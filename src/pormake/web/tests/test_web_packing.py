"""Stacked layers and nets in each other: what page and command line build."""

import io
import json
from wsgiref.util import setup_testing_defaults

import numpy as np
import pytest

from pormake import cli
from pormake.web import builds

from .cif_tools import assert_same_file

COF = {
    "topology": "hcb",
    "nodes": {"0": "N10"},
    "edges": {"0-0": "E14"},
}
MOF_5 = {
    "topology": "pcu",
    "supercell": "2",
    "nodes": {"0": "N16"},
    "edges": {"0-0": "E14"},
}
PILLARED = {
    "topology": "stack",
    "nodes": {"0": "Zn2-bdc2"},
    "edges": {"0-0": "E14"},
}


def ask(app, path, body):
    """Send a request to the page and return the last line of its answer."""
    data = json.dumps(body).encode()
    environ = {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": path,
        "HTTP_HOST": "localhost",
        "HTTP_X_PORMAKE": "1",
        "CONTENT_TYPE": "application/json",
        "CONTENT_LENGTH": str(len(data)),
        "wsgi.input": io.BytesIO(data),
    }
    setup_testing_defaults(environ)
    chunks = app(environ, lambda *args: None)
    return json.loads(b"".join(chunks).splitlines()[-1])


def test_layers_are_stacked_as_asked(app):
    """The result says what was chosen, and which atom is in which layer."""
    plain = ask(app, "/api/builds", COF)
    assert plain["packing"] is None
    body = COF | {"stacking": "serrated", "slip": 2, "spacing": 5}
    result = ask(app, "/api/builds", body)
    packing = result["packing"]
    assert packing["summary"] == (
        "serrated, 2 layers per cell, 5.00 angstrom apart"
    )
    assert f"Packing: {packing['summary']}" in result["cif"]
    assert (packing["kind"], packing["slip"]) == ("layers", 2)
    assert 0 <= packing["direction"] < 360
    n = plain["n_atoms"]
    assert packing["copy_of_atom"] == [0] * n + [1] * n
    assert result["n_atoms"] == 2 * n
    assert result["cell"][2] == pytest.approx(10)
    assert result["title"] == "hcb-N10-E14-serrated-5A"
    # A click on an atom finds the slot of the net that was chosen.
    assert result["owners"] == 2 * plain["owners"]
    assert result["slots"] == plain["slots"]


def test_layers_without_room_are_built_with_a_warning(app):
    """As in Python, where this may be what somebody wants to relax."""
    body = COF | {"stacking": "staggered", "spacing": 2.5}
    result = ask(app, "/api/builds", body)
    assert result["packing"]["overlaps"]
    [warning] = result["warnings"]
    assert warning.startswith("The layers overlap")
    assert "spacing=" in warning


def test_a_number_that_has_room_is_offered(app):
    """The page turns the choice into a button."""
    result = ask(app, "/api/builds", MOF_5 | {"nets": 3})
    assert result["error"].startswith("There is no room for 3 copies")
    assert "The largest number that fits is 2" in result["error"]
    assert result["choices"] == {"nets": 2, "inverted": False}
    result = ask(app, "/api/builds", MOF_5 | result["choices"])
    assert result["packing"]["copies"] == 2
    assert result["packing"]["room"] == pytest.approx(1.40, abs=0.02)
    assert "kept" not in result
    body = MOF_5 | {"nets": 3, "inverted": True}
    assert ask(app, "/api/builds/room", body)["room_for"] == 2


def test_a_net_that_has_to_be_inverted_is_offered(app):
    """The button of the page builds what has room."""
    body = {
        "topology": "lon",
        "nodes": {"0": "N600"},
        "edges": {"0-0": "E14"},
    }
    answer = ask(app, "/api/builds/room", body)
    assert (answer["room_for"], answer["inverted"]) == (2, True)
    assert answer["room"] == pytest.approx(1.35, abs=0.01)
    result = ask(app, "/api/builds", body | {"nets": 2})
    assert result["choices"] == {"nets": 2, "inverted": True}
    result = ask(app, "/api/builds", body | result["choices"])
    assert not result["packing"]["overlaps"]


def test_what_does_not_repeat_like_that_is_explained(app):
    """The functions know better than a table of nets would."""
    layers = ask(app, "/api/builds", MOF_5 | {"stacking": "abc"})
    assert layers["error"].startswith("Only frameworks that repeat in two")
    nets = ask(app, "/api/builds", COF | {"nets": 2})
    assert nets["error"].startswith("Only frameworks that repeat in three")
    assert nets["choices"] == {}
    assert "repeat in three" in ask(app, "/api/builds/room", COF)["error"]


def test_another_packing_needs_no_other_build(app, monkeypatch):
    """Changing it is quick, however long the build took."""
    body = MOF_5 | {"accuracy": 5}  # not built in another test
    plain = ask(app, "/api/builds", body)

    def refuse(*args):
        raise AssertionError("it was built again")

    monkeypatch.setattr(builds, "_run_builder", refuse)
    assert ask(app, "/api/builds/room", body)["room_for"] == 2
    packed = ask(app, "/api/builds", body | {"nets": 2, "inverted": True})
    assert packed["packing"]["copies"] == 2
    assert ask(app, "/api/builds", body) == plain
    with pytest.raises(AssertionError, match="built again"):
        ask(app, "/api/builds", body | {"accuracy": 4})


def test_size_counts_all_copies(app):
    """A packing is no way around the limit."""
    body = MOF_5 | {"supercell": "6", "nets": 4}
    assert "at most 30000" in ask(app, "/api/builds", body)["error"]
    # This shows only after the build, as the net has two layers per cell.
    result = ask(app, "/api/builds", MOF_5 | {"nets": 2})
    assert result["n_atoms"] == 2 * 424


def test_pillared_layers_can_be_in_each_other(app):
    """Whatever the builder, the finished framework decides."""
    result = ask(app, "/api/builds", PILLARED | {"nets": 2})
    [best] = result["arrangements"]
    assert best["packing"]["copies"] == best["number"] + 1 == 2
    assert best["n_atoms"] == len(best["packing"]["copy_of_atom"]) == 88
    assert result["n_without_room"] == 0
    assert set(best["owners"]) == {0, 1}
    answer = ask(app, "/api/builds/room", PILLARED | {"arrangement": 1})
    assert answer["room_for"] == 2


def test_rods_without_room_are_explained(app):
    """If no arrangement has room, the best one says why."""
    body = {
        "topology": "hcb",
        "nodes": {"0": "Zn-MOF-74"},
        "edges": {"0-0": "dobdc-ring"},
    }
    result = ask(app, "/api/builds", body | {"nets": 2})
    assert "no room for 2 copies" in result["error"]
    answer = ask(app, "/api/builds/room", body)
    assert answer == {"room_for": 1, "inverted": False, "room": None}


def test_the_command_line_packs_like_the_page(app, tmp_path, capsys):
    """The same choices mean the same structure in both."""
    output = tmp_path / "out.cif"
    args = ["build", "pcu", "-n", "0=N16", "-e", "0-0=E14", "-s", "2"]
    args += ["--interpenetrate", "2", "--remove", "1", "-o", str(output)]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "packing: 2 interpenetrating copies\n" in out
    assert "closest atoms of different nets: 14" in out
    result = ask(app, "/api/builds", MOF_5 | {"nets": 2, "removed": [1]})
    name = f"data_{result['title']}\n"
    assert_same_file(
        output.read_text(), result["cif"].replace(name, "data_out\n")
    )


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--interpenetrate", "3"], "The largest number that fits is 2"),
        (["--spacing", "3.4"], "also choose how they are stacked"),
        (["--stacking", "abc"], "repeats in three directions"),
    ],
)
def test_the_command_line_explains_what_is_not_possible(
    tmp_path, capsys, args, expected
):
    base = ["build", "pcu", "-n", "0=N16", "-e", "0-0=E14", "-s", "2"]
    output = tmp_path / "out.cif"
    assert cli.main([*base, *args, "-o", str(output)]) != 0
    assert expected in capsys.readouterr().err
    assert not output.exists()


def test_the_command_line_stacks_layers(app, layer_cache, tmp_path, capsys):
    """The direction that was found is told, for whoever wants it again."""
    output = tmp_path / "out.cif"
    args = ["build", "hcb", "-n", "0=N10", "-e", "0-0=E14", "-o", str(output)]
    args += ["--stacking", "inclined", "--slip", "2.5", "--spacing", "6"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    result = ask(
        app,
        "/api/builds",
        COF | {"stacking": "inclined", "slip": 2.5, "spacing": 6},
    )
    direction = result["packing"]["direction"]
    assert f"slips by 2.50 Å, {direction:.0f}° from a" in out
    assert np.isclose(result["cell"], cell_of(output), atol=0.01).all()


def cell_of(path):
    """Return the lengths and angles of the cell in a CIF file."""
    lines = path.read_text().splitlines()
    return [
        float(line.split()[1])
        for line in lines
        if "_cell_length" in line or "_cell_angle" in line
    ]
