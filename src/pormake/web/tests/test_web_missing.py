"""Missing linkers and clusters: what the page and the command line build."""

import io
import json
from wsgiref.util import setup_testing_defaults

import ase.io
import numpy as np
import pytest

from pormake import cli

from .cif_tools import assert_same_file

PCU = {
    "topology": "pcu",
    "supercell": "2x1x1",
    "nodes": {"0": "N16"},
    "edges": {"0-0": "E14"},
    "max_enlarged_atoms": 0,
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


def test_a_missing_linker_leaves_a_cap_on_both_nodes(app):
    """The atoms of the caps belong to the slot, which a click can select."""
    whole = ask(app, "/api/builds", PCU)
    result = ask(app, "/api/builds", PCU | {"removed": [1]})
    benzene = 10  # C6H4 in place of a linker
    assert result["n_atoms"] == whole["n_atoms"] - benzene + 2
    assert result["owners"].count(1) == 2
    assert result["slots"][1]["block"] == "E14 replaced by 2 H"
    assert result["cell"] == pytest.approx(whole["cell"], abs=0.01)
    assert result["warnings"] == whole["warnings"]


def test_the_page_learns_which_slots_are_missing(app):
    """What chance chose is marked in the net, before anything is built."""
    body = PCU | {"removed": [0], "drawn": {"0-0": "50%"}}
    missing = ask(app, "/api/code", body)["missing"]
    beside = {1, 2, 3, 5}
    assert missing["drawn"] == {"0-0": [1, 2]}
    assert {0, *beside} < set(missing["slots"]) < {0, *beside, 6, 7}
    assert "problem" not in missing
    assert "missing" not in ask(app, "/api/code", PCU)


def test_a_share_that_takes_nothing_out_is_said(app):
    """Neither the page nor the name of the file claim a defect."""
    body = PCU | {"drawn": {"0-0": "1%"}}
    [note] = ask(app, "/api/code", body)["missing"]["notes"]
    assert note.startswith("1% of 6 linkers is less than one")
    result = ask(app, "/api/builds", body)
    assert note in result["warnings"]
    assert result["title"] == ask(app, "/api/builds", PCU)["title"]
    # The name of another structure is not used again.
    again = body | {"taken": [result["title"]]}
    assert ask(app, "/api/builds", again)["title"] == f"{result['title']}-2"


@pytest.mark.parametrize("path", ["/api/builds", "/api/code"])
def test_a_larger_cell_is_offered_if_no_node_is_left(app, path):
    """The page turns the choice into a button."""
    answer = ask(app, path, PCU | {"supercell": "1", "removed": [0]})
    told = answer.get("missing", answer)
    assert "2x1x1" in told.get("problem", told.get("error"))
    assert told["choices"] == {"cells": [2, 1, 1]}


def test_caps_without_room_are_explained(app):
    """That turns out while the blocks are made, and is no failure."""
    body = PCU | {"edges": {"0-0": "E50"}, "removed": [1], "cap": "Cs"}
    error = ask(app, "/api/builds", body)["error"]
    assert error.startswith("This cannot be taken out. E50 is too short")


def test_a_cap_is_no_block_for_a_node(app):
    """One point gives a block no direction, even if a node has one edge."""
    net = """CRYSTAL
  NAME loose
  GROUP P1
  CELL 1 1 1 90 90 90
  NODE a 5 0 0 0
  NODE b 1 0.4 0.4 0.4
  EDGE 0 0 0 1 0 0
  EDGE 0 0 0 0 1 0
  EDGE a b
END
"""
    cap = "2\n\nF 0.6 0 0\nX 0 0 0\n"
    body = {"topology": "loose.cgd", "uploads": {"loose.cgd": net}}
    upload = body | {"filename": "cap.xyz", "text": cap}
    assert ask(app, "/api/building-blocks", upload)["fits"] == {}
    body["uploads"]["cap.xyz"] = cap
    body["nodes"] = {"0": "N133", "1": "cap.xyz"}
    error = ask(app, "/api/builds", body)["error"]
    assert "Node type 1 has only one neighbor" in error


@pytest.mark.parametrize("which", ["cap", "metal_cap"])
def test_large_caps_count_for_the_size(app, which):
    """Many caps of a large molecule are no way around the limit."""
    rows = "\n".join(f"C 0 {i} 0" for i in range(900))
    big = f"901\n\n{rows}\nX -0.7 0 0\n900 0 S\n"
    body = {
        "topology": "pcu",
        "supercell": "3",
        "nodes": {"0": "N16"},
        "edges": {"0-0": "E14"},
        "drawn": {"0-0": "50%"},
        which: "big.xyz",
        "uploads": {"big.xyz": big},
    }
    assert "at most 30000" in ask(app, "/api/builds", body)["error"]


@pytest.mark.parametrize(
    "changes",
    [
        {"removed": [4]},
        {"removed": [0, 6], "cap": "F"},
        {"supercell": "2", "removed": [0], "drawn": {"0-0": "3"}, "seed": 4},
    ],
    ids=["node", "node and linker", "node and drawn"],
)
def test_code_removes_nodes_like_the_page(app, tmp_path, monkeypatch, changes):
    """Whoever goes on in Python gets the vacancy that the page shows."""
    result = check_code_and_page(app, tmp_path, monkeypatch, PCU | changes)
    assert changes["removed"][0] not in result["owners"]


def test_water_is_a_cap_for_metal_atoms(app, tmp_path, monkeypatch):
    """The page says so, once, if there is hydrogen instead."""
    body = PCU | {
        "nodes": {"0": "N_octahedral_Zn"},
        "edges": {"0-0": "E_bipyridine"},
        "removed": [1, 4],
    }
    found = ask(app, "/api/builds", body)["warnings"]
    assert sum("use the block C_water" in each for each in found) == 1
    result = check_code_and_page(
        app, tmp_path, monkeypatch, body | {"cap": "C_water"}
    )
    assert "O" in ase.io.read(io.StringIO(result["cif"]), format="cif").symbols
    assert not any("C_water" in each for each in result["warnings"])


#: Nodes that end in carbon next to nodes that are a metal atom.
TWO_ENDS = {
    "topology": "pts",
    "nodes": {"0": "N_tetrahedral_Zn", "1": "N13"},
    "edges": {"0-1": "E_dipyridylbenzene"},
    "max_enlarged_atoms": 0,
}


def test_metal_atoms_have_a_cap_of_their_own(app, tmp_path, monkeypatch):
    """The page, its code and the command line build the same structure."""
    body = TWO_ENDS | {"removed": [6], "metal_cap": "C_water"}
    result = check_code_and_page(app, tmp_path, monkeypatch, body)
    atoms = ase.io.read(io.StringIO(result["cif"]), format="cif")
    before = ase.io.read(
        io.StringIO(ask(app, "/api/builds", TWO_ENDS)["cif"]), format="cif"
    )
    owners = np.array(result["owners"])
    # Water with three atoms at the metal, and hydrogen at the other end.
    assert sorted(atoms.symbols[owners == 6]) == ["H", "H", "H", "O"]
    assert len(atoms) < len(before)
    assert not any("C_water" in each for each in result["warnings"])

    output = tmp_path / "out.cif"
    args = ["build", "pts", "-n", "0=N_tetrahedral_Zn", "-n", "1=N13"]
    args += ["-e", "0-1=E_dipyridylbenzene", "--max-enlarged-atoms", "0"]
    args += ["--remove", "6", "--metal-cap", "C_water", "-o", str(output)]
    assert cli.main(args) == 0
    name = f"data_{result['title']}\n"
    assert_same_file(
        output.read_text(), result["cif"].replace(name, "data_out\n")
    )


def test_an_element_can_be_the_cap_of_metal_atoms(app, tmp_path, monkeypatch):
    body = TWO_ENDS | {"removed": [6], "cap": "F", "metal_cap": "Cl"}
    result = check_code_and_page(app, tmp_path, monkeypatch, body)
    symbols = ase.io.read(io.StringIO(result["cif"]), format="cif").symbols
    owners = np.array(result["owners"])
    assert sorted(symbols[owners == 6]) == ["Cl", "F"]


@pytest.mark.parametrize(
    "changes",
    [
        {"drawn": {"0": "1"}},
        {
            "removed": [0, 9],
            "drawn": {"0": "25%", "0-0": "3"},
            "seed": 4,
            "cap": "F",
        },
    ],
    ids=["alone", "with linkers and slots"],
)
def test_code_draws_the_nodes_of_the_page(app, tmp_path, monkeypatch, changes):
    body = PCU | {"supercell": "2"} | changes
    result = check_code_and_page(app, tmp_path, monkeypatch, body)
    missing = ask(app, "/api/code", body)["missing"]
    n, _ = missing["drawn"]["0"]
    types = ask(app, "/api/topologies", {"topology": "pcu", "supercell": "2"})
    nodes = {node["slot"] for node in types["nodes"]}
    gone = nodes & set(missing["slots"])
    assert len(gone) == n + (0 in changes.get("removed", ()))
    assert gone.isdisjoint(result["owners"])


def test_whole_rods_are_drawn(app, tmp_path, monkeypatch):
    """These rods share bonds, so two neighbors are never drawn."""
    body = {
        "topology": "hcb",
        "supercell": "2x2x2",
        "nodes": {"0": "Zn-IRMOF-74"},
        "drawn": {"0": "2"},
    }
    missing = ask(app, "/api/code", body)["missing"]
    assert missing["drawn"] == {"0": [2, 8]}
    result = check_code_and_page(app, tmp_path, monkeypatch, body)
    assert len(set(missing["slots"]) - set(result["owners"])) >= 4


def test_code_removes_nodes_without_linkers_like_the_page(
    app, tmp_path, monkeypatch
):
    """The caps stand in the place of the node, so nothing stays open."""
    body = {
        "topology": "tbo",
        "nodes": {"0": "N10", "1": "N409"},
        "removed": [0, 3],
    }
    result = check_code_and_page(app, tmp_path, monkeypatch, body)
    assert result["owners"].count(0) == 3


MIL_53 = {
    "topology": "sql",
    "supercell": "2x1x2",
    "nodes": {"0": "Al-MIL-53"},
    "edges": {"0-0": "phenylene"},
}


@pytest.mark.parametrize(
    ("changes", "lost"),
    [
        # A linker is C6H4, and a hydrogen atom closes each of its two ends.
        ({"removed": [2]}, {"C": 6, "H": 2}),
        ({"drawn": {"0-0": "25%"}, "seed": 5}, {"C": 12, "H": 4}),
        # Two periods of Al2(OH)2(CO2)4 with three linkers each. There are
        # two ends in each period where a linker was bonded to the other rod.
        ({"removed": [0]}, {"Al": 4, "O": 20, "C": 44, "H": 24}),
    ],
    ids=["linker", "drawn", "rod"],
)
def test_rods_and_their_linkers_can_be_missing(
    app, tmp_path, monkeypatch, changes, lost
):
    """The code builds what the page shows, and nothing else moves."""
    whole = ask(app, "/api/builds", MIL_53)["arrangements"][0]
    result = check_code_and_page(app, tmp_path, monkeypatch, MIL_53 | changes)
    before, after = (
        ase.io.read(io.StringIO(each["cif"]), format="cif").symbols
        for each in (whole, result)
    )
    counts = {s: before.count(s) - after.count(s) for s in lost}
    assert counts == lost
    assert len(before) - len(after) == sum(lost.values())
    assert result["cell"] == pytest.approx(whole["cell"], abs=0.01)


def test_a_rod_is_missing_in_all_periods(app):
    """The page marks the slots of the rod that nobody clicked."""
    missing = ask(app, "/api/code", MIL_53 | {"removed": [0]})["missing"]
    assert set(missing["slots"]) == {0, 3, 1, 2, 8, 4, 5, 11}
    # A file of the user is not sent again, so the page tells what it is.
    body = MIL_53 | {"nodes": {"0": "own.xyz"}, "removed": [0]}
    for endless, slots in [(["own.xyz"], {0, 3}), ([], {0})]:
        body["endless"] = endless
        missing = ask(app, "/api/code", body)["missing"]
        assert {0, 3} & set(missing["slots"]) == slots


@pytest.mark.parametrize(
    ("body", "cells"),
    [
        (MIL_53 | {"supercell": "1x1x2"}, [2, 1, 2]),
        (
            {
                "topology": "stack",
                "supercell": "2x2x1",
                "nodes": {"0": "Zn2-bdc2"},
                "edges": {"0-0": "dabco"},
            },
            [2, 2, 2],
        ),
    ],
    ids=["rods", "sheets"],
)
def test_more_rods_and_sheets_are_offered_and_not_longer_ones(app, body, cells):
    """More periods of the only rod would not leave another one."""
    answer = ask(app, "/api/builds", body | {"removed": [0]})
    assert answer["choices"] == {"cells": cells}


@pytest.mark.parametrize("on_edges", ["-1", "-2", "-3"])
def test_a_cell_with_another_rod_is_offered_on_strands(app, on_edges):
    """Twice the cell along the only rod would not leave another one."""
    body = {"topology": "pcu", "symmetry": "P1"}
    net = ask(app, "/api/topologies", body)
    [ends] = [
        [end["position"] for end in edge["ends"]]
        for edge in net["edges"]
        if edge["symmetry_type"] == int(on_edges)
    ]
    step = [abs(b - a) for a, b in zip(*ends, strict=True)]
    body["nodes"] = {"0": "Al-MIL-53"}
    body["edges"] = {on_edges: "Al-MIL-53"}
    answer = ask(app, "/api/builds", body | {"removed": [0]})
    along = step.index(max(step))
    expected = [1, 2, 1] if along == 0 else [2, 1, 1]
    assert answer["choices"] == {"cells": expected}


def test_a_part_of_a_rod_is_no_linker(app):
    """Neither a click nor chance takes a piece out of a rod."""
    body = {
        "topology": "etb",
        "nodes": {"0": "Zn-MOF-74"},
        "edges": {"-1": "dobdc-ring", "-2": "Zn-MOF-74"},
    }
    net = ask(app, "/api/topologies", body)
    strand = {
        edge["slot"] for edge in net["edges"] if edge["symmetry_type"] == -2
    }
    drawn = ask(app, "/api/code", body | {"drawn": {"0-0": "100%"}})["missing"]
    assert strand.isdisjoint(drawn["slots"])
    assert drawn["drawn"]["0-0"] == [net["n_edges"] - len(strand)] * 2
    slot = min(strand)
    missing = ask(app, "/api/code", body | {"removed": [slot]})["missing"]
    assert "is a part of a rod or sheet" in missing["problem"]
    whole = ask(app, "/api/code", body | {"removed": [0]})["missing"]["slots"]
    [beside] = [each for each in net["strands"][0]["strands"] if 0 in each]
    assert {i for i in whole if i < net["n_nodes"]} == set(beside)


def check_code_and_page(app, tmp_path, monkeypatch, body):
    """Compare the structure of the page with that of its Python code."""
    result = ask(app, "/api/builds", body)
    assert "error" not in result, result
    # Rods and sheets can have several arrangements. The code writes the first.
    result |= result.get("arrangements", [{}])[0]
    monkeypatch.chdir(tmp_path)
    exec(compile(ask(app, "/api/code", body)["code"], "code", "exec"), {})
    [path] = tmp_path.glob("*.cif")
    assert path.stem == result["title"]
    assert_same_file(path.read_text(), result["cif"])
    return result


def test_the_command_line_removes_nodes(tmp_path):
    output = tmp_path / "out.cif"
    args = ["build", "pcu", "-n", "0=N16", "-e", "0-0=E14", "-s", "2x1x1"]
    assert cli.main([*args, "--remove", "4", "-o", str(output)]) == 0
    assert "H" in ase.io.read(output).symbols


def test_the_command_line_warns_if_nothing_is_left_out(tmp_path, capsys):
    args = ["build", "pcu", "-n", "0=N16", "-e", "0-0=E14"]
    args += ["--remove-linkers", "0-0=1%", "-o", str(tmp_path / "out.cif")]
    assert cli.main(args) == 0
    err = capsys.readouterr().err
    assert "warning: 1% of 3 linkers is less than one" in err


def test_the_command_line_draws_nodes(tmp_path, capsys):
    args = ["build", "pcu", "-n", "0=N16", "-e", "0-0=E14", "-s", "2x2x1"]
    args += ["--remove-nodes", "0=25%", "-o", str(tmp_path / "out.cif")]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "left out: 1 of 4 nodes of type 0, slots " in out


def test_the_command_line_leaves_out_the_linkers_of_the_page(
    app, tmp_path, capsys
):
    """The same numbers mean the same structure in both."""
    output = tmp_path / "out.cif"
    args = ["build", "pcu", "-n", "0=N16", "-e", "0-0=E14", "-s", "2x1x1"]
    args += ["--remove", "1, 2", "--remove-linkers", "0-0=50%"]
    args += ["--seed", "3", "--cap", "F", "-o", str(output)]
    args += ["--max-enlarged-atoms", "0"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "left out: slots 1, 2\n" in out
    assert "left out: 2 of 4 linkers of edge type 0-0, slots " in out
    body = PCU | {"removed": [1, 2], "drawn": {"0-0": "50%"}, "seed": 3}
    result = ask(app, "/api/builds", body | {"cap": "F"})
    name = f"data_{result['title']}\n"
    assert_same_file(
        output.read_text(), result["cif"].replace(name, "data_out\n")
    )
