"""Take a crystal apart on the page and build it again from the blocks."""

import functools
import io
import json
from wsgiref.util import setup_testing_defaults

import numpy as np
import pytest

import pormake
from pormake.periodic_block import find_bonds
from pormake.web.app import Application

MOF_5 = {"topology": "pcu", "nodes": {"0": "N16"}, "edges": {"0-0": "E14"}}
MOF_74 = {
    "topology": "hcb",
    "nodes": {"0": "Zn-MOF-74"},
    "edges": {"0-0": "dobdc-ring"},
}
#: A chain of carbon atoms along c, with a symmetry operation to apply.
SMALL = """data_small
_cell_length_a 10
_cell_length_b 10
_cell_length_c 3
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P -1'
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'-x, -y, -z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
C1 C 0.05 0.0 0.25 OCCUPANCY
"""


@pytest.fixture(scope="module")
def ask(layer_cache):
    """Return a function that sends a request to one page."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PORMAKE_CACHE_DIR", str(layer_cache))
        yield functools.partial(request, Application())


def request(app, path, body):
    """Send a request and return the last line of the answer."""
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
    return json.loads(
        b"".join(app(environ, lambda *args: None)).splitlines()[-1]
    )


def cuts_between(crystal, *ends):
    """Return all bonds of one kind."""
    [kind] = [kind for kind in crystal["kinds"] if kind["ends"] == [*ends]]
    return kind["pairs"]


@pytest.fixture(scope="module")
def mof_5(ask):
    """MOF-5 as a file."""
    text = ask("/api/builds", MOF_5)["cif"]
    return {"filename": "MOF-5.cif", "text": text}


def test_bonds_are_sorted_by_kind(ask, mof_5):
    """One click cuts all bonds that are equal, not one of hundreds."""
    crystal = ask("/api/crystals", mof_5)
    assert crystal["n_atoms"] == 53
    assert crystal["warnings"] == []
    kinds = {tuple(kind["ends"]): kind for kind in crystal["kinds"]}
    linker = kinds["C(C3)", "C(CO2)"]
    assert (linker["n"], len(linker["pairs"])) == (6, 6)
    assert 1.4 < linker["length"] < 1.6
    assert sum(kind["n"] for kind in kinds.values()) == 64
    assert crystal["cif"].count(" 1_") > 0  # bonds into the next cell


def test_blocks_of_a_crystal_build_it_again(ask, mof_5):
    """What was cut can be used at once, and gives the crystal back."""
    cuts = cuts_between(ask("/api/crystals", mof_5), "C(C3)", "C(CO2)")
    answer = ask("/api/crystals/blocks", mof_5 | {"cuts": cuts})
    assert answer["n_units"] == 4
    cluster, linker = sorted(
        answer["units"], key=lambda unit: -unit["connection_points"]
    )
    assert (cluster["formula"], cluster["count"]) == ("C6O13Zn4", 1)
    assert (linker["formula"], linker["count"]) == ("C6H4", 3)
    assert len(linker["atoms"]) == 12  # with both connection points

    own = {
        "topology": "pcu",
        "nodes": {"0": "cluster.xyz"},
        "edges": {"0-0": "linker.xyz"},
        "uploads": {
            "cluster.xyz": cluster["text"],
            "linker.xyz": linker["text"],
        },
    }
    again = ask("/api/builds", own)
    assert again["n_atoms"] == 53
    assert again["max_rmsd"] < 0.01
    original = ask("/api/builds", MOF_5)
    np.testing.assert_allclose(again["cell"], original["cell"], rtol=0.01)


def test_rods_come_out_as_rods(ask):
    """A crystal with rods gives a block that fits a layer net."""
    [best, *_] = ask("/api/builds", MOF_74)["arrangements"]
    file = {"filename": "MOF-74.cif", "text": best["cif"]}
    crystal = ask("/api/crystals", file)
    cuts = [
        pair
        for kind in crystal["kinds"]
        if kind["ends"] == ["C(C2O)", "O(CZn2)"]
        or kind["ends"] == ["C(C3)", "C(CO2)"]
        for pair in kind["pairs"]
    ]
    units = ask("/api/crystals/blocks", file | {"cuts": cuts})["units"]
    rods = [unit for unit in units if unit.get("kind") == "rod"]
    assert rods, [unit["formula"] for unit in units]
    checked = ask(
        "/api/building-blocks", {"filename": "a.xyz", "text": rods[0]["text"]}
    )
    assert checked["kind"] == "rod"


def test_code_writes_the_same_blocks(ask, mof_5, tmp_path, monkeypatch):
    """Whoever goes on in Python gets the files of the page."""
    cuts = cuts_between(ask("/api/crystals", mof_5), "C(C3)", "C(CO2)")
    units = ask("/api/crystals/blocks", mof_5 | {"cuts": cuts})["units"]
    names = {str(unit["number"]): f"{unit['formula']}.xyz" for unit in units}
    body = {"filename": "MOF-5.cif", "cuts": cuts, "names": names}
    code = ask("/api/crystals/code", body)["code"]
    (tmp_path / "MOF-5.cif").write_text(mof_5["text"])
    monkeypatch.chdir(tmp_path)

    exec(compile(code, "code", "exec"), {})

    for unit in units:
        assert (tmp_path / f"{unit['formula']}.xyz").read_text() == unit["text"]


def test_symmetry_is_applied_and_disorder_is_told(ask):
    """All atoms of the cell count, whether they are always there or not."""
    file = {
        "filename": "small.cif",
        "text": SMALL.replace("OCCUPANCY", "1.0"),
    }
    crystal = ask("/api/crystals", file)
    assert (crystal["n_atoms"], crystal["warnings"]) == (2, [])
    file["text"] = SMALL.replace("OCCUPANCY", "0.5")
    [warning] = ask("/api/crystals", file)["warnings"]
    assert "occupancy" in warning
    file["text"] = SMALL.replace("0.05 0.0 0.25 OCCUPANCY", "0.02 0 0.05 1")
    [warning] = ask("/api/crystals", file)["warnings"]
    assert "too close" in warning


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"filename": "a.xyz"}, "must end in .cif"),
        ({"filename": "../a.cif"}, "no slashes"),
        ({"text": ""}, "not a readable CIF file"),
        ({"text": "<html>"}, "not a readable CIF file"),
        ({"text": "data_x\n_cell_length_a 1\n"}, "readable CIF file"),
        ({"cuts": [[0]]}, "pairs of atoms"),
        ({"cuts": [[0, -1]]}, "pairs of atoms"),
        ({"cuts": [[0, 1]]}, "not bonded"),
        ({"cuts": []}, "Choose more bonds to cut"),
    ],
)
def test_unusable_crystals_are_explained(ask, mof_5, change, expected):
    """A sentence says what to do."""
    answer = ask("/api/crystals/blocks", mof_5 | {"cuts": []} | change)
    assert expected in answer["error"]
    assert "/pormake" not in answer["error"]


def test_every_bond_is_found_once(database):
    """The list holds what cut_blocks compares its pairs with."""
    framework = pormake.Builder().build_by_type(
        database.get_topology("pcu"), {0: database.get_building_block("N16")}
    )
    bonds = find_bonds(framework.atoms)
    keys = {(b.i, b.j, b.image) for b in bonds}
    keys |= {(b.j, b.i, tuple(-n for n in b.image)) for b in bonds}
    assert len(keys) == 2 * len(bonds) == 2 * len(framework.bonds)
