"""Every choice on the web page: the Python code gives the same structure."""

import io
import json
import re
from importlib.resources import files
from urllib.parse import parse_qsl
from wsgiref.util import setup_testing_defaults

import ase.io
import numpy as np
import pytest

import pormake

from .cif_tools import assert_same_file, best_of

PCU = {"topology": "pcu", "nodes": {"0": "N16"}, "edges": {"0-0": "E14"}}
TBO = {
    "topology": "tbo",
    "nodes": {"0": "N10", "1": "N409"},
    "edges": {"0-1": "E41"},
}
NETS = """CRYSTAL
  NAME cubes
  GROUP Pm-3m
  CELL 1 1 1 90 90 90
  NODE 1 6 0 0 0
  EDGE 0 0 0 1 0 0
END
CRYSTAL
  NAME squares
  GROUP p4mm
  CELL 1 1 90
  NODE 1 4 0 0
  EDGE 0 0 1 0
END
"""
FIRST_NET = NETS[: NETS.index("END") + 4]
#: Three or five diamond nets, which the file leaves open.
DIAMONDS = """CRYSTAL
  NAME diamonds
  GROUP I41/amd:2
  CELL 1.633 1.633 0.4619 90 90 90
  NODE V1 4 0 0.75 0.125
  EDGE_CENTER 0.5 0 0
END
"""
#: A cap: its connection point is where the bond to the neighbor is cut.
METHYL = """5
methyl
C 0 0 0
H 0.363 1.028 0
H 0.363 -0.514 0.890
H 0.363 -0.514 -0.890
X -0.75 0 0
0 1 S
0 2 S
0 3 S
0 4 S
"""
#: Strands along a and strands along b, joined where they cross.
CROSSED = """CRYSTAL
  NAME crossed
  GROUP P1
  CELL 1 1 2 90 90 90
  NODE A 4 0 0 0
  NODE B 4 0 0 0.5
  EDGE A 1 0 0
  EDGE B 0 1 0.5
  EDGE A 0 0 0.5
  EDGE B 0 0 1
END
"""
#: One arm up and one arm down in each period.
TWO_ARMS = """7
Lattice="0 0 0 0 0 0 0 0 4" pbc="F F T"
Zn 0 0 0
O 0 0 1.333333
O 0 0 -1.333333
C 2 0 0
C -2 0 0
X 2.75 0 0
X -2.75 0 0
0 1 S
0 2 S
1 2 S
0 3 S
0 4 S
3 5 S
4 6 S
"""
MOF_74 = {
    "topology": "etb",
    "nodes": {"0": "Zn-MOF-74"},
    "edges": {"-1": "dobdc-ring", "-2": "Zn-MOF-74"},
}
CROSSED_RODS = {
    "topology": "crossed.cgd",
    "nodes": {"0": "arms.xyz", "1": "arms.xyz"},
    "edges": {"-1": "arms.xyz", "-2": "arms.xyz"},
    "uploads": {"crossed.cgd": CROSSED, "arms.xyz": TWO_ARMS},
    "endless": ["arms.xyz"],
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


@pytest.fixture(scope="module")
def build(app):
    """Return a function that builds a selection, each only once."""
    known = {}

    def build(selection):
        key = json.dumps(selection, sort_keys=True)
        if key not in known:
            known[key] = ask(app, "/api/builds", selection)
        return known[key]

    return build


def with_charges(name):
    """Return the file of a block with a charge on every atom."""
    block = pormake.Database().get_building_block(name)
    lines = (pormake.Database().bb_dir / f"{name}.xyz").read_text().split("\n")
    for i in range(2, 2 + block.n_atoms):
        lines[i] += f" {0.01 * i:.3f}"
    return "\n".join(lines)


SELECTIONS = {
    "single slots": TBO | {"slots": {"60": "E1", "61": "E1", "70": ""}},
    "another node at one slot": PCU
    | {"supercell": "2x1x1", "slots": {"4": "N9"}},
    "classes of edges": {
        "topology": "pcu",
        "supercell": "2",
        "symmetry": "1",
        "nodes": {"0": "N16"},
        "edges": {"-1": "E14", "-2": ""},
    },
    "single atoms": PCU
    | {
        "supercell": "2x1x1",
        "nodes": {"0": "N_octahedral_Fe"},
        "slots": {"4": "N_trigonal_prismatic_Zr (mirror image)"},
    },
    "types after two steps": {
        "topology": "pcu",
        "supercell": "2",
        "symmetry": "0.0",
        "nodes": {"0": "N16", "1": "N9"},
    },
    "no symmetry": {
        "topology": "pcu",
        "supercell": "2x1x1",
        "symmetry": "P1",
        "nodes": {"0": "N16", "1": "N16"},
        "edges": {"0-0": "E14", "0-1": "E1"},
    },
    "fixed turns": PCU | {"turns": {"0": [2, 3, 1, 0, 4, 5], "2": [1, 0]}},
    "options": PCU | {"accuracy": 4, "optimize_orientation": False},
    "blocks that do not settle": TBO | {"settle": False},
    "exactly symmetric blocks": TBO | {"symmetrize": True},
    "gap between layers": {
        "topology": "hcb",
        "nodes": {"0": "N10"},
        "gap": 5.5,
    },
    "mirror image": PCU | {"edges": {"0-0": "E14 (mirror image)"}},
    "sheets of two kinds": {
        "topology": "stack",
        "sheets": 2,
        "nodes": {"0": "Zn2-bdc2", "1": "Zn2-bdc2-py2"},
    },
    "a rod at one slot": {
        "topology": "sql",
        "supercell": "2x1x1",
        "nodes": {"0": "Al-MIL-53"},
        "slots": {"3": "rod.xyz", "4": "E73"},
        "edges": {"0-0": "phenylene"},
        "uploads": {
            "rod.xyz": (
                pormake.Database().bb_dir.with_name("periodic_bbs")
                / "Al-MIL-53.xyz"
            ).read_text()
        },
        "endless": ["rod.xyz"],
    },
    "rods and ordinary nodes on a layer": {
        "topology": "sql",
        "supercell": "2x2x1",
        "nodes": {"0": "Al-MIL-53"},
        "slots": {"3": "N12", "6": "N12"},
    },
    "a rod on the strands of a net": MOF_74,
    "rods that cross": CROSSED_RODS,
    "a rod and linkers left out between strands": CROSSED_RODS
    | {
        "supercell": "2x2x1",
        "edges": CROSSED_RODS["edges"] | {"-3": "E14", "-4": "E14"},
        "removed": [1],
        "drawn": {"-3": "1"},
    },
    "a rod on the strands of a net with copies": {
        "topology": "d.cgd",
        "copies": 3,
        "symmetry": "1",
        "nodes": {"0": "Al-MIL-53"},
        "edges": {"-1": "Al-MIL-53", "-2": "E41"},
        "uploads": {"d.cgd": DIAMONDS},
    },
    "nets with rods on strands in each other": {
        "topology": "pcu",
        "symmetry": "0",
        "nodes": {"0": "Al-MIL-53"},
        "edges": {"-1": "E41", "-2": "Al-MIL-53"},
        "nets": 2,
    },
    "own net": {
        "topology": "mine.cgd",
        "nodes": {"0": "N16"},
        "uploads": {"mine.cgd": FIRST_NET},
    },
    "second net of a file": {
        "topology": "two nets.cgd",
        "entry": 1,
        "supercell": "2x1x1",
        "nodes": {"0": "N409"},
        "uploads": {"two nets.cgd": NETS},
    },
    "copies": {
        "topology": "d.cgd",
        "copies": 3,
        "nodes": {"0": "N17"},
        "uploads": {"d.cgd": DIAMONDS},
    },
    "linkers left out": TBO
    | {
        "slots": {"60": "E1", "70": ""},
        "removed": [60, 81, 59],
        "drawn": {"0-1": "12.5%"},
        "seed": 5,
        "turns": {"59": [1, 0], "62": [1, 0]},
        "cap": "F",
    },
    "linkers of a class left out, with a molecule instead": {
        "topology": "pcu",
        "supercell": "2",
        "symmetry": "1",
        "nodes": {"0": "N16"},
        "edges": {"-1": "E14", "-2": "E41"},
        "drawn": {"-1": "3", "-2": "50%"},
        "cap": "methyl.xyz (mirror image)",
        "uploads": {"methyl.xyz": METHYL},
    },
    "linkers left out, with a file as the cap of metal atoms": {
        "topology": "pts",
        "nodes": {"0": "N_tetrahedral_Zn", "1": "N13"},
        "edges": {"0-1": "E_dipyridylbenzene"},
        "removed": [6],
        "metal_cap": "methyl.xyz",
        "uploads": {"methyl.xyz": METHYL},
    },
    "linkers of a type and of one of its classes left out": {
        "topology": "pcu",
        "supercell": "2",
        "symmetry": "0.0",
        "nodes": {"0": "N16", "1": "N16"},
        "edges": {"0-1": "E14"},
        "slots": {"9": "", "13": ""},
        "removed": [10],
        "drawn": {"0-1": "30%", "-1": "4"},
        "seed": 3,
    },
    "a share too small for a linker": PCU | {"drawn": {"0-0": "1%"}},
    "layers that slip": {
        "topology": "hcb",
        "nodes": {"0": "N10"},
        "edges": {"0-0": "E14"},
        "supercell": "1x1x2",
        "stacking": "serrated",
        "slip": 2.25,
        "direction": 40.125,
        "spacing": 4.5,
    },
    "staggered layers": {
        "topology": "hcb",
        "nodes": {"0": "N10"},
        "stacking": "staggered",
    },
    "nets with missing linkers": PCU
    | {"supercell": "2", "removed": [1], "drawn": {"0-0": "10%"}, "nets": 2},
    "inverted nets": PCU | {"nets": 2, "inverted": True},
    "pillared layers in each other": {
        "topology": "stack",
        "nodes": {"0": "Zn2-bdc2"},
        "edges": {"0-0": "E14"},
        "nets": 2,
    },
    "partial charges": PCU
    | {
        "nodes": {"0": "charged.xyz"},
        "uploads": {"charged.xyz": with_charges("N16")},
    },
}


@pytest.mark.parametrize("name", SELECTIONS)
def test_code_gives_the_file_of_the_page(
    app, build, tmp_path, monkeypatch, name
):
    """Whoever goes on in Python starts from the structure on the screen."""
    selection = SELECTIONS[name]
    result = build(selection)
    assert "error" not in result, result
    code = ask(app, "/api/code", selection)["code"]
    monkeypatch.chdir(tmp_path)
    for file, text in selection.get("uploads", {}).items():
        (tmp_path / file).write_text(text)

    exec(compile(code, "code", "exec"), {})

    [path] = tmp_path.glob("*.cif")
    shown = result.get("arrangements", [result])[0]
    assert path.stem == shown["title"]
    assert_same_file(path.read_text(), shown["cif"])


def test_examples_of_the_start_page_can_be_built(app):
    """A newcomer sees a sound structure first."""
    script = files("pormake.web").joinpath("static", "app.js").read_text()
    addresses = re.findall(r'"(net=[^"]+)"\]', script)
    assert len(addresses) == 4
    for address in addresses:
        query = dict(parse_qsl(address))
        body = {
            "topology": query["net"],
            "supercell": query.get("cells", "1"),
            "nodes": {"0": query["node.0"]},
            "edges": {},
        }
        for key, name in query.items():
            kind, _, place = key.partition(".")
            if place:
                body[f"{kind}s"][place] = name
        result = ask(app, "/api/builds", body)
        assert "error" not in result, address
        assert result["warnings"] == []
        assert result.get("max_rmsd", 0) < 0.3


def test_a_name_that_is_taken_gets_a_number(app):
    """Different structures of the same blocks do not share a file name."""
    names = ["pcu-N16-E14", "pcu-N16-E14-2"]
    selection = PCU | {"slots": {"1": ""}}
    for taken, expected in ([], ""), (names[:1], "-2"), (names, "-3"):
        body = selection | {"taken": taken}
        title = names[0] + expected
        assert ask(app, "/api/builds", body)["title"] == title
        code = ask(app, "/api/code", body)["code"]
        assert f'write_cif("{title}.cif")' in code


def test_choices_change_the_structure(build):
    """A choice that did nothing would pass the test above."""
    plain = {
        "PCU": build(PCU),
        "TBO": build(TBO),
    }
    changed = {
        name: build(SELECTIONS[name])
        for name in ("single slots", "fixed turns", "options", "mirror image")
    }
    files = {result["cif"] for result in [*plain.values(), *changed.values()]}
    assert len(files) == 6
    slots = changed["single slots"]["slots"]
    assert [slots[i]["block"] for i in (59, 60, 61, 70)] == [
        "E41",
        "E1",
        "E1",
        None,
    ]
    turns = changed["fixed turns"]["slots"]
    assert turns[0]["turn"] == [2, 3, 1, 0, 4, 5]
    assert turns[2]["turn"] == [1, 0]
    charged = build(SELECTIONS["partial charges"])
    assert charged["charge"] > 0
    assert plain["PCU"]["charge"] is None


@pytest.mark.parametrize("name", ["single slots", "a rod at one slot"])
def test_atoms_know_their_slots(build, name):
    """A click on an atom has to lead to the block that it belongs to."""
    result = best_of(build(SELECTIONS[name]))
    lines = result["cif"].split("\n")
    first = lines.index("_atom_type_partial_charge") + 1
    symbols = [
        line.split()[1] for line in lines[first : first + result["n_atoms"]]
    ]
    owners = result["owners"]
    assert len(owners) == result["n_atoms"]
    database = pormake.Database()
    for slot in result["slots"]:
        own = [
            symbol
            for symbol, owner in zip(symbols, owners, strict=True)
            if owner == slot["slot"]
        ]
        block = slot["block"]
        if block is None:
            assert own == []
            continue
        if block in database.building_block_list:
            atoms = database.get_building_block(block).atoms
        else:
            block = "Al-MIL-53" if block == "rod" else block
            atoms = pormake.load_periodic_block(block).atoms
        expected = atoms[atoms.numbers != 0].get_chemical_symbols()
        # An edge between rods takes several linkers.
        assert own == expected * (len(own) // len(expected))
        assert own


def test_turns_can_be_stepped_through(app):
    """All turns of a node that fit equally well are offered and can be set."""
    turns = ask(app, "/api/turns", PCU | {"slot": "0", "block": "N16"})["turns"]
    assert len({tuple(turn) for turn in turns}) == len(turns) >= 24
    for turn in turns[:: len(turns) // 3]:
        result = ask(app, "/api/builds", PCU | {"turns": {"0": turn}})
        assert result["slots"][0]["turn"] == turn
        assert result["max_rmsd"] < 0.1
    around = ask(app, "/api/turns", PCU | {"slot": "1", "block": "E14"})
    assert around == {"turns": [[0, 1], [1, 0]]}


def test_files_of_blocks_and_nets_can_be_used_again(app, tmp_path):
    """What is downloaded is what Python writes and reads."""
    body = {
        "block": "charged.xyz (mirror image)",
        "uploads": {"charged.xyz": with_charges("N16")},
    }
    files = ask(app, "/api/building-blocks/files", body)
    path = tmp_path / "block.xyz"
    path.write_text(files["xyz"])
    block = pormake.BuildingBlock(path)
    original = pormake.Database().get_building_block("N16")
    np.testing.assert_allclose(
        block.atoms.positions, -original.atoms.positions, atol=1e-5
    )
    assert block.atoms.get_initial_charges()[0] == pytest.approx(0.02)
    block.write_cif(path.with_suffix(".cif"))
    assert_same_file(path.with_suffix(".cif").read_text(), files["cif"])
    rod = ask(app, "/api/building-blocks/files", {"block": "Zn-MOF-74"})
    assert set(rod) == {"xyz"}
    atom = ask(app, "/api/building-blocks/files", {"block": "N_cubic_Zr"})
    path.write_text(atom["xyz"])
    assert pormake.BuildingBlock(path).n_connection_points == 8

    pormake.Database().get_topology("tbo").write_cif(
        tmp_path / "net.cif", with_edge_atoms=True, scale=2.0
    )
    options = {"topology": "tbo", "edge_atoms": True, "scale": 2}
    net = ask(app, "/api/topologies/file", options)
    assert net["cif"] == (tmp_path / "net.cif").read_text()
    options = {"topology": "tbo", "format": "cgd"}
    text = ask(app, "/api/topologies/file", options)["cgd"]
    own = {"topology": "own.cgd", "uploads": {"own.cgd": text}}
    again = ask(app, "/api/topologies", own)
    assert (again["n_nodes"], again["n_edges"]) == (56, 96)


@pytest.mark.parametrize("scale", [None, 0.5, 3.0])
def test_net_download_scales_all_three_cell_vectors(app, scale):
    """An omitted scale keeps the dimensions of the original cell."""
    body = {"topology": "pcu"}
    if scale is not None:
        body["scale"] = scale
    result = ask(app, "/api/topologies/file", body)
    atoms = ase.io.read(io.StringIO(result["cif"]), format="cif")
    cell = pormake.Database().get_topology("pcu").atoms.cell
    np.testing.assert_allclose(
        atoms.cell.lengths(), cell.lengths() * (scale or 1), atol=1e-5
    )
