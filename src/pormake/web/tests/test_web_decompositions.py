"""Take crystals apart on the page, build them again, exchange blocks."""

import base64
import functools
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from wsgiref.util import setup_testing_defaults

import numpy as np
import pytest
from net_tools import DATA

from pormake.decomposer import DecompositionError
from pormake.decomposer import proof as proof_module
from pormake.decomposer.any_directions import build_any
from pormake.web import decompositions, exchanges

from .cif_tools import best_of

CRYSTALS = DATA / "crystals"


@pytest.mark.parametrize("length", [59, 60, 61, 100])
def test_own_net_names_are_safe_short_filenames(database, length):
    """A long name or a slash must not hide the file extension."""
    net = database.get_topo("pcu").copy()
    net.name = "a/b." + "x" * (length - 4)
    choice = SimpleNamespace(
        topology=net, is_own=True, nodes={}, edges={}, replaced=[]
    )
    part = SimpleNamespace(name=None, is_stack=False, blocks_by_type=choice)
    answer = decompositions._find_selection(SimpleNamespace(net=part, units=[]))
    assert answer["topology"] == "a-b-" + "x" * min(length - 4, 56) + ".cgd"
    assert answer["net_text"]


#: What the page builds, and which units it has to find in it.
BUILT = {
    "MOF-5": ("pcu", {"0": "N16"}, {"0-0": "E14"}),
    "HKUST-1": ("tbo", {"0": "N10", "1": "N409"}, {}),
    "UiO-66": ("fcu", {"0": "N419"}, {"0-0": "E14"}),
    "ZIF-8": (
        "sod",
        {"0": "N_tetrahedral_Zn"},
        {"0-0": "E_2-methylimidazolate"},
    ),
    "MOF-74": ("hcb", {"0": "Zn-MOF-74"}, {"0-0": "dobdc-ring"}),
    "sheets": ("stack", {"0": "S14"}, {"0-0": "E14"}),
}
#: Zinc cyanide with an oxygen atom where a carbon atom is.
AMBIGUOUS = """data_x
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Zn1 Zn 0 0 0 1
C0 C 0.385 0 0 1
N0 N 0.615 0 0 1
C1 C 0 0.385 0 1
N1 N 0 0.615 0 1
C2 C 0 0 0.385 1
N2 N 0 0 0.615 1
O1 O 0.42 0 0 1
"""


@pytest.fixture(scope="module")
def ask(app):
    """Return a function that sends a request and returns all lines."""
    return functools.partial(request, app)


def request(app, path, body):
    """Send a request and return every line of the answer that says much."""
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
    answer = b"".join(app(environ, lambda *args: None))
    return [json.loads(line) for line in answer.splitlines() if line.strip()]


@pytest.fixture(scope="module")
def built(ask):
    """Return a function that builds a structure and gives it as a file."""

    @functools.cache
    def build(name):
        net, nodes, edges = BUILT[name]
        body = {"topology": net, "nodes": nodes, "edges": edges}
        if net == "pcu":
            body["max_enlarged_atoms"] = 0
        [result] = ask("/api/builds", body)
        text = result.get("cif") or result["arrangements"][0]["cif"]
        return {"filename": f"{name}.cif", "text": text}

    return build


@pytest.fixture(scope="module")
def taken_apart(ask, built):
    """Return a function that takes a built structure apart."""
    return functools.cache(lambda name: ask("/api/decompositions", built(name)))


def real(name):
    """Return a published crystal as an upload."""
    text = (CRYSTALS / f"{name}.cif").read_text(encoding="utf-8")
    return {"filename": f"{name}.cif", "text": text}


@pytest.mark.parametrize("name", BUILT)
def test_a_built_structure_comes_apart_into_its_blocks(taken_apart, name):
    """Net and blocks are those that were chosen, for the same places."""
    parts, proof, rest = taken_apart(name)
    net, nodes, edges = BUILT[name]
    chosen = parts["selection"]
    known = [unit["known_as"] for unit in parts["units"]]
    assert chosen["topology"] == net
    assert chosen["sheets"] == 1
    assert {t: known[k] for t, k in chosen["nodes"].items()} == nodes
    assert {t: known[k] for t, k in chosen["edges"].items()} == edges
    assert parts["nets"][0]["certainty"] == "proven"
    assert parts["doubts"] == []
    assert parts["convention"] == "blocks"
    assert proof["proof"]["conclusion"].startswith(
        "The blocks and the net are right"
    )
    assert proof["proof"]["is_cut"] is False
    assert {net["convention"] for net in rest["nets"]} >= {
        "blocks",
        "single-node",
        "all-node",
    }


@pytest.mark.parametrize("name", BUILT)
def test_every_atom_belongs_to_a_unit(taken_apart, name):
    """The 3D view colors by unit, and shows as many copies as there are."""
    parts = taken_apart(name)[0]
    structure, units = parts["structure"], parts["units"]
    owners, kinds = structure["owners"], structure["kinds"]
    assert (
        len(owners) == parts["n_atoms"] == structure["cif"].count("0.00000\n")
    )
    assert set(owners) == set(range(len(kinds)))
    for k, unit in enumerate(units):
        assert kinds.count(k) == unit["count"]
        atoms = sum(kinds[owner] == k for owner in owners)
        size = int(unit["text"].split()[0]) - unit["connection_points"]
        assert atoms == unit["count"] * size


def test_all_parts_can_be_downloaded(taken_apart):
    """One archive has the blocks, the net and the summary with the proof."""
    parts, _, rest = taken_apart("MOF-5")
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(rest["files"])))
    assert sorted(archive.namelist()) == [
        "decomposition.json",
        "linker1.xyz",
        "net1.cgd",
        "node1.xyz",
        "summary.txt",
    ]
    assert archive.read("node1.xyz").decode() == parts["units"][0]["text"]
    assert "The blocks and the net are right" in archive.read(
        "summary.txt"
    ).decode("utf-8")


@pytest.mark.parametrize("net", ["ideal", "crystal"])
def test_exchanging_a_linker_builds_the_longer_framework(ask, built, net):
    """The linker of MOF-5 is replaced by that of IRMOF-10."""
    body = built("MOF-5") | {"blocks": {"linker1": "E34"}, "net": net}
    [result] = ask("/api/decompositions/builds", body)
    assert result["title"] == "MOF-5-E34"
    # What the crystal says about the joints is shown like the joints of rods.
    assert ("arrangements" in result) == (net == "crystal")
    shown = best_of(result)
    assert shown["cell"][:3] == pytest.approx([17.25] * 3, abs=0.1)
    assert len(shown["owners"]) == shown["n_atoms"]


def test_the_page_says_whose_place_a_block_has(ask, built):
    """Both names are in the table of the slots."""
    body = built("MOF-5") | {"blocks": {"linker1": "E34"}}
    [result] = ask("/api/decompositions/builds", body)
    slots = best_of(result)["slots"]
    named = {(slot["block"], slot["unit"]) for slot in slots}
    assert named == {("node1", "node1"), ("E34", "linker1")}


def test_one_of_several_frameworks_is_built_alone(ask, built):
    """Without a number, all stay where they are."""
    body = built("MOF-5") | {"blocks": {"linker1": "E34"}}
    [everything] = ask("/api/decompositions/builds", body)
    [first] = ask("/api/decompositions/builds", body | {"framework": 0})
    assert best_of(everything)["n_atoms"] == best_of(first)["n_atoms"]
    [code] = ask("/api/decompositions/code", body | {"framework": 0})
    assert 'build(net="crystal", framework=0)' in code["code"]
    [code] = ask("/api/decompositions/code", body)
    assert 'build(net="crystal")' in code["code"]


def test_rods_are_built_again(ask, built):
    """The answer is one arrangement, as the page shows rods."""
    [result] = ask("/api/decompositions/builds", built("MOF-74"))
    [arrangement] = result["arrangements"]
    assert arrangement["max_gap"] < 0.1
    assert arrangement["n_atoms"] == 54


def test_an_uploaded_block_can_take_a_place(ask, built, taken_apart):
    """What came out of one crystal goes into another."""
    [linker] = [
        unit
        for unit in taken_apart("UiO-66")[0]["units"]
        if unit["name"] == "linker1"
    ]
    body = built("MOF-5") | {
        "blocks": {"linker1": "mine.xyz"},
        "uploads": {"mine.xyz": linker["text"]},
    }
    [result] = ask("/api/decompositions/builds", body)
    assert result["title"] == "MOF-5-mine"
    assert best_of(result)["formula"] == "C24H12O13Zn4"


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"blocks": {"linker1": "N16"}}, "connection points"),
        ({"blocks": {"linker7": "E14"}}, "not a unit of MOF-5"),
        ({"blocks": {"linker1": "nothing"}}, "nothing"),
        ({"framework": 3}, "1 separate frameworks"),
    ],
)
def test_impossible_exchanges_are_explained(ask, built, change, expected):
    """The page says what is wrong and builds nothing."""
    [answer] = ask("/api/decompositions/builds", built("MOF-5") | change)
    assert expected in answer["error"]


def test_blocks_are_ranked_for_the_place_of_a_unit(ask, built, taken_apart):
    """The first line comes before anything is built, the last one is that of Python."""
    [linker] = [
        unit
        for unit in taken_apart("UiO-66")[0]["units"]
        if unit["name"] == "linker1"
    ]
    names = ["E14", "E120", "mine.xyz", "E34", "N16"]
    lines = ask(
        "/api/decompositions/ranking",
        built("MOF-5")
        | {"unit": "linker1", "candidates": names}
        | {"uploads": {"mine.xyz": linker["text"]}},
    )
    # N16 has six connection points.
    assert {fit["name"] for fit in lines[0]["fits"]} == set(names[:4])
    n_built = [sum(f["is_built"] for f in line["fits"]) for line in lines]
    assert n_built == [0, 1, 2, 3, 3]
    fits = lines[-1]["fits"]
    assert not fits[0]["doubts"]
    assert fits[0]["strain"] < fits[1]["strain"] + 0.1
    assert fits[-1]["name"] == "E120"
    assert fits[-1]["bend"] > 25
    assert fits[-1]["refusal"]


def test_blocks_are_ranked_together_with_other_exchanges(ask, built):
    """The node of the page is that of the order, and the unit itself is free."""
    body = built("MOF-5") | {"unit": "linker1", "candidates": ["E14"]}
    blocks = {"node1": "N690", "linker1": "E34"}
    *_, alone = ask("/api/decompositions/ranking", body)
    *_, both = ask("/api/decompositions/ranking", body | {"blocks": blocks})
    assert alone["fits"][0]["strain"] != both["fits"][0]["strain"]


def test_blocks_that_would_make_a_structure_too_large_are_not_tried(
    built, database
):
    *_, line = exchanges.rank(
        *built("MOF-5").values(),
        decompositions.Options(),
        100,
        exchanges.Place("linker1", {}, "crystal", None),
        {name: database.get_bb(name) for name in ("E47", "E44")},
    )
    small, large = line["fits"]
    assert (small["name"], small["is_built"]) == ("E44", True)
    assert large["name"] == "E47"
    assert "The web page builds at most" in large["refusal"]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"unit": "linker7"}, "not a unit of MOF-5"),
        ({"blocks": {"node1": "E14"}}, "connection points"),
        ({"framework": 3}, "separate frameworks"),
        ({"candidates": []}, "candidates must be a list"),
        ({"candidates": ["nothing"]}, "nothing"),
    ],
)
def test_impossible_rankings_are_explained(ask, built, change, expected):
    body = built("MOF-5") | {"unit": "linker1", "candidates": ["E14"]}
    [answer] = ask("/api/decompositions/ranking", body | change)
    assert expected in answer["error"]


def test_the_cell_of_a_crystal_can_be_larger(ask, built):
    """Nothing else changes, and all slots are in the table."""
    [small] = ask("/api/decompositions/builds", built("MOF-5"))
    body = built("MOF-5") | {"supercell": "2x1x3"}
    [large] = ask("/api/decompositions/builds", body)
    assert large["title"] == "MOF-5-2x1x3"
    [small], [large] = small["arrangements"], large["arrangements"]
    assert large["n_atoms"] == 6 * small["n_atoms"]
    assert len(large["slots"]) == 6 * len(small["slots"])
    np.testing.assert_allclose(
        np.divide(large["cell"][:3], small["cell"][:3]), [2, 1, 3], atol=1e-3
    )


def test_blocks_are_left_out_of_a_crystal(ask, built):
    """By hand and by chance, each with a cap on every end."""
    body = built("MOF-5") | {"supercell": "2x2x2"}
    [whole] = map(best_of, ask("/api/decompositions/builds", body))
    linkers = [s["slot"] for s in whole["slots"] if s["unit"] == "linker1"]
    changed = body | {"removed": linkers[:1], "drawn": {"linker1": "25%"}}
    [lacking] = map(best_of, ask("/api/decompositions/builds", changed))
    assert lacking["title"] == "MOF-5-2x2x2-1-25pct-linker1-missing"
    # Of 23 linkers that are left, 6 are drawn. C6H4 is replaced by two H.
    assert whole["n_atoms"] - lacking["n_atoms"] == 7 * (10 - 2)
    missing = [
        slot["slot"]
        for slot in lacking["slots"]
        if slot["block"] == "linker1 replaced by 2 H"
    ]
    assert len(missing) == 7
    assert linkers[0] in missing


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            {"drawn": {"linker1": "1%"}},
            "1% of 24 linker1 is less than one, so none is removed.",
        ),
        (
            {"supercell": "1x1x1", "drawn": {"node1": "100%"}},
            "No node1 is removed, as no node would be left.",
        ),
        (
            {"supercell": "1x1x1", "removed": "all", "drawn": {"linker1": "1"}},
            "There is no linker1 left to remove.",
        ),
    ],
)
def test_the_page_says_why_chance_takes_out_nothing(
    ask, built, change, expected
):
    body = built("MOF-5") | {"supercell": "2x2x2"} | change
    if change.get("removed") == "all":
        [whole] = ask(
            "/api/decompositions/builds", built("MOF-5") | {"supercell": "1"}
        )
        body["removed"] = [
            slot["slot"]
            for slot in best_of(whole)["slots"]
            if slot["unit"] == "linker1"
        ]
    [result] = ask("/api/decompositions/builds", body)
    assert any(expected in warning for warning in result["warnings"])


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"supercell": "9x9x9"}, "atoms. The web page builds at most"),
        ({"removed": [9999]}, "9999"),
        ({"drawn": {"linker7": "1"}}, "There is no block 'linker7'"),
        ({"removed": [1], "cap": "nothing"}, "nothing"),
        ({"removed": [1], "cap": "N16"}, "connection point"),
    ],
)
def test_impossible_changes_are_explained(ask, built, change, expected):
    [answer] = ask("/api/decompositions/builds", built("MOF-5") | change)
    assert expected in answer["error"]


@pytest.mark.parametrize(
    "change",
    [
        {"supercell": "0"},
        {"supercell": "2x2"},
        {"removed": 3},
        {"removed": [-1]},
        {"removed": ["a"]},
        {"drawn": ["linker1"]},
        {"drawn": {"linker1": "many"}},
        {"drawn": {"linker1": "110%"}},
        {"drawn": {f"linker{k}": "1" for k in range(1000)}},
        {"seed": -1},
        {"cap": 1},
    ],
)
def test_changes_that_nobody_can_read_are_refused(ask, built, change):
    [answer] = ask("/api/decompositions/builds", built("MOF-5") | change)
    assert answer["error"]
    assert "n_atoms" not in answer


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"net": "upright"}, "net must be ideal or crystal."),
        ({"net": ["ideal"]}, "net must be ideal or crystal."),
        (
            {"convention": "single"},
            "convention must be one of blocks, single-node, all-node, ligand.",
        ),
        ({"solvent": 1}, "solvent must be one of keep, remove."),
        ({"hydrogen": ""}, "hydrogen must be one of report, add."),
        ({"ambiguous": None}, "ambiguous must be one of raise, accept."),
    ],
)
def test_words_that_do_not_exist_are_refused(ask, built, change, message):
    """They are named here, as nothing after this looks at them again."""
    [answer] = ask("/api/decompositions/builds", built("MOF-5") | change)
    assert answer["error"] == message


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("MOF-5", {}),
        ("MOF-5", {"blocks": {"linker1": "E34"}, "net": "crystal"}),
        ("MOF-74", {"blocks": {"linker1": "dobdc-ring"}}),
        ("MOF-5", {"supercell": "2x1x1"}),
        ("UiO-66", {"removed": [0, 1, 4], "cap": "C_water"}),
        (
            "UiO-66",
            {
                "supercell": "2x1x1",
                "blocks": {"linker1": "E34"},
                "removed": [3],
                "drawn": {"linker1": "20%", "node1": "1"},
                "seed": 5,
                "cap": "F",
                "metal_cap": "C_water",
            },
        ),
        ("MOF-74", {"supercell": "2x1x1", "drawn": {"linker1": "2"}}),
    ],
)
def test_the_code_does_what_the_page_does(
    ask, built, taken_apart, name, body, tmp_path, monkeypatch, capsys
):
    """The script writes the same blocks and the same new structure."""
    crystal = built(name)
    [answer] = ask("/api/decompositions/code", crystal | body)
    monkeypatch.chdir(tmp_path)
    Path(crystal["filename"]).write_text(crystal["text"], encoding="utf-8")
    exec(compile(answer["code"], "code", "exec"), {})

    parts, proof, _ = taken_apart(name)
    assert proof["proof"]["conclusion"] in capsys.readouterr().out
    folder = tmp_path / f"{name}-parts"
    for unit in parts["units"]:
        text = (folder / f"{unit['name']}.xyz").read_text(encoding="utf-8")
        assert text == unit["text"]
    if body:
        [result] = ask("/api/decompositions/builds", crystal | body)
        cif = result.get("cif") or result["arrangements"][0]["cif"]
        [written] = tmp_path.glob(f"{name}-*.cif")
        assert written.stem == result["title"]
        assert atoms_of(written.read_text(encoding="utf-8")) == pytest.approx(
            atoms_of(cif), abs=1e-3
        )


def atoms_of(cif):
    """Return the coordinates in a CIF file of PORMAKE."""
    rows = [line.split() for line in cif.splitlines()]
    return np.array(
        [[float(x) for x in row[2:5]] for row in rows if len(row) == 6]
    )


def test_options_are_written_into_the_code(ask, built):
    """Only those that differ from the defaults, in the words of Python."""
    [answer] = ask(
        "/api/decompositions/code",
        built("MOF-5")
        | {
            "convention": "all-node",
            "solvent": "remove",
            "hydrogen": "add",
            "hydrogen_bonds": True,
            "ambiguous": "accept",
        },
    )
    assert (
        'parts = pm.decompose("MOF-5.cif", convention="all-node", '
        'solvent="remove", hydrogen="add", hydrogen_bonds=True, '
        'ambiguous="accept")'
    ) in " ".join(answer["code"].split()).replace("( ", "(")


def test_a_real_crystal_tells_what_was_in_its_pores(ask):
    """DMF is on the metal and beside it, and can be removed."""
    parts = ask("/api/decompositions", real("HKUST-1") | {"seconds": 0})[0]
    assert parts["selection"]["topology"] == "tbo"
    kinds = {content["kind"] for content in parts["contents"]}
    assert "framework" in kinds
    assert len(parts["structure"]["owners"]) == parts["n_atoms"]


def test_linkers_of_one_type_are_placed_by_class(ask):
    """The net has two linkers between the same nodes, and none is left out."""
    parts = ask("/api/decompositions", real("Zn2-bdc2-dabco") | {"seconds": 0})
    chosen = parts[0]["selection"]
    linkers = [
        k for k, u in enumerate(parts[0]["units"]) if u["kind"] == "linker"
    ]
    assert sorted(chosen["edges"].values()) == linkers
    assert all(int(key) < 0 for key in chosen["edges"])
    assert "# PORMAKE_TYPES " in chosen["net_text"]
    assert "note" not in chosen


def test_a_search_out_of_time_offers_more(ask):
    """Nobody takes an unfinished comparison for a failed one."""
    answer = ask("/api/decompositions", real("MOF-5") | {"seconds": 0.001})
    proof = answer[1]["proof"]
    assert proof["is_cut"] is True


@pytest.mark.parametrize("start", ["bonds", "places"])
def test_the_page_tells_where_the_check_of_rods_started(
    ask, monkeypatch, start
):
    """A start from the crystal shows less, so it never goes unsaid."""

    def build(*args, start, **options):
        if start not in allowed:
            raise DecompositionError("This start leads nowhere.")
        return build_any(*args, start=start, **options)

    allowed = {start}
    monkeypatch.setattr(proof_module, "build_any", build)
    text = (DATA / "core_mof_2019" / "IYOQAQ.cif").read_text(encoding="utf-8")
    _, line, _ = ask(
        "/api/decompositions", {"filename": "IYOQAQ.cif", "text": text}
    )
    proof = line["proof"]
    assert len(proof["starts"]) == len(proof["checks"])
    assert set(proof["starts"]) - {""} == {start}


def test_a_disordered_crystal_is_taken_on_request(ask):
    """The page offers what the function asks for, and tells the doubts."""
    crystal = {"filename": "chain.cif", "text": AMBIGUOUS}
    [refused] = ask("/api/decompositions", crystal)
    assert refused["choices"] == {"ambiguous": "accept"}
    assert "ambiguous" not in refused["error"]
    assert "crystal.cif" not in refused["error"]

    parts, proof, _ = ask("/api/decompositions", crystal | refused["choices"])
    assert len(parts["doubts"]) == 1
    assert parts["doubts"][0] not in parts["warnings"]
    assert parts["nets"][0]["names"] == ["pcu"]
    assert proof["proof"]["conclusion"]


def test_molecules_can_be_joined_by_hydrogen_bonds(ask):
    """The page offers it for crystals that have no framework otherwise."""
    body = {
        "topology": "dia",
        "nodes": {"0": "N600"},
        "edges": {"0-0": "E_carboxylic_acid_pair"},
    }
    [built] = ask("/api/builds", body)
    crystal = {"filename": "acid.cif", "text": built["cif"]}
    [refused] = ask("/api/decompositions", crystal)
    assert refused["choices"] == {"hydrogen_bonds": True}
    assert "hydrogen_bonds=" not in refused["error"]
    parts, *_ = ask("/api/decompositions", crystal | refused["choices"])
    assert parts["selection"]["topology"] == "dia"


@pytest.mark.parametrize(
    "text",
    ["", "no crystal", "data_x\nloop_\n_atom_site_label\n", "\0" * 100],
    ids=["empty", "text", "cut off", "binary"],
)
def test_a_file_without_a_crystal_is_explained(ask, text):
    """The answer is a sentence that names the file of the visitor."""
    [answer] = ask(
        "/api/decompositions", {"filename": "a<b>.cif", "text": text}
    )
    assert "crystal.cif" not in answer["error"]
    assert "pormake-" not in answer["error"]
    assert answer["error"].endswith(".")


def test_a_downloaded_linker_keeps_three_bonds_at_each_end(ask):
    crystal = real("MFU-4-Co")
    parts, *_ = ask("/api/decompositions", crystal)
    [linker] = [u for u in parts["units"] if u["name"] == "linker1"]
    assert linker["has_several_bonds"]
    assert "pormake=joint-bonds" in linker["text"].splitlines()[1]
    assert "pormake_partners=" in linker["text"].splitlines()[1]
    body = crystal | {
        "blocks": {"linker1": "mine.xyz"},
        "uploads": {"mine.xyz": linker["text"]},
    }
    [result] = ask("/api/decompositions/builds", body)
    assert best_of(result)["cif"]


@pytest.mark.parametrize("name", ["IYOQAQ", "DUDZOT"])
def test_the_page_opens_the_projected_layer(ask, name):
    path = DATA / "core_mof_2019" / f"{name}.cif"
    body = {"filename": path.name, "text": path.read_text(), "seconds": 0}
    parts = ask("/api/decompositions", body)[0]
    choice = parts["selection"]
    files = {choice["topology"]: choice["net_text"]}
    nodes = {}
    for t, i in choice["nodes"].items():
        unit = parts["units"][i]
        nodes[t] = unit["name"] + ".xyz"
        files[nodes[t]] = unit["text"]
    [built] = ask(
        "/api/builds",
        {
            "topology": choice["topology"],
            "nodes": nodes,
            "edges": {},
            "uploads": files,
        },
    )
    assert built["arrangements"][0]["cif"]


def test_replace_oxalate_on_the_page(ask):
    path = DATA / "core_mof_2019" / "DUQCAU.cif"
    body = {"filename": path.name, "text": path.read_text(), "seconds": 0}
    parts = ask("/api/decompositions", body)[0]
    [unit] = [u for u in parts["units"] if u["known_as"] == "E_oxalate"]
    body["blocks"] = {unit["name"]: "E_chloranilate"}
    [result] = ask("/api/decompositions/builds", body)
    assert "Cl" in best_of(result)["cif"]
