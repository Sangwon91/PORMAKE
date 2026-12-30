"""Frameworks that PORMAKE builds must come apart into the same blocks."""

import json
import pickle
import time
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import ase
import ase.build
import numpy as np
import pytest

import pormake as pm
from pormake.decomposer import DecompositionError, proof
from pormake.decomposer.proof import Proof
from pormake.decomposer.units import shape_of

MOFS = {
    "mof5": ("pcu", {0: "N16"}, {(0, 0): "E14"}),
    "uio67": ("fcu", {0: "N419"}, {(0, 0): "E34"}),
    "hkust1": ("tbo", {0: "N10", 1: "N17"}, {}),
    "bare": ("pcu", {0: "N16"}, {}),
}


def build(net, nodes, linkers, **options):
    database = pm.Database()
    return pm.Builder().build_by_type(
        database.get_topo(net),
        {t: database.get_bb(name) for t, name in nodes.items()},
        {t: database.get_bb(name) for t, name in linkers.items()},
        **options,
        max_enlarged_atoms=0,
    )


def expected(net, nodes, linkers):
    topology = pm.Database().get_topo(net)
    counts = Counter(
        nodes[int(topology.node_types[i])] for i in topology.node_indices
    )
    for i in topology.edge_indices:
        key = tuple(int(t) for t in topology.edge_types[i])
        if key in linkers:
            counts[linkers[key]] += 1
    return counts


def found(parts):
    return Counter({u.known_as or u.formula: u.count for u in parts.units})


@pytest.fixture(scope="module")
def mof5():
    return build(*MOFS["mof5"])


SHEARED = [[1, 1, 0], [0, 1, 0], [2, -1, 1]]
DOUBLED = [[1, 1, 0], [1, -1, 0], [0, 0, 1]]


@pytest.mark.parametrize("name", ["mof5", "uio67", "hkust1", "bare"])
def test_same_blocks_and_net_come_back(name):
    net, nodes, linkers = MOFS[name]
    parts = pm.decompose(build(net, nodes, linkers))
    assert found(parts) == expected(net, nodes, linkers)
    assert parts.net.name == net
    assert parts.n_frameworks == 1
    proof = parts.verify()
    assert proof.is_complete
    assert proof.is_reproduced
    assert proof.max_displacement < 0.05
    assert proof.cell_change < 0.005


@pytest.mark.parametrize("whole", [SHEARED, DOUBLED])
@pytest.mark.parametrize("name", ["uio67", "hkust1"])
def test_cell_order_and_origin_do_not_matter(disguise, name, whole):
    net, nodes, linkers = MOFS[name]
    atoms = disguise(build(net, nodes, linkers).atoms, whole)
    parts = pm.decompose(atoms)
    cells = round(abs(np.linalg.det(whole)))
    wanted = expected(net, nodes, linkers)
    assert found(parts) == Counter({k: n * cells for k, n in wanted.items()})
    assert parts.net.name == net
    proof = parts.verify()
    assert proof.is_reproduced
    assert proof.max_displacement < 0.05


@pytest.mark.parametrize(
    "case", [MOFS["mof5"], ("reo", {0: "N212"}, {(0, 0): "E15"})]
)
def test_twist_of_linkers_is_told_apart(disguise, case):
    """A straight linker turns on its axis, a bent one swings around it."""
    # Blocks that have settled are not where the net puts them.
    framework = build(*case, settle=False)
    parts = pm.decompose(disguise(framework.atoms, np.eye(3, dtype=int)))
    atoms = parts.crystal.atoms.copy()
    # Turn one linker about the line between its connection points.
    fragment = next(
        fragment
        for fragment, (unit, _) in zip(
            parts.net.network.part.fragments, parts.net.units, strict=True
        )
        if unit.kind == "linker"
    )
    shape = shape_of(parts.crystal, fragment)
    n = len(fragment.atoms)
    first, last = shape.positions[n:]
    axis = (last - first) / np.linalg.norm(last - first)
    turned = ase.Atoms(positions=shape.positions[:n])
    turned.rotate(50, axis, center=first)
    atoms.positions[list(fragment.atoms)] += (
        turned.positions - shape.positions[:n]
    )
    check = pm.decompose(atoms).verify().worst("own net")
    assert not check.is_reproduced
    assert check.without_twist < 0.2
    assert "If they were turned as in the crystal" in check.explain()


def test_the_closer_framework_can_need_the_places_in_the_crystal():
    """The worst displacement and the starting information can come from different nets."""
    right = [proof.Check("parts"), proof.Check("net")]
    rod = proof.Check(
        "own net", start="places", max_heavy_displacement=0.01, cell_change=0
    )
    other = replace(rod, start="", max_heavy_displacement=0.1)
    for first, second in [(rod, other), (other, rod)]:
        result = Proof([[*right, first], [*right, second]], 60)
        assert result.is_reproduced
        assert result.worst("own net") is other
        assert (
            "had to start from the places in the crystal" in result.conclusion
        )
    assert (
        "places in the crystal" not in Proof([[*right, other]], 60).conclusion
    )


def test_the_conclusion_comes_first(mof5):
    """It tells a turned linker from a wrong decomposition."""
    parts = pm.decompose(mof5)
    proof = parts.verify()
    first = str(proof).splitlines()[0]
    assert first == proof.conclusion
    assert first.startswith("The blocks and the net are right")
    assert "PORMAKE builds the crystal from them" in first

    *right, own, ideal, settled = proof.checks[0]
    turned = replace(own, max_heavy_displacement=1.5, without_twist=0.1)
    text = Proof([[*right, turned, ideal]], 60.0).conclusion
    assert "are right" in text
    assert "turned about their axes" in text
    moved = replace(own, max_heavy_displacement=1.5, without_twist=1.5)
    text = Proof([[*right, moved, ideal]], 60.0).conclusion
    assert "differs from the crystal by up to 1.5 Å" in text
    # Where settling leads says nothing about the blocks and the net.
    far = replace(settled, max_heavy_displacement=6.0)
    for checks in (
        [*right, own, ideal],
        [*right, turned, ideal],
        [*right, moved, ideal],
    ):
        without = Proof([checks], 60.0).conclusion
        assert Proof([[*checks, far]], 60.0).conclusion == without
        close = Proof([[*checks, settled]], 60.0).conclusion
        assert close.startswith(without) and "blocks settled" in close
    # Only what was shown is called right.
    wrong = [replace(c, reason="something is missing") for c in right]
    for checks, start in (
        (wrong, "The blocks and the net do not describe"),
        ([wrong[0], right[1]], "The blocks do not describe"),
        ([right[0], wrong[1]], "The blocks are right"),
    ):
        text = Proof([[*checks, own, ideal]], 60.0).conclusion
        assert text.startswith(start) and "something is missing" in text
    failed = replace(own, reason="the search was given up")
    text = Proof([[*right, failed, ideal]], 60.0).conclusion
    assert text.startswith("The blocks and the net are right")
    assert "not shown that this is possible: the search was given up" in text


def test_interpenetrating_frameworks_are_told_apart(mof5):
    second = mof5.atoms.copy()
    second.positions += mof5.atoms.cell.sum(axis=0) / 2
    atoms = mof5.atoms + second
    parts = pm.decompose(atoms)
    assert parts.n_frameworks == 2
    assert [framework.name for framework in parts.frameworks] == ["pcu"] * 2
    assert found(parts) == {"N16": 2, "E14": 6}
    assert parts.verify().is_reproduced


def test_frameworks_related_by_a_lattice_vector(mof5):
    """Two copies in half of the cell are one framework in twice the cell."""
    atoms = mof5.atoms.copy()
    a = atoms.cell[0, 0]
    # The body-centered lattice maps one copy onto the other.
    cell = np.array([[a, a, a], [0, 2 * a, 0], [0, 0, 2 * a]]) / 2
    atoms.set_cell(np.vstack([cell[0], [0, a, 0], [0, 0, a]]))
    parts = pm.decompose(atoms)
    assert len(parts.frameworks) == 1
    assert parts.net.copies == 2
    assert parts.n_frameworks == 2
    assert parts.net.name == "pcu"
    assert parts.verify().is_reproduced


def test_every_atom_is_accounted_for(mof5):
    atoms = mof5.atoms.copy()
    corner = np.array([6.4, 6.4, 6.4]) + mof5.atoms.positions[0]
    water = ase.Atoms(
        "OH2", np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]) + corner
    )
    parts = pm.decompose(atoms + water)
    kinds = {content.kind: content for content in parts.contents}
    assert kinds["guest"].name == "water"
    assert kinds["guest"].count == 1
    assert sum(len(content.atoms) for content in parts.contents) == len(
        atoms
    ) + len(water)
    assert found(parts) == {"N16": 1, "E14": 3}


def test_molecules_are_refused():
    atoms = ase.build.molecule("C6H6", cell=[12] * 3, pbc=True)
    with pytest.raises(
        DecompositionError, match=r"No part of it repeats.*C6H6"
    ):
        pm.decompose(atoms)


def write_cyanide(path, occupancy, *more):
    """Write metal atoms on a cubic lattice that cyanide joins.

    `more` are further atoms as ``(label, symbol, x, occupancy)`` on the first
    axis, and `occupancy` is that of the metal atom.
    """
    rows = [("Zn1", "Zn", (0, 0, 0), occupancy)]
    for k in range(3):
        for symbol, x in (("C", 0.38), ("N", 0.61)):
            place = [0.0, 0.0, 0.0]
            place[k] = x
            rows.append((f"{symbol}{k}", symbol, place, 1))
    rows += [
        (name, symbol, (x, 0, 0), share) for name, symbol, x, share in more
    ]
    tags = ["label", "type_symbol", *(f"fract_{x}" for x in "xyz"), "occupancy"]
    lines = ["data_x", *(f"_cell_length_{x} 5.0" for x in "abc")]
    lines += [f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")]
    lines += ["loop_", *(f"_atom_site_{tag}" for tag in tags)]
    lines += [
        f"{name} {symbol} {x} {y} {z} {share}"
        for name, symbol, (x, y, z), share in rows
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_refusal_names_what_was_left_out(tmp_path):
    # An oxygen atom that is there more often than the metal atom.
    path = write_cyanide(tmp_path / "a.cif", 0.2, ("O1", "O", 0.12, 0.8))

    with pytest.raises(pm.decomposer.DecompositionError) as error:
        pm.decompose(path)

    assert "1 Zn (Zn1, second position" in str(error.value)


def test_refusal_names_the_atoms_that_do_not_fit_together(tmp_path):
    # The metal atom is lost, and there are two atoms in place of nitrogen.
    more = ("O1", "O", 0.12, 0.8), ("F1", "F", 0.64, 1)
    path = write_cyanide(tmp_path / "a.cif", 0.2, *more)

    with pytest.raises(pm.decomposer.DecompositionError) as error:
        pm.decompose(path, ambiguous="accept")

    assert "no framework" in str(error.value)
    assert "probably due to disorder" in str(error.value)
    assert "F1, N0, O1" in str(error.value)


def test_doubts_about_the_atoms_come_first(tmp_path):
    # Oxygen and carbon at almost the same place.
    path = write_cyanide(tmp_path / "a.cif", 1, ("O1", "O", 0.42, 1))

    with pytest.raises(
        pm.decomposer.DecompositionError,
        match=r"C0, O1.*Pass ambiguous='accept'",
    ) as error:
        pm.decompose(path)
    assert "Pass" not in error.value.reason
    copy = pickle.loads(pickle.dumps(error.value))
    assert (str(copy), copy.options) == (str(error.value), error.value.options)
    parts = pm.decompose(path, **error.value.options)

    assert parts.net.names == ("pcu",)
    (doubt,) = parts.doubts
    assert parts.warnings[0] == doubt
    assert parts.summary().index(doubt) < parts.summary().index("Building")
    assert parts.summary().count(doubt) == 1


def test_linker_is_exchanged(mof5):
    database = pm.Database()
    parts = pm.decompose(mof5)
    longer = parts.replace({"E14": database.get_bb("E34")})
    again = pm.decompose(longer.build())
    assert found(again) == {"N16": 1, "E34": 3}
    # The same as if it had been built from the start.
    reference = build("pcu", {0: "N16"}, {(0, 0): "E34"})
    np.testing.assert_allclose(
        longer.build().atoms.cell.volume, reference.atoms.cell.volume, rtol=0.01
    )


def test_linker_is_exchanged_on_the_ideal_net(mof5):
    longer = pm.decompose(mof5).replace({"E14": pm.Database().get_bb("E34")})
    reference = build("pcu", {0: "N16"}, {(0, 0): "E34"})
    np.testing.assert_allclose(
        longer.build(net="ideal").atoms.cell.volume,
        reference.atoms.cell.volume,
        rtol=0.01,
    )


@pytest.mark.parametrize("name", ["uio67", "hkust1"])
def test_ideal_net_gives_the_crystal_back(disguise, name):
    atoms = disguise(build(*MOFS[name]).atoms, SHEARED)
    check = pm.decompose(atoms).verify().worst("ideal net")
    assert check.net == MOFS[name][0]
    assert not check.reason
    assert check.max_displacement < 0.05


def test_exchange_needs_a_block_that_fits(mof5):
    database = pm.Database()
    parts = pm.decompose(mof5)
    with pytest.raises(ValueError, match="has 2 connection points"):
        parts.replace({"linker1": database.get_bb("N10")})
    with pytest.raises(KeyError, match="node1 = N16, linker1 = E14"):
        parts.replace({"N17": database.get_bb("N17")})


def test_written_files_can_be_read_again(mof5, tmp_path):
    parts = pm.decompose(mof5, name="mine")
    assert "not verified" in parts.summary()
    parts.verify()
    assert "not verified" not in parts.summary()
    files = parts.write(tmp_path / "out")
    assert [file.name for file in files] == [
        "node1.xyz",
        "linker1.xyz",
        "net1.cgd",
        "decomposition.json",
        "summary.txt",
    ]
    node = pm.BuildingBlock(files[0])
    linker = pm.BuildingBlock(files[1])
    topology = pm.Topology(files[2])
    data = json.loads(files[3].read_text(encoding="utf-8"))
    assert data["units"][0]["known_as"] == "N16"
    assert data["proof"][0][1]["max_displacement"] < 0.05
    blocks = [node, linker, linker, linker]
    again = pm.Builder().build(topology, blocks, max_enlarged_atoms=0)
    assert found(pm.decompose(again)) == {"N16": 1, "E14": 3}


def test_net_under_every_convention(mof5):
    nets = pm.decompose(mof5).nets()
    assert nets.pop("points-of-extension").name == "cab"
    assert set(nets) == {"blocks", "single-node", "all-node", "ligand"}
    assert all(net.name == "pcu" for net in nets.values())


@pytest.mark.parametrize(
    ("option", "possible"),
    [
        ("convention", "blocks, single-node, all-node, ligand"),
        ("bonds", "auto, file, distances"),
        ("solvent", "keep, remove"),
        ("hydrogen", "report, add"),
        ("ambiguous", "raise, accept"),
    ],
)
def test_wrong_options_are_named(mof5, option, possible):
    text = f"^{option} must be one of {possible}, not 'drop'$"
    with pytest.raises(ValueError, match=text):
        pm.decompose(mof5, **{option: "drop"})


@pytest.mark.parametrize("whole", [np.eye(3, dtype=int), np.diag([2, 1, 1])])
def test_a_joint_that_is_too_long_for_a_bond_is_named(whole):
    """In one direction the linkers of MOF-5 hold on at one end only."""
    database = pm.Database()
    linker = database.get_bb("E14").copy()
    end = linker.connection_point_indices[0]
    along = linker.atoms.positions[end] - linker.atoms.get_center_of_mass()
    linker.atoms.positions[end] += 0.35 * along / np.linalg.norm(along)
    topology = database.get_topo("pcu")
    blocks = [database.get_bb("N16"), *[database.get_bb("E14")] * 2, linker]
    atoms = pm.Builder().build(topology, blocks).atoms

    parts = pm.decompose(ase.build.make_supercell(atoms, whole))

    assert parts.net.periodicity == 2
    (warning,) = [w for w in parts.warnings if "too far apart" in w]
    assert "1.8" in warning


def test_joints_of_several_bonds_are_built_again():
    """Cut at the metal atoms, a carboxylate holds a node with two bonds."""
    database = pm.Database()
    built = pm.Builder().build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N16")},
        {(0, 0): database.get_bb("E14")},
        max_enlarged_atoms=0,
    )
    parts = pm.decompose(built.atoms, convention="ligand")
    assert {u.block.n_connection_points for u in parts.units} == {2, 6}
    proof = parts.verify()
    assert proof.is_reproduced
    framework = proof.worst("own net").framework
    n_copies = len(framework.atoms) / len(built.atoms)
    assert len(framework.bonds) == n_copies * len(built.bonds)
    assert len(framework.bond_images) == len(framework.bonds)


def test_known_nets_are_read_once_for_all_crystals(mof5):
    first, second = pm.decompose(mof5.atoms), pm.decompose(mof5.atoms)

    assert first.net.database is second.net.database


def test_arrangements_without_room_are_not_compared(mof5, monkeypatch):
    """All atoms touch each other there, too many contacts to list them."""
    parts = pm.decompose(mof5)
    compared = []
    monkeypatch.setattr(
        proof, "compare", lambda ours, *others, **options: compared.append(ours)
    )
    flat = parts.crystal.atoms.copy()
    flat.set_cell(flat.cell[:] * [[1.0], [1.0], [1e-3]], scale_atoms=True)
    both = (flat, parts.crystal.atoms)
    built = [SimpleNamespace(atoms=atoms) for atoms in both]
    (framework,) = parts.frameworks
    deadline = time.monotonic() + 10
    check = proof._judge(
        "own net", "", parts.crystal, framework, built, deadline
    )
    assert len(compared) == 1
    assert "none of the 2 results" in check.reason


def test_the_result_as_plain_data_says_what_the_proof_says():
    """A page or a script needs no other call to show it."""
    parts = pm.decompose(build(*MOFS["mof5"]).atoms)
    data = parts.as_dict()
    assert data["proof"] is None and data["conclusion"] == ""
    proof = parts.verify()
    data = json.loads(json.dumps(parts.as_dict()))
    assert data["conclusion"] == proof.conclusion
    ((*_, check, settled),) = data["proof"]
    assert check["kind"] == "ideal net" and check["net"] == "pcu"
    assert check["without_twist"] == pytest.approx(
        proof.worst("ideal net").without_twist, abs=1e-3
    )
    assert settled["kind"] == "ideal net, blocks settled"
    assert settled.keys() == check.keys() and not settled["is_cut"]


def test_reasons_are_not_told_twice(mof5):
    """Without an ideal net there is neither a plain nor a settled build."""
    *right, own, ideal, settled = pm.decompose(mof5).verify().checks[0]
    assert "did not have to move" in settled.explain()
    same = [replace(c, reason="it is a chain") for c in (ideal, settled)]
    text = str(Proof([[*right, own, *same]], 60.0))
    assert text.count("it is a chain") == 1
    other = replace(settled, reason="rods and sheets do not settle")
    assert "do not settle" in str(Proof([[*right, own, ideal, other]], 1))


def test_units_with_fewer_connections_hint_at_defects():
    database = pm.Database(download=False)
    net = database.get_topo("pcu") * (2, 1, 1)
    blocks = [None] * net.n_slots
    for slot in net.node_indices:
        blocks[slot] = database.get_bb("N16")
    for slot in net.edge_indices:
        blocks[slot] = database.get_bb("E14")
    whole = pm.Builder().build(net, blocks, settle=False)
    blocks = pm.remove_linkers(net, blocks, int(net.edge_indices[0]))
    parts = pm.decompose(pm.Builder().build(net, blocks, settle=False).atoms)

    # The net is that of the gaps, which has a name of its own by chance.
    assert parts.net.name == "fsg"
    (warning,) = parts.warnings
    assert "node2 has the atoms of node1" in warning
    assert "4 connection points instead of 6" in warning
    assert pm.decompose(whole.atoms).warnings == []
