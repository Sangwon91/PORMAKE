"""Finished frameworks in a larger cell."""

import functools

import numpy as np
import pytest
from net_tools import DATA

import pormake as pm
from pormake.assembly.doubts import measure_contact
from pormake.assembly.framework import bond_images_of
from pormake.assembly.owners import blocks_of, find_owners


@pytest.fixture(scope="module")
def crystal():
    """Return a function that builds a published crystal from its parts."""

    @functools.cache
    def build(name):
        return pm.decompose(DATA / "crystals" / f"{name}.cif").build()

    return build


def lengths(framework):
    """Return the lengths of all bonds."""
    i, j = framework.bonds.T
    images = bond_images_of(framework) @ framework.atoms.cell.array
    positions = framework.atoms.positions
    return np.linalg.norm(positions[j] + images - positions[i], axis=1)


def away_from(atoms, places):
    """Return how far each atom is from its place, whatever cell that is in."""
    cell = atoms.cell.array
    moves = np.linalg.solve(cell.T, (atoms.positions - places).T).T
    return np.linalg.norm((moves - np.rint(moves)) @ cell, axis=1)


@pytest.mark.parametrize("name", ["ZIF-8", "CPO-27-Mg", "Co-BDP", "COF-320"])
@pytest.mark.parametrize("repeats", [(2, 1, 1), (1, 3, 2), 2])
def test_every_atom_is_there_in_every_cell(crystal, name, repeats):
    """Atoms, bonds and slots are those of the small cell, moved by its vectors."""
    small = crystal(name)
    large = pm.make_supercell(small, repeats)
    n_cells = np.prod(np.broadcast_to(repeats, 3))
    n, n_slots = len(small.atoms), small.info["topology"].n_slots

    # The atoms of a slot are listed as they were, in every cell.
    cells, slots = np.divmod(large.atom_slots, n_slots)
    order = np.lexsort([slots, cells])
    np.testing.assert_array_equal(np.bincount(cells), [n] * n_cells)
    before = np.argsort(small.atom_slots, kind="stable")
    folded = large.atoms[order]
    folded.set_cell(small.atoms.cell)
    expected = np.tile(small.atoms.positions[before], (n_cells, 1))
    assert away_from(folded, expected).max() < 1e-6
    # No two of them lie on the same place, and each is where its block is.
    placed = [
        block.atoms.positions[block.atoms.numbers != 0]
        for entry in large.info["located_bbs"]
        for block in blocks_of(entry)
    ]
    listed = large.atoms[np.argsort(large.atom_slots, kind="stable")]
    assert away_from(listed, np.concatenate(placed)).max() < 1e-6

    np.testing.assert_allclose(
        np.sort(lengths(large)),
        np.sort(np.tile(lengths(small), n_cells)),
        atol=1e-6,
    )
    assert large.info["units"] == small.info["units"] * n_cells
    assert large.info["min_contact"] == pytest.approx(measure_contact(large))


def test_slots_are_those_of_the_larger_net(database, builder):
    """The atoms are listed as if they had been built on ``topology * repeats``.

    A builder moves edges by whole cells, so a slot may lie in another cell.
    """
    net = database.get_topo("fcu")
    bbs = {0: database.get_bb("N419")}
    linkers = {(0, 0): database.get_bb("E14")}
    small = builder.build_by_type(net, bbs, linkers)
    expected = builder.build_by_type(net * (1, 2, 1), bbs, linkers)
    large = pm.make_supercell(small, (1, 2, 1))
    np.testing.assert_array_equal(large.atom_slots, expected.atom_slots)
    for found, wanted in [
        (large.atoms, expected.atoms),
        (large.info["topology"].atoms, expected.info["topology"].atoms),
    ]:
        assert found.numbers.tolist() == wanted.numbers.tolist()
        folded = found.copy()
        folded.set_cell(small.atoms.cell)
        assert away_from(folded, wanted.positions).max() < 1e-3


def linkers_by_node(framework):
    """Return the edges with a linker at every node, by the bonds and by the net.

    All periods of a rod or sheet are one node.
    """
    net, slots = framework.info["topology"], framework.atom_slots
    parts = find_owners(framework).parts
    node_of = dict(zip(slots.tolist(), parts.tolist(), strict=True))
    nodes = set(net.node_indices.tolist())
    bonded, listed = {}, {}
    for i, j in framework.bonds:
        for one, other in ((i, j), (j, i)):
            if slots[one] in nodes and slots[other] not in nodes:
                bonded.setdefault(int(parts[one]), set()).add(int(slots[other]))
    for slot in nodes:
        listed.setdefault(node_of[slot], set()).update(
            int(neighbor.index)
            for neighbor in net.neighbor_list[slot]
            if blocks_of(framework.info["located_bbs"][neighbor.index])
        )
    return bonded, listed


@pytest.mark.parametrize(
    "name",
    ["MOF-5", "UiO-66", "ZIF-8", "COF-320", "MIL-53-Cr", "Zn2-bdc2-dabco"],
)
@pytest.mark.parametrize("repeats", [(3, 1, 1), (1, 3, 2)])
def test_linkers_are_next_to_the_nodes_of_the_net(crystal, name, repeats):
    """Otherwise a node that is taken out takes other linkers along."""
    large = pm.make_supercell(crystal(name), repeats)
    bonded, listed = linkers_by_node(large)
    assert bonded == listed

    # What is known about the joints is about the same blocks.
    slots = large.atom_slots
    pairs = {
        tuple(pair)
        for bond in slots[large.bonds].tolist()
        for pair in (bond, bond[::-1])
    }
    assert all((j.edge, j.node) in pairs for j in large.info["junctions"])


@pytest.mark.parametrize("repeats", [1, (3, 1, 1), (1, 3, 2)])
def test_joints_name_the_right_copy_of_a_block(repeats):
    """QEKLUP has two equal blocks per period of its rods, both on one node."""
    net = pm.decompose(DATA / "core_mof_2019" / "QEKLUP.cif").net
    choice = net.blocks_by_type
    built = pm.PeriodicBuilder().build_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    assert 2 in [len(blocks_of(entry)) for entry in built.info["located_bbs"]]
    large = pm.make_supercell(built, repeats)

    located, joints = large.info["located_bbs"], large.info["junctions"]
    # Without linkers, two blocks meet at every connection point.
    places = np.array(
        [
            blocks_of(located[joint.node])[joint.copy].atoms.positions[
                joint.connection_point
            ]
            for joint in joints
        ]
    )
    moves = np.linalg.solve(large.atoms.cell.array.T, places[::2].T).T
    moves -= np.linalg.solve(large.atoms.cell.array.T, places[1::2].T).T
    np.testing.assert_allclose(moves, np.rint(moves), atol=1e-3)
    ends = {
        (joint.node, joint.copy, joint.connection_point) for joint in joints
    }
    assert len(ends) == len(joints)

    # The nodes are those that the bonds and the net name.
    bonds = large.atom_slots[large.bonds].tolist()
    pairs = {tuple(sorted(bond)) for bond in bonds}
    net = large.info["topology"]
    for one, other in zip(joints[::2], joints[1::2], strict=True):
        assert one.edge == other.edge
        assert tuple(sorted((one.node, other.node))) in pairs
        assert one.node in {end.index for end in net.neighbor_list[one.edge]}


def test_a_node_takes_its_own_linkers_along(crystal):
    """In MOF-5, it has six of them, and 12 others stay without a neighbor."""
    small = crystal("MOF-5")
    large = pm.make_supercell(small, (3, 1, 1))
    slots = large.atom_slots
    for node in large.info["topology"].node_indices.tolist():
        ends = slots[large.bonds]
        own = {
            slot
            for pair in ends[(ends == node).any(axis=1)].tolist()
            for slot in pair
        }
        assert len(own) == 7
        left = pm.remove_blocks(large, node, None)
        assert set(slots.tolist()) - set(left.atom_slots.tolist()) == own


@pytest.mark.parametrize("name", ["MOF-5", "COF-300", "MIL-68-In"])
@pytest.mark.parametrize("cap", ["H", None])
def test_a_node_can_be_taken_out_before_or_after(crystal, name, cap):
    """It is missing in every small cell, with the linkers that it has there."""
    small, repeats = crystal(name), (3, 1, 2)
    net = small.info["topology"]
    node = int(net.node_indices[-1])
    before = pm.make_supercell(pm.remove_blocks(small, node, cap), repeats)
    slots = [node + k * net.n_slots for k in range(6)]
    after = pm.remove_blocks(pm.make_supercell(small, repeats), slots, cap)
    for one, other in (
        (
            before.atoms.symbols.get_chemical_formula(),
            after.atoms.symbols.get_chemical_formula(),
        ),
        (np.bincount(before.atom_slots), np.bincount(after.atom_slots)),
    ):
        np.testing.assert_array_equal(one, other)
    assert len(before.bonds) == len(after.bonds)
    joints = [
        sorted(
            (j.edge, j.node, j.connection_point) for j in f.info["junctions"]
        )
        for f in (before, after)
    ]
    assert joints[0] == joints[1]


def test_the_number_of_cells_of_the_net_is_known(database, builder):
    """MOF-5 has eight of them already."""
    small = builder.build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N16")},
        {(0, 0): database.get_bb("E14")},
    )
    assert small.info["supercell"] == (2, 2, 2)
    large = pm.make_supercell(small, (1, 3, 2))
    assert large.info["supercell"] == (2, 6, 4)
    assert large.info["topology"].n_slots == 6 * small.info["topology"].n_slots


def test_blocks_are_known_in_a_larger_cell(crystal):
    """All periods of a rod go together, and only those of one rod."""
    large = pm.make_supercell(crystal("CPO-27-Mg"), (2, 1, 3))
    slot = large.info["units"].index("node1")
    left = pm.remove_blocks(large, slot, None)
    gone = np.setdiff1d(large.atom_slots, left.atom_slots)
    rods = [k for k, u in enumerate(large.info["units"]) if u == "node1"]
    # Two rods in each of the two cells beside each other.
    assert len(rods) == 12
    assert len(gone) == 3
    positions = large.info["topology"].atoms.get_scaled_positions()[gone]
    np.testing.assert_allclose(np.ptp(positions[:, :2], axis=0), 0, atol=1e-6)


def test_constraints_and_the_given_framework(crystal):
    """Numbers of atoms mean something else afterwards."""
    from ase.constraints import FixAtoms

    small = crystal("ZIF-8")
    fixed = pm.make_supercell(small, 1)
    fixed.atoms.set_constraint(FixAtoms([0]))
    before = fixed.atoms.positions.copy()
    large = pm.make_supercell(fixed, (2, 1, 1))
    assert not large.atoms.constraints
    assert fixed.atoms.constraints
    np.testing.assert_array_equal(fixed.atoms.positions, before)
    assert fixed.info["topology"].n_slots == small.info["topology"].n_slots


@pytest.mark.parametrize("repeats", [0, -1, 1.5, (1, 2), (1, 0, 1), "2"])
def test_what_is_no_number_of_cells_is_refused(crystal, repeats):
    with pytest.raises(ValueError, match="repeats must be a whole number"):
        pm.make_supercell(crystal("ZIF-8"), repeats)


def test_atoms_without_a_net_can_be_repeated(crystal, tmp_path):
    """Nobody has to know which block an atom belongs to."""
    known = crystal("ZIF-8")
    stranger = pm.Framework(known.atoms, known.bonds, known.bond_types, {})
    large = pm.make_supercell(stranger, (2, 1, 1))
    assert len(large.atoms) == 2 * len(known.atoms)
    np.testing.assert_allclose(
        np.sort(lengths(large)), np.sort(np.tile(lengths(known), 2)), atol=1e-6
    )
    large.write_cif(tmp_path / "large.cif")
