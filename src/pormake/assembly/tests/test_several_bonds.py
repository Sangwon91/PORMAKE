"""Joints at which one block holds another with several atoms."""

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.assembly.several_bonds import join, pair_atoms
from pormake.assembly.twist import connection_normals, outward_directions


def chelate(holders=True):
    """Return O2C2O2 with two oxygen atoms at each end, 2.6 apart."""
    places = [[x, y, 0] for x in (-1.3, 1.3) for y in (-1.3, 1.3)]
    places += [[-0.7, 0, 0], [0.7, 0, 0], [-1.8, 0, 0], [1.8, 0, 0]]
    atoms = ase.Atoms("O4C2X2", places)
    bonds = [[0, 4], [1, 4], [2, 5], [3, 5], [4, 5]]
    bonds += [[0, 6], [1, 6], [2, 7], [3, 7]]
    block = pm.BuildingBlock.from_atoms(atoms, "chelate", bonds)
    if holders:
        block.holders = [[0, 1], [2, 3]]
    return block


def octahedron(arm):
    places = arm * np.concatenate([np.eye(3), -np.eye(3)])
    atoms = ase.Atoms("FeX6", np.vstack([np.zeros(3), places]))
    bonds = [[0, k] for k in range(1, 7)]
    return pm.BuildingBlock.from_atoms(atoms, "iron", bonds)


def test_a_block_says_which_atoms_hold_its_neighbors():
    block = chelate()
    assert block.has_several_bonds
    assert block.holders == [[0, 1], [2, 3]]
    assert block.copy().holders == block.holders
    assert block.make_chiral_building_block().holders == block.holders
    assert block.symmetrized().holders == block.holders


def test_bonds_alone_do_not_say_it():
    """Where bonds follow from distances, a point may be near two atoms."""
    block = chelate(holders=False)
    assert not block.has_several_bonds
    assert block.holders == [[atom] for atom in block.anchors.tolist()]


@pytest.mark.parametrize(
    ("holders", "reason"),
    [
        ([[0, 1]], "2 connection points"),
        ([[0, 1], [2, 4]], "all its listed bonds"),
        ([[0, 0], [2, 3]], "all its listed bonds"),
    ],
)
def test_wrong_holders(holders, reason):
    with pytest.raises(ValueError, match=reason):
        chelate().holders = holders


def test_one_atom_is_bonded_to_all():
    three = np.arange(9.0).reshape(3, 3)
    assert pair_atoms(three[:1], three) == [(0, 0), (0, 1), (0, 2)]
    assert pair_atoms(three, three[:1]) == [(0, 0), (1, 0), (2, 0)]


def test_several_atoms_have_one_partner_each():
    first = np.array([[0, 0, 0], [3.0, 0, 0]])
    second = np.array([[3.1, 1.5, 0], [0.1, 1.5, 0]])
    assert pair_atoms(first, second) == [(0, 1), (1, 0)]
    # A cross leaves both choices equal, but for rounding.
    second = np.array([[1.5, 1.5, 0], [1.5, -1.5, 0]])
    noise = np.random.default_rng(1).normal(scale=1e-9, size=(20, 2, 3))
    assert {tuple(pair_atoms(first, second + n)) for n in noise} == {
        ((0, 0), (1, 1))
    }


def test_numbers_that_do_not_go_together():
    with pytest.raises(ValueError, match="with 3 atoms cannot meet one with 2"):
        pair_atoms(np.zeros((3, 3)), np.zeros((2, 3)))


def test_directions_begin_between_the_atoms():
    block = chelate()
    np.testing.assert_allclose(
        outward_directions(block, block.anchors.tolist()),
        [[-1, 0, 0], [1, 0, 0]],
    )


def test_planes_are_those_of_the_atoms_and_their_point():
    """So two blocks that hold each other with two atoms each do not cross."""
    block = chelate()
    np.testing.assert_allclose(
        np.abs(connection_normals(block)), [[0, 0, 1], [0, 0, 1]], atol=1e-9
    )
    # Three atoms around the axis are in no plane.
    angles = np.radians([0, 120, 240])
    ring = np.column_stack([np.cos(angles), np.sin(angles), 0 * angles])
    atoms = ase.Atoms("C3X", np.vstack([1.5 * ring, [0, 0, 0.8]]))
    bonds = [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]]
    block = pm.BuildingBlock.from_atoms(atoms, "ring", bonds)
    block.holders = [[0, 1, 2]]
    np.testing.assert_array_equal(connection_normals(block), np.zeros((1, 3)))


def test_all_bonds_are_made(database):
    """Iron with six chelates has twelve bonds, and nothing overlaps."""
    framework = pm.Builder().build_by_type(
        database.get_topology("pcu"), {0: octahedron(1.5)}, {(0, 0): chelate()}
    )
    numbers = framework.atoms.numbers
    degrees = np.bincount(framework.bonds.ravel())
    assert set(degrees[numbers == 26]) == {12}
    assert set(degrees[numbers == 8]) == {2}
    vectors = framework.atoms.positions[framework.bonds] @ np.linalg.inv(
        framework.atoms.cell[:]
    )
    steps = vectors[:, 1] - vectors[:, 0] + framework.bond_images
    lengths = np.linalg.norm(steps @ framework.atoms.cell[:], axis=1)
    is_joint = (numbers[framework.bonds] == 26).any(axis=1)
    np.testing.assert_allclose(lengths[is_joint], np.hypot(2, 1.3), atol=0.02)
    assert framework.info["strain"] < 0.05
    assert framework.info["settled"]


def test_a_cap_closes_one_bond_only(database):
    topology = database.get_topology("pcu")
    bbs = pm.Builder().make_bbs_by_type(
        topology, {0: chelate_node()}, {(0, 0): database.get_bb("E14")}
    )
    with pytest.raises(ValueError, match="several bonds"):
        pm.remove_linkers(topology, bbs, topology.edge_indices[:1])


def chelate_node():
    """Return six pairs of carbon atoms around a point."""
    numbers, places, bonds, holders = [26], [[0, 0, 0]], [], []
    for axis in np.concatenate([np.eye(3), -np.eye(3)]):
        side = np.roll(axis, 1)
        first = len(numbers)
        numbers += [6, 6, 0]
        places += [2 * axis + side, 2 * axis - side, 2.75 * axis]
        bonds += [[0, first], [0, first + 1]]
        bonds += [[first, first + 2], [first + 1, first + 2]]
        holders.append([first, first + 1])
    atoms = ase.Atoms(numbers, places)
    block = pm.BuildingBlock.from_atoms(atoms, "node", bonds)
    block.holders = holders
    return block


def test_a_periodic_build_needs_separate_points(database):
    topology = database.get_topology("pcu")
    with pytest.raises(ValueError, match="one point per bond"):
        pm.PeriodicBuilder().build_by_type(
            topology, {0: octahedron(1.5)}, {(0, 0): chelate()}
        )


def test_an_atom_with_two_partners_does_not_get_the_same_bond_twice():
    """The two closest pairs would put both bonds between the first atoms."""
    atoms = ase.Atoms("C2X", [[0, 0, 0], [2, 0, 0], [1, 1, 0]])
    block = pm.BuildingBlock.from_atoms(
        atoms, "three", [(0, 2), (0, 2), (1, 2)], joint_bonds=True
    )
    shift = np.array([0.0, 2.0, 0.0])
    assert set(join(block, 0, block, 0, shift)) == {(0, 0), (0, 1), (1, 0)}
    with pytest.raises(ValueError, match="same atoms twice"):
        join(block, 0, octahedron(1.5), 0, shift)


@pytest.mark.parametrize(
    "node, metal, a, length",
    [
        # In-plane repeats from diffraction, in angstrom.
        ("hexaiminotriphenylene", "Ni", 21.75, 1.84),  # 10.1021/ja502765n
        (
            "hexaoxidotriphenylene",
            "Cu",
            21.2,
            1.95,
        ),  # 10.1038/s41467-019-12857-4
        ("hexaiminobenzene", "Ni", 13.5, 1.90),  # 10.1021/jacs.7b07234
        ("hexaoxidobenzene", "Cu", 13.1, 1.95),  # 10.1021/acs.nanolett.3c04125
        ("hexathiolatotriphenylene", "Ni", None, 2.2),
    ],
)
def test_conductive_layers(layers, node, metal, a, length):
    database = pm.Database()
    ligand = database.get_bb("N_" + node)
    atom = database.get_bb("N_bischelate_" + metal)
    layer = pm.Builder().build_by_type(
        database.get_topo("hcb"), {0: ligand}, {(0, 0): atom}
    )
    atoms = layer.atoms
    i, j = layer.bonds.T
    is_metal = atoms.symbols == metal
    lengths = np.linalg.norm(
        atoms.positions[j]
        - atoms.positions[i]
        + layer.bond_images @ atoms.cell[:],
        axis=1,
    )
    bonds = lengths[is_metal[i] | is_metal[j]]
    assert not pm.find_doubts(layer)
    assert atom.holders == [[0, 0], [0, 0]]
    assert [len(group) for group in ligand.holders] == [2, 2, 2]
    assert atoms.cell.angles()[2] == pytest.approx(120, abs=0.01)
    assert is_metal.sum() == 3
    assert (np.bincount(layer.bonds.ravel())[is_metal] == 4).all()
    assert np.ptp(atoms.positions[:, 2]) < 1e-3
    np.testing.assert_allclose(bonds, length, atol=0.10)
    if a is not None:
        np.testing.assert_allclose(atoms.cell.lengths()[:2], a, rtol=0.02)


@pytest.mark.parametrize("spacing", [0.1, 1, 10])
def test_preserving_the_cut_bonds_comes_before_length(spacing):
    """Avoid one changed neighbor even when that means two longer bonds."""
    first = spacing * np.array([[0, 0, 0], [1, 0, 0]])
    second = first + np.array([0, 1, 0])
    for offset in (0, 1):
        priority = np.array([[1, 0], [0, 0]]) + offset
        assert pair_atoms(first, second, priority) == [(0, 1), (1, 0)]
        assert pair_atoms(first, second, priority * 0) == [(0, 0), (1, 1)]
