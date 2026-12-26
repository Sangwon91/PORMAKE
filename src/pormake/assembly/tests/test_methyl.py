import ase
import numpy as np
import pytest

from pormake import BuildingBlock
from pormake.assembly.contacts import CLASH_FRACTION
from pormake.assembly.methyl import find_methyls, turn_methyls

CELL = 30 * np.eye(3)


@pytest.fixture
def linker(database):
    return database.get_building_block("E_2-methylimidazolate")


@pytest.fixture
def facing(linker):
    """Two linkers whose methyl groups face each other, hydrogen to hydrogen."""
    other = linker.copy()
    other.atoms.positions *= [1, -1, 1]
    # The carbon atoms are 2.4 angstrom apart.
    other.atoms.translate([0, 2 * 1.8982 + 2.4, 0])
    return [linker, None, other]


def distances(first, second):
    """Return the distances between the hydrogen atoms of two groups."""
    a, b = (bb.atoms.positions[8:11] for bb in (first, second))
    return np.linalg.norm(a[:, None] - b, axis=-1)


def test_groups_are_found(linker, database):
    assert find_methyls(linker) == [(0, 7, [8, 9, 10])]
    assert find_methyls(database.get_building_block("E_imidazolate")) == []


def test_a_group_with_a_connection_point_is_none(database):
    """E50 is C2H4, whose carbon atoms have two hydrogen atoms each."""
    assert find_methyls(database.get_building_block("E50")) == []


def test_hydrogen_atoms_with_two_bonds_do_not_turn():
    """They would lose the atom that they bridge to."""
    angles = np.radians([0, 120, 240])
    light = np.column_stack([np.cos(angles), np.sin(angles), [0.4] * 3])
    positions = [[0, 0, 0], [0, 0, -1.6], *light, [2.4, 0, 1.4]]
    positions += [[0, 0, -2.3], [3.4, 0, 2.4]]
    atoms = ase.Atoms("BCHHHZrXX", positions)
    bonds = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 6), (5, 7)]
    free = BuildingBlock.from_atoms(atoms, "free", bonds=[*bonds, (5, 1)])
    assert find_methyls(free) == [(1, 0, [2, 3, 4])]
    bridge = BuildingBlock.from_atoms(atoms, "bridge", bonds=[*bonds, (5, 2)])
    assert find_methyls(bridge) == []


def test_groups_that_touch_turn(facing):
    limit = 2 * 1.2 * CLASH_FRACTION
    assert distances(facing[0], facing[2]).min() < limit - 0.1
    turned = turn_methyls(facing, CELL)
    bbs = [turned.get(slot, bb) for slot, bb in enumerate(facing)]
    assert distances(bbs[0], bbs[2]).min() >= limit - 1e-3


def test_only_the_hydrogen_atoms_move(facing):
    before = facing[0].atoms.positions.copy()
    turned = turn_methyls(facing, CELL)
    assert turned
    np.testing.assert_array_equal(facing[0].atoms.positions, before)
    for slot, bb in turned.items():
        old = facing[slot].atoms
        moved = np.linalg.norm(bb.atoms.positions - old.positions, axis=1)
        assert np.flatnonzero(moved > 1e-9).tolist() == [8, 9, 10]
        for i in (0, 7, 8, 9, 10):
            np.testing.assert_allclose(
                bb.atoms.get_distances(i, [0, 7, 8, 9, 10]),
                old.get_distances(i, [0, 7, 8, 9, 10]),
                atol=1e-9,
            )


def test_images_of_a_group_turn_along(linker):
    """Above each other, two groups are farthest apart as they are drawn."""
    cell = np.diag([30.0, 30.0, 2.9])
    askew = linker.copy()
    group = askew.atoms[8:11]
    group.rotate(15, "y")
    askew.atoms.positions[8:11] = group.positions

    def closest(bb):
        x = bb.atoms.positions[8:11]
        return np.linalg.norm(x[:, None] - x - cell[2], axis=-1).min()

    (turned,) = turn_methyls([askew], cell).values()
    assert closest(askew) < 1.3
    assert closest(turned) == pytest.approx(closest(linker), abs=1e-3)


def test_groups_with_enough_space_stay(linker):
    assert turn_methyls([linker, None], CELL) == {}


def test_blocks_without_such_groups(database):
    assert turn_methyls([database.get_building_block("E14")], CELL) == {}
