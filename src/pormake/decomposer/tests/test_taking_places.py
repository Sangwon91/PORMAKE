"""How a new block is turned that takes the place of another one."""

import ase
import numpy as np
import pytest

from pormake.blocks.periodic_block import PeriodicBlock, rotation
from pormake.decomposer.taking_places import take_place, take_rod_place


def turned_about_its_ends(block, angle):
    """Return a linker that is turned by some degrees about the line between its ends."""
    first, second = block.connection_points
    axis = (second - first) / np.linalg.norm(second - first)
    x, y, z = axis
    cross = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    turn = (
        np.eye(3)
        + np.sin(np.radians(angle)) * cross
        + (1 - np.cos(np.radians(angle))) * cross @ cross
    )
    other = block.copy()
    other.atoms.set_positions((block.atoms.positions - first) @ turn + first)
    return other


@pytest.mark.parametrize("angle", [0.0, 1.5, 40.7, 124.6])
def test_a_linker_is_turned_exactly_like_the_old_one(database, angle):
    ring = database.get_bb("E14")
    old = turned_about_its_ends(ring, angle)
    taken = take_place(ring, old)

    ours = taken.block.atoms.positions @ taken.turn
    ours -= taken.block.connection_points.mean(axis=0) @ taken.turn
    theirs = old.atoms.positions - old.connection_points.mean(axis=0)
    apart = np.linalg.norm(ours[:, np.newaxis] - theirs, axis=2)
    # A half turn lays the ring on itself.
    assert apart.min(axis=0).max() < 1e-3


def rod(side):
    """Return a chain of carbon atoms with ends on two sides and an atom on a third."""
    atoms = ase.Atoms(
        "CNXX",
        [[0, 0, 0], [0.3, 1.4 * side, 0.2], [1.0, 0, 0], [-1.0, 0, 0]],
        cell=[0, 0, 2.5],
        pbc=[False, False, True],
    )
    return PeriodicBlock.from_atoms("rod", atoms, [(0, 1), (0, 2), (0, 3)])


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("angle", [0.0, 33.3])
def test_atoms_decide_where_the_ends_of_a_rod_do_not(side, angle):
    """Turned over or around, the ends are at the same places."""
    old = rod(side).transformed(rotation(np.radians(angle)), [1.0, 2.0, 3.0])
    pose = take_rod_place(rod(1), old)

    block = pose.block
    middle = block.connection_points.mean(axis=0)
    ours = (block.atoms.positions - middle) @ pose.turn + pose.center
    (nitrogen,) = np.flatnonzero(block.atoms.numbers == 7)
    (other,) = np.flatnonzero(old.atoms.numbers == 7)
    way = ours[nitrogen] - old.atoms.positions[other]
    way[2] -= 2.5 * np.rint(way[2] / 2.5)
    np.testing.assert_allclose(way, 0, atol=1e-6)
