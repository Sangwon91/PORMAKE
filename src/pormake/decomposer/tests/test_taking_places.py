"""How a new block is turned that takes the place of another one."""

import ase
import numpy as np
import pytest

from pormake.blocks.building_block import BuildingBlock
from pormake.blocks.periodic_block import PeriodicBlock, rotation
from pormake.decomposer.taking_places import (
    _first_of_equals,
    take_place,
    take_rod_place,
)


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
    return PeriodicBlock.from_atoms(atoms, "rod", [(0, 1), (0, 2), (0, 3)])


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


def straight(block):
    """Return a linker without the atoms beside the line between its ends."""
    start, stop = block.connection_points
    ways = np.cross(block.atoms.positions - start, stop - start)
    far = np.linalg.norm(ways, axis=1) / np.linalg.norm(stop - start)
    return BuildingBlock.from_atoms(block.atoms[far < 0.1], "straight")


@pytest.mark.parametrize("angle", [0.0, 40.7])
@pytest.mark.parametrize(
    ("linker", "is_straight"),
    [("E19", False), ("E14", False), ("E14", True)],
    ids=["two equal ways", "one way", "every way is equal"],
)
def test_rounding_does_not_choose_between_equal_ways(
    linker, is_straight, angle, database
):
    """Ethylene fits two ways where a benzene ring was, which are mirror images.

    Any turn suits a place where all atoms were on a line.
    """
    old = turned_about_its_ends(database.get_bb("E14"), angle)
    if is_straight:
        old = straight(old)
    chance = np.random.default_rng(0)
    start = old.atoms.positions
    places = []
    for _ in range(8):
        block = database.get_bb(linker).copy()
        noise = chance.normal(scale=1e-13, size=(block.n_atoms, 3))
        block.atoms.set_positions(block.atoms.positions + noise)
        noise = chance.normal(scale=1e-13, size=start.shape)
        old.atoms.set_positions(start + noise)
        taken = take_place(block, old)
        middle = block.connection_points.mean(axis=0)
        places.append((block.atoms.positions - middle) @ taken.turn)
    np.testing.assert_allclose(places, [places[0]] * 8, atol=1e-9)


@pytest.mark.parametrize("errors", [(0, 1e-12), (1e-12, 0)])
def test_the_side_of_a_plane_tells_ways_apart(errors):
    """Atoms on one side of the unit or on the other are as far from it."""
    unit = np.array([[1.0, 0, 0], [0, 1, 0], [-1, 0, 0]])
    above = np.array([[1.0, 0, 0.5], [-1, 0, 0.5]])
    ways = np.array([above, above * [1, 1, -1]])
    first = _first_of_equals(np.array(errors), ways, unit)
    assert _first_of_equals(np.array(errors), ways[::-1], unit) == 1 - first


def test_equal_places_are_taken_in_the_same_way(database):
    """The copies of a unit in a crystal are turned, and so are the new blocks there."""
    ethylene, old = database.get_bb("E19"), database.get_bb("E14")
    turn = rotation(1.0)[[1, 2, 0]]
    copy = old.copy()
    copy.atoms.set_positions(old.atoms.positions @ turn)
    first, second = (take_place(ethylene, one) for one in (old, copy))
    np.testing.assert_allclose(second.turn, first.turn @ turn, atol=1e-3)
