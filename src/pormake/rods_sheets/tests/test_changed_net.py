"""Where the blocks of a crystal go if its cell changes."""

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.assembly.resting_blocks import compare_ends
from pormake.rods_sheets.block_net import BlockNet
from pormake.rods_sheets.changed_net import Places, change

from .test_block_net import HALF, star

STILL = np.zeros((0, 3), dtype=int)
# How far apart the middles of two crosses are that are joined.
RADIUS = 5.0
SPAN = 2 * (RADIUS + HALF)


def layers(heights, offsets, cell):
    """Return square layers of crosses, one per height, at some offsets."""
    blocks, joints, centers = [], [], []
    for k, (height, offset) in enumerate(zip(heights, offsets, strict=True)):
        cross = star(4, RADIUS)
        center = np.array([*offset, height])
        cross.atoms.positions += center
        blocks.append(cross)
        centers.append(center)
        # The arms point along x, y, -x and -y.
        joints += [(k, 0, k, 2, 1, 0, 0), (k, 1, k, 3, 0, 1, 0)]
    net = BlockNet(blocks, [STILL] * len(blocks), np.array(joints))
    return Places(net, np.array(cell), np.array(centers), 2)


def test_a_wide_offset_of_layers_grows_and_a_slip_does_not():
    """The third vector leads to the layer after the last one."""
    places = layers(
        [0.0, 3.4],
        [(0.0, 0.0), (SPAN / 2, SPAN / 2)],
        [[SPAN, 0, 0], [0, SPAN, 0], [1.2, 0, 6.8]],
    )
    larger = np.diag([2 * SPAN, 2 * SPAN, 1.0])
    centers, cell = places.follow(larger)

    # Half of a cell away before and after. Only then comes the slip of 1.2, which is a
    # part of the way from the second layer to the next one.
    np.testing.assert_allclose(centers[1] - centers[0], [SPAN, SPAN, 3.4])
    np.testing.assert_allclose(cell[:2], larger[:2])
    assert cell[2, 2] == pytest.approx(6.8)


def test_layers_with_a_slip_keep_it():
    places = layers(
        [0.0], [(0.0, 0.0)], [[SPAN, 0, 0], [0, SPAN, 0], [1.2, 0, 3.4]]
    )
    _, cell = places.follow(np.diag([2 * SPAN, 2 * SPAN, 1.0]))
    np.testing.assert_allclose(cell[2], [1.2, 0, 3.4])


def test_equal_layers_are_laid_on_each_other_as_a_whole():
    """The next block of the same name may be another one of the layer."""
    # Two crosses per layer, 9 angstrom apart in one that repeats after 10.
    wide = [[10.0, 0, 0], [0, 10.0, 0], [1.2, 0, 3.4]]
    places = layers([0.0, 0.0], [(0.0, 0.0), (9.0, 0.0)], wide)
    joints = [(0, 0, 1, 2, 0, 0, 0), (1, 0, 0, 2, 1, 0, 0)]
    joints += [(k, 1, k, 3, 0, 1, 0) for k in range(2)]
    net = BlockNet(places.net.blocks, places.net.periods, np.array(joints))
    places = Places(net, places.cell, places.centers, 2)
    _, cell = places.follow(np.diag([20.0, 20.0, 1.0]))
    # From the first to the second of the next layer it is only 0.2 angstrom aside, which
    # would leave 2.2 between those that belong to each other.
    np.testing.assert_allclose(cell[2], [1.2, 0, 3.4])


@pytest.mark.parametrize("levels", [(0, 1), (0, -2), (3, 1)])
def test_a_layer_can_be_given_in_any_cell(levels):
    """The order of the layers is that within one period."""
    offsets = np.array([(0.0, 0.0), (SPAN / 2, 1.0)])
    cell = np.array([[SPAN, 0, 0], [0, SPAN, 0], [1.2, 0, 6.8]])
    larger = np.diag([2 * SPAN, 2 * SPAN, 1.0])
    expected, _ = layers([0.0, 3.4], offsets, cell).follow(larger)
    heights = np.array([0.0, 3.4]) + 6.8 * np.array(levels)
    offsets = offsets + 1.2 * np.array(levels)[:, np.newaxis] * [1, 0]
    found, new_cell = layers(heights, offsets, cell).follow(larger)
    found = found - np.array(levels)[:, np.newaxis] * new_cell[2]
    np.testing.assert_allclose(
        found - found[0], expected - expected[0], atol=1e-9
    )


def test_layers_that_turn_take_everything_along():
    """The joints say nothing about how the cell lies in space."""
    places = layers(
        [0.0, 3.4],
        [(0.0, 0.0), (1.0, 0.3)],
        [[SPAN, 0, 0], [0, SPAN, 0], [1.2, 0, 6.8]],
    )
    before = places.follow(np.array(places.cell))
    angle = 0.3
    turn = np.array(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )
    after = places.follow(places.cell @ turn)
    for still, turned in zip(before, after, strict=True):
        still, turned = still - before[0][0], turned - after[0][0]
        np.testing.assert_allclose(
            still @ still.T, turned @ turned.T, atol=1e-9
        )
    np.testing.assert_allclose(before[1] @ turn, after[1], atol=1e-9)


def test_a_chain_grows_along_itself_only():
    ends = star(2, RADIUS)
    net = BlockNet([ends], [STILL], np.array([(0, 0, 0, 1, 0, 0, 1)]))
    # The chain is along x, the last vector of the cell.
    cell = np.array([[0, 9.0, 0], [0, 0, 8.0], [SPAN, 0, 0]])
    places = Places(net, cell, np.zeros((1, 3)), 1)
    _, found = places.follow(cell * np.array([[1], [1], [1.5]]))
    np.testing.assert_allclose(
        found, [[0, 9, 0], [0, 0, 8], [1.5 * SPAN, 0, 0]]
    )


def test_nets_in_each_other_keep_their_fractions():
    places = layers(
        [0.0, 3.0], [(0, 0), (1.0, 2.0)], np.diag([SPAN, SPAN, 7.0])
    )
    places = Places(places.net, places.cell, places.centers, 3)
    larger = np.diag([2 * SPAN, 1.5 * SPAN, 14.0])
    centers, cell = places.follow(larger)
    np.testing.assert_allclose(centers[1], [2.0, 3.0, 6.0])
    # As large as the new one, with the shape of the old one.
    np.testing.assert_allclose(
        cell / cell[0, 0], places.cell / SPAN, atol=1e-12
    )


def test_only_the_new_block_pushes():
    """A cross with longer arms widens its layer, and the other layer follows."""
    places = layers(
        [0.0, 3.4], [(0.0, 0.0), (0.5, 0.0)], np.diag([SPAN, SPAN, 6.8])
    )
    old = places.net.blocks[0]
    longer = star(4, RADIUS + 0.5)
    net = BlockNet([longer, longer], places.net.periods, places.net.joints)
    still = np.eye(3)
    newcomer = compare_ends(longer, old, np.arange(4), still)
    solution = change(
        Places(net, places.cell, places.centers, 2), [newcomer, newcomer]
    )

    assert solution.gaps.max() < 1e-3
    np.testing.assert_allclose(
        solution.cell, np.diag([SPAN + 1, SPAN + 1, 6.8]), atol=0.02
    )


def test_nothing_moves_without_a_new_block():
    places = layers(
        [0.0], [(0.3, 0.1)], [[SPAN, 0, 0], [0, SPAN, 0], [1, 0, 3]]
    )
    solution = change(places, [None])
    np.testing.assert_allclose(solution.cell, places.cell, atol=1e-12)
    np.testing.assert_allclose(
        solution.blocks[0].atoms.positions, places.net.blocks[0].atoms.positions
    )


@pytest.mark.parametrize("miss", [0.0, 0.05])
def test_an_ion_in_the_middle_of_a_ring_stays_there(miss):
    """All bonds of the ring to the ion are one joint, and that has no direction.

    The point is in the middle of the bonds, which is where the ion is, whatever the
    file says about the last digit.
    """
    size, corners = 5.0, 2.6 * np.vstack([np.eye(3)[:2], -np.eye(3)[:2]])
    middle = np.array([[miss, 0.0, 0.0]])
    arms = size / 2.6 * corners
    atoms = ase.Atoms("O4X5", np.vstack([corners, middle / 2, arms]))
    bonds = [(k, (k + 1) % 4) for k in range(4)]
    bonds += [(k, 4) for k in range(4)] + [(k, 5 + k) for k in range(4)]
    ring = pm.BuildingBlock.from_atoms(atoms, "ring", bonds)
    ring.holders = [[0, 1, 2, 3], [0], [1], [2], [3]]
    ends = [[0.0, 0.0, size], [0.0, 0.0, -size]]
    places = np.vstack([middle, middle / 2, middle + ends])
    ion = pm.BuildingBlock.from_atoms(
        ase.Atoms("KX3", places), "ion", [(0, 1), (0, 2), (0, 3)]
    )
    joints = [
        [0, 0, 1, 0, 0, 0, 0],
        [0, 1, 0, 3, 1, 0, 0],
        [0, 2, 0, 4, 0, 1, 0],
        [1, 1, 1, 2, 0, 0, 1],
    ]
    net = BlockNet([ring, ion], [STILL, STILL], np.array(joints))
    centers = [b.connection_points.mean(axis=0) for b in net.blocks]
    solution = change(
        Places(net, 2 * size * np.eye(3), np.array(centers), 3), [None, None]
    )
    solution.check("the net of the crystal")
    np.testing.assert_allclose(solution.bends, 0, atol=1e-4)
    np.testing.assert_allclose(solution.gaps, 0, atol=1e-9)
