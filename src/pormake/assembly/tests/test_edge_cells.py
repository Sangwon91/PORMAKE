"""Linkers lie in the same unit cell as the edges of the net."""

import itertools
from typing import NamedTuple

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.assembly.edge_cells import cells_of_nodes, on_their_edges
from pormake.nets.net import plain_net

CELL = 10.0


class Joint(NamedTuple):
    """A connection point of the block on a node, and the edge that it is for."""

    edge: int
    node: int
    connection_point: int
    copy: int = 0


def block(points, atoms):
    """Return a block with one bond from every connection point to an atom."""
    n = len(points)
    return pm.BuildingBlock.from_atoms(
        ase.Atoms("X" * n + "C" * len(atoms), [*points, *atoms]),
        "block",
        [(k, n + k % len(atoms)) for k in range(n)]
        + [(n + k, n + k + 1) for k in range(len(atoms) - 1)],
        ["S"] * (n + len(atoms) - 1),
    )


def column():
    """Return a net with one node and one edge, and where the block is joined.

    The edge goes along the third axis, but the block on the node reaches far to the
    side, so that the linker is closer to the edge of the next cell than to its own.
    """
    net = pm.Topology.from_net(
        plain_net(
            "column",
            (CELL, CELL, CELL, 90, 90, 90),
            [(0, 0, 0)],
            [(0, 0)],
            [(0, 0, 1)],
            periodicity=1,
        )
    )
    node = block([(5.6, 0, 3), (5.6, 0, -3)], [(4.9, 0, 2), (4.9, 0, -2)])
    (edge,) = net.edge_indices.tolist()
    return net, [node, None], [Joint(edge, 0, 0), Joint(edge, 0, 1)]


@pytest.mark.parametrize("cells", [(0, 0, 0), (-1, 0, 0), (1, 2, -1)])
def test_a_linker_goes_where_its_node_is(cells):
    """The middle of its edge would be the wrong thing to look at."""
    net, located, joints = column()
    place = np.array([(5.6, 0, 3), (5.6, 0, 7)])
    atoms = np.array([(6.3, 0, 4), (6.3, 0, 6)])
    shift = CELL * np.array(cells)
    linker = block(place + shift, atoms + shift)
    located[1] = linker
    before = linker.atoms.positions.copy()

    moved = on_their_edges(net, located, joints)[1]
    np.testing.assert_allclose(moved.connection_points, place, atol=1e-9)
    np.testing.assert_allclose(moved.atoms.positions[2:], atoms, atol=1e-9)
    np.testing.assert_array_equal(linker.atoms.positions, before)
    # The first joint is in this cell, the other one in the next.
    found = cells_of_nodes(net, [located[0], moved], joints)
    assert np.array(found).tolist() == [[0, 0, 0], [0, 0, 1]]


@pytest.mark.parametrize("cells", [(0, 0, 0), (0, 1, 2), (-1, 0, -1)])
def test_linkers_from_end_to_end_stay_together(cells):
    """The one in the middle is joined to the others only."""
    net, located, joints = column()
    heights = (3, 4.2, 5.8, 7)
    points = [
        np.array([(5.6, 0, low), (5.6, 0, high)])
        for low, high in itertools.pairwise(heights)
    ]
    shifts = CELL * np.array([(0, 0, 0), cells, (0, 0, -1)])
    located[1] = tuple(
        block(place + shift, [place.mean(axis=0) + shift])
        for place, shift in zip(points, shifts, strict=True)
    )
    moved = on_their_edges(net, located, joints)[1]
    for one, place in zip(moved, points, strict=True):
        np.testing.assert_allclose(one.connection_points, place, atol=1e-9)


def test_every_copy_of_a_block_has_its_own_linker():
    """One node can hold several equal blocks, each with the same atom numbers."""
    net, located, joints = column()
    node = located[0]
    away = np.array([0, 4, 0])
    joints += [joint._replace(copy=1) for joint in joints]
    points = np.array([(5.6, 0, 3), (5.6, 0, 7)])
    places = [points, points + away]
    shifts = CELL * np.array([(0, 1, 0), (-1, 0, 2)])
    located = [
        (node, node.transformed(np.eye(3), away)),
        tuple(
            block(place + shift, [place.mean(axis=0) + shift])
            for place, shift in zip(places, shifts, strict=True)
        ),
    ]
    moved = on_their_edges(net, located, joints)
    for one, place in zip(moved[1], places, strict=True):
        np.testing.assert_allclose(one.connection_points, place, atol=1e-9)
    found = cells_of_nodes(net, moved, joints)
    assert np.array(found).tolist() == [[0, 0, 0], [0, 0, 1]] * 2


def test_what_is_left_of_a_linker_moves_with_it():
    """Its caps stay where they are relative to the linker that is missing."""
    net, located, joints = column()
    place = np.array([(5.6, 0, 3), (5.6, 0, 7)])
    linker = block(place - (CELL, 0, 0), [(-3.7, 0, 4), (-3.7, 0, 6)])
    left = linker.copy()
    left.replaces = linker
    located[1] = left
    moved = on_their_edges(net, located, joints)[1]
    np.testing.assert_allclose(moved.connection_points, place)
    np.testing.assert_allclose(moved.replaces.connection_points, place)
    assert linker.connection_points[0, 0] == pytest.approx(-4.4)


def test_blocks_can_be_joined_without_a_linker():
    """The bond is then where both connection points of the edge meet."""
    net, _, joints = column()
    node = block([(5.6, 0, 5), (5.6, 0, -5)], [(4.9, 0, 4), (4.9, 0, -4)])
    located = [node, None]
    assert on_their_edges(net, located, joints) == located
    found = cells_of_nodes(net, located, joints)
    assert np.array(found).tolist() == [[0, 0, 0], [0, 0, 1]]
