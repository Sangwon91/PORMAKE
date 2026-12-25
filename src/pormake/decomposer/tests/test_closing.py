"""Rigid bodies move until the points where they are joined meet."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pormake.decomposer.closing import Contact, close_contacts

HOME = np.zeros(3)


def moved(points, turn, shift):
    """Turn points about their center by a rotation vector, and shift them."""
    center = points.mean(axis=0)
    matrix = Rotation.from_rotvec(turn).as_matrix().T
    return (points - center) @ matrix + center + shift


def largest_gap(bodies, contacts, moves):
    placed = [
        points @ matrix + shift
        for points, (matrix, shift) in zip(bodies, moves, strict=True)
    ]
    return max(
        np.abs(placed[a][ours] - placed[b][theirs] - contact.offset).max()
        for contact in contacts
        for (a, b), (ours, theirs) in [(contact.bodies, contact.points)]
    )


def chain(rng):
    """Two bodies in a cell that repeats, with two joints of three points."""
    cell = np.array([12.0, 1.0, 0.0])
    joints = [rng.normal(size=(3, 3)), rng.normal(size=(3, 3)) + cell / 2]
    first = np.vstack([joints[0], joints[1] - cell])
    second = np.vstack(joints)
    low, high = [0, 1, 2], [3, 4, 5]
    contacts = [
        Contact((0, 1), (low, low), HOME),
        Contact((1, 0), (high, high), cell),
    ]
    return [first, second], contacts


@pytest.mark.parametrize("seed", range(5))
def test_bodies_come_back_to_where_they_fit(seed):
    rng = np.random.default_rng(seed)
    bodies, contacts = chain(rng)
    shaken = [
        moved(points, *rng.uniform(-0.4, 0.4, size=(2, 3))) for points in bodies
    ]

    moves = close_contacts(shaken, contacts)

    assert largest_gap(shaken, contacts, moves) < 1e-2
    for matrix, _ in moves:
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(matrix) > 0


def test_a_body_between_two_others_is_turned_by_any_angle():
    rng = np.random.default_rng(3)
    bodies, contacts = chain(rng)
    ends = [bodies[1][:3].mean(axis=0), bodies[1][3:].mean(axis=0)]
    axis = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    matrix = Rotation.from_rotvec(3.0 * axis).as_matrix().T
    bodies[1] = (bodies[1] - ends[0]) @ matrix + ends[0]

    moves = close_contacts(bodies, contacts)

    assert largest_gap(bodies, contacts, moves) < 1e-2


def test_nothing_moves_without_a_reason():
    """Single points on one line say nothing about a turn."""
    node = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]])
    linker = np.array([[1.0, 0, 0], [9.0, 0, 0]])
    contacts = [
        Contact((0, 1), ([0], [0]), HOME),
        Contact((1, 0), ([1], [1]), np.array([10.0, 0, 0])),
    ]

    for matrix, shift in close_contacts([node, linker], contacts):
        np.testing.assert_allclose(matrix, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(shift, 0.0, atol=1e-9)
