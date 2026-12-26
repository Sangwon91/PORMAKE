"""Move rigid bodies until the points at which they are joined meet.

The builder gives every block one connection point per neighbor. Where several
bonds lead to the same neighbor, the block has more to say: how it is turned about
the line between its neighbors, and how it leans. This module uses that, and knows
nothing about atoms.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

# The search ends after this many steps, or when no body moves farther than the
# second number (angstrom or radian).
_MAX_STEPS = 40
_DONE = 1e-4
# The largest turn of a body in one step (radian).
_LARGEST_TURN = 0.3
# Weight that keeps a body where it is if its joints do not say anything else.
_REST = 1e-3
# Below this (square angstrom) points do not tell how a body is turned about an
# axis, because they lie on it.
_ON_AXIS = 0.05


@dataclass(frozen=True, eq=False)
class Contact:
    """Points of two bodies that belong at the same places.

    Attributes
    ----------
    bodies : (int, int)
        Numbers of the bodies.
    points : (list of int, list of int)
        Corresponding points of the first and of the second one.
    offset : numpy.ndarray of shape (3,)
        Translation of the second body.
    """

    bodies: tuple[int, int]
    points: tuple[list[int], list[int]]
    offset: NDArray[np.float64]


def close_contacts(
    bodies: Sequence[NDArray[np.float64]], contacts: Sequence[Contact]
) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Return how to move bodies so that their contacts close.

    Parameters
    ----------
    bodies : list of numpy.ndarray of shape (k, 3)
        The points of every body.
    contacts : list of Contact
        Which of them belong together.

    Returns
    -------
    list of (numpy.ndarray of shape (3, 3), numpy.ndarray of shape (3,))
        For every body a rotation, applied to row vectors from the right, and
        the translation afterwards. A body with two contacts is turned about
        the line between them first, by any angle. After that, all bodies move
        together to the nearest arrangement with the smallest gaps.
    """
    moves = [(np.eye(3), np.zeros(3)) for _ in bodies]
    placed = [np.array(points, dtype=float) for points in bodies]

    def move(
        b: int, matrix: NDArray[np.float64], shift: NDArray[np.float64]
    ) -> None:
        """Move one body."""
        placed[b] = placed[b] @ matrix + shift
        before, start = moves[b]
        moves[b] = before @ matrix, start @ matrix + shift

    for b, (axis, points, targets) in _axles(placed, contacts).items():
        turn = _turn_about(axis, points, targets)
        if turn is not None:
            move(b, *turn)
    for _ in range(_MAX_STEPS):
        centers = [points.mean(axis=0) for points in placed]
        steps = _step(placed, centers, contacts)
        turns = np.linalg.norm(steps[:, 3:], axis=1)
        steps *= min(1.0, _LARGEST_TURN / max(turns.max(), 1e-12))
        for b, (step, center) in enumerate(zip(steps, centers, strict=True)):
            matrix = Rotation.from_rotvec(step[3:]).as_matrix().T
            move(b, matrix, center + step[:3] - center @ matrix)
        if np.abs(steps).max() < _DONE:
            break
    return moves


def _axles(
    placed: Sequence[NDArray[np.float64]], contacts: Sequence[Contact]
) -> dict[
    int,
    tuple[list[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]],
]:
    """Return what is known about the turn of bodies between two others.

    Returns
    -------
    dict
        Maps a body to the two ends of its axis, its points, and where they
        belong. Gaps between the ends do not count.
    """
    ends: list[list[tuple[NDArray[np.float64], NDArray[np.float64]]]] = [
        [] for _ in placed
    ]
    for contact in contacts:
        first, second = (
            placed[b][points]
            for b, points in zip(contact.bodies, contact.points, strict=True)
        )
        ends[contact.bodies[0]].append((first, second + contact.offset))
        ends[contact.bodies[1]].append((second, first - contact.offset))
    axles = {}
    for b, found in enumerate(ends):
        if len(found) != 2:
            continue
        axis = [ours.mean(axis=0) for ours, _ in found]
        if np.linalg.norm(axis[1] - axis[0]) < 1e-3:
            continue
        targets = [
            theirs - theirs.mean(axis=0) + center
            for (_, theirs), center in zip(found, axis, strict=True)
        ]
        axles[b] = (
            axis,
            np.vstack([ours for ours, _ in found]),
            np.vstack(targets),
        )
    return axles


def _turn_about(
    axis: Sequence[NDArray[np.float64]],
    points: NDArray[np.float64],
    targets: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return the turn about an axis that brings points closest to targets."""
    origin, stop = axis
    direction = (stop - origin) / np.linalg.norm(stop - origin)
    across, wanted = (
        vectors - np.outer(vectors @ direction, direction)
        for vectors in (points - origin, targets - origin)
    )
    one = np.sum(across * wanted)
    other = np.sum(np.cross(direction, across) * wanted)
    if np.hypot(one, other) < _ON_AXIS:
        return None
    angle = np.arctan2(other, one)
    matrix = Rotation.from_rotvec(angle * direction).as_matrix().T
    return matrix, origin - origin @ matrix


def _step(
    placed: Sequence[NDArray[np.float64]],
    centers: Sequence[NDArray[np.float64]],
    contacts: Sequence[Contact],
) -> NDArray[np.float64]:
    """Return a small shift and turn of every body that narrows the gaps.

    It solves the linear least-squares problem for small turns.

    Returns
    -------
    numpy.ndarray of shape (n, 6)
        Shift of the center and rotation vector about it.
    """
    rows, columns, values, gaps = [], [], [], []
    n_rows = 0
    for contact in contacts:
        (a, b), (ours, theirs) = contact.bodies, contact.points
        gap = placed[b][theirs] + contact.offset - placed[a][ours]
        gaps.append(gap.ravel())
        for body, chosen, sign in ((a, ours, 1.0), (b, theirs, -1.0)):
            block = np.zeros((len(chosen), 3, 6))
            block[:, range(3), range(3)] = sign
            x, y, z = (placed[body][chosen] - centers[body]).T * sign
            # The turn w moves a point p by the cross product of w and p.
            block[:, 0, 4], block[:, 0, 5] = z, -y
            block[:, 1, 3], block[:, 1, 5] = -z, x
            block[:, 2, 3], block[:, 2, 4] = y, -x
            row, column = np.indices((3 * len(chosen), 6))
            rows.append((row + n_rows).ravel())
            columns.append((column + 6 * body).ravel())
            values.append(block.ravel())
        n_rows += 3 * len(ours)
    n = 6 * len(placed)
    matrix = coo_matrix(
        (
            np.concatenate(values),
            (np.concatenate(rows), np.concatenate(columns)),
        ),
        shape=(n_rows, n),
    ).tocsr()
    normal = (matrix.T @ matrix + _REST * identity(n)).tocsc()
    steps: NDArray[np.float64] = spsolve(
        normal, matrix.T @ np.concatenate(gaps)
    )
    return steps.reshape(-1, 6)
