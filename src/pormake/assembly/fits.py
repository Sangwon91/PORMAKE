"""Find every good way to put a building block on a node slot.

A slot says in which directions the neighbors of a node lie, a block has a
connection point for each of them. Every order of the connection points gives
one way to put the block there, but only a few fit, and often several fit
equally well. All of these are listed, because the slot alone cannot tell which
one suits the neighbors best.

A block may also fit as its mirror image. Whether that is allowed depends on
the block, see :func:`mirror_gain`.
"""

import math
from dataclasses import dataclass
from itertools import permutations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from ..blocks.building_block import BuildingBlock
from .chirality import find_stereocenters
from .twist import REFERENCE, cross, unit

# Fits are equally good when their RMSDs differ by less than this.
RELATIVE_RMSD_TOLERANCE = 1e-2
ABSOLUTE_RMSD_TOLERANCE = 1e-3

# A block equals its mirror image when no atom is farther than this
# (angstrom) from its counterpart. It is less than a bond length, so no two
# atoms can have changed places.
MAX_MIRROR_DISPLACEMENT = 1.0

# To win by fit alone a mirror image must lower the RMSD by this much,
# on the regular net and in the finished structure. It is a
# tenth of what makes a block unsuitable for a slot, and turns the connections
# by about 2 degrees.
MIN_MIRROR_GAIN = 0.03

# Blocks that fit worse than this do not suit their slot at all. A warning says
# so, and advice on how to arrange them would be misleading.
GOOD_FIT = 0.3

# All orders of the connection points are tried if there are at most this many
# points. That is 720 orders, which takes some milliseconds.
MAX_POINTS_FOR_ALL_ORDERS = 6

# How many pairs of connection points are laid over each pair of directions.
# One pair finds the best fit of 98% of all blocks and slots, ten of all but 1
# in 5000.
N_PAIRS = 10

# Two directions closer to one line than this cosine do not make a frame.
MAX_PAIR_COSINE = 0.99


@dataclass(frozen=True, slots=True)
class Fit:
    """One way to put a building block on a node slot.

    Attributes
    ----------
    permutation : numpy.ndarray of int
        Connection point for each neighbor of the slot.
    mirrored : bool
        Whether the mirror image of the block is used.
    rmsd : float
        Deviation of the connection points from the slot.
    """

    permutation: NDArray[np.int64]
    mirrored: bool
    rmsd: float


def mirror_gain(bb: BuildingBlock, mirror: bool | None = None) -> float:
    """Return how much better the mirror image of a block must fit.

    A chiral block and its mirror image are different molecules, or at least
    different conformations. The hand that was asked for is kept unless the
    other fits better or keeps more cut bonds at a similar fit. A block with
    a stereocenter keeps its hand unless mirroring is explicitly allowed.

    Parameters
    ----------
    bb : BuildingBlock
        Building block of a node.
    mirror : bool, optional
        ``True`` allows the mirror image wherever it fits as well as the
        block, ``False`` forbids it. The mirror image of an achiral block is
        the block itself and always allowed. By default a block with a slight
        twist is one, see :func:`is_achiral`; with ``False`` only one that has
        an improper symmetry operation, see
        :meth:`BuildingBlock.find_symmetry
        <pormake.blocks.building_block.BuildingBlock.find_symmetry>`.

    Returns
    -------
    float
        Smallest difference of the RMSDs, infinite if the mirror image must
        not be used at all.
    """
    if mirror is False:
        # Whoever forbids it does not want the other hand of a block that is only
        # slightly twisted either.
        is_own_image = np.linalg.det(bb.find_symmetry().turns) < 0
        return 0.0 if is_own_image.any() else math.inf
    if mirror or is_achiral(bb):
        return 0.0
    if len(
        find_stereocenters(
            bb.atoms.numbers, bb.bonds, joint_bonds=bb.has_several_bonds
        )
    ):
        return math.inf
    return MIN_MIRROR_GAIN


def good_fits(
    target: NDArray[np.float64],
    points: NDArray[np.float64],
    gain: float = math.inf,
    permutation: NDArray[np.int64] | None = None,
    *,
    widths: NDArray[np.int64] | None = None,
    changes: NDArray[np.float64] | None = None,
) -> list[Fit]:
    """Find every way to fit connection points that is as good as the best.

    Every order is tried if there are few points. Otherwise the fits are found
    by laying two given points over all pairs of target directions, since a
    good fit brings them close to one of these.

    Parameters
    ----------
    target : numpy.ndarray of shape (n, 3)
        Directions of the slot.
    points : numpy.ndarray of shape (n, 3)
        Directions of the connection points of the building block.
    gain : float, optional
        Result of :func:`mirror_gain`. By default the inverted points are not
        considered.
    permutation : numpy.ndarray of int, optional
        The only order of the points to consider.
    widths : numpy.ndarray of int, optional
        Bond counts or kinds of points. Keep good fits for each way of
        distributing them among the neighbors.
    changes : numpy.ndarray of shape (n, n), optional
        Least cost in changed bonds for each direction and point. When
        only some orders are tried, try those that keep the bonds too.

    Returns
    -------
    list of Fit
        Fits whose RMSD is within the tolerance of the smallest one. Fits
        without inversion come first, then those of smaller RMSD.
    """
    hands = {}
    for mirrored in (False, True) if gain < math.inf else (False,):
        hand = -points if mirrored else points
        if permutation is not None:
            matches = np.array([permutation])
        elif len(points) <= MAX_POINTS_FOR_ALL_ORDERS:
            matches = np.array([*permutations(range(len(points)))])
        else:
            matches = _match_by_pairs(unit(target), unit(hand), changes)
        _, rmsds = superimpose(target, hand[matches])
        hands[mirrored] = [
            Fit(match, mirrored, float(rmsd))
            for match, rmsd in zip(matches, rmsds, strict=True)
        ]

    if 0 < gain < math.inf and changes is None:
        own, other = (min(f.rmsd for f in hands[m]) for m in (False, True))
        del hands[other >= own - gain]
    fits = [fit for hand in hands.values() for fit in hand]

    return good_orders(fits, widths)


def good_orders(fits: list[Fit], widths: NDArray[np.int64] | None) -> list[Fit]:
    """Keep near ties by fit for each assignment of point kinds."""
    groups: dict[tuple[int, ...], list[Fit]] = {}
    for fit in fits:
        order = (
            () if widths is None else tuple(widths[fit.permutation].tolist())
        )
        groups.setdefault(order, []).append(fit)
    kept = []
    for group in groups.values():
        best = min(fit.rmsd for fit in group)
        limit = max(
            best * (1 + RELATIVE_RMSD_TOLERANCE), best + ABSOLUTE_RMSD_TOLERANCE
        )
        kept.extend(fit for fit in group if fit.rmsd <= limit)
    return sorted(
        kept,
        key=lambda fit: (
            fit.mirrored,
            round(fit.rmsd, 6),
            tuple(fit.permutation),
        ),
    )


def is_achiral(bb: BuildingBlock) -> bool:
    """Return whether a building block and its mirror image are the same.

    They count as the same when the mirror image can be rotated so that
    every atom comes to lie within ``MAX_MIRROR_DISPLACEMENT`` of an atom of
    the same element. Blocks cut out of crystal structures are never exactly
    symmetric, but exchanging two different groups of a stereocenter moves
    atoms by more than that.
    """
    points = bb.local_structure().positions
    positions = bb.atoms.positions - bb.centroid
    numbers = bb.atoms.numbers
    other_element = numbers[:, np.newaxis] != numbers[np.newaxis, :]

    matches = _match_by_pairs(unit(points), unit(-points))
    rotations, rmsds = superimpose(points, -points[matches])
    # The most promising one first.
    for rotation in rotations[np.argsort(rmsds, kind="stable")]:
        offsets = positions[:, np.newaxis] - (-positions @ rotation)
        squares = np.sum(offsets**2, axis=-1) + 1e6 * other_element
        if squares.min(axis=1).max() >= MAX_MIRROR_DISPLACEMENT**2:
            continue
        pairs = linear_sum_assignment(squares)
        if squares[pairs].max() < MAX_MIRROR_DISPLACEMENT**2:
            return True
    return False


def superimpose(
    target: NDArray[np.float64], points: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the best rotations of point sets onto a target, and the RMSDs.

    Parameters
    ----------
    target : numpy.ndarray of shape (n, 3)
        Fixed points.
    points : numpy.ndarray of shape (..., n, 3)
        One or more point sets, matched element-wise with ``target``.

    Returns
    -------
    rotations : numpy.ndarray of shape (..., 3, 3)
        Proper rotations to apply as ``points @ rotation``.
    rmsds : numpy.ndarray of shape (...)
        Per-point deviation after rotation.

    Notes
    -----
    Points on one line leave the turn about it open. They are rotated as
    little as possible.
    """
    left, sizes, right = np.linalg.svd(np.swapaxes(points, -1, -2) @ target)
    # Flipping the weakest axis turns a reflection into a rotation.
    flip = np.sign(np.linalg.det(left @ right))
    left[..., :, 2] *= flip[..., np.newaxis]
    rotations = left @ right
    for index in np.argwhere(sizes[..., 1] <= 1e-6 * sizes[..., 0]):
        at = tuple(index)
        rotations[at] = _shortest_turn(left[at][:, 0], right[at][0])
    deviations = points @ rotations - target
    return rotations, np.sqrt(np.mean(np.sum(deviations**2, -1), -1))


def _shortest_turn(
    start: NDArray[np.float64], stop: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the smallest rotation, as a matrix, of one unit vector to another.

    It is applied from the right.
    """
    middle = start + stop
    if middle @ middle < 1e-12:
        # Any axis across is as good for half a turn.
        axis = unit(cross(start, REFERENCE))
        return 2 * np.outer(axis, axis) - np.eye(3)
    # Two half turns, about the start and about the middle, make the turn.
    middle = unit(middle)
    first, second = (
        2 * np.outer(axis, axis) - np.eye(3) for axis in (start, middle)
    )
    return first @ second


def _match_by_pairs(
    slot: NDArray[np.float64],
    directions: NDArray[np.float64],
    changes: NDArray[np.float64] | None = None,
) -> NDArray[np.int64]:
    """Return the permutations that superimposing pairs of directions gives.

    The pairs closest to a right angle are laid over every pair of the slot,
    and the remaining directions are matched to the nearest ones.
    """
    # Rounding makes the order of equal numbers one of their indices.
    cosines = np.abs(directions @ directions.T).round(6)
    first, second = np.triu_indices(len(directions), k=1)
    order = np.argsort(cosines[first, second], kind="stable")[:N_PAIRS]
    pairs = [
        (i, j)
        for i, j in zip(first[order], second[order], strict=True)
        if cosines[i, j] <= MAX_PAIR_COSINE
    ]
    if not pairs:
        # All on one line: turning about it changes nothing.
        return _match(-slot @ directions.T)

    k, m = np.nonzero(np.abs(slot @ slot.T) <= MAX_PAIR_COSINE)
    slot_frames = _pair_frames(slot[k], slot[m])
    found = [np.empty((0, len(slot)), dtype=int)]
    for i, j in pairs:
        frame = _pair_frames(directions[i], directions[j])
        turned = directions @ frame.T @ slot_frames
        costs = -slot @ np.swapaxes(turned, 1, 2)
        found.append(_match(costs))
        if changes is not None:
            # The sum of n cosines can differ by at most 2n.
            found.append(_match(costs + (2 * len(slot) + 1) * changes))
    return np.unique(np.concatenate(found), axis=0)


def _match(costs: NDArray[np.float64]) -> NDArray[np.int64]:
    """Return the cheapest assignments for tables of costs (..., n, n)."""
    costs = costs.round(6).reshape(-1, *costs.shape[-2:])
    matches = np.argmin(costs, axis=2)
    # Where the nearest ones are all different, they are the answer.
    n = matches.shape[1]
    taken_twice = np.any(np.sort(matches, axis=1) != np.arange(n), axis=1)
    for index in np.flatnonzero(taken_twice):
        _, matches[index] = linear_sum_assignment(costs[index])
    return np.unique(matches, axis=0)


def _pair_frames(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the right-handed frames, as rows, spanned by unit vectors."""
    up = unit(cross(first.T, second.T).T)
    return np.stack([first, cross(up.T, first.T).T, up], axis=-2)
