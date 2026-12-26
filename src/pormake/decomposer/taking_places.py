"""Put a new block where a unit of a crystal was.

The connection points of the unit say where those of the new block go. That often leaves a
choice: an octahedral cluster can be turned in 24 ways, a linker with two ends freely
about the line between them, and a propeller has two hands. The unit has answered this, too.
Its bonds left in certain directions, its planar groups lay in certain planes, and its atoms
were at certain places, so the new block is turned like it as far as it can.
"""

import math
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..assembly.fits import MIN_MIRROR_GAIN, good_fits, mirror_gain
from ..assembly.twist import (
    BEND_WEIGHT,
    axis_frame,
    connection_normals,
)
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import PeriodicBlock
from ..rods_sheets.block_net import outward
from ..rods_sheets.poses import Pose, find_poses
from .matching import fit

# Steps (degrees) in which a linker is turned about the line between its ends.
_STEP = 3

# What it costs if no atom of an element is where one was, on average for all atoms of
# the unit. A bend of 5 degrees or a twist of 13 degrees at one end costs as much, so
# this decides between ways that suit the neighbors equally well.
_ATOM_WEIGHT = 0.1

# Atoms farther apart than this (angstrom) are not at the same place at all.
_FAR = 1.0

# The hand that was asked for is kept unless the other one costs less by this much.
_HAND_GAIN = 0.02


class TakenPlace(NamedTuple):
    """A new block where a unit was.

    Attributes
    ----------
    block : BuildingBlock
        The new block, or its mirror image if that fits better and is allowed.
    is_mirrored : bool
        Whether it is the mirror image.
    points : numpy.ndarray of int
        Its connection point for every one of the old block.
    turn : numpy.ndarray of shape (3, 3)
        The rotation, for row vectors.
    """

    block: BuildingBlock
    is_mirrored: bool
    points: NDArray[np.int64]
    turn: NDArray[np.float64]


def take_place(new: BuildingBlock, old: BuildingBlock) -> TakenPlace:
    """Turn a block like the one whose place it takes.

    Parameters
    ----------
    new : BuildingBlock
        The block to put there. It has as many connection points as the other one.
    old : BuildingBlock
        The unit at its place in the crystal.
    """
    hands = [_Hand(new, old, is_mirrored=False)]
    # Only breaking bonds would change the hand of a stereocenter.
    if mirror_gain(new) < math.inf:
        image = _Hand(new.make_chiral_building_block(), old, is_mirrored=True)
        # The connection points alone can decide for one of them.
        if image.rmsd <= hands[0].rmsd + MIN_MIRROR_GAIN:
            hands.append(image)
        if hands[0].rmsd > image.rmsd + MIN_MIRROR_GAIN:
            hands = [image]
    best = [hand.best() for hand in hands]
    if len(best) == 2 and best[1][0] < best[0][0] - _HAND_GAIN:
        return best[1][1]
    return best[0][1]


class _Hand:
    """A new block or its mirror image, which is to be turned like an old one."""

    def __init__(
        self, block: BuildingBlock, old: BuildingBlock, *, is_mirrored: bool
    ) -> None:
        """Find the orders of the connection points that fit."""
        self.block, self.old, self.is_mirrored = block, old, is_mirrored
        self.targets = old.connection_points - old.connection_points.mean(
            axis=0
        )
        own = block.connection_points - block.connection_points.mean(axis=0)
        self.rmsd = 0.0
        if len(own) == 2:
            self.orders = [np.array(order) for order in ((0, 1), (1, 0))]
            self.turns = _about(self.targets[1] - self.targets[0])
        else:
            fits = good_fits(self.targets, own)
            self.rmsd = min(one.rmsd for one in fits)
            self.orders = [one.permutation for one in fits]
            self.turns = np.eye(3)[np.newaxis]

    def best(self) -> tuple[float, TakenPlace]:
        """Return what the best way to turn it costs, and this way."""
        old, block = self.old, self.block
        ways, normals = outward(old), connection_normals(old)
        our_ways, our_normals = outward(block), connection_normals(block)
        least, best = np.inf, None
        for points in self.orders:
            ends = block.connection_points[points]
            rotation = fit(ends, self.targets)[0] @ self.turns
            cost = _misfit(
                our_ways[points] @ rotation,
                our_normals[points] @ rotation,
                ways,
                normals,
            ) + _ATOM_WEIGHT * self._atoms_away(ends.mean(axis=0), rotation)
            k = int(np.argmin(cost.round(6)))
            # Of equally good ones, the first is taken.
            if cost[k] < least - 1e-6:
                least = float(cost[k])
                best = TakenPlace(block, self.is_mirrored, points, rotation[k])
        assert best is not None
        return least, best

    def _atoms_away(
        self, center: NDArray[np.float64], rotations: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return how many atoms of the unit have none of the block at their place.

        It is a number between 0 and 1 for every rotation, with something in between for
        atoms that are nearly there. Only the elements have to agree.
        """
        old, block = self.old, self.block
        there = old.atoms.positions - old.connection_points.mean(axis=0)
        here = (block.atoms.positions - center) @ rotations
        return _atoms_away(there, old.atoms.numbers, here, block.atoms.numbers)


def take_rod_place(new: PeriodicBlock, old: PeriodicBlock) -> Pose:
    """Lay a rod or sheet like the one whose place it takes.

    Parameters
    ----------
    new : PeriodicBlock
        The one to put there. It has as many connection points per period.
    old : PeriodicBlock
        The one at its place in the crystal.

    Raises
    ------
    PeriodicBuildError
        If the block has another number of connection points.
    """
    poses = find_poses(new, old.connection_points, outward(old), old.lattice)
    # What is between the connection points decides among those that suit them.
    costs = []
    for pose in poses:
        block = pose.block
        rest = block.atoms.positions - block.connection_points.mean(axis=0)
        # The period of the new one may differ, and it is that of the net which counts.
        fractions = rest @ np.linalg.pinv(block.lattice)
        across = rest - fractions @ block.lattice
        here = across @ pose.turn + fractions @ old.lattice + pose.center
        away = _atoms_away(
            old.atoms.positions,
            old.atoms.numbers,
            here[np.newaxis],
            new.atoms.numbers,
            old.lattice,
        )
        costs.append(
            pose.misfit
            + _ATOM_WEIGHT * float(away[0])
            + _HAND_GAIN * pose.is_mirrored
        )
    return poses[int(np.argmin(np.round(costs, 6)))]


def _atoms_away(
    there: NDArray[np.float64],
    numbers: NDArray[np.int64],
    here: NDArray[np.float64],
    our_numbers: NDArray[np.int64],
    lattice: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return how many atoms have none of a new block at their place.

    Parameters
    ----------
    there : numpy.ndarray of shape (n, 3)
        Where the atoms of the old block are. Its connection points do not count.
    numbers : numpy.ndarray of int, shape (n,)
        Their atomic numbers.
    here : numpy.ndarray of shape (k, m, 3)
        Those of a new block for ``k`` ways to put it there.
    our_numbers : numpy.ndarray of int, shape (m,)
    lattice : numpy.ndarray of shape (d, 3), optional
        Along which both repeat.

    Returns
    -------
    numpy.ndarray of shape (k,)
        A number between 0 and 1, with something in between for atoms that are nearly
        there. Only the elements have to agree.
    """
    away = np.ones((len(here), len(there)))
    for number in set(numbers.tolist()) - {0}:
        ours = here[:, our_numbers == number]
        rows = np.flatnonzero(numbers == number)
        if not ours.shape[1]:
            continue
        apart = ours[:, np.newaxis] - there[rows, np.newaxis]
        if lattice is not None:
            apart -= np.rint(apart @ np.linalg.pinv(lattice)) @ lattice
        squares = np.sum(apart**2, axis=-1).min(axis=-1)
        away[:, rows] = np.minimum(squares / _FAR**2, 1.0)
    counted: NDArray[np.float64] = away[:, numbers != 0]
    return counted.mean(axis=1)


def _misfit(
    ways: NDArray[np.float64],
    normals: NDArray[np.float64],
    old_ways: NDArray[np.float64],
    old_normals: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return how differently the bonds and planes of two blocks lie.

    Bends and twists of the joints would count as much.

    Parameters
    ----------
    ways, normals : numpy.ndarray of shape (k, n, 3)
        Directions of the bonds, and normals of the planar groups, of a block that is
        turned in ``k`` ways. A group that is not planar has a normal of zeros.
    old_ways, old_normals : numpy.ndarray of shape (n, 3)
        The same of the other block.
    """
    bends = np.sum((ways - old_ways) ** 2, axis=(1, 2))
    cosines = np.einsum("kni,ni->kn", normals, old_normals)
    planar = normals.any(axis=2) & old_normals.any(axis=1)
    twists = np.sum(planar * (1 - cosines**2), axis=1)
    misfit: NDArray[np.float64] = BEND_WEIGHT * bends + 2 * twists
    return misfit


def _about(axis: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the rotations about an axis, the one that changes nothing first."""
    frame = axis_frame(axis)
    angles = np.radians(np.arange(0, 360, _STEP))
    cosine, sine = np.cos(angles), np.sin(angles)
    turns = np.zeros((len(angles), 3, 3))
    turns[:, 0, 0] = 1.0
    turns[:, 1, 1] = turns[:, 2, 2] = cosine
    turns[:, 1, 2], turns[:, 2, 1] = sine, -sine
    rotations: NDArray[np.float64] = frame.T @ turns @ frame
    return rotations
