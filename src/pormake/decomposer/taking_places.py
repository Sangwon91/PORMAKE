"""Put a new block where a unit of a crystal was.

The connection points of the unit say where those of the new block go. That often leaves a
choice: an octahedral cluster can be turned in 24 ways, a linker with two ends freely
about the line between them, and a propeller has two hands. The unit has answered this, too.
Its bonds left in certain directions, its planar groups lay in certain planes, and its atoms
were at certain places, so the new block is turned like it as far as it can.

Sometimes even that leaves a choice. Ethylene can take the place of a benzene ring in two
ways, which are mirror images of each other. Rounding errors must not decide then, because
they are different on every computer, see :func:`_first_of_equals`.
"""

import itertools
import math
from dataclasses import replace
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
from ..rods_sheets.poses import ACROSS, Pose, find_poses
from .matching import Colors, Shape, fit
from .units import lay_on

# Steps (degrees) in which a linker is turned about the line between its ends. Around every
# turn that may be the best, smaller ones follow.
_STEPS = (3.0, 0.3, 0.03, 0.003)

# Turns whose costs differ by less than this after the first steps may change places.
_MARGIN = 0.05

# What it costs if no atom of an element is where one was, on average for all atoms of
# the unit. A bend of 5 degrees or a twist of 13 degrees at one end costs as much, so
# this decides between ways that suit the neighbors equally well.
_ATOM_WEIGHT = 0.1

# Atoms farther apart than this (angstrom) are not at the same place at all.
_FAR = 1.0

# The hand that was asked for is kept unless the other one costs less by this much.
_HAND_GAIN = 1e-3

# Ways whose costs differ by less than this are equally good. Rounding changes them by far
# less, and a cluster that nearly is its own mirror image, as that of Zn2(bdc)2(dabco) is,
# costs 1e-5 more in the wrong way.
_SAME_COST = 1e-6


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
    is_copy : bool
        Whether all atoms and bonds at shared points were matched.
    """

    block: BuildingBlock
    is_mirrored: bool
    points: NDArray[np.int64]
    turn: NDArray[np.float64]
    is_copy: bool = False


def _same_shape(new: BuildingBlock, old: BuildingBlock) -> TakenPlace | None:
    """Use all atoms to tell apart turns that the joint centres do not fix."""
    colors = Colors()

    def shape(block: BuildingBlock) -> Shape:
        """Keep the order of the atoms and all bonds to each point."""
        return colors.paint(
            Shape(
                block.atoms.numbers,
                block.atoms.positions,
                block.bonds.tolist(),
                block.lattice,
            )
        )

    place = lay_on(shape(old), shape(new))
    if place is None or (place.is_mirrored and mirror_gain(new) == math.inf):
        return None
    order = place.order[old.connection_point_indices]
    points = np.searchsorted(new.connection_point_indices, order)
    if place.is_mirrored:
        new = new.make_chiral_building_block()
    turn = (-1 if place.is_mirrored else 1) * place.matrix.T
    if old.is_edge:
        # The two points leave a turn free. Let the atoms that actually
        # hold the neighbours decide it, even on a long linker.
        ends = [i for group in old.holders for i in group]
        ends.extend(old.connection_point_indices.tolist())
        turn, _ = fit(
            new.atoms.positions[place.order[ends]], old.atoms.positions[ends]
        )
    return TakenPlace(new, place.is_mirrored, points, turn, is_copy=True)


def take_place(new: BuildingBlock, old: BuildingBlock) -> TakenPlace:
    """Turn a block like the one whose place it takes.

    Parameters
    ----------
    new : BuildingBlock
        The block to put there. It has as many connection points as the other one.
    old : BuildingBlock
        The unit at its place in the crystal.
    """
    if new.has_several_bonds and old.has_several_bonds:
        placed = _same_shape(new, old)
        if placed is not None:
            return placed
    hands = [_Hand(new, old, is_mirrored=False)]
    # Only breaking bonds would change the hand of a stereocenter.
    if mirror_gain(new) < math.inf:
        image = _Hand(new.make_chiral_building_block(), old, is_mirrored=True)
        # The connection points alone can decide for one of them.
        if image.rmsd <= hands[0].rmsd + MIN_MIRROR_GAIN:
            hands.append(image)
        if hands[0].rmsd > image.rmsd + MIN_MIRROR_GAIN:
            hands = [image]
    best = [hand.best() for hand in hands if hand.orders]
    if not best:
        raise ValueError(
            f"no orientation of {new.name} matches the bond counts at the "
            f"connection points of {old.name}"
        )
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
        else:
            fits = good_fits(self.targets, own)
            self.rmsd = min(one.rmsd for one in fits)
            self.orders = [one.permutation for one in fits]
        if block.has_several_bonds:
            widths = np.array(list(map(len, block.holders)))
            wanted = np.array(list(map(len, old.holders)))
            self.orders = [
                order
                for order in self.orders
                if np.all((widths[order] == wanted) | (widths[order] == 1))
            ]
            if not self.orders:
                self.rmsd = math.inf
        self._ways = outward(old), outward(block)
        self._normals = connection_normals(old), connection_normals(block)

    def best(self) -> tuple[float, TakenPlace]:
        """Return what the best way to turn it costs, and this way."""
        orders, costs, turns = [], [], []
        for points in self.orders:
            ends = self.block.connection_points[points]
            if len(points) == 2:
                # A fit would leave the turn about the line to rounding errors.
                own, wanted = (
                    axis_frame(two[1] - two[0]) for two in (ends, self.targets)
                )
                found, turned = self._turned_about(points, own.T @ wanted)
            else:
                turned = fit(ends, self.targets)[0][np.newaxis]
                found = self._costs(points, turned)
            orders += [points] * len(found)
            costs.append(found)
            turns.append(turned)
        all_costs, all_turns = np.concatenate(costs), np.concatenate(turns)
        middle = self.block.connection_points.mean(axis=0)
        k = _first_of_equals(
            all_costs,
            (self.block.atoms.positions - middle) @ all_turns,
            self.old.atoms.positions - self.old.connection_points.mean(axis=0),
        )
        place = TakenPlace(
            self.block, self.is_mirrored, orders[k], all_turns[k]
        )
        return float(all_costs[k]), place

    def _turned_about(
        self, points: NDArray[np.int64], rotation: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Turn a linker about the line between its ends.

        Returns
        -------
        costs : numpy.ndarray of shape (k,)
            What the turns cost that are better than those next to them.
        rotations : numpy.ndarray of shape (k, 3, 3)
        """
        axis = self.targets[1] - self.targets[0]
        angles = np.arange(0, 360, _STEPS[0])
        costs = self._costs(points, rotation @ _about(axis, angles))
        # Of turns that cost the same, the first one counts, not what rounding prefers. That
        # is every turn if the unit is straight.
        costs += _SAME_COST * angles / 360
        is_valley = (costs <= np.roll(costs, 1)) & (costs <= np.roll(costs, -1))
        found = np.flatnonzero(is_valley & (costs < costs.min() + _MARGIN))
        best, least = angles[found], costs[found]
        for before, step in itertools.pairwise(_STEPS):
            nearby = np.arange(-round(before / step), round(before / step) + 1)
            trials = best[:, np.newaxis] + step * nearby
            costs = self._costs(
                points, rotation @ _about(axis, trials.ravel())
            ).reshape(trials.shape)
            # Here it is one close to the middle.
            far = _SAME_COST * np.abs(nearby + 0.25) / len(nearby)
            columns = np.argmin(costs + far, axis=1)[:, np.newaxis]
            best = np.take_along_axis(trials, columns, axis=1)[:, 0]
            least = np.take_along_axis(costs, columns, axis=1)[:, 0]
        return least, rotation @ _about(axis, best)

    def _costs(
        self, points: NDArray[np.int64], rotations: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return how badly the block takes the place, for every rotation."""
        (ways, our_ways), (normals, our_normals) = self._ways, self._normals
        middle = self.block.connection_points.mean(axis=0)
        costs: NDArray[np.float64] = _misfit(
            our_ways[points] @ rotations,
            our_normals[points] @ rotations,
            ways,
            normals,
        ) + _ATOM_WEIGHT * self._atoms_away(middle, rotations)
        return costs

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
    poses = [
        turned_closest(pose, old)
        for pose in find_poses(
            new, old.connection_points, outward(old), old.lattice
        )
    ]
    # What is between the connection points decides among those that suit them.
    costs, places = [], []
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
        places.append(here - pose.center)
    middle = old.connection_points.mean(axis=0)
    return poses[
        _first_of_equals(
            np.array(costs), np.array(places), old.atoms.positions - middle
        )
    ]


def _first_of_equals(
    costs: NDArray[np.float64],
    here: NDArray[np.float64],
    there: NDArray[np.float64],
) -> int:
    """Return the way that costs least, and the same of equally good ones everywhere.

    Of these, the one is taken whose atoms are farthest to one side. The side is given by
    the atoms of the unit, because its copies in the crystal have theirs in the same order.
    So the new blocks take their places in the same way, and what was symmetric can stay so.

    Parameters
    ----------
    costs : numpy.ndarray of shape (k,)
        What every way costs.
    here : numpy.ndarray of shape (k, m, 3)
        Where the atoms of the new block are then, as seen from the middle.
    there : numpy.ndarray of shape (n, 3)
        Where those of the unit are.
    """
    good = np.flatnonzero(costs <= costs.min() + _SAME_COST)
    if len(good) == 1:
        return int(good[0])
    first, second = (_lopsided(len(there), k) @ there for k in (1, 2))
    # The normal decides if all atoms are in one plane.
    side = first + 0.1 * np.cross(first, second)
    sides = _lopsided(here.shape[1], 1) @ (here[good] @ side).T
    return int(good[np.argmax(sides)])


def _lopsided(n: int, k: int) -> NDArray[np.float64]:
    """Return a weight for each of some atoms, so that no two sides are equal."""
    steps = np.arange(1, n + 1, dtype=np.float64) * (k * math.sqrt(2.0))
    return 1.0 + np.mod(steps, 1.0)


def turned_closest(pose: Pose, old: PeriodicBlock) -> Pose:
    """Turn a rod about its axis as far as its bonds and connection points ask for.

    Poses are found in steps of some degrees. A sheet has no such freedom.
    """
    block = pose.block
    if block.periodicity != 1:
        return pose
    points = block.connection_points
    ours = np.vstack(
        [
            outward(block)[pose.points],
            (points - points.mean(axis=0))[pose.points],
        ]
    )
    theirs = np.vstack([outward(old), old.connection_points - pose.center])
    weights = np.repeat([1.0, ACROSS], len(points))
    frame = axis_frame(old.lattice[0])
    # The parts across the axis.
    ours = (ours @ pose.turn @ frame.T)[:, 1:]
    theirs = (theirs @ frame.T)[:, 1:]
    cosine = weights @ np.sum(ours * theirs, axis=1)
    sine = weights @ (ours[:, 0] * theirs[:, 1] - ours[:, 1] * theirs[:, 0])
    angle = np.degrees(np.arctan2(sine, cosine))
    turn = pose.turn @ _about(old.lattice[0], np.array([angle]))[0]
    gain = 2 * (np.hypot(sine, cosine) - cosine)
    return replace(pose, turn=turn, misfit=pose.misfit - float(gain))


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


def _about(
    axis: NDArray[np.float64], angles: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the rotations by some angles (degrees) about an axis."""
    frame = axis_frame(axis)
    angles = np.radians(angles)
    cosine, sine = np.cos(angles), np.sin(angles)
    turns = np.zeros((len(angles), 3, 3))
    turns[:, 0, 0] = 1.0
    turns[:, 1, 1] = turns[:, 2, 2] = cosine
    turns[:, 1, 2], turns[:, 2, 1] = sine, -sine
    rotations: NDArray[np.float64] = frame.T @ turns @ frame
    return rotations
