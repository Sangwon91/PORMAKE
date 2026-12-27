"""Find where new blocks settle in a crystal, from more than one start.

The search for the least strain only goes down to the nearest valley. For new blocks that
fit, that is the right one, because they are turned like the old ones at first. Two things
can go wrong:

Ridges
    A crystal is symmetric, and so are the first places of its new blocks. If this is a
    ridge between two valleys, nothing but rounding errors leads down from it, to a side
    that depends on the computer. So the search is made again after a push that is too small
    to matter elsewhere. Where it ends at another place, there is a ridge, and the push
    decides.

Other valleys
    Linkers that do not fit as the old ones lay may fit if they are turned about the line
    between their ends. This is tried from a few starts if much strain is left. The crystal
    has told how its linkers lie, so they are only turned if the others cannot be joined to
    them otherwise, or if a lot is gained.

Pushes and turns look random, but they are the same on every computer.
"""

import math
import random
from collections.abc import Callable, Iterator

import numpy as np

from ..assembly.moving_vectors import Arrangement
from ..assembly.rigid_blocks import RigidBlocks
from ..assembly.twist import unit
from .block_net import Solution, relax

# How far new blocks are pushed (angstrom and radians) to see whether they are on a ridge,
# and how far together with a turn.
SMALL_PUSH = 1e-3
PUSH = 0.05

# If no block is farther away than this (angstrom and radians) after a small push, there is
# no ridge.
SAME_PLACE = 0.02

# Two starts have led to the same valley if their strains differ by less than this fraction,
# or if both have less than the second value, which is no strain at all.
SAME_VALLEY = 1e-3
NO_STRAIN = 1e-6

# By how much the root of the strain of an average joint has to fall for another turn of
# linkers that can be joined as the old ones lay. Of 184 exchanges between measured crystals
# with the same nodes and net, 12 have less strain with another turn, by 0.1 or more. The
# volume is farther from the measured one in 4 of them and closer in 2. With 0.4 or more, it
# is not farther in any.
WORTH_A_TURN = 0.5

# Turns of the new linkers about the line between their ends, as steps in degrees and
# whether each linker is turned by a number of steps of its own. Without one of them, some
# exchanges cannot be built or keep more strain.
TURNS = ((90, True), (120, False), (180, False))


def settle_new_blocks(
    model: RigidBlocks,
    first: Arrangement,
    new: list[int],
    finished: Callable[[Arrangement, float], Solution],
) -> Solution:
    """Find the arrangement of least strain that new blocks of a crystal lead to.

    Parameters
    ----------
    model : RigidBlocks
        The blocks of the crystal.
    first : Arrangement
        Where they are at first, the new ones turned like the old ones.
    new : list of int
        The new blocks.
    finished : callable
        Makes a solution of an arrangement and its strain.

    Returns
    -------
    Solution
        The one next to the first arrangement, unless another one is clearly better or
        that one cannot be joined.
    """
    near = relax(model, first, [])
    pushed = _moved(model, first, new, SMALL_PUSH)
    beside = relax(model, pushed, [])
    if not _is_same(near[0], beside[0]):
        near = beside
    solution = finished(*near)
    limit = math.inf
    if solution.is_joined:
        n_joints = len(model.first)
        goal = math.sqrt(near[1]) - WORTH_A_TURN * math.sqrt(n_joints)
        if goal <= 0:
            return solution
        limit = goal**2
    found: list[tuple[Arrangement, float]] = []
    for start, loose in _other_starts(model, first, pushed, new):
        least = min((strain for _, strain in found), default=limit)
        arrangement, strain = relax(model, start, loose, least)
        if strain <= limit and finished(arrangement, strain).is_joined:
            found.append((arrangement, strain))
    if not found:
        return solution
    arrangement, strain = model.relax(_first_of_least(found)[0])
    return finished(model.lay_hinges(arrangement), strain)


def _other_starts(
    model: RigidBlocks, first: Arrangement, pushed: Arrangement, new: list[int]
) -> Iterator[tuple[Arrangement, list[int]]]:
    """Yield starts for other valleys, and the blocks of which every turn is tried there."""
    yield pushed, new
    if any(model.linkers[k] and not model.hinges[k] for k in new):
        for step, is_own in TURNS:
            yield _moved(model, first, new, PUSH, step, is_own=is_own), []


def _first_of_least[T](found: list[tuple[T, float]]) -> tuple[T, float]:
    """Return what has the least strain, and the first one if several have it.

    Rounding errors would choose among these, for example if they are mirror images.
    """
    least = min(strain for _, strain in found)
    limit = max(least * (1 + SAME_VALLEY), NO_STRAIN)
    return next(one for one in found if one[1] <= limit)


def _is_same(one: Arrangement, other: Arrangement) -> bool:
    """Tell whether all blocks are at the same places and turned alike."""
    return all(
        np.abs(a - b).max() < SAME_PLACE
        for a, b in zip(one, other, strict=True)
    )


def _moved(
    model: RigidBlocks,
    first: Arrangement,
    new: list[int],
    push: float,
    step: int = 0,
    *,
    is_own: bool = False,
) -> Arrangement:
    """Push new blocks, and turn the linkers among them.

    Parameters
    ----------
    model, first, new
        See :func:`settle_new_blocks`.
    push : float
        By how much blocks are shifted along each axis at most (angstrom) and turned about
        it (radians).
    step : int
        By how many degrees linkers are turned about the line between their ends.
    is_own : bool
        Whether each is turned by another multiple of that.
    """
    # Python promises the same sequence for random() everywhere.
    chance = random.Random(0)
    shifts, tilts, turns = np.zeros((3, model.n, 3))
    for k in new:
        shifts[k], tilts[k] = (
            push * np.array([2 * chance.random() - 1 for _ in range(3)])
            for _ in range(2)
        )
        if step and model.linkers[k]:
            start, stop = model.points[k]
            times = int(chance.random() * 360 / step) if is_own else 1
            axis = unit(stop - start) @ first.rotations[k]
            turns[k] = np.radians(step * times) * axis
    still, cell = np.zeros_like(shifts), np.zeros(6)
    turned = model.moved(first, np.hstack([still.ravel(), turns.ravel(), cell]))
    motion = np.hstack([shifts.ravel(), tilts.ravel(), cell])
    return model.moved(turned, motion)
