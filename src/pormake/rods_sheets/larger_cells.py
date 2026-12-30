"""Arrange parallel rods or sheets on several cells of the net if one does not do.

A cell of ``sql`` holds one rod, so all rods are the same one, moved. In many crystals
neighbors are turned in another way: turned over, or turned about the axis by another angle,
so that the arms of both meet at the same height. This needs a cell with two rods.

Whether a larger cell helps is not known before it was tried. It is tried if nothing fits
in the cell of the net, if atoms overlap there, or if a bond is bent so much that it is one of
the doubts. All cells of twice the size come first, then the one that is doubled in every
direction in which the net repeats. Cells that an operation of the net maps onto each other
give the same crystals, so only one of them is tried.
"""

import logging
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..assembly.contacts import CLASH_FRACTION
from ..assembly.edge_ends import Image
from ..assembly.net_symmetry import symmetry_of
from ..blocks.periodic_block import Block
from ..nets.repeats import fold_by
from ..nets.topology import Topology
from ..platform.log import logger, only_messages_from
from .arrangements import (
    arrange_in_cell,
    find_arrangements,
    suits,
    try_more_turns,
)
from .block_net import PeriodicBuildError
from .copies import distinct
from .junctions import largest_bend
from .layouts import PARTNER_GAP, Solution
from .making_room import SAME_CONTACT, find_contact
from .overlays import SAME_MISFIT
from .parallel_task import ParallelTask, make_task, slot_labels
from .small_cell import fold_task, unfold

# A larger cell is worth its atoms if this much of the misfit is left at most.
WORTH = 0.5


@dataclass(frozen=True)
class Arranged:
    """All arrangements in one choice of the cell.

    Attributes
    ----------
    task : ParallelTask
        The net and its blocks.
    free, overlapping : list of Solution
        Those without and with overlapping atoms, each from the best to the worst.
    cells : tuple of int
        How many cells of the net that was given there are.
    """

    task: ParallelTask
    free: list[Solution]
    overlapping: list[Solution]
    cells: Image = (1, 1, 1)

    @property
    def suits(self) -> bool:
        """bool: Whether the best one has room and no bond that is bent too much."""
        return bool(self.free) and suits(self.task, self.free[0])

    @cached_property
    def misfit(self) -> float:
        """float: That of the best one with room, for each cell of the net."""
        if not self.free:
            return math.inf
        return self.free[0].misfit / math.prod(self.cells)

    def keeps_more_bonds(self, other: "Arranged") -> bool:
        """Compare bonds per cell for equally good fits with the same room."""
        if bool(self.free) != bool(other.free):
            return False
        own = (self.free or self.overlapping)[0]
        theirs = (other.free or other.overlapping)[0]
        n, m = math.prod(self.cells), math.prod(other.cells)
        return (
            own.rms_misfit <= theirs.rms_misfit + PARTNER_GAP
            and own.changes(self.task) * m < theirs.changes(other.task) * n
            and (
                bool(self.free)
                or find_contact(self.task, own) + SAME_CONTACT
                >= find_contact(other.task, theirs)
            )
        )

    def only_better_than(self, misfit: float) -> "Arranged":
        """Return this without what is not worth the size of the cell."""
        limit = (WORTH * misfit - SAME_MISFIT) * math.prod(self.cells)
        free = [solution for solution in self.free if solution.misfit <= limit]
        return replace(self, free=free, overlapping=[])

    def with_more_turns(self) -> "Arranged":
        """Give the original cell one more try if larger cells did not help."""
        best = (self.free or self.overlapping)[0]
        try:
            other = try_more_turns(self.task, best)
            if other is None:
                return self
            if find_contact(self.task, other) >= CLASH_FRACTION:
                free = distinct(self.task, [other, *self.free])
                return replace(self, free=free)
            tight = distinct(self.task, [other, *self.overlapping])
            return replace(self, overlapping=tight)
        except PeriodicBuildError:
            # Keep the best already found if time runs out.
            return self


def arrange(
    topology: Topology,
    bbs: Sequence[Block | None],
    mirror: bool | None,
    *,
    every: bool,
    seconds: float | None,
    max_atoms: int,
) -> list[Arranged]:
    """Find arrangements in the cell of a net, and in larger ones if that is better.

    Parameters
    ----------
    topology, bbs, mirror, seconds
        See :func:`~pormake.rods_sheets.parallel_task.make_task`.
    every : bool
        Whether all arrangements are wanted, not only the best one.
    max_atoms : int
        No cell is tried that would have more atoms.

    Returns
    -------
    list of Arranged
        The best comes first: one for the cell of the net, and one more for a larger
        cell if some arrangements are clearly better there.

    Raises
    ------
    PeriodicBuildError
        If the blocks do not fit together in any arrangement.
    """
    task = make_task(topology, bbs, mirror, seconds)
    found: Arranged | None = None
    refusal: PeriodicBuildError | None = None
    try:
        found = Arranged(task, *find_arrangements(task, every))
    except PeriodicBuildError as error:
        task.check_time()
        refusal = error
    if found is not None and found.suits:
        return [found]
    n_atoms = _count_atoms(topology, bbs)
    larger = _best_larger(task, bbs, mirror, max_atoms // max(n_atoms, 1))
    if found is None:
        if larger is None:
            task.check_time()
            assert refusal is not None
            raise refusal
        return [larger]
    if larger is not None:
        if larger.keeps_more_bonds(found):
            return [larger, found]
        larger = larger.only_better_than(found.misfit)
    if larger is None or not larger.free:
        return [found.with_more_turns()]
    if found.free:
        bends = [
            largest_bend(each.task, each.free[0]) for each in (found, larger)
        ]
        logger.info(
            "%s is built on %dx%dx%d cells, because its blocks fit together better "
            "there: the largest bend falls from %.0f to %.0f degrees. Pass "
            "max_enlarged_atoms=0 to keep one cell.",
            topology.name,
            *larger.cells,
            *bends,
        )
    return [larger, found]


def _best_larger(
    task: ParallelTask,
    bbs: Sequence[Block | None],
    mirror: bool | None,
    max_cells: int,
) -> Arranged | None:
    """Return what fits best on several cells of the net, or None if nothing does.

    If the time is over, it is the best until then.
    """
    best: Arranged | None = None
    if max_cells < 2:
        return None
    # The largest cell has everything that there is in the others, but takes the most time.
    for step in (_twice_as_large, _doubled_everywhere):
        for cells, shift in step(task.topology, bbs, task.net_axes):
            if math.prod(cells) > max_cells:
                continue
            with only_messages_from(logging.WARNING):
                larger = make_task(
                    task.topology * cells, [*bbs] * math.prod(cells), mirror
                )
            larger = replace(
                larger, check_time=task.check_time, shared=task.shared
            )
            try:
                free, overlapping = _arrange_by(larger, shift)
            except PeriodicBuildError:
                if _is_over(task):
                    return best
                continue
            found = Arranged(larger, free, overlapping, cells)
            if (
                best is None
                or found.keeps_more_bonds(best)
                or found.misfit < WORTH * best.misfit - SAME_MISFIT
            ):
                best = found
        if best is not None and best.suits:
            break
    return best


def _is_over(task: ParallelTask) -> bool:
    """Return whether there is no time left."""
    try:
        task.check_time()
    except PeriodicBuildError:
        return True
    return False


def _arrange_by(
    task: ParallelTask, shift: NDArray[np.float64] | None
) -> tuple[list[Solution], list[Solution]]:
    """Return the arrangements that repeat after a shift, or all in the cell."""
    if shift is None:
        return arrange_in_cell(task)
    folding = fold_by(task.repetition, task.net_axes, shift)
    free, overlapping = arrange_in_cell(fold_task(task, folding))
    return (
        [unfold(task, folding, solution) for solution in free],
        [unfold(task, folding, solution) for solution in overlapping],
    )


def _doubled_everywhere(
    _topology: Topology, _bbs: Sequence[Block | None], net_axes: list[int]
) -> Iterator[tuple[Image, None]]:
    """Yield twice the period in every direction, if there are two."""
    if len(net_axes) == 2:
        yield _repeats(np.isin(range(3), net_axes)), None


def _twice_as_large(
    topology: Topology, bbs: Sequence[Block | None], net_axes: list[int]
) -> Iterator[tuple[Image, NDArray[np.float64] | None]]:
    """Yield every cell of twice the size that is not the image of an earlier one.

    There are three in a plane. In two of them, one vector of the net is twice as long.
    In the third one, neighbors along both vectors differ, like the squares of a
    chessboard.

    Yields
    ------
    cells : tuple of int
        Repeats of the net.
    shift : numpy.ndarray of shape (3,) or None
        For the chessboard, the fractional coordinates by which one half of the
        repeated net follows from the other one.
    """
    labels = np.array(slot_labels(topology, bbs))
    symmetry = symmetry_of(topology)
    keeps = (labels[symmetry.images] == labels).all(axis=1)
    kept = np.unique(np.flatnonzero(keeps) // symmetry.group.n_t)
    rotations = symmetry.group.operations.rotations[kept]
    seen: set[tuple[int, ...]] = set()
    for steps in np.ndindex(*[2 if k in net_axes else 1 for k in range(3)]):
        # Along these vectors of the net, a neighbor differs. A step is a period if the
        # sum of its components along them is even.
        differ = np.array(steps)
        if not any(steps) or steps in seen:
            continue
        images = np.rint(differ @ np.linalg.inv(rotations)).astype(int) % 2
        seen |= {tuple(image) for image in images.tolist()}
        yield _repeats(differ), None if sum(steps) == 1 else differ / 2


def _repeats(chosen: ArrayLike) -> Image:
    """Return repeats that double the chosen ones of three cell vectors."""
    a, b, c = np.where(chosen, 2, 1).tolist()
    return a, b, c


def _count_atoms(topology: Topology, bbs: Sequence[Block | None]) -> int:
    """Return about how many atoms one cell of the net gets.

    How many linkers there are follows from the connection points of the rods or sheets.
    """
    blocks = [bbs[i] for i in topology.node_indices.tolist()]
    linkers = [bbs[e] for e in topology.edge_indices.tolist()]
    n_points = sum(bb.n_connection_points for bb in blocks if bb is not None)
    per_point = max(
        (
            np.count_nonzero(bb.atoms.numbers) / bb.n_connection_points
            for bb in linkers
            if bb is not None
        ),
        default=0.0,
    )
    return round(
        n_points * per_point
        + sum(
            np.count_nonzero(bb.atoms.numbers)
            for bb in blocks
            if bb is not None
        )
    )
