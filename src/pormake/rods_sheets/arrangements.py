"""Find every arrangement of parallel rods or sheets on a net, the best first."""

from dataclasses import replace

import numpy as np

from ..assembly.contacts import CLASH_FRACTION
from ..nets.repeats import fold
from .block_net import PeriodicBuildError
from .combining import search
from .copies import distinct
from .joint_doubts import LARGE_BEND
from .junctions import is_joined, largest_bend, refuse
from .layouts import PARTNER_GAP, SCORE_TOLERANCE, Solution
from .making_room import (
    SAME_CONTACT,
    better_turn,
    find_contact,
    make_room,
    ranked_by_room,
    without_overlap,
)
from .overlays import SAME_MISFIT
from .parallel_task import ParallelTask
from .periodic_joints import NO_LINKER, ranked
from .refinement import refine
from .shared import Shared
from .small_cell import fold_task, unfold


def find_arrangements(
    task: ParallelTask, every: bool = True
) -> tuple[list[Solution], list[Solution]]:
    """Return the arrangements without and with overlapping atoms.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    every : bool, optional
        Whether to look for arrangements that repeat less often than the
        net does although one that repeats as often has room and suits.

    Returns
    -------
    free, overlapping : list of Solution
        The best comes first.

    Raises
    ------
    PeriodicBuildError
        If the blocks do not fit together in any arrangement.
    """
    folding = fold(task.repetition, task.net_axes)
    if folding is None:
        return arrange_in_cell(task)
    free: list[Solution] = []
    overlapping: list[Solution] = []
    try:
        free, overlapping = (
            [unfold(task, folding, solution) for solution in found]
            for found in arrange_in_cell(fold_task(task, folding))
        )
    except PeriodicBuildError:
        task.check_time()
    is_good = bool(free) and suits(task, free[0])
    if is_good and not every:
        return free, overlapping
    try:
        others = arrange_in_cell(task)
    except PeriodicBuildError:
        task.check_time()
        if not free and not overlapping:
            raise
        others = [], []
    if free and not is_good:
        free = _ordered(task, free + others[0], [])
    else:
        free += others[0]
    return (
        distinct(task, _by_bonds(task, free)),
        distinct(task, _by_bonds(task, overlapping + others[1], tight=True)),
    )


def suits(task: ParallelTask, solution: Solution) -> bool:
    """Return whether no bond is bent so much that it is a doubt."""
    return largest_bend(task, solution) <= LARGE_BEND and not solution.changes(
        task
    )


def _refined(task: ParallelTask) -> list[Solution]:
    """Return different arrangements, before turning linkers to make room."""
    starts = search(task)
    if any(linker.has_offset for linker in task.linkers.values()):
        # What prefers to be coplanar may have no room there.
        starts += search(task, crosswise=True)
    return distinct(
        task,
        ranked(
            refine(task, starts),
            (lambda solution: solution.score, SAME_MISFIT),
        ),
    )


def try_more_turns(task: ParallelTask, best: Solution) -> Solution | None:
    """Try the turns left out of the first search if its best fit is poor."""
    if not any(
        linker.sites is not NO_LINKER
        and (linker.has_offset or linker.has_equal_ends)
        for linker in task.linkers.values()
    ):
        return None
    # The stored joints were made with only one order for equal ends.
    other = replace(
        task,
        linkers={
            slot: replace(linker, more_turns=True)
            for slot, linker in task.linkers.items()
        },
        shared=Shared(),
    )
    return better_turn(other, best, _refined(other))


def arrange_in_cell(
    task: ParallelTask,
) -> tuple[list[Solution], list[Solution]]:
    """Do the work of :func:`find_arrangements` in the cell as it is."""
    solutions = _refined(task)
    if not solutions:
        raise PeriodicBuildError(
            f"the blocks do not fit together on {task.topology.name}: the "
            "unit cell would have zero volume"
        )
    possible = [s for s in solutions if is_joined(task, s)]
    if not possible:
        refuse(task, solutions[0])

    free, tight = [], []
    for solution in possible:
        turned = without_overlap(task, solution)
        if find_contact(task, turned) < CLASH_FRACTION:
            tight.append((solution, turned))
        else:
            free.append(turned)
    bent, overlapping = make_room(task, tight, vital=not free)
    order = _ordered(task, free, bent)
    return _by_bonds(task, order), _by_bonds(task, overlapping, tight=True)


def _by_bonds(
    task: ParallelTask, choices: list[Solution], *, tight: bool = False
) -> list[Solution]:
    """Among arrangements that fit as well, keep more of the original bonds."""
    if not any(s.changes(task) for s in choices):
        return choices
    return ranked(
        choices,
        (lambda s: -find_contact(task, s) if tight else 0.0, SAME_CONTACT),
        (lambda s: s.rms_misfit, PARTNER_GAP),
        (lambda s: s.changes(task), 0),
    )


def _ordered(
    task: ParallelTask, free: list[Solution], bent: list[Solution]
) -> list[Solution]:
    """Rank all arrangements without overlap.

    Those without gaps and bends come first. Among the others, twists
    count as well. Bending joints on purpose has to pay: it often trades
    bends for twists, so such an arrangement comes after all others whose
    joints fit as well or whose score is as good.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    free, bent : list of Solution
        Arrangements that have room as they are, and those whose joints
        were bent to make room.
    """
    order = ranked_by_room(
        task,
        free,
        (lambda solution: solution.misfit > SCORE_TOLERANCE, 0),
        (lambda solution: solution.score, SCORE_TOLERANCE),
    )
    for option in ranked_by_room(
        task,
        bent,
        (lambda solution: solution.misfit, SCORE_TOLERANCE),
        (lambda solution: solution.score, SCORE_TOLERANCE),
    ):
        as_good = [
            other.misfit <= option.misfit + SCORE_TOLERANCE
            or other.score <= option.score + SCORE_TOLERANCE
            for other in order
        ]
        last = max(np.flatnonzero(as_good), default=-1)
        order.insert(last + 1, option)
    return order
