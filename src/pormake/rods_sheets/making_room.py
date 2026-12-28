"""Turn linkers where atoms would overlap otherwise.

Straight linkers turn about their axes, which costs nothing. Turning a bent one bends
its joints, so this is done only where nothing else helps.
"""

from collections.abc import Callable, Collection, Sequence

import numpy as np

from ..assembly.contacts import CLASH_FRACTION, has_room
from ..assembly.twist import CLASH_WEIGHT, STRETCH_WEIGHT
from .fusing import Crowd, closest, contacts, fuse
from .junctions import is_joined, largest_bend
from .layouts import (
    SCORE_TOLERANCE,
    LaidLink,
    Placement,
    Solution,
    make_solution,
)
from .overlays import SAME_MISFIT
from .parallel_task import ParallelTask, grow
from .periodic_joints import NO_LINKER, ranked
from .placed_blocks import locate

# Where atoms would overlap, straight linkers are turned out of the common
# plane in steps of this (degrees).
TURN_STEP = 15
# Every degree by which a bent linker is turned bends its joints further. The
# best angle is searched for in steps of this, and then to a degree.
BENT_TURN_STEP = 5
# Closest contacts are equal within this (relative to the van der Waals radii).
SAME_CONTACT = 0.01
# Arrangements whose closest contacts are equal are crowded alike within this. It is
# what one more contact at 90 % of the van der Waals radii adds.
SAME_CROWDING = 0.01
# Degrees. Much less than one step in the search for a turn.
SAME_BEND = 1e-4


def without_overlap(task: ParallelTask, solution: Solution) -> Solution:
    """Turn straight linkers about their axes where atoms overlap.

    All turn by the same angle, so that rotations and inversions of the
    crystal survive. It is the smallest that makes enough room, because
    planar groups prefer to be coplanar, or else the one that makes most.
    """
    turning = [
        slot for slot in _turnable(task) if task.linkers[slot].is_straight
    ]
    crowd = Crowd(task, solution)
    best, most_room = solution, crowd.closest(solution)
    if not turning or most_room >= CLASH_FRACTION:
        return best
    for step in range(TURN_STEP, 90 + TURN_STEP, TURN_STEP):
        roomy = []
        for angle in (step, -step):
            turned = _turned(task, solution, turning, angle)
            # The ends of a linker are not exactly in line, so a turn may
            # bend its bonds.
            if not is_joined(task, turned):
                continue
            room = crowd.closest(turned)
            if room >= CLASH_FRACTION:
                roomy.append(turned)
            elif room > most_room + 1e-6:
                best, most_room = turned, room
        if roomy:
            return ranked_by_room(
                task, roomy, (lambda option: option.score, SAME_MISFIT)
            )[0]
    return best


def make_room(
    task: ParallelTask, tight: Sequence[tuple[Solution, Solution]], vital: bool
) -> tuple[list[Solution], list[Solution]]:
    """Bend the joints of arrangements that overlap otherwise.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    tight : list of tuple of Solution
        Every arrangement before and after turning its straight linkers.
    vital : bool
        Whether all arrangements overlap. Bent joints must then be a gain
        over the best of them, which may overlap by next to nothing.

    Returns
    -------
    bent, overlapping : list of Solution
        Those that are free of overlap now, and the others as they were.
    """
    overlapping = ranked_by_room(
        task,
        [turned for _, turned in tight],
        (lambda turned: _strain(task, turned), SCORE_TOLERANCE),
        (lambda turned: turned.score, SCORE_TOLERANCE),
    )
    limit = _strain(task, overlapping[0]) if vital else np.inf
    bent = []
    for solution, turned in tight:
        found = _bent_to_fit(task, solution)
        if found is not None and _strain(task, found) < limit - SCORE_TOLERANCE:
            bent.append(found)
            overlapping = [s for s in overlapping if s is not turned]
    return bent, overlapping


def better_turn(
    task: ParallelTask, best: Solution, alternatives: Sequence[Solution]
) -> Solution | None:
    """Keep a second try only if the worst bend, room and strain all improve."""
    bend = largest_bend(task, best)
    room = find_contact(task, best)
    strain = _strain(task, best)
    better = []
    for solution in alternatives:
        if not is_joined(task, solution):
            continue
        turned = without_overlap(task, solution)
        if (
            largest_bend(task, turned) < bend - SAME_BEND
            and find_contact(task, turned) > room + SAME_CONTACT
            and _strain(task, turned) < strain - SCORE_TOLERANCE
        ):
            better.append(turned)
    if not better:
        return None
    return ranked_by_room(
        task, better, (lambda s: _strain(task, s), SCORE_TOLERANCE)
    )[0]


def find_contact(task: ParallelTask, solution: Solution) -> float:
    """Return the closest contact, see :func:`closest`."""
    task.check_time()
    return closest(task, fuse(task, solution, locate(task, solution)))


def _crowding(task: ParallelTask, solution: Solution) -> float:
    """Return how many atoms are close to each other, and how close.

    The closest contact is often one between a linker and the block that it is bonded
    to, which all arrangements have. This counts the others, too.
    """
    merged = fuse(task, solution, locate(task, solution))
    if not has_room(len(merged.atoms), merged.atoms.cell.array):
        return np.inf
    # Every pair is listed in both directions.
    return 0.5 * float(np.sum((1.0 - contacts(task, merged, 1.0)) ** 2))


def ranked_by_room(
    task: ParallelTask,
    solutions: Sequence[Solution],
    *criteria: tuple[Callable[[Solution], float], float],
) -> list[Solution]:
    """Sort arrangements as :func:`ranked` does, equal ones by their room.

    Rods with phosphonates show what this is good for: all of one hand, or both
    in turn as in the crystals of STA-12, fit equally well and have the same closest
    contact, but the second has fewer others. Any of them would do if that is equal,
    too, but not a different one each time, so the densest comes first.
    """
    return ranked(
        solutions,
        *criteria,
        (lambda solution: -find_contact(task, solution), SAME_CONTACT),
        (lambda solution: _crowding(task, solution), SAME_CROWDING),
        (lambda solution: abs(np.linalg.det(solution.cell)), 1e-2),
    )


def _bent_to_fit(task: ParallelTask, solution: Solution) -> Solution | None:
    """Turn all linkers, bent ones too, until no atoms overlap.

    A turn about the line between the ends of a bent linker bends its
    joints, so the one with the smallest misfit is chosen.

    Returns
    -------
    Solution or None
        None if no turn makes enough room before the joints break. Then
        nothing is gained by bending them.
    """
    if all(task.linkers[slot].is_straight for slot in _turnable(task)):
        return None
    for angles in (
        range(-180, 180, BENT_TURN_STEP),
        range(1 - BENT_TURN_STEP, BENT_TURN_STEP),
    ):
        turned = [
            _turned(task, solution, _turnable(task), angle) for angle in angles
        ]
        roomy: list[Solution] = []
        crowd = Crowd(task, solution)
        for option in ranked(turned, (lambda s: s.misfit, SAME_MISFIT)):
            if roomy and option.misfit > roomy[0].misfit + SAME_MISFIT:
                break
            if (
                is_joined(task, option)
                and crowd.closest(option) >= CLASH_FRACTION
            ):
                roomy.append(option)
        if not roomy:
            return None
        solution = ranked_by_room(
            task, roomy, (lambda option: option.misfit, SAME_MISFIT)
        )[0]
    return solution


def _strain(task: ParallelTask, solution: Solution) -> float:
    """Return the misfit and overlap on the scale of the finite builder."""
    return STRETCH_WEIGHT * solution.misfit + CLASH_WEIGHT * _overlap(
        task, solution
    )


def _overlap(task: ParallelTask, solution: Solution) -> float:
    """Return how much atoms overlap, 0 if the closest have room."""
    merged = fuse(task, solution, locate(task, solution))
    if not has_room(len(merged.atoms), merged.atoms.cell.array):
        return np.inf
    depths = 1.0 - contacts(task, merged, CLASH_FRACTION) / CLASH_FRACTION
    # Every pair is listed in both directions.
    return 0.5 * float(np.sum(depths**2))


def _turnable(task: ParallelTask) -> list[int]:
    """Return the edge slots of linkers with one point at each end.

    Others cannot turn about a line through their connection points.
    """
    return [
        slot
        for slot, linker in task.linkers.items()
        if linker.sites is not NO_LINKER and linker.size == 1
    ]


def _turned(
    task: ParallelTask, solution: Solution, slots: Collection[int], angle: float
) -> Solution:
    """Return a solution with the linkers of some edges turned.

    Around every node, all turn in the same sense if the net can be
    divided into two kinds of nodes that are neighbors of each other only.
    The angle is in degrees.
    """
    kinds: dict[int, int] = {}
    for node, edges in grow(task):
        others = [i for edge in edges for i in edge.nodes if i != node]
        kinds[node] = 1 - kinds[others[0]] if others else 0

    links = dict(solution.links)
    for edge in task.edges:
        if edge.slot not in slots:
            continue
        linker = task.linkers[edge.slot]
        i, j = edge.nodes
        signed = np.radians(-angle if kinds[i] > kinds[j] else angle)
        links[edge.slot] = [
            LaidLink(
                link,
                targets,
                *linker.turned(link.order, targets, matrix, shift, signed),
            )
            for link, targets, matrix, shift in links[edge.slot]
        ]
    return make_solution(
        task,
        Placement(solution.cell, solution.matrices, solution.positions, links),
    )
