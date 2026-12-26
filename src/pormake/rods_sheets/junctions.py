"""Measure how well the bonds between blocks and linkers fit."""

import itertools
from collections.abc import Iterable
from typing import NamedTuple, NoReturn

import numpy as np
from ase.data import chemical_symbols
from numpy.typing import NDArray

from .block_net import MAX_BEND, MAX_GAP, Junction, PeriodicBuildError
from .layouts import Solution
from .parallel_task import Edge, ParallelTask
from .periodic_joints import Linker
from .placed_blocks import Located, find_ends, layers_of
from .sites import Sites


class _Fit(NamedTuple):
    """How well each point of a linker fits.

    Attributes
    ----------
    lengths : numpy.ndarray of shape (n,)
        The bonds (angstrom).
    elements : list of (str, str)
        What they join, the atom of the block at the node first.
    gaps, bends : numpy.ndarray of shape (n,)
        See :class:`~pormake.rods_sheets.block_net.Junction`.
    twists : list of float
        The same, NaN where there is none.
    """

    lengths: NDArray[np.float64]
    elements: list[tuple[str, str]]
    gaps: NDArray[np.float64]
    bends: NDArray[np.float64]
    twists: list[float]


def measure(
    task: ParallelTask, solution: Solution, located: Located | None = None
) -> list[Junction]:
    """Return a junction for each side of every new bond.

    With the placed blocks, those at open ends are left out.
    """
    junctions: list[Junction] = []
    for edge in task.edges:
        linker = task.linkers[edge.slot]
        measured: list[_Fit] = []
        for link, targets, matrix, shift in solution.links[edge.slot]:
            own = linker.reaching(link.order, targets).moved(matrix, shift)
            facing = linker.sites.ordered(link.order).moved(matrix, shift)
            gaps = targets.points - own.points
            directions = own.directions
            if task.linker_bbs[edge.slot] is None:
                # Each block faces the other one.
                facing = targets.ordered([1, 0])
                gaps = targets.points - facing.points
                gaps = gaps - (own.points - own.points[::-1])
                directions = facing.directions
            gaps = np.linalg.norm(gaps, axis=1)
            apart = facing.anchor_points - targets.anchor_points
            lengths = np.linalg.norm(apart, axis=1)
            elements = [
                (chemical_symbols[one.number], chemical_symbols[other.number])
                for one, other in zip(targets.arms, facing.arms, strict=True)
            ]
            misses = np.linalg.norm(directions + targets.directions, axis=1)
            bends = np.degrees(2 * np.arcsin(np.clip(misses / 2, 0, 1)))
            measured.append(
                _Fit(
                    lengths,
                    elements,
                    gaps,
                    bends,
                    _twist_angles(linker, own, targets),
                )
            )
        for step, n in itertools.product(
            range(len(task.steps)), range(len(measured))
        ):
            junctions += _junctions(
                task, edge, n, step, solution, located, measured[n]
            )
    return junctions


def _junctions(
    task: ParallelTask,
    edge: Edge,
    n: int,
    step: int,
    solution: Solution,
    located: Located | None,
    measured: _Fit,
) -> list[Junction]:
    """Return the junctions of one linker, given how well they fit."""
    link, targets, _, _ = solution.links[edge.slot][n]
    q = task.linkers[edge.slot].size
    is_bond = np.ones(2 * q, dtype=bool)
    if located is not None:
        ends = find_ends(task, edge, n, step, solution, located)
        is_bond = (ends.own >= 0) & (ends.others >= 0)
        # Caps may be there instead of the blocks that were arranged.
        lengths = np.linalg.norm(ends.own_places - ends.places, axis=1)
        measured = measured._replace(lengths=lengths, elements=ends.elements)
    points = link.first + link.second
    junctions = []
    for k in np.flatnonzero(is_bond).tolist():
        node, layer = edge.nodes[k // q], 0
        block = (task.blocks if located is None else located.nodes)[node]
        atom = int(block.connection_point_indices[points[k]])
        if located is not None:
            place = targets.points[k] + task.steps[step] @ task.lattice
            place = place - (k // q) * edge.image @ solution.cell
            [layer] = layers_of(task, block, [atom], [place]).tolist()
        junctions.append(
            Junction(
                edge=task.slots[edge.slot, step],
                node=task.slots[node, layer],
                connection_point=atom,
                elements=measured.elements[k],
                length=float(measured.lengths[k]),
                gap=float(measured.gaps[k]),
                bend=float(measured.bends[k]),
                twist=float(measured.twists[k]),
            )
        )
    return junctions


def is_joined(junctions: Iterable[Junction]) -> bool:
    """Return whether all joints fit well enough to be bonds."""
    return all(j.gap <= MAX_GAP and j.bend <= MAX_BEND for j in junctions)


def largest_bend(task: ParallelTask, solution: Solution) -> float:
    """Return the angle in degrees by which the worst joint is bent."""
    return max((j.bend for j in measure(task, solution)), default=0.0)


def refuse(task: ParallelTask, solution: Solution) -> NoReturn:
    """Report the joint that is farthest from being a bond."""
    worst = max(
        measure(task, solution),
        key=lambda j: max(j.gap / MAX_GAP, j.bend / MAX_BEND),
    )
    linker = task.linker_bbs[worst.edge]
    raise PeriodicBuildError(
        f"the blocks do not fit together on {task.topology.name}: at "
        f"best, connection point {worst.connection_point} of "
        f"{task.blocks[worst.node].name} (node slot {worst.node}) is "
        f"{worst.gap:.2f} angstrom away from its partner and bent by "
        f"{worst.bend:.0f} degrees on edge slot {worst.edge} "
        f"({'no linker' if linker is None else linker.name}); the "
        f"limits are {MAX_GAP} angstrom and {MAX_BEND:.0f} degrees"
    )


def _twist_angles(linker: Linker, own: Sites, targets: Sites) -> list[float]:
    """Return the angle in degrees between the planes at each joint."""
    facing = own.normals
    if linker.is_straight and not linker.has_planes:
        facing = targets.normals[::-1]
    angles = []
    for normal, other, axis in zip(
        targets.normals, facing, own.directions, strict=True
    ):
        # Compare the planes along the joint: drop what lies along its axis.
        one = normal - (normal @ axis) * axis
        two = other - (other @ axis) * axis
        norms = np.linalg.norm(one) * np.linalg.norm(two)
        angles.append(
            np.degrees(np.arccos(np.clip(abs(one @ two) / norms, 0.0, 1.0)))
            if norms > 0.1
            else np.nan
        )
    return angles
