"""Lay blocks and linkers in a unit cell, and say how well they meet there."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..blocks.periodic_block import rotation
from .parallel_task import ParallelTask
from .periodic_joints import (
    TWIST_WEIGHT,
    Link,
    joined,
    joint_misfit,
    twist_mismatches,
)
from .sites import Sites

# Two arrangements fit equally well, and one has no gaps and bends, within this
# (square angstrom).
SCORE_TOLERANCE = 1e-4


class LaidLink(NamedTuple):
    """A linker at its place between two blocks.

    Attributes
    ----------
    link : Link
        Which connection points it joins.
    targets : Sites
        Those of the blocks.
    matrix : numpy.ndarray of shape (3, 3)
        Rotation of the linker, for row vectors.
    shift : numpy.ndarray of shape (3,)
        Translation applied afterwards.
    """

    link: Link
    targets: Sites
    matrix: NDArray[np.float64]
    shift: NDArray[np.float64]


@dataclass(frozen=True)
class Placement:
    """Blocks and linkers placed in a unit cell.

    ``matrices`` and ``positions`` place the block of every node, and
    ``links`` holds the linkers of every edge slot.
    """

    cell: NDArray[np.float64]
    matrices: dict[int, NDArray[np.float64]]
    positions: dict[int, NDArray[np.float64]]
    links: dict[int, list[LaidLink]]


@dataclass(frozen=True)
class Layout(Placement):
    """Placed blocks and linkers with a number that says how well they meet.

    ``score`` is the misfit of all joints including a small contribution of
    their twists, and of ends that were made for other partners (square angstrom).
    """

    score: float


@dataclass(frozen=True)
class Start(Layout):
    """The start of a refinement, which needs to know the poses."""

    poses: dict[int, int]


@dataclass(frozen=True)
class Solution(Layout):
    """A refined arrangement with the misfit of its gaps and bends alone."""

    misfit: float


def lay(
    task: ParallelTask,
    poses: Mapping[int, int],
    angles: NDArray[np.float64],
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    links: Mapping[int, Iterable[Link]],
) -> Placement:
    """Place all blocks, and linkers between them.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    poses : dict
        Index of the pose of every node.
    angles, positions : sequence
        Further turn (radians, for rods) and position of every node.
    cell : numpy.ndarray of shape (3, 3)
        The unit cell.
    links : dict
        The links of every edge slot.

    Returns
    -------
    Placement
    """
    turns = dict(zip(task.nodes, map(rotation, angles), strict=True))
    places = dict(zip(task.nodes, positions, strict=True))
    chosen = {i: task.poses[i][poses[i]] for i in task.nodes}
    placed = {
        i: pose.sites.moved(turns[i], places[i]) for i, pose in chosen.items()
    }
    laid: dict[int, list[LaidLink]] = {}
    for edge in task.edges:
        i, j = edge.nodes
        linker = task.linkers[edge.slot]
        far = placed[j].moved(np.eye(3), edge.image @ cell)
        laid[edge.slot] = []
        for link in links[edge.slot]:
            targets = joined(link, placed[i], far, task.lattice)
            laid[edge.slot].append(
                LaidLink(link, targets, *linker.placed(link, targets))
            )
    matrices = {i: pose.matrix @ turns[i] for i, pose in chosen.items()}
    return Placement(cell, matrices, places, laid)


def make_solution(task: ParallelTask, placed: Placement) -> Solution:
    """Return placed blocks and linkers with their misfit."""
    misfit, twist, strangeness = 0.0, 0.0, 0.0
    for slot, laid in placed.links.items():
        linker = task.linkers[slot]
        for link, targets, matrix, shift in laid:
            own = linker.reaching(link.order, targets).moved(matrix, shift)
            misfit += float(joint_misfit(own, targets))
            twist += float(np.sum(twist_mismatches(linker, own, targets)))
            strangeness += linker.strangeness(link.order, targets)
    return Solution(
        placed.cell,
        placed.matrices,
        placed.positions,
        placed.links,
        score=misfit + TWIST_WEIGHT * twist + strangeness,
        misfit=misfit,
    )


def make_cell(
    task: ParallelTask, free: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the unit cell with the given free vectors."""
    cell = np.zeros((3, 3))
    cell[task.net_axes] = free
    cell[task.block_axes] = task.lattice
    return cell
