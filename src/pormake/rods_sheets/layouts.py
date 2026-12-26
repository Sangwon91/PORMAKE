"""Lay blocks and linkers in a unit cell, and say how well they meet there."""

from dataclasses import dataclass

import numpy as np

from ..blocks.periodic_block import rotation
from .periodic_joints import (
    TWIST_WEIGHT,
    joined,
    joint_misfit,
    twist_mismatches,
)

# Two arrangements fit equally well, and one has no gaps and bends, within this
# (square angstrom).
SCORE_TOLERANCE = 1e-4


@dataclass(frozen=True)
class Layout:
    """Blocks and linkers placed in a unit cell.

    ``matrices`` and ``positions`` place the block of every node, and
    ``links`` holds the linkers of every edge slot as ``(link, targets,
    matrix, shift)``. ``score`` is the misfit of all joints including a small
    contribution of their twists (square angstrom).
    """

    cell: np.ndarray
    matrices: dict
    positions: dict
    links: dict
    score: float


@dataclass(frozen=True)
class Start(Layout):
    """The start of a refinement, which needs to know the poses."""

    poses: dict


@dataclass(frozen=True)
class Solution(Layout):
    """A refined arrangement with its misfit without the twists."""

    misfit: float


def lay(task, poses, angles, positions, cell, links):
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
    dict
        Fields of a :class:`Layout` except for the score.
    """
    turns = dict(zip(task.nodes, map(rotation, angles), strict=True))
    positions = dict(zip(task.nodes, positions, strict=True))
    poses = {i: task.poses[i][poses[i]] for i in task.nodes}
    placed = {
        i: pose.sites.moved(turns[i], positions[i]) for i, pose in poses.items()
    }
    laid = {}
    for edge in task.edges:
        i, j = edge.nodes
        linker = task.linkers[edge.slot]
        far = placed[j].moved(np.eye(3), edge.image @ cell)
        laid[edge.slot] = []
        for link in links[edge.slot]:
            targets = joined(link, placed[i], far, task.lattice)
            laid[edge.slot].append(
                (link, targets, *linker.placed(link, targets))
            )
    return {
        "cell": cell,
        "matrices": {i: p.matrix @ turns[i] for i, p in poses.items()},
        "positions": positions,
        "links": laid,
    }


def make_solution(task, **layout):
    """Return a layout with its misfit."""
    misfit, twist = 0.0, 0.0
    for slot, laid in layout["links"].items():
        linker = task.linkers[slot]
        for link, targets, matrix, shift in laid:
            own = linker.sites.ordered(link.order).moved(matrix, shift)
            misfit += float(joint_misfit(own, targets))
            twist += float(np.sum(twist_mismatches(linker, own, targets)))
    return Solution(
        **layout, score=misfit + TWIST_WEIGHT * twist, misfit=misfit
    )


def make_cell(task, free):
    """Return the unit cell with the given free vectors."""
    cell = np.zeros((3, 3))
    cell[task.net_axes] = free
    cell[task.block_axes] = task.lattice
    return cell
