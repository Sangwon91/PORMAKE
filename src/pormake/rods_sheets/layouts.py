"""Lay blocks and linkers in a unit cell, and say how well they meet there."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..assembly.bond_partners import End
from ..blocks.periodic_block import rotation
from .overlays import TWIST_WEIGHT, misfits
from .parallel_task import ParallelTask
from .periodic_joints import Link, Linker, joined, stacked
from .sites import Sites

# Two arrangements fit equally well, and one has no gaps and bends, within this
# (square angstrom).
SCORE_TOLERANCE = 1e-4

# Allow bond preferences as much leeway as the twist of a linker:
# a tenth of an angstrom in the RMS error at its ends.
PARTNER_GAP = 0.1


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

    @property
    def rms_misfit(self) -> float:
        """Root mean square gap and bend error per end, in angstrom."""
        n = sum(
            len(laid.targets.arms)
            for links in self.links.values()
            for laid in links
        )
        return float(np.sqrt(self.misfit / max(1, n)))

    def cuts(self, task: ParallelTask, slot: int) -> Iterator[tuple[End, End]]:
        """Yield the bonds with a known partner on this edge in one layer."""
        for laid in self.links[slot]:
            for a, b in task.linkers[slot].pairs(
                laid.link.order, laid.targets.arms
            ):
                if a.end.partner or b.end.partner:
                    yield a.end, b.end

    def changes(self, task: ParallelTask) -> int:
        """Count ends bonded to another element in one layer."""
        return sum(
            a.difference(b)[0] + b.difference(a)[0]
            for edge in task.edges
            for a, b in self.cuts(task, edge.slot)
        )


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
    waiting: list[tuple[int, Link, Sites]] = []
    for edge in task.edges:
        i, j = edge.nodes
        far = placed[j].moved(np.eye(3), edge.image @ cell)
        waiting += [
            (edge.slot, link, joined(link, placed[i], far, task.lattice))
            for link in links[edge.slot]
        ]
    laid: dict[int, list[LaidLink]] = {edge.slot: [] for edge in task.edges}
    for linker, group in _by_linker(task, waiting):
        of_group = [link for _, link, _ in group]
        targets = [there for *_, there in group]
        for (slot, link, there), matrix, shift in zip(
            group, *linker.placed(of_group, targets), strict=True
        ):
            laid[slot].append(LaidLink(link, there, matrix, shift))
    matrices = {i: pose.matrix @ turns[i] for i, pose in chosen.items()}
    return Placement(cell, matrices, places, laid)


def make_solution(task: ParallelTask, placed: Placement) -> Solution:
    """Return placed blocks and linkers with their misfit."""
    misfit, twist, strangeness = 0.0, 0.0, 0.0
    everything = [
        (slot, each) for slot, laid in placed.links.items() for each in laid
    ]
    for linker, group in _by_linker(task, everything):
        laid = [each for _, each in group]
        targets = stacked([each.targets for each in laid])
        own = stacked(
            [linker.reaching(each.link.order, each.targets) for each in laid]
        ).moved(
            np.array([each.matrix for each in laid]),
            np.array([each.shift for each in laid]),
        )
        misfit += float(misfits(own, targets).sum())
        twist += float(linker.mismatches(own, targets).sum())
        strangeness += sum(
            linker.strangeness(each.link.order, each.targets.arms)
            for each in laid
        )
    return Solution(
        placed.cell,
        placed.matrices,
        placed.positions,
        placed.links,
        score=misfit + TWIST_WEIGHT * twist + strangeness,
        misfit=misfit,
    )


def _by_linker[Row: tuple[int, *tuple[object, ...]]](
    task: ParallelTask, rows: Iterable[Row]
) -> Iterator[tuple[Linker, list[Row]]]:
    """Put rows together, which begin with an edge slot, if their linkers are equal.

    Linkers are laid many at a time, which takes hardly longer than laying one.
    """
    groups: dict[int, list[Row]] = {}
    for row in rows:
        groups.setdefault(id(task.linkers[row[0]]), []).append(row)
    for group in groups.values():
        yield task.linkers[group[0][0]], group


def make_cell(
    task: ParallelTask, free: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the unit cell with the given free vectors."""
    cell = np.zeros((3, 3))
    cell[task.net_axes] = free
    cell[task.block_axes] = task.lattice
    return cell
