"""Put the blocks of an arrangement into their slots, and find what meets there.

A net can have several layers, each of which stands for a period of the rods or sheets,
and some of its blocks can be missing. Which atoms are bonded shows only when both are
taken into account.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..assembly.capping import suit_caps
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from .block_net import PeriodicBuildError
from .layouts import Solution
from .parallel_task import Edge, ParallelTask
from .periodic_joints import Link


@dataclass(frozen=True)
class Located:
    """The placed blocks of a framework.

    Attributes
    ----------
    nodes : dict
        The rod or sheet in every node slot.
    linkers : dict
        The linkers in every edge slot that has some.
    """

    nodes: dict[int, PeriodicBlock]
    linkers: dict[int, tuple[BuildingBlock, ...]]

    def by_slot(
        self, n_slots: int
    ) -> list[PeriodicBlock | tuple[BuildingBlock, ...] | None]:
        """Return them as ``info["located_bbs"]`` has them, ``None`` for none."""
        return [
            self.nodes.get(slot) or self.linkers.get(slot)
            for slot in range(n_slots)
        ]


class Meeting(NamedTuple):
    """The atoms that a linker is to be bonded to, and its own.

    All are in the order of the link, one for every connection point.

    Attributes
    ----------
    own : numpy.ndarray of int, shape (n,)
        The atom in the linker, -1 at open ends.
    own_places : numpy.ndarray of shape (n, 3)
        Where this atom is.
    others : numpy.ndarray of int, shape (n,)
        The atom in the block at the node, -1 at open ends.
    layers : numpy.ndarray of int, shape (n,)
        The layer in which that one lies.
    places : numpy.ndarray of shape (n, 3)
        Where it is.
    elements : list of (str, str)
        The element of the atom in the block, and of the one in the linker.
    """

    own: NDArray[np.int64]
    own_places: NDArray[np.float64]
    others: NDArray[np.int64]
    layers: NDArray[np.int64]
    places: NDArray[np.float64]
    elements: list[tuple[str, str]]


def locate(
    task: ParallelTask,
    solution: Solution,
    stand_ins: Mapping[int, Block] | None = None,
) -> Located:
    """Put the blocks into their slots.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    solution : Solution
        The arrangement of one layer.
    stand_ins : dict, optional
        Blocks by slot to put in the place of those that were arranged.
    """
    stand_ins = stand_ins or {}
    nodes: dict[int, PeriodicBlock] = {}
    shifts = task.steps @ task.lattice
    for i in task.nodes:
        slots = [task.slots[i, k] for k in range(len(shifts))]
        missing = [slot for slot in slots if slot in stand_ins]
        if missing and missing != slots:
            raise PeriodicBuildError(
                f"{task.blocks[i].name} goes through the node slots "
                f"{slots}, so it cannot be missing on {missing} only"
            )
        for slot, shift in zip(slots, shifts, strict=True):
            place = solution.matrices[i], solution.positions[i] + shift
            nodes[slot] = task.blocks[i].transformed(*place)
            match stand_ins.get(slot):
                case PeriodicBlock() as block:
                    repeats = np.rint(
                        np.linalg.norm(task.lattice, axis=1)
                        / np.linalg.norm(block.lattice, axis=1)
                    )
                    block = block.fitted(
                        repeats.astype(int).tolist(), task.lattice
                    )
                    block.replaces = task.blocks[i]
                    block = suit_caps(block, _find_direct(task, solution, i))
                    block = block.transformed(*place)
                    block.replaces, nodes[slot] = nodes[slot], block
                case BuildingBlock() | None:
                    pass

    linkers: dict[int, tuple[BuildingBlock, ...]] = {}
    for edge in task.edges:
        if (bb := task.linker_bbs[edge.slot]) is None:
            continue
        for k, step in enumerate(shifts):
            slot = task.slots[edge.slot, k]
            copies = []
            for link, _, matrix, shift in solution.links[edge.slot]:
                placed = bb.copy()
                placed.atoms.set_positions(
                    bb.atoms.positions @ matrix + shift + step
                )
                match stand_ins.get(slot):
                    case PeriodicBlock() | None:
                        copies.append(placed)
                    case BuildingBlock() as stand_in:
                        suited = _suited(task, stand_in, edge, link, nodes)
                        left = suited.copy()
                        left.atoms.set_positions(
                            suited.atoms.positions @ matrix + shift + step
                        )
                        left.replaces = placed
                        copies.append(left)
            linkers[slot] = tuple(copies)
    return Located(nodes, linkers)


def _find_direct(
    task: ParallelTask, solution: Solution, node: int
) -> dict[int, str]:
    """Return the atoms that a rod or sheet is bonded to without a linker.

    They are given as elements, by the connection points of the rod or sheet.
    """
    found = {}
    for edge in task.edges:
        if task.linker_bbs[edge.slot] is not None or node not in edge.nodes:
            continue
        for link, *_ in solution.links[edge.slot]:
            points = *link.first, *link.second
            for own, other in ((0, 1), (1, 0)):
                if edge.nodes[own] == node:
                    block = task.blocks[edge.nodes[other]]
                    atom = block.anchors[points[other]]
                    found[points[own]] = block.atoms.symbols[atom]
    return found


def _suited(
    task: ParallelTask,
    block: BuildingBlock,
    edge: Edge,
    link: Link,
    nodes: Mapping[int, PeriodicBlock],
) -> BuildingBlock:
    """Return what is left of a missing linker, with its caps in place.

    They belong where a neighbor is left. Which end of the linker that is
    shows only when it is arranged.
    """
    q = task.linkers[edge.slot].size
    neighbors = {}
    for k, point in enumerate(link.first + link.second):
        node = nodes[edge.nodes[k // q]]
        if (atom := node.anchors[point]) >= 0:
            neighbors[link.order[k]] = node.atoms.symbols[atom]
    return suit_caps(block, neighbors, neighbors)


def layers_of(
    task: ParallelTask,
    block: PeriodicBlock,
    atoms: NDArray[np.int64] | Sequence[int],
    places: NDArray[np.float64] | Sequence[NDArray[np.float64]],
) -> NDArray[np.int64]:
    """Return the layers in which some atoms of a rod or sheet lie.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    block : PeriodicBlock
        The placed block in the first layer.
    atoms : numpy.ndarray of int, shape (n,)
        Indices of its atoms.
    places : numpy.ndarray of shape (n, 3)
        Where they are, up to whole periods from there.
    """
    apart = places - block.atoms.positions[atoms]
    steps = np.rint(apart @ np.linalg.pinv(task.lattice)).astype(int)
    layers = np.transpose(steps % np.array(task.counts))
    return np.asarray(np.ravel_multi_index(layers, task.counts))


def find_ends(
    task: ParallelTask,
    edge: Edge,
    n: int,
    step: int,
    solution: Solution,
    located: Located,
) -> Meeting:
    """Find out which atoms one linker is to be bonded to.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    edge : Edge
        The edge.
    n : int
        Which of its linkers in one layer.
    step : int
        The layer.
    """
    link, targets, matrix, shift = solution.links[edge.slot][n]
    linker = task.linkers[edge.slot]
    points = link.first + link.second
    shift_of_layer = task.steps[step] @ task.lattice
    anchors, places = targets.anchors.copy(), targets.anchor_points
    layers = np.zeros(len(points), dtype=int)
    symbols = np.empty(len(points), dtype="U2")
    for end, node in enumerate(edge.nodes):
        block = located.nodes[node]
        mine = np.arange(len(points)) // linker.size == end
        if block.replaces is not None:
            mine_points = np.array(points)[mine]
            atoms, vectors = block.find_anchors()
            anchors[mine] = atoms[mine_points]
            places[mine] = targets.points[mine] + vectors[mine_points]
        symbols[mine] = np.array(block.atoms.symbols)[anchors[mine]]
        # The second block may be the one of a cell further on, and the
        # cell vectors need not be level.
        image = end * edge.image @ solution.cell
        layers[mine] = layers_of(
            task, block, anchors[mine], places[mine] + shift_of_layer - image
        )
    places = places + shift_of_layer
    blocks = located.linkers.get(task.slots[edge.slot, step])
    if blocks is None:
        own, own_places, facing = anchors[::-1], places[::-1], symbols[::-1]
    else:
        if blocks[n].replaces is None:
            sites = linker.sites.ordered(link.order).moved(matrix, shift)
            own = sites.anchors
            own_places = sites.anchor_points + shift_of_layer
        else:
            own = blocks[n].anchors[list(link.order)]
            own_places = blocks[n].atoms.positions[own]
        facing = np.array(blocks[n].atoms.symbols)[own]
    elements = list(zip(symbols.tolist(), facing.tolist(), strict=True))
    return Meeting(own, own_places, anchors, layers, places, elements)
