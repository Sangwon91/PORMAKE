"""Put the blocks of an arrangement into their slots, and find what meets there.

A net can have several layers, each of which stands for a period of the rods or sheets,
and some of its blocks can be missing. Which atoms are bonded shows only when both are
taken into account.
"""

import numpy as np

from ..assembly.capping import cap_ends
from .block_net import PeriodicBuildError
from .parallel_task import number_of_layer


def locate(task, solution, stand_ins=None):
    """Return the placed block, or tuple of linkers, for every slot.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    solution : Solution
        The arrangement of one layer.
    stand_ins : dict, optional
        Blocks by slot to put in the place of those that were arranged.
    """
    located = [None] * task.topology.n_slots
    shifts = task.steps @ task.lattice
    for i in task.nodes:
        slots = [task.slots[i, k] for k in range(len(shifts))]
        missing = [slot for slot in slots if slot in (stand_ins or {})]
        if missing and missing != slots:
            raise PeriodicBuildError(
                f"{task.blocks[i].name} goes through the node slots "
                f"{slots}, so it cannot be missing on {missing} only"
            )
        for slot, shift in zip(slots, shifts, strict=True):
            place = solution.matrices[i], solution.positions[i] + shift
            located[slot] = task.blocks[i].transformed(*place)
            if missing:
                block = stand_ins[slot]
                repeats = np.rint(
                    np.linalg.norm(task.lattice, axis=1)
                    / np.linalg.norm(block.lattice, axis=1)
                )
                block = block.fitted(
                    repeats.astype(int).tolist(), task.lattice
                ).transformed(*place)
                block.replaces, located[slot] = located[slot], block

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
                copies.append(placed)
                if slot not in (stand_ins or {}):
                    continue
                block = _suited(task, stand_ins[slot], edge, link, located)
                copies[-1] = block.copy()
                copies[-1].atoms.set_positions(
                    block.atoms.positions @ matrix + shift + step
                )
                copies[-1].replaces = placed
            located[slot] = tuple(copies)
    return located


def _suited(task, block, edge, link, located):
    """Return what is left of a missing linker, with its caps in place.

    They belong where a neighbor is left. Which end of the linker that is
    shows only when it is arranged.
    """
    q = task.linkers[edge.slot].size
    points = link.first + link.second
    closed = [
        link.order[k]
        for k in range(2 * q)
        if points[k] not in located[edge.nodes[k // q]].open_ends
    ]
    if (
        block.cap is None
        or len(closed) == 2 * q
        or len(closed) + len(block.open_ends) != 2 * q
    ):
        return block
    return cap_ends(block.replaces, block.cap, closed)


def layers_of(task, block, atoms, places):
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
    return number_of_layer(steps, task.counts)


def find_ends(task, edge, n, step, solution, located):
    """Return the atoms that one linker is to be bonded to.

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

    Returns
    -------
    own : tuple of numpy.ndarray
        For every connection point, in the order of the link, its atom in
        the linker, -1 at open ends, and where this atom is.
    others : tuple of numpy.ndarray
        The same for the blocks at the nodes, and the layers in which
        their atoms lie in between.
    """
    link, targets, matrix, shift = solution.links[edge.slot][n]
    linker = task.linkers[edge.slot]
    points = link.first + link.second
    shift_of_layer = task.steps[step] @ task.lattice
    anchors, places = targets.anchors.copy(), targets.anchor_points
    layers = np.zeros(len(points), dtype=int)
    for end, node in enumerate(edge.nodes):
        block = located[node]
        mine = np.arange(len(points)) // linker.size == end
        if block.replaces is not None:
            mine_points = np.array(points)[mine]
            atoms, vectors = block.find_anchors()
            anchors[mine] = atoms[mine_points]
            places[mine] = targets.points[mine] + vectors[mine_points]
        # The second block may be the one of a cell further on, and the
        # cell vectors need not be level.
        image = end * edge.image @ solution.cell
        layers[mine] = layers_of(
            task, block, anchors[mine], places[mine] + shift_of_layer - image
        )
    places = places + shift_of_layer
    if (blocks := located[task.slots[edge.slot, step]]) is None:
        return (anchors[::-1], places[::-1]), (anchors, layers, places)
    if blocks[n].replaces is None:
        own = linker.sites.ordered(link.order).moved(matrix, shift)
        own_places = own.anchor_points + shift_of_layer
        return (own.anchors, own_places), (anchors, layers, places)
    own = blocks[n].anchors[list(link.order)]
    own_places = blocks[n].atoms.positions[own]
    return (own, own_places), (anchors, layers, places)
