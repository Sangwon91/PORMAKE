"""Go to the smallest cell of a net, and back with what was found there.

``folding`` is what :func:`~pormake.nets.repeats.fold` says about the net of the task.
"""

from dataclasses import replace

import numpy as np

from ..blocks.periodic_block import nearest
from ..nets.repeats import Folding
from .layouts import LaidLink, Placement, Solution, make_cell, make_solution
from .parallel_task import ParallelTask, with_directions


def fold_task(task: ParallelTask, folding: Folding) -> ParallelTask:
    """Return the same task in the smallest cell of the net.

    Slots keep their numbers, but only the first copy of each is left.
    """
    nodes = [i for i in task.nodes if folding.originals[i] == i]
    ends = []
    for edge in task.edges:
        if folding.originals[edge.slot] != edge.slot:
            continue
        i, j = edge.nodes
        image = np.zeros(3, dtype=int)
        image[task.net_axes] = (
            edge.image[task.net_axes] @ folding.vectors
            + folding.cells[j]
            - folding.cells[i]
        )
        first, _ = edge.ends
        ends.append(
            (
                edge.slot,
                folding.originals[i],
                folding.originals[j],
                image,
                task.directions[i][first],
            )
        )
    edges, directions = with_directions(ends, task.net_axes)
    slots = [edge.slot for edge in edges]
    return replace(
        task,
        nodes=nodes,
        edges=edges,
        directions=directions,
        linkers={e: task.linkers[e] for e in slots},
        linker_bbs={e: task.linker_bbs[e] for e in slots},
    )


def unfold(
    task: ParallelTask, folding: Folding, solution: Solution
) -> Solution:
    """Repeat an arrangement of the smallest cell over the whole net."""
    axes = task.net_axes
    free = folding.vectors @ solution.cell[axes]
    # A cell vector may be exchanged for one that is a period further.
    periods = nearest(free @ np.linalg.pinv(task.lattice))
    cell = make_cell(task, free - periods @ task.lattice)
    shifts = {
        i: cell @ solution.cell[axes] for i, cell in folding.cells.items()
    }
    matrices, positions = {}, {}
    for i in task.nodes:
        original = folding.originals[i]
        matrices[i] = solution.matrices[original]
        positions[i] = solution.positions[original] + shifts[i]
    links = {}
    for edge in task.edges:
        shift = shifts[edge.nodes[0]]
        further = edge.image[axes] @ periods
        links[edge.slot] = [
            LaidLink(
                link.moved(further),
                targets.moved(np.eye(3), shift),
                matrix,
                place + shift,
            )
            for link, targets, matrix, place in solution.links[
                folding.originals[edge.slot]
            ]
        ]
    return make_solution(task, Placement(cell, matrices, positions, links))
