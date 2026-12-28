"""Turn an arrangement of parallel rods or sheets into a framework.

One layer of the net was arranged. Here all of them are built, and blocks that are
missing are exchanged for what is left of them.
"""

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ..assembly.bond_partners import End, describe_changes, points_of
from ..assembly.edge_cells import on_their_edges
from ..assembly.edge_ends import Image
from ..assembly.framework import Framework
from ..blocks.partners import PARTNERS
from ..blocks.periodic_block import Block
from ..nets.topology import Topology
from .block_framework import PeriodicInfo
from .fusing import closest, full_cell, fuse
from .joint_doubts import describe_doubts
from .junctions import measure
from .layouts import Solution
from .parallel_task import ParallelTask
from .placed_blocks import Located, find_ends, locate


def make_framework(
    task: ParallelTask,
    solution: Solution,
    wrap: bool,
    stand_ins: Mapping[int, Block],
    cells: Image = (1, 1, 1),
) -> Framework:
    """Turn a refined arrangement into a framework.

    ``stand_ins`` maps slots to the blocks that take the place of those
    which were arranged, and ``cells`` says how many cells of the net there are.
    """
    whole = replace(task, counts=task.periods)
    located = locate(whole, solution, stand_ins)
    junctions = measure(whole, solution, located)
    merged = fuse(whole, solution, located)
    twists = [j.twist for j in junctions if not np.isnan(j.twist)]
    gaps = defaultdict(list)
    for junction in junctions:
        gaps[junction.edge].append(junction.gap)
    rmsds = [np.sqrt(np.mean(np.square(g))) for g in gaps.values()]
    net = _final_net(whole, solution)
    info: PeriodicInfo = {
        "topology": net,
        "located_bbs": on_their_edges(
            net, located.by_slot(net.n_slots), junctions
        ),
        "junctions": junctions,
        "max_joint_length": max((j.length for j in junctions), default=0.0),
        "max_gap": max((j.gap for j in junctions), default=0.0),
        "max_bend": max((j.bend for j in junctions), default=0.0),
        "max_twist": max(twists) if twists else np.nan,
        "min_contact": closest(task, merged),
        "mirrored": _mirrored(whole, solution),
        "strains": {
            task.slots[i, k]: task.strains[i]
            for i in task.nodes
            for k in range(len(whole.steps))
        },
        "relax_obj": solution.misfit * len(whole.steps),
        "max_rmsd": max(rmsds, default=0.0),
        "mean_rmsd": float(np.mean(rmsds or [0.0])),
        "doubts": describe_doubts(
            junctions, merged.atoms.get_chemical_symbols(), merged.bonds
        ),
        "supercell": cells,
    }
    info["doubts"].extend(
        describe_changes(_cut_bonds(whole, solution, located), periodic=True)
    )
    return Framework(
        merged.atoms,
        merged.bonds,
        merged.bond_types,
        dict(info),
        wrap=wrap,
        bond_images=merged.bond_images,
    )


def _cut_bonds(
    task: ParallelTask, solution: Solution, located: Located
) -> Iterator[tuple[End, End]]:
    """Follow the placed bonds through the layers, leaving out caps."""
    blocks: list[Block] = list(located.nodes.values())
    for linkers in located.linkers.values():
        blocks.extend(linkers)
    if not any(PARTNERS in b.atoms.arrays for b in blocks):
        return
    points = {
        id(b): points_of(b, slot=i)
        for i, b in enumerate(blocks)
        if b.replaces is None and b.caps is None
    }
    for edge in task.edges:
        q = task.linkers[edge.slot].size
        for k in range(len(task.steps)):
            placed = located.linkers.get(task.slots[edge.slot, k])
            for n, (link, *_) in enumerate(solution.links[edge.slot]):
                ends = find_ends(task, edge, n, k, solution, located)
                nodes = [
                    located.nodes[task.slots[edge.nodes[c // q], layer]]
                    for c, layer in enumerate(ends.layers)
                ]
                ports = link.first + link.second
                for c in np.flatnonzero((ends.own >= 0) & (ends.others >= 0)):
                    if placed is None:
                        if c:
                            continue  # A direct bond appears at both ends.
                        other, p = nodes[1], ports[1]
                    else:
                        other, p = placed[n], link.order[c]
                    a, b = id(nodes[c]), id(other)
                    if a in points and b in points:
                        yield points[a][ports[c]].ends[0], points[b][p].ends[0]


def _mirrored(task: ParallelTask, solution: Solution) -> tuple[int, ...]:
    """Return the nodes with a block that differs from the original."""
    return tuple(
        sorted(
            task.slots[i, k]
            for i in task.nodes
            if np.linalg.det(solution.matrices[i]) < 0
            and task.blocks[i].is_chiral
            for k in range(len(task.steps))
        )
    )


def _final_net(task: ParallelTask, solution: Solution) -> Topology:
    """Return a copy of the net with its nodes on the blocks."""
    net = task.topology.copy()
    positions = net.atoms.positions.copy()
    records: list[list[tuple[int, NDArray[np.float64]]]] = [
        [] for _ in range(net.n_slots)
    ]
    for k, shift in enumerate(task.steps @ task.lattice):
        for i, position in solution.positions.items():
            positions[task.slots[i, k]] = position + shift
        for edge in task.edges:
            e = task.slots[edge.slot, k]
            i, j = (task.slots[node, k] for node in edge.nodes)
            half = (
                positions[j] + edge.image @ solution.cell - positions[i]
            ) / 2
            positions[e] = positions[i] + half
            records[e] = [(i, -half), (j, half)]
            records[i].append((e, half))
            records[j].append((e, -half))
    net.atoms.set_cell(full_cell(task, solution))
    net.atoms.set_positions(positions)
    net.neighbor_list.set_data(records)
    return net
