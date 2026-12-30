"""Choose the cell in which a net with rods or sheets is arranged, and find strands.

A net that was repeated is arranged in its smallest cell. The other cells follow.
Nodes and edges that go on without end in it are its strands and layers.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..blocks.periodic_block import Block
from ..nets.periodic_graph import Component, PeriodicGraph, components
from ..nets.repeats import (
    count_layers,
    describe_repetition,
    fold,
    read_edges,
    slot_labels,
)
from ..nets.topology import Topology
from .block_framework import Cells


class NetEdge(NamedTuple):
    """An edge between two nodes of a net.

    Attributes
    ----------
    first, second : int
        The slots of the nodes.
    image : numpy.ndarray of int, shape (3,)
        The cell of the second one.
    vector : numpy.ndarray of shape (3,)
        From the first to the second one.
    """

    first: int
    second: int
    image: NDArray[np.int64]
    vector: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class SmallNet:
    """A net in a cell in which it is arranged, and how the whole net follows.

    Attributes
    ----------
    topology : Topology
        The whole net.
    originals : dict
        For every slot the one that is arranged in its place.
    steps : dict
        For every slot the cell in which it lies: for an edge that of the first node
        of its original.
    cells : Cells
        The cell of the whole net in terms of the small one.
    nodes : list of int
        The slots of the nodes that are arranged.
    edges : dict
        The edges that are arranged.
    cell : numpy.ndarray of shape (3, 3)
        The small cell in the units of the net.
    """

    topology: Topology
    originals: dict[int, int]
    steps: dict[int, NDArray[np.int64]]
    cells: Cells
    nodes: list[int]
    edges: dict[int, NetEdge]
    cell: NDArray[np.float64]

    @property
    def n_cells(self) -> int:
        """int: How many small cells the net has."""
        volume: float = np.linalg.det(self.cells.vectors)
        return abs(round(volume))

    @classmethod
    def of(
        cls, topology: Topology, bbs: Sequence[Block | None], smallest: bool
    ) -> "SmallNet":
        """Find the cell of a net with its blocks.

        Each layer of a layer net stands for a period of the rods, so only the first
        one is arranged, whether or not the smallest cell is wanted.
        """
        task = describe_repetition(topology, slot_labels(topology, bbs))
        slots = range(topology.n_slots)
        originals = {i: i for i in slots}
        steps: dict[int, NDArray[np.int64]]
        steps = {i: np.zeros(3, dtype=int) for i in slots}
        vectors = np.eye(3, dtype=int)
        rank = topology.periodicity
        by_rank: dict[int, list[int]] = {3: [], 2: [2], 1: [0, 1]}
        across = by_rank[rank]
        along = [k for k in range(3) if k not in across]
        if across:
            counts, layers = count_layers(task, across)
            if layers is not None:
                vectors[across, across] = counts
                originals = dict(layers.originals)
                for i in slots:
                    steps[i][across] = layers.cells[i]
                task = task.only(originals.values())
        folding = fold(task, along, either_way=True) if smallest else None
        if folding is not None:
            vectors[np.ix_(along, along)] = folding.vectors
            for i in slots:
                steps[i][along] = folding.cells[originals[i]]
                originals[i] = folding.originals[originals[i]]
        if np.linalg.det(vectors) < 0:
            # The small cell is right-handed, too.
            vectors[:, along[0]] *= -1
            for step in steps.values():
                step[along[0]] *= -1
        kept = set(originals.values())
        edges: dict[int, NetEdge] = {}
        listed = {}
        for e, i, j, image, vector in read_edges(topology):
            here, there = steps[i], steps[j] + image @ vectors
            steps[e] = here
            listed[e] = originals[i], originals[j], tuple(there - here)
            if e in kept:
                edges[e] = NetEdge(
                    originals[i], originals[j], there - here, vector
                )
        for e, ends in listed.items():
            if ends != listed[originals[e]]:
                # It lists its nodes the other way round.
                steps[e] = steps[e] + ends[2]
        return cls(
            topology,
            originals,
            steps,
            Cells(vectors),
            [i for i in topology.node_indices.tolist() if i in kept],
            edges,
            np.linalg.inv(vectors) @ topology.atoms.cell.array,
        )


class Strand(NamedTuple):
    """Nodes that are joined without end, and how they repeat."""

    slots: list[int]
    piece: Component


def strands_of(
    net: SmallNet, nodes: list[int], edges: Iterable[int]
) -> list[Strand]:
    """Return the strands or layers that some edges of a net form."""
    number = {slot: k for k, slot in enumerate(nodes)}
    ends = [
        (number[net.edges[e].first], number[net.edges[e].second])
        for e in sorted(edges)
    ]
    images = [net.edges[e].image for e in sorted(edges)]
    graph = PeriodicGraph(
        len(nodes),
        np.array(ends, dtype=int).reshape(-1, 2),
        np.array(images, dtype=int).reshape(-1, 3),
    )
    return [
        Strand([nodes[k] for k in piece.vertices.tolist()], piece)
        for piece in components(graph)
    ]
