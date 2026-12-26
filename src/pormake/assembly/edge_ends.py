"""Resolve which connections of which nodes an edge slot joins.

A topology lists the neighbors of every slot, but not which entry of a
node's list is the other side of a given edge. Scaling the net, orienting
the blocks and fusing the bonds all need exactly that, so it is worked out
once here, from slot indices, instead of being searched for in every stage.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import PeriodicBlock
from ..nets.neighbor_list import Neighbor
from ..nets.topology import Topology

#: Building blocks by slot, ``None`` for an edge without a linker.
type Blocks = Sequence[BuildingBlock | None]

#: Any block, also a rod or a sheet.
type Block = BuildingBlock | PeriodicBlock

#: By slot, the connection point of its block that each neighbor of the slot
#: gets. ``None`` where there is no block, or none has been chosen yet.
type Permutations = Sequence[NDArray[np.int64] | None]

#: How many cells away along each cell vector something lies.
type Image = tuple[int, int, int]

#: The slot of a block and the number of one of its connection points.
type BlockPoint = tuple[int, int]


@dataclass(frozen=True, slots=True)
class EdgeEnds:
    """Both ends of one edge slot.

    Attributes
    ----------
    slot : int
        Index of the edge slot.
    nodes : tuple of int
        Node slots at the first and second end, in the order of
        ``topology.neighbor_list[slot]``. They are equal when the edge
        joins a node to its own periodic image.
    connections : tuple of int
        Position of this edge in the neighbor list of each node, that is,
        which connection of the node the edge takes up.
    image : tuple of int
        Unit cells between the second node and the one actually bonded:
        the bond runs from node ``nodes[0]`` to ``nodes[1]`` shifted by
        ``image @ cell``.
    """

    slot: int
    nodes: tuple[int, int]
    connections: tuple[int, int]
    image: Image

    def points(
        self, permutations: Permutations
    ) -> tuple[BlockPoint, BlockPoint]:
        """Return the connection points of both nodes that the edge joins."""
        first, second = (
            (node, filled(permutations, node)[connection])
            for node, connection in zip(
                self.nodes, self.connections, strict=True
            )
        )
        return first, second


class JointEnds(NamedTuple):
    """Two connection points at which blocks meet.

    Attributes
    ----------
    slot, point : int
        The slot of a block and the number of its connection point.
    other, other_point : int
        The same of the block on the other side.
    image : tuple of int
        Lattice translation of the other block.
    """

    slot: int
    point: int
    other: int
    other_point: int
    image: Image


def filled[Item](items: Sequence[Item | None], slot: int) -> Item:
    """Return what a list holds for a slot that is known not to be empty."""
    item = items[slot]
    assert item is not None
    return item


def resolve_edge_ends(topology: Topology) -> list[EdgeEnds]:
    """Return the ends of every edge slot of a topology.

    Parameters
    ----------
    topology : Topology
        Net whose edges are resolved. It is not modified.

    Returns
    -------
    list of EdgeEnds
        One entry per edge slot, in the order of ``topology.edge_indices``.
    """
    ends = []
    for slot in map(int, topology.edge_indices):
        first, second, image = topology.get_edge_ends(slot)
        start, stop = topology.neighbor_list[slot]
        x, y, z = image.tolist()
        ends.append(
            EdgeEnds(
                slot=slot,
                nodes=(first, second),
                connections=(
                    _connection_towards(topology, slot, start),
                    _connection_towards(topology, slot, stop),
                ),
                image=(x, y, z),
            )
        )
    return ends


def list_joints(
    edges: Iterable[EdgeEnds], bbs: Blocks, permutations: Permutations
) -> list[JointEnds]:
    """Return the pairs of connection points at which blocks meet.

    Whether there is a bond depends on the blocks: at an open end, there is
    none.

    Parameters
    ----------
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Blocks by slot, ``None`` for edges without a linker.
    permutations : list
        Connection-point permutations by slot.

    Returns
    -------
    list of JointEnds
        A linker comes before its nodes, and its joint with the first node
        before that with the second one.
    """
    joints = []
    for edge in edges:
        start, stop = edge.points(permutations)
        if bbs[edge.slot] is None:
            joints.append(JointEnds(*start, *stop, edge.image))
        else:
            # A linker starts at the first node of its edge and ends at the
            # copy of the second one.
            first, second = filled(permutations, edge.slot)
            joints.append(JointEnds(edge.slot, first, *start, (0, 0, 0)))
            joints.append(JointEnds(edge.slot, second, *stop, edge.image))
    return joints


def _connection_towards(topology: Topology, slot: int, end: Neighbor) -> int:
    """Return which connection of node ``end.index`` leads to edge ``slot``.

    The slot index settles it, except for an edge between a node and its own
    image: that node lists the edge twice, once per direction, and the entry
    looking back along ``end`` is the right one.
    """
    entries = [
        (neighbor.distance_vector @ end.distance_vector, k)
        for k, neighbor in enumerate(topology.neighbor_list[end.index])
        if neighbor.index == slot
    ]
    return min(entries)[1]
