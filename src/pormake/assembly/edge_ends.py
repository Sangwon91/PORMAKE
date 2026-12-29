"""Resolve which connections of which nodes an edge slot joins.

A topology lists the neighbors of every slot, but not which entry of a
node's list is the other side of a given edge. Scaling the net, orienting
the blocks and fusing the bonds all need exactly that, so it is worked out
once here, from slot indices, instead of being searched for in every stage.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, check_block
from ..nets.neighbor_list import Neighbor
from ..nets.topology import Topology, check_topology

#: Building blocks by slot, ``None`` for an edge without a linker.
type Blocks = Sequence[BuildingBlock | None]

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


def check_slots(topology: Topology, bbs: Sequence[Block | None]) -> None:
    """Refuse a net that is none, and lists that hold no block for every slot.

    Raises
    ------
    TypeError
        If ``topology`` is no net, or a list holds something else than building
        blocks and ``None``, such as their names.
    ValueError
        If the list is not as long as the net has slots, or a node has no block.
    """
    check_topology(topology)
    if len(bbs) != topology.n_slots:
        raise ValueError(
            f"{len(bbs)} building blocks were given for the "
            f"{topology.n_slots} slots of {topology.name}"
        )
    for bb in bbs:
        if bb is not None:
            check_block(bb)
    for i in topology.node_indices.tolist():
        if bbs[i] is None:
            raise ValueError(f"No building block for node slot {i}")


def read_slots(topology: Topology, given: object) -> list[int]:
    """Return the slots of a net that a user named, one or several, as a list.

    Parameters
    ----------
    topology : Topology
        The net.
    given : object
        What the user gave: a whole number, or an iterable of them.

    Raises
    ------
    ValueError
        If it is anything else, or the net has no such slot.
    """
    slots = list(given) if isinstance(given, Iterable) else [given]
    whole = [int(slot) for slot in slots if isinstance(slot, Integral)]
    if len(whole) < len(slots):
        raise ValueError(f"Slots must be whole numbers, not {slots}")
    for slot in whole:
        if not 0 <= slot < topology.n_slots:
            raise ValueError(
                f"{topology.name} has slots 0 to {topology.n_slots - 1}, not "
                f"{slot}"
            )
    return whole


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


def resize(
    topology: Topology,
    edges: Iterable[EdgeEnds],
    scaled_positions: NDArray[np.float64],
    cell: NDArray[np.float64],
) -> Topology:
    """Return a copy of a topology with new node positions and cell.

    Edge slots are put back halfway between their nodes, and the neighbor
    list keeps its order so that permutations found on the original
    topology stay valid.
    """
    positions = scaled_positions @ cell
    neighbors: list[list[tuple[int, NDArray[np.float64]]]] = [
        [(0, np.zeros(3))] * len(topology.neighbor_list[slot])
        for slot in range(topology.n_slots)
    ]
    for edge in edges:
        i, j = edge.nodes
        span = positions[j] - positions[i] + np.array(edge.image) @ cell

        positions[edge.slot] = positions[i] + 0.5 * span
        neighbors[edge.slot] = [(i, -0.5 * span), (j, 0.5 * span)]
        neighbors[i][edge.connections[0]] = (edge.slot, 0.5 * span)
        neighbors[j][edge.connections[1]] = (edge.slot, -0.5 * span)

    scaled_topology = topology.copy()
    scaled_topology.atoms.set_positions(positions)
    scaled_topology.atoms.set_cell(cell)
    scaled_topology.neighbor_list.set_data(neighbors)
    return scaled_topology
