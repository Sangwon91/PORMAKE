"""Resolve which connections of which nodes an edge slot joins.

A topology lists the neighbors of every slot, but not which entry of a
node's list is the other side of a given edge. Scaling the net, orienting
the blocks and fusing the bonds all need exactly that, so it is worked out
once here, from slot indices, instead of being searched for in every stage.
"""

from dataclasses import dataclass

import numpy as np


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
    image: tuple[int, int, int]


def resolve_edge_ends(topology):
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
    positions = topology.atoms.positions
    inverse_cell = np.linalg.inv(topology.atoms.cell[:])

    ends = []
    for slot in topology.edge_indices:
        slot = int(slot)
        first, second = topology.neighbor_list[slot]
        i, j = int(first.index), int(second.index)

        span = second.distance_vector - first.distance_vector
        offset = (span - (positions[j] - positions[i])) @ inverse_cell

        ends.append(
            EdgeEnds(
                slot=slot,
                nodes=(i, j),
                connections=(
                    _connection_towards(topology, slot, first),
                    _connection_towards(topology, slot, second),
                ),
                image=tuple(int(n) for n in np.rint(offset)),
            )
        )
    return ends


def _connection_towards(topology, slot, end):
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
