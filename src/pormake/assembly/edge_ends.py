"""Resolve which connections of which nodes an edge slot joins.

A topology lists the neighbors of every slot, but not which entry of a
node's list is the other side of a given edge. Scaling the net, orienting
the blocks and fusing the bonds all need exactly that, so it is worked out
once here, from slot indices, instead of being searched for in every stage.
"""

from dataclasses import dataclass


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
    ends = []
    for slot in map(int, topology.edge_indices):
        first, second, image = topology.get_edge_ends(slot)
        ends.append(
            EdgeEnds(
                slot=slot,
                nodes=(first, second),
                connections=tuple(
                    _connection_towards(topology, slot, end)
                    for end in topology.neighbor_list[slot]
                ),
                image=tuple(image.tolist()),
            )
        )
    return ends


def list_joints(edges, bbs, permutations):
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
    list of tuple
        For every joint the slot of a block and the number of its connection
        point, both of the block on the other side, and the lattice
        translation of that block. A linker comes before its nodes, and its
        joint with the first node before that with the second one.
    """
    joints = []
    for edge in edges:
        start, stop = (
            (node, permutations[node][connection])
            for node, connection in zip(
                edge.nodes, edge.connections, strict=True
            )
        )
        if bbs[edge.slot] is None:
            joints.append((*start, *stop, edge.image))
        else:
            # A linker starts at the first node of its edge and ends at the
            # copy of the second one.
            first, second = permutations[edge.slot]
            joints.append((edge.slot, first, *start, (0, 0, 0)))
            joints.append((edge.slot, second, *stop, edge.image))
    return joints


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
