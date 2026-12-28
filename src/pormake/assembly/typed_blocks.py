"""Give every slot of a net the block that belongs to its type.

Whoever describes a structure names one block for each type of node and edge. The
builder needs a list with a block for every slot.
"""

from collections.abc import Mapping, Sequence
from numbers import Integral

from ..blocks.periodic_block import Block, check_block
from ..nets.topology import Topology, check_topology
from ..platform.input_checks import check_type
from ..platform.log import logger
from .draws import LinkerType

#: The block of every node type. A list serves as well as a dictionary, since
#: types count from 0.
type NodeBlocks = Mapping[int, Block] | Sequence[Block]

#: The linker of every type or class of edges, ``None`` to leave them empty.
type EdgeBlocks = Mapping[LinkerType, Block | None]


def blocks_by_slot(
    topology: Topology, node_bbs: NodeBlocks, edge_bbs: EdgeBlocks | None
) -> list[Block | None]:
    """Return a copy of the block of its type for every slot.

    The arguments, the result and the errors are those of
    :meth:`~pormake.assembly.builder.Builder.make_bbs_by_type`.
    """
    check_topology(topology)
    bbs: list[Block | None] = [None] * topology.n_slots

    node_types = topology.unique_node_types.tolist()
    absent = [t for t in node_types if _lookup(node_bbs, t) is None]
    if absent:
        raise ValueError(
            f"{topology.name} has nodes of the types {node_types}, but "
            f"node_bbs holds no building block for {absent}"
        )
    for t in node_types:
        check_block(node_bbs[t])
    for i in topology.node_indices:
        bbs[i] = node_bbs[int(topology.node_types[i])].copy()

    edge_bbs = _normalize_edge_types(edge_bbs or {})
    undefined = _find_undefined_edges(topology, edge_bbs)

    types: set[LinkerType] = set()
    for i in topology.edge_indices:
        t, pair = _types_of_edge(topology, i)
        types |= {t, pair}
        bb = edge_bbs.get(t if t in edge_bbs else pair)
        if bb is not None:
            bbs[i] = bb.copy()

    missing = [
        t for t, bb in edge_bbs.items() if t not in types and bb is not None
    ]
    if undefined and missing:
        raise ValueError(
            f"edge_bbs gives linkers for edges of type {missing}, which "
            f"{topology.name} does not have, but none for its edges of type "
            f"{sorted(undefined)}. Use None as the value to leave edges empty."
        )
    for pair in undefined:
        logger.info("No edge building block for type %s in edge_bbs.", pair)

    return bbs


def warn_missing_linkers(
    topology: Topology, edge_bbs: EdgeBlocks | None
) -> None:
    """Tell the user about nodes that are bonded to others of their type."""
    edge_bbs = _normalize_edge_types(edge_bbs or {})
    for pair in _find_undefined_edges(topology, edge_bbs):
        if pair[0] == pair[1]:
            logger.warning(
                "The nodes of type %d of %s are bonded to each other, because "
                "edge_bbs holds no linker for %s. If that is right, say so "
                "with edge_bbs={%s: None}.",
                pair[0],
                topology.name,
                pair,
                pair,
            )


def _normalize_edge_types(
    edge_bbs: EdgeBlocks,
) -> dict[LinkerType, Block | None]:
    """Return linkers by edge class or by sorted pair of node types."""
    check_type(
        edge_bbs, Mapping, "a dictionary such as {(0, 0): linker} as edge_bbs"
    )
    normalized: dict[LinkerType, Block | None] = {}
    for key, bb in edge_bbs.items():
        t = _read_edge_type(key)
        if bb is not None:
            check_block(bb)
        if normalized.get(t, bb) is not bb:
            raise ValueError(
                f"edge_bbs gives different linkers for the two orders of {t}"
            )
        normalized[t] = bb
    return normalized


def _read_edge_type(key: object) -> LinkerType:
    """Return an edge class, or a sorted pair of node types, that a user gave."""
    if isinstance(key, Integral) and int(key) < 0:
        return int(key)
    if isinstance(key, tuple) and len(key) == 2:
        types = sorted(int(n) for n in key if isinstance(n, Integral))
        if len(types) == 2:
            return types[0], types[1]
    raise ValueError(
        f"The keys of edge_bbs must be pairs of node types like "
        f"(0, 1), or negative edge classes, not {key!r}"
    )


def _lookup(blocks: NodeBlocks, node_type: int) -> Block | None:
    """Return the block for a node type, None if there is none.

    A list serves as well as a dictionary, since types count from 0.
    """
    try:
        return blocks[node_type]
    except LookupError:
        return None


def _types_of_edge(
    topology: Topology, slot: int
) -> tuple[int, tuple[int, int]]:
    """Return the class of an edge and the sorted types of its nodes."""
    low, high = sorted(int(n) for n in topology.edge_types[slot])
    return int(topology.node_types[slot]), (low, high)


def _find_undefined_edges(
    topology: Topology, edge_bbs: EdgeBlocks
) -> list[tuple[int, int]]:
    """Return the pairs of node types that normalized linkers leave out."""
    kinds = {_types_of_edge(topology, i) for i in topology.edge_indices}
    return sorted(
        {
            pair
            for t, pair in kinds
            if t not in edge_bbs and pair not in edge_bbs
        }
    )
