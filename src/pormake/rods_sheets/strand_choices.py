"""List the strands of a net on which rods or sheets can lie."""

import itertools
from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..nets.topology import Topology, check_topology
from .small_net import SmallNet, strands_of

# Edge classes of a net of which every choice is looked at for strands.
MAX_CLASSES = 10

# Edges that are looked at for the strands of any nodes, over all choices.
MAX_LOOKED_AT = 20_000


def find_strands(
    topology: Topology,
    node_types: Collection[int] | None = None,
    periodicity: int = 1,
) -> dict[tuple[int, ...], tuple[int, ...]]:
    """Find the edges of a net on which rods or sheets can lie.

    In a net whose nodes are points of extension, a rod lies on an infinite
    one-dimensional strand of nodes and edges. This function returns which edge
    classes can form such strands, for use in ``edge_bbs`` of
    :meth:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder.build_by_type`.

    Parameters
    ----------
    topology : Topology
        A net that repeats in three directions.
    node_types : iterable of int, optional
        Node types allowed on the strands; by default all node types.
    periodicity : int, optional
        1 for rods, 2 for sheets.

    Returns
    -------
    dict
        Maps tuples of edge classes, the negative numbers in
        ``topology.node_types``, to the numbers of connection points per period that
        a rod needs there. Choices of fewer classes come first.

    Raises
    ------
    ValueError
        If ``periodicity`` is neither 1 nor 2, or the net lacks one of the
        ``node_types``.

    Examples
    --------
    >>> import pormake as pm
    >>> pm.find_strands(pm.Database().get_topo("pcu"))
    {}
    """
    check_topology(topology)
    if periodicity not in (1, 2):
        raise ValueError(
            "periodicity must be 1 for rods or 2 for sheets, not "
            f"{periodicity!r}"
        )
    present = topology.unique_node_types.tolist()
    allowed = present if node_types is None else [*node_types]
    if absent := [t for t in allowed if t not in present]:
        raise ValueError(
            f"{topology.name} has nodes of the types {present}, not {absent}"
        )
    net = SmallNet.of(topology, [None] * topology.n_slots, smallest=False)
    types = topology.node_types
    nodes = [i for i in net.nodes if types[i] in allowed]
    held, classes = set(nodes), defaultdict(list)
    for e, (i, j, *_) in net.edges.items():
        if i in held and j in held:
            classes[int(types[e])].append(e)
    names = sorted(classes, reverse=True)[:MAX_CLASSES]
    found = {}
    for size in range(1, len(names) + 1):
        for chosen in itertools.combinations(names, size):
            edges = {e for name in chosen for e in classes[name]}
            strands = _strands_if_all(net, nodes, edges, periodicity)
            if strands:
                found[chosen] = _bonds_beside(net, strands, edges)
    return found


def _strands_if_all(
    net: SmallNet, nodes: list[int], edges: Iterable[int], periodicity: int
) -> list[list[int]]:
    """Return the slots of the nodes of each strand if a rod can lie on all of them.

    ``periodicity`` is 2 for sheets.
    """
    strands = strands_of(net, nodes, edges)
    if any(
        piece.periodicity != periodicity or piece.copies != 1
        for _, piece in strands
    ):
        return []
    return [slots for slots, _ in strands]


def _bonds_beside(
    net: SmallNet, strands: list[list[int]], edges: Collection[int]
) -> tuple[int, ...]:
    """Return the different numbers of ends of other edges on a strand."""
    degrees: defaultdict[int, int] = defaultdict(int)
    for e, (i, j, *_) in net.edges.items():
        if e not in edges:
            degrees[i] += 1
            degrees[j] += 1
    return tuple(sorted({sum(degrees[i] for i in slots) for slots in strands}))


@dataclass(frozen=True)
class StrandChoice:
    """Edges of a net that rods or sheets can take together with their ends.

    Attributes
    ----------
    classes : tuple of int
        The classes of the edges.
    node_types : tuple of int
        The types of the nodes at their ends.
    strands : list of list of int
        The slots of the nodes of every strand.
    """

    classes: tuple[int, ...]
    node_types: tuple[int, ...]
    strands: list[list[int]]


def list_strands(
    topology: Topology, periodicity: int = 1
) -> list[StrandChoice]:
    """List the places for rods or sheets on a net, whichever nodes they take.

    :func:`find_strands` is about nodes of given types, which are all on strands.
    This finds out which nodes these can be. Choices that are made of two others
    without a common node are left out, and so are those with a loose end, i.e. a node
    with a single edge of the strand. If a net has so many classes that not all choices
    can be looked at, those of many classes are missing.

    Parameters
    ----------
    topology : Topology
        A net that repeats in three directions.
    periodicity : int, optional
        1 for rods, 2 for sheets.

    Returns
    -------
    list of StrandChoice
        Those of fewer classes first.
    """
    net = SmallNet.of(topology, [None] * topology.n_slots, smallest=False)
    types = topology.node_types.tolist()
    nodes, classes = defaultdict(list), defaultdict(set)
    ends: dict[int, set[int]] = {}
    degrees: defaultdict[int, NDArray[np.int64]]
    degrees = defaultdict(lambda: np.zeros(topology.n_slots, dtype=int))
    for i in net.nodes:
        nodes[types[i]].append(i)
    for e, (i, j, *_) in net.edges.items():
        classes[types[e]].add(e)
        ends[types[e]] = {types[i], types[j]}
        degrees[types[e]][i] += 1
        degrees[types[e]][j] += 1
    names = sorted(classes, reverse=True)
    found: list[StrandChoice] = []
    looked_at = 0
    for size in range(1, len(names) + 1):
        for chosen in itertools.combinations(names, size):
            looked_at += size
            if looked_at > MAX_LOOKED_AT:
                return found
            held = set[int]().union(*(ends[name] for name in chosen))
            slots = sorted(i for t in held for i in nodes[t])
            joined = np.sum([degrees[name] for name in chosen], axis=0)
            if joined[slots].min() < 2:
                continue
            if any(
                set(each.classes) < set(chosen)
                and not any(
                    ends[name] & set(each.node_types)
                    for name in chosen
                    if name not in each.classes
                )
                for each in found
            ):
                continue
            edges = set[int]().union(*(classes[name] for name in chosen))
            looked_at += len(edges)
            strands = _strands_if_all(net, slots, edges, periodicity)
            if strands:
                found.append(StrandChoice(chosen, tuple(sorted(held)), strands))
    return found
