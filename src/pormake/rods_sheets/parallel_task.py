"""Prepare parallel rods or sheets for the search of their arrangements.

What the net and the blocks say is checked and worked out once: the common period, the
layers of the net, the neighbors of every node, and the ways to turn its block. All
later stages look it up here and change nothing of it.
"""

from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.partners import PARTNERS
from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.repeats import (
    Task,
    count_layers,
    describe_repetition,
    number_blocks,
    read_edges,
)
from ..nets.topology import Topology
from ..platform.log import logger
from .block_net import PeriodicBuildError
from .common_period import with_common_period
from .given_time import time_limit
from .periodic_joints import NO_LINKER, Linker
from .poses import Orientation
from .shared import Shared, Turns
from .sites import block_sites


@dataclass(frozen=True)
class Edge:
    """An edge of the net, from the first node to an image of the second.

    ``ends`` holds the number of its direction at either node, see
    :func:`with_directions`.
    """

    slot: int
    nodes: tuple[int, int]
    image: NDArray[np.int64]
    ends: tuple[int, int]


@dataclass(frozen=True)
class ParallelTask:
    """Parallel rods or sheets on a net, and the linkers between them.

    Attributes
    ----------
    topology : Topology
        The net as it was given.
    block_axes, net_axes : list of int
        Directions in which the blocks repeat, and those of the net.
    periods : list of int
        How many layers the net has along the ``block_axes``. Each of them stands
        for a period of the blocks.
    counts : list of int
        How many of these layers are built. Only the first is arranged.
    slots : dict
        Maps a slot of the first layer and the number of a layer to the slot there.
    repetition : pormake.nets.repeats.Task
        The first layer, as far as it matters for its repetition.
    nodes : list of int
        Its node slots.
    edges : list of Edge
        Its edges.
    directions : dict
        For every node slot, one vector per edge end.
    blocks, strains : dict
        Rod or sheet of every node slot, stretched to the common period, and the
        relative change of its own period.
    lattice : numpy.ndarray of shape (d, 3)
        The common period.
    linker_bbs : dict
        Linker of every edge slot, or ``None``.
    linkers : dict
        The same as they are joined to the blocks.
    may_mirror : dict
        For every node slot, whether its block may be mirrored.
    check_time : callable
        Raises an error if the search took too long.
    shared : Shared
        What was worked out about nodes and edges that look alike.
    """

    topology: Topology
    block_axes: list[int]
    net_axes: list[int]
    periods: list[int]
    counts: list[int]
    slots: dict[tuple[int, int], int]
    repetition: Task
    nodes: list[int]
    edges: list[Edge]
    directions: dict[int, NDArray[np.float64]]
    blocks: dict[int, PeriodicBlock]
    strains: dict[int, float]
    lattice: NDArray[np.float64]
    linker_bbs: dict[int, BuildingBlock | None]
    linkers: dict[int, Linker]
    may_mirror: dict[int, bool]
    check_time: Callable[[], None]
    shared: Shared = field(default_factory=Shared)

    @property
    def steps(self) -> NDArray[np.int64]:
        """numpy.ndarray of int: Place of every layer that is built."""
        return np.array(list(np.ndindex(*self.counts)))

    @cached_property
    def turns(self) -> dict[int, Turns]:
        """dict: The ways to turn the block of every node, and which nodes are alike."""
        return {
            i: self.shared.turns(
                self.blocks[i],
                self.directions[i],
                mirror=self.may_mirror[i],
                slot=i,
                check=self.check_time,
            )
            for i in self.nodes
        }

    @property
    def poses(self) -> dict[int, list[Orientation]]:
        """dict: The orientations to try for the block of every node."""
        return {i: turns.orientations for i, turns in self.turns.items()}


def slot_labels(topology: Topology, bbs: Sequence[Block | None]) -> list[int]:
    """A translation may identify slots only if their bundle sizes agree."""
    labels = number_blocks(bbs)
    counts = topology.atoms.arrays.get("pormake_linkers")
    if counts is None:
        return labels
    kinds: dict[tuple[int, int], int] = {}
    return [
        kinds.setdefault(pair, len(kinds))
        for pair in zip(labels, counts.tolist(), strict=True)
    ]


def make_task(
    topology: Topology,
    bbs: Sequence[Block | None],
    mirror: bool | None,
    seconds: float | None = None,
) -> ParallelTask:
    """Check the input and derive everything that does not change.

    Parameters
    ----------
    topology : Topology
        A layer for rods, or a chain for sheets.
    bbs : list
        Block of every slot, without any that is missing.
    mirror : bool or None
        Whether blocks may be mirrored, see
        :meth:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder.build`.
    seconds : float, optional
        Longest time for the search, unlimited by default.

    Returns
    -------
    ParallelTask
    """
    check_time = time_limit(seconds)
    endless, linker_bbs = _sort_blocks(topology, bbs)
    block_axes = [2] if topology.periodicity == 2 else [0, 1]
    net_axes = [k for k in range(3) if k not in block_axes]

    # Each layer of the net stands for a period of the blocks. Only the
    # first is arranged, and its slots stand for those of all.
    repetition = describe_repetition(topology, slot_labels(topology, bbs))
    periods, layers = count_layers(repetition, block_axes)
    slots = {(i, 0): i for i in range(topology.n_slots)}
    if layers is not None:
        slots = {
            (layers.originals[i], number_of_layer(step, periods)): i
            for i, step in layers.cells.items()
        }
        repetition = repetition.only(layers.originals.values())
    nodes = [i for i in topology.node_indices.tolist() if i in repetition.slots]
    ends = [e for e in read_edges(topology) if e[0] in repetition.slots]
    linker_bbs = {e: linker_bbs[e] for e, *_ in ends}
    blocks, strains = with_common_period({i: endless[i] for i in nodes})
    edges, directions = with_directions(ends, net_axes)
    return ParallelTask(
        topology=topology,
        block_axes=block_axes,
        net_axes=net_axes,
        periods=periods,
        counts=[1] * len(block_axes),
        slots=slots,
        repetition=repetition,
        nodes=nodes,
        edges=edges,
        directions=directions,
        blocks=blocks,
        strains=strains,
        lattice=blocks[nodes[0]].lattice,
        linker_bbs=linker_bbs,
        linkers=_read_linkers(
            linker_bbs,
            any(PARTNERS in b.atoms.arrays for b in endless.values()),
        ),
        may_mirror=_find_what_may_be_mirrored(
            {i: endless[i] for i in nodes}, mirror
        ),
        check_time=check_time,
    )


def number_of_layer(step: NDArray[np.int64], counts: list[int]) -> int:
    """Return the number of a layer from its place."""
    return int(np.ravel_multi_index(step % np.array(counts), counts))


def grow(task: ParallelTask) -> Iterator[tuple[int, list[Edge]]]:
    """Yield the nodes in an order in which the net grows connected.

    Each comes with its edges to itself and to the nodes before it.
    """
    placed: list[int] = []
    queue = [task.nodes[0]]
    while queue:
        node = queue.pop(0)
        placed.append(node)
        yield (
            node,
            [
                edge
                for edge in task.edges
                if node in edge.nodes and set(edge.nodes) <= set(placed)
            ],
        )
        for edge in task.edges:
            for one, two in (edge.nodes, edge.nodes[::-1]):
                if one == node and two not in (*placed, *queue):
                    queue.append(two)
    if len(placed) < len(task.nodes):
        raise PeriodicBuildError(
            f"the net {task.topology.name} is not connected. If it is "
            "repeated across its layers, each of them stands for one "
            "period of the blocks, and all need the same blocks"
        )


def with_directions(
    edges: list[tuple[int, int, int, NDArray[np.int64], NDArray[np.float64]]],
    net_axes: list[int],
) -> tuple[list[Edge], dict[int, NDArray[np.float64]]]:
    """Number the ends of all edges at every node.

    Parameters
    ----------
    edges : list of tuple
        As :func:`~pormake.nets.repeats.read_edges` returns them.
    net_axes : list of int
        Directions in which the net repeats.

    Returns
    -------
    edges : list of Edge
        In the same order.
    directions : dict
        For every node slot, one vector per edge end, which ``Edge.ends``
        refers to. Components along the other axes are zero.
    """
    numbered, directions = [], defaultdict(list)
    for e, i, j, image, vector in edges:
        flat = np.zeros(3)
        flat[net_axes] = vector[net_axes]
        directions[i].append(flat)
        directions[j].append(-flat)
        ends = (len(directions[i]) - 1, len(directions[j]) - 1)
        if i == j:
            ends = (len(directions[i]) - 2, len(directions[i]) - 1)
        numbered.append(Edge(e, (i, j), image, ends))
    return numbered, {i: np.array(v) for i, v in directions.items()}


def _sort_blocks(
    topology: Topology, bbs: Sequence[Block | None]
) -> tuple[dict[int, PeriodicBlock], dict[int, BuildingBlock | None]]:
    """Check that the blocks repeat where the net does not.

    Returns
    -------
    endless : dict
        The rod or sheet of every node slot.
    linkers : dict
        The linker of every edge slot, or ``None``.
    """
    needed = 3 - topology.periodicity
    if needed == 0:
        raise PeriodicBuildError(
            f"none of the blocks on {topology.name} is a rod or sheet; use "
            "pormake.Builder for finite blocks"
        )
    endless: dict[int, PeriodicBlock] = {}
    linkers: dict[int, BuildingBlock | None] = {}
    nodes: list[int] = topology.node_indices.tolist()
    edges: list[int] = topology.edge_indices.tolist()
    for i in nodes:
        block = bbs[i]
        match block:
            case PeriodicBlock():
                endless[i], found = block, block.periodicity
            case BuildingBlock() | None:
                found = 0
        if found != needed:
            raise PeriodicBuildError(
                f"the net {topology.name} repeats in {topology.periodicity} "
                f"direction(s), so its nodes have to be blocks that repeat in "
                f"the other {needed}, but {block!r} on node slot {i} repeats "
                f"in {found}"
            )
    for e in edges:
        match bbs[e]:
            case BuildingBlock() | None as linker:
                linkers[e] = linker
            case PeriodicBlock():
                raise PeriodicBuildError(
                    f"edge slot {e} of {topology.name} holds a rod or sheet. "
                    "In a net that does not repeat in three directions, they "
                    "belong on nodes only"
                )
    return endless, linkers


def _read_linkers(
    linker_bbs: Mapping[int, BuildingBlock | None],
    compare_neighbors: bool = False,
) -> dict[int, Linker]:
    """Return how the linker of every edge slot is joined to the blocks.

    Edges with the same linker share one object, so that many can be laid together.
    """
    kinds = {
        id(bb): Linker(
            NO_LINKER if bb is None else block_sites(bb),
            compare_neighbors=compare_neighbors,
        )
        for bb in linker_bbs.values()
    }
    linkers = {e: kinds[id(bb)] for e, bb in linker_bbs.items()}
    for e, bb in linker_bbs.items():
        if bb is None:
            continue
        if (n := len(linkers[e].sites.points)) % 2 or n == 0:
            raise PeriodicBuildError(
                f"the linker {bb.name} on edge slot {e} "
                f"has {n} connection points; an even number is needed"
            )
    return linkers


def _find_what_may_be_mirrored(
    blocks: Mapping[int, PeriodicBlock], mirror: bool | None
) -> dict[int, bool]:
    """Return for every node slot whether its block may be mirrored."""
    if mirror is not None:
        return dict.fromkeys(blocks, mirror)
    centers = {i: block.stereocenters.tolist() for i, block in blocks.items()}
    _report_unused_mirror_images(blocks, centers)
    return {i: not found for i, found in centers.items()}


def _report_unused_mirror_images(
    blocks: Mapping[int, PeriodicBlock], centers: Mapping[int, list[int]]
) -> None:
    """Name the atoms that keep blocks from being mirrored.

    ``centers`` maps node slots to the stereocenters of their blocks.
    """
    messages: dict[tuple[str, str], None] = {}
    for i, found in centers.items():
        # The mirror image of a block with both hands is the block itself.
        if found and blocks[i].is_chiral:
            symbols = blocks[i].atoms.symbols
            atoms = ", ".join(f"{symbols[k]}{k}" for k in found)
            messages[blocks[i].name, atoms] = None
    for name, atoms in messages:
        logger.info(
            "The mirror image of %s is not used because of its stereocenters "
            "%s (element and index); pass mirror=True to allow it.",
            name,
            atoms,
        )
