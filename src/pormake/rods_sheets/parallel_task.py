"""Prepare parallel rods or sheets for the search of their arrangements.

What the net and the blocks say is checked and worked out once: the common period, the
layers of the net, the neighbors of every node, and the ways to turn its block. All
later stages look it up here and change nothing of it.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..blocks.periodic_block import PeriodicBlock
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
from .periodic_joints import NO_LINKER, Linker, block_sites
from .poses import find_orientations


@dataclass(frozen=True)
class Edge:
    """An edge of the net, from the first node to an image of the second.

    ``ends`` holds the number of its direction at either node, see
    :func:`with_directions`.
    """

    slot: int
    nodes: tuple[int, int]
    image: np.ndarray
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
    """

    topology: Topology
    block_axes: list[int]
    net_axes: list[int]
    periods: list[int]
    counts: list[int]
    slots: dict
    repetition: Task
    nodes: list[int]
    edges: list[Edge]
    directions: dict
    blocks: dict
    strains: dict
    lattice: np.ndarray
    linker_bbs: dict
    linkers: dict[int, Linker]
    may_mirror: dict
    check_time: Callable[[], None]

    @property
    def steps(self):
        """numpy.ndarray of int: Place of every layer that is built."""
        return np.array(list(np.ndindex(*self.counts)))

    @cached_property
    def poses(self):
        """dict: The orientations to try for the block of every node."""
        return {
            i: find_orientations(
                self.blocks[i],
                self.directions[i],
                mirror=self.may_mirror[i],
                slot=i,
                check=self.check_time,
            )
            for i in self.nodes
        }


def make_task(topology, bbs, mirror, seconds=None):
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
    d = _check_blocks(topology, bbs)
    block_axes = [2] if d == 1 else [0, 1]
    net_axes = [k for k in range(3) if k not in block_axes]

    # Each layer of the net stands for a period of the blocks. Only the
    # first is arranged, and its slots stand for those of all.
    repetition = describe_repetition(topology, number_blocks(bbs))
    periods, layers = count_layers(repetition, block_axes)
    slots = {(i, 0): i for i in range(topology.n_slots)}
    if layers is not None:
        slots = {
            (layers.originals[i], number_of_layer(step, periods)): i
            for i, step in layers.cells.items()
        }
        repetition = repetition.only(layers.originals.values())
    nodes = [i for i in topology.node_indices.tolist() if i in repetition.slots]
    edges = [e for e in read_edges(topology) if e[0] in repetition.slots]
    linker_bbs = {e: bbs[e] for e, *_ in edges}
    blocks, strains = with_common_period({i: bbs[i] for i in nodes})
    edges, directions = with_directions(edges, net_axes)
    return ParallelTask(
        topology=topology,
        block_axes=block_axes,
        net_axes=net_axes,
        periods=periods,
        counts=[1] * d,
        slots=slots,
        repetition=repetition,
        nodes=nodes,
        edges=edges,
        directions=directions,
        blocks=blocks,
        strains=strains,
        lattice=blocks[nodes[0]].lattice,
        linker_bbs=linker_bbs,
        linkers=_read_linkers(linker_bbs),
        may_mirror=_find_what_may_be_mirrored(bbs, nodes, mirror),
        check_time=check_time,
    )


def number_of_layer(step, counts):
    """Return the number of a layer, or of many, from its place."""
    return np.ravel_multi_index(np.transpose(step % np.array(counts)), counts)


def grow(task):
    """Yield the nodes in an order in which the net grows connected.

    Each comes with its edges to itself and to the nodes before it.
    """
    placed, queue = [], [task.nodes[0]]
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


def with_directions(edges, net_axes):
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


def _check_blocks(topology, bbs):
    """Check that the blocks repeat where the net does not.

    Returns
    -------
    int
        Number of directions in which the blocks repeat.
    """
    needed = 3 - topology.periodicity
    if needed == 0:
        raise PeriodicBuildError(
            f"none of the blocks on {topology.name} is a rod or sheet; use "
            "pormake.Builder for finite blocks"
        )
    for i in topology.node_indices:
        found = bbs[i].periodicity if isinstance(bbs[i], PeriodicBlock) else 0
        if found != needed:
            raise PeriodicBuildError(
                f"the net {topology.name} repeats in {topology.periodicity} "
                f"direction(s), so its nodes have to be blocks that repeat in "
                f"the other {needed}, but {bbs[i]!r} on node slot {i} repeats "
                f"in {found}"
            )
    for e in topology.edge_indices.tolist():
        if isinstance(bbs[e], PeriodicBlock):
            raise PeriodicBuildError(
                f"edge slot {e} of {topology.name} holds a rod or sheet. In a "
                "net that does not repeat in three directions, they belong on "
                "nodes only"
            )
    return needed


def _read_linkers(linker_bbs):
    """Return how the linker of every edge slot is joined to the blocks."""
    linkers = {
        e: Linker(NO_LINKER if bb is None else block_sites(bb))
        for e, bb in linker_bbs.items()
    }
    for e, linker in linkers.items():
        if (n := len(linker.sites.points)) % 2 or n == 0:
            raise PeriodicBuildError(
                f"the linker {linker_bbs[e].name} on edge slot {e} "
                f"has {n} connection points; an even number is needed"
            )
    return linkers


def _find_what_may_be_mirrored(bbs, nodes, mirror):
    """Return for every node slot whether its block may be mirrored."""
    if mirror is not None:
        return dict.fromkeys(nodes, mirror)
    centers = {i: bbs[i].stereocenters.tolist() for i in nodes}
    _report_unused_mirror_images(bbs, centers)
    return {i: not found for i, found in centers.items()}


def _report_unused_mirror_images(bbs, centers):
    """Name the atoms that keep blocks from being mirrored.

    ``centers`` maps node slots to the stereocenters of their blocks.
    """
    messages = {}
    for i, found in centers.items():
        # The mirror image of a block with both hands is the block itself.
        if found and bbs[i].is_chiral:
            atoms = ", ".join(f"{bbs[i].atoms.symbols[k]}{k}" for k in found)
            messages[bbs[i].name, atoms] = None
    for name, atoms in messages:
        logger.info(
            "The mirror image of %s is not used because of its stereocenters "
            "%s (element and index); pass mirror=True to allow it.",
            name,
            atoms,
        )
