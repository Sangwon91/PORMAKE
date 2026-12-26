"""Build frameworks from nets that hold rods, sheets and finite blocks together.

Two kinds of nets say what is joined to what:

- **A layer or chain**, as for parallel rods or sheets alone, with finite blocks on
  some of its nodes. Nothing is said about places along the rods. How many finite
  blocks there are per period follows from the connection points of the rods.
- **A net that repeats in three directions**, whose nodes are points of extension. A rod
  lies on a strand, i.e. on nodes and the edges between them that go on without end,
  and a sheet on a layer of the net. They may run in different directions.

Both are turned into the same thing: blocks, the ways to turn each of them, and the
bonds that they must have (:class:`~pormake.rods_sheets.wiring.Puzzle`). The best ways
to wire them are worked out by :func:`~pormake.rods_sheets.block_net.solve`, and what
fits is turned into frameworks. A net that was repeated is built in its smallest cell
first.
"""

import itertools
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..assembly.capping import cap_ends, find_stand_ins
from ..assembly.contacts import CLASH_FRACTION
from ..assembly.framework import Framework
from ..assembly.twist import unit
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import PeriodicBlock
from ..nets.periodic_graph import Component, PeriodicGraph, components
from ..nets.repeats import (
    count_layers,
    describe_repetition,
    fold,
    number_blocks,
    read_edges,
)
from ..nets.topology import Topology
from .block_framework import Cells, Piece, lay_net, merge
from .block_net import Block, PeriodicBuildError, Solution, onto_lattice, solve
from .common_period import MAX_REPEATS, with_common_period
from .given_time import time_limit
from .poses import (
    ALONG,
    Orientation,
    as_rotation,
    find_orientations,
    find_poses,
    with_lattice,
)
from .wiring import (
    N_SOLVED,
    Body,
    BondStage,
    Division,
    End,
    Place,
    Puzzle,
    Turn,
    TurnStage,
    Wiring,
    divide,
)

# Ways to lay a rod on its strand that are tried, the best ones.
N_POSES = 12
# Replaces ALONG where a linker holds on to a rod with several connection points. All
# belong to one node of the net, but they are spread along the rod.
SPREAD = 0.2
# Ways to spread the connection points of all rods over their neighbors.
MAX_SPREADS = 16
# Edge classes of a net of which every choice is looked at for strands.
MAX_CLASSES = 10
# Edges that are looked at for the strands of any nodes, over all choices.
MAX_LOOKED_AT = 20_000

# Two arrangements are the same if their strains, their closest contacts and
# their volumes (relative) agree this well.
SAME_ARRANGEMENT = 1e-3
# Closest contacts say which of two equally good arrangements comes first if they
# differ by more than this (relative to the van der Waals radii).
SAME_CONTACT = 0.01
# Strains that are equally good.
SAME_STRAIN = 1e-2


def is_mixed(topology: Topology, bbs: Sequence[Block | None]) -> bool:
    """Tell whether a net needs what this module does.

    Parameters
    ----------
    topology : Topology
    bbs : list
        Block of every slot, or ``None``.

    Returns
    -------
    bool
        ``False`` for a layer or chain with rods or sheets on all its nodes, if every
        linker has as many connection points on one side as on the other.
    """
    endless = [
        isinstance(bbs[i], PeriodicBlock)
        for i in topology.node_indices.tolist()
    ]
    if topology.periodicity == 3:
        return any(endless)
    linkers = [bbs[e] for e in topology.edge_indices.tolist()]
    is_uneven = any(
        linker is not None and linker.n_connection_points % 2
        for linker in linkers
    )
    return any(endless) and (is_uneven or not all(endless))


def build_on_net(
    topology: Topology,
    bbs: Sequence[Block | None],
    *,
    mirror: bool | None = None,
    wrap: bool = True,
    seconds: float | None = None,
) -> list[Framework]:
    """Return all frameworks that are found for a net with rods or sheets.

    Parameters
    ----------
    topology, bbs, mirror, wrap, seconds
        See :meth:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder.build_all`.

    Returns
    -------
    list of Framework
        Those without overlapping atoms first, then by how well the blocks fit.

    Raises
    ------
    PeriodicBuildError
        If the blocks do not suit the net or do not fit together.
    """
    bbs, stand_ins = find_stand_ins(bbs)
    check = time_limit(seconds)
    error: PeriodicBuildError | None = None
    whole = _SmallNet.of(topology, bbs, smallest=False)
    small = _SmallNet.of(topology, bbs, smallest=True)
    for net in (small, whole) if small.n_cells > whole.n_cells else (small,):
        kind = _OnStrands if topology.periodicity == 3 else _AlongBlocks
        try:
            found = kind(net, bbs, mirror, check).arrangements()
        except PeriodicBuildError as reason:
            check()
            error = error or reason
            continue
        if found[0].solution.min_contact >= CLASH_FRACTION or net is whole:
            break
        # Atoms overlap in the smallest cell, and may find room in a larger one.
    else:
        if error is not None:
            raise error
    return [each.framework(topology, stand_ins, wrap) for each in found]


class _Edge(NamedTuple):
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
class _SmallNet:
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
    edges: dict[int, _Edge]
    cell: NDArray[np.float64]

    @property
    def n_cells(self) -> int:
        """int: How many small cells the net has."""
        volume: float = np.linalg.det(self.cells.vectors)
        return abs(round(volume))

    @classmethod
    def of(
        cls, topology: Topology, bbs: Sequence[Block | None], smallest: bool
    ) -> "_SmallNet":
        """Find the cell of a net with its blocks.

        Each layer of a layer net stands for a period of the rods, so only the first
        one is arranged, whether or not the smallest cell is wanted.
        """
        task = describe_repetition(topology, number_blocks(bbs))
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
        edges: dict[int, _Edge] = {}
        listed = {}
        for e, i, j, image, vector in read_edges(topology):
            here, there = steps[i], steps[j] + image @ vectors
            steps[e] = here
            listed[e] = originals[i], originals[j], tuple(there - here)
            if e in kept:
                edges[e] = _Edge(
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


# Every edge has up to four ends: 0 is at its first node, 1 at its second one, 2 is
# the side of its linker towards the first node, and 3 that towards the second.


@dataclass(frozen=True, eq=False)
class _Group:
    """A rod or sheet, or a finite block with its copies along the rods.

    Attributes
    ----------
    slot : int
        The slot of the net that it is on, the first one for a strand.
    ends : list of (int, int)
        Its ends of edges.
    towards : numpy.ndarray of shape (n, 3)
        Unit vectors to its neighbors there.
    is_endless : bool
        Whether it is a rod or sheet.
    """

    slot: int
    ends: list[End]
    towards: NDArray[np.float64]
    is_endless: bool


@dataclass(frozen=True, eq=False)
class _Origin:
    """Where a body of a puzzle comes from.

    Attributes
    ----------
    slot : int
        Its slot in the net, the first one for a strand.
    block : BuildingBlock or PeriodicBlock
        The block before it was turned.
    repeats : list of int or None
        How many periods of the block that was given it has, ``None`` for a finite
        one.
    is_mirrored : list of bool
        For every variant whether it is the mirror image of ``block``.
    strand_nodes : list of dict
        For every variant of a rod on a strand, the places on each of its nodes.
        Empty for all other bodies.
    """

    slot: int
    block: Block
    repeats: list[int] | None = None
    is_mirrored: Sequence[bool] = (False,)
    strand_nodes: Sequence[Mapping[int, list[Place]]] = ()


@dataclass(frozen=True, eq=False)
class _Arrangement:
    """A solution, and what it takes to turn it into a framework.

    Attributes
    ----------
    net : _SmallNet
    solution : Solution
    joint_edges : list of (int, numpy.ndarray)
        For every joint its edge, and the cell of the first node of that edge, seen
        from the first block of the joint.
    origins : list of _Origin
        Where every body comes from.
    is_mirrored : list of bool
        For every body whether it is the mirror image of its original.
    strand_nodes : dict
        For the nodes of strands, the connection points of the rod that belong
        there: its body and a list of :class:`~pormake.rods_sheets.wiring.Place`.
    """

    net: _SmallNet
    solution: Solution
    joint_edges: list[tuple[int, NDArray[np.int64]]]
    origins: list[_Origin]
    is_mirrored: list[bool]
    strand_nodes: dict[int, tuple[int, list[Place]]]

    def framework(
        self, topology: Topology, stand_ins: Mapping[int, Block], wrap: bool
    ) -> Framework:
        """Return the framework in the cell of the whole net."""
        net, solution = self.net, self.solution
        small = solution.cell
        bodies = defaultdict(list)
        for body, origin in enumerate(self.origins):
            bodies[origin.slot].append(body)
        order = [
            *topology.node_indices.tolist(),
            *topology.edge_indices.tolist(),
        ]
        pieces = []
        for slot in order:
            step = tuple(net.steps[slot].tolist())
            for body in bodies[net.originals[slot]]:
                block = _moved(solution.blocks[body], np.array(step) @ small)
                pieces.append(Piece(slot, body, step, block))
        if stand_ins:
            pieces = self._with_stand_ins(pieces, stand_ins)
        by_place = {
            (net.originals[e], net.cells.split(net.steps[e])[0]): e
            for e in topology.edge_indices.tolist()
        }
        edge_slots = {}
        joints = solution.net.joints.tolist()
        for k, (edge, cell) in enumerate(self.joint_edges):
            for piece in pieces:
                if piece.body == joints[k][0]:
                    home, _ = net.cells.split(np.add(piece.step, cell))
                    edge_slots[k, piece.step] = by_place[edge, home]
        return merge(
            solution,
            pieces,
            net.cells,
            edge_slots,
            self._final_net(topology),
            mirrored=[
                body
                for body, origin in enumerate(self.origins)
                if self.is_mirrored[body]
                # Finite blocks are never mirrored.
                and isinstance(origin.block, PeriodicBlock)
                and origin.block.is_chiral
            ],
            wrap=wrap,
        )

    def _with_stand_ins(
        self, pieces: list[Piece], stand_ins: Mapping[int, Block]
    ) -> list[Piece]:
        """Exchange the blocks that are missing for what takes their place."""
        cells = self.net.cells
        at = {
            (piece.body, cells.split(piece.step)[0]): k
            for k, piece in enumerate(pieces)
        }
        changed: dict[int, Block] = {}
        for k, piece in enumerate(pieces):
            if piece.slot not in stand_ins:
                continue
            new = stand_ins[piece.slot]
            if not isinstance(new, PeriodicBlock):
                new = self._facing(piece, new, pieces, at, stand_ins)
            origin = self.origins[piece.body]
            changed[k] = _in_place_of(
                origin.block,
                piece.block,
                new,
                self.is_mirrored[piece.body],
                origin.repeats,
            )
        return [
            Piece(piece.slot, piece.body, piece.step, changed[k])
            if k in changed
            else piece
            for k, piece in enumerate(pieces)
        ]

    def _facing(
        self,
        piece: Piece,
        new: BuildingBlock,
        pieces: list[Piece],
        at: Mapping[tuple[int, tuple[int, ...]], int],
        stand_ins: Mapping[int, Block],
    ) -> BuildingBlock:
        """Return caps on those ends of a block whose neighbors are there.

        Which ends these are is only known now. Only their number was right before.
        """
        there = []
        ends = self.solution.net.ends[piece.body]
        for point, (body, theirs, image) in enumerate(ends):
            home, _ = self.net.cells.split(np.add(piece.step, image))
            other = stand_ins.get(pieces[at[body, home]].slot)
            if other is None or theirs not in other.open_ends.tolist():
                there.append(point)
        n_caps = new.n_connection_points - len(new.open_ends)
        if new.cap is None or new.replaces is None or n_caps != len(there):
            return new
        capped: BuildingBlock = cap_ends(new.replaces, new.cap, there)
        return capped

    def _final_net(self, topology: Topology) -> Topology:
        """Return a copy of the whole net with its nodes on the blocks."""
        net, cell = self.net, self.solution.cell
        blocks = self.solution.blocks
        scale = np.linalg.inv(net.cell) @ cell
        places = {
            node: topology.atoms.positions[node] @ scale for node in net.nodes
        }
        for body, origin in reversed(list(enumerate(self.origins))):
            slot = origin.slot
            if slot in places and slot not in self.strand_nodes:
                places[slot] = blocks[body].connection_points.mean(axis=0)
        for node, (body, points) in self.strand_nodes.items():
            rod = blocks[body]
            if not isinstance(rod, PeriodicBlock):
                continue
            own = rod.connection_points
            middle = own.mean(axis=0)
            along = np.linalg.pinv(rod.lattice) @ rod.lattice
            place = np.mean(
                [own[q.point] + np.array(q.image) @ cell for q in points],
                axis=0,
            )
            # On the rod itself, in the period of the node.
            shift = np.mean([q.image for q in points], axis=0) @ cell
            places[node] = middle + shift + (place - middle - shift) @ along
        return lay_net(
            topology,
            [edge[:4] for edge in read_edges(topology)],
            net.cells.vectors @ cell,
            {
                node: places[net.originals[node]] + net.steps[node] @ cell
                for node in topology.node_indices.tolist()
            },
        )


def _moved(block: Block, shift: NDArray[np.float64]) -> Block:
    """Return a copy of a block that is shifted."""
    if isinstance(block, PeriodicBlock):
        return block.transformed(np.eye(3), shift)
    copy = block.copy()
    copy.atoms.set_positions(block.atoms.positions + shift)
    return copy


def _in_place_of(
    original: Block,
    placed: Block,
    new: Block,
    is_mirrored: bool,
    repeats: list[int] | None,
) -> Block:
    """Move a block to where another one was put that had its connection points.

    Parameters
    ----------
    original, placed : BuildingBlock or PeriodicBlock
        The same block before and after it was moved.
    new : BuildingBlock or PeriodicBlock
        What lies like ``original``.
    is_mirrored : bool
        Whether ``placed`` is the mirror image.
    repeats : list of int or None
        How many of its periods a rod or sheet has.
    """
    start, end = original.atoms.positions, placed.atoms.positions
    centers = start.mean(axis=0), end.mean(axis=0)
    covariance = (start - centers[0]).T @ (end - centers[1])
    if isinstance(original, PeriodicBlock) and isinstance(
        placed, PeriodicBlock
    ):
        covariance += original.bond_vectors.T @ placed.bond_vectors
    u, _, vt = np.linalg.svd(covariance)
    if (np.linalg.det(u @ vt) < 0) != is_mirrored:
        u[:, 2] *= -1
    turn = u @ vt
    shift = centers[1] - centers[0] @ turn
    if (
        repeats is None
        or not isinstance(new, PeriodicBlock)
        or not isinstance(placed, PeriodicBlock)
    ):
        moved = new.copy()
        moved.atoms.set_positions(new.atoms.positions @ turn + shift)
        return moved
    whole = new.fitted(
        repeats, np.array(repeats)[:, np.newaxis] * new.lattice
    ).transformed(turn, shift)
    basis = np.rint(placed.lattice @ np.linalg.pinv(whole.lattice)).astype(int)
    middle = placed.connection_points.mean(axis=0)
    fitted = (
        with_lattice(whole, basis)
        .transformed(np.eye(3), -middle)
        .fitted([1] * len(repeats), placed.lattice)
        .transformed(np.eye(3), middle)
    )
    fitted.replaces, fitted.cap = new.replaces, new.cap
    return fitted


@dataclass(frozen=True, eq=False)
class _Draft:
    """A puzzle, and where each of its bodies comes from."""

    puzzle: Puzzle
    origins: list[_Origin]


@dataclass(frozen=True, eq=False)
class _Endless:
    """A rod or sheet with the ways to turn it."""

    group: _Group
    body: Body
    turns: list[Turn]
    origin: _Origin


class _Arranger(ABC):
    """What both kinds of nets have in common."""

    @abstractmethod
    def upright(self, solution: Solution) -> Solution:
        """Turn a solution as a whole to where frameworks of its kind are."""

    @abstractmethod
    def drafts(self) -> list[_Draft]:
        """Return the puzzles, each with its own way to share the bonds."""

    def __init__(
        self,
        net: _SmallNet,
        bbs: Sequence[Block | None],
        mirror: bool | None,
        check: Callable[[], None],
    ) -> None:
        """Look up which ends of edges are joined."""
        self.net, self.bbs, self.check = net, bbs, check
        self.mirror = mirror
        self.name = net.topology.name
        self.strand_edges = {
            e for e in net.edges if isinstance(bbs[e], PeriodicBlock)
        }
        # How far the axis of the rod on it is from each node.
        self.off_axis = {i: np.zeros(3) for i in net.nodes}
        self.edge_map: dict[End, tuple[End, NDArray[np.int64]]] = {}
        # The ends of edges at every node, with the directions to the other ones.
        self.at_node: defaultdict[int, list[tuple[End, NDArray[np.float64]]]]
        self.at_node = defaultdict(list)
        self.linkers: list[_Group] = []
        for e, (i, j, image, vector) in net.edges.items():
            if e in self.strand_edges:
                continue
            here = np.zeros(3, dtype=int)
            pairs = [((e, 0), (e, 1), image)]
            if bbs[e] is not None:
                pairs = [((e, 0), (e, 2), here), ((e, 3), (e, 1), image)]
                toward = unit(vector)
                self.linkers.append(
                    _Group(
                        e,
                        [(e, 2), (e, 3)],
                        np.array([-toward, toward]),
                        False,
                    )
                )
            for one, other, cell in pairs:
                self.edge_map[one] = other, cell
                self.edge_map[other] = one, -cell
            self.at_node[i].append(((e, 0), unit(vector)))
            self.at_node[j].append(((e, 1), unit(-vector)))

    def may_mirror(self, block: PeriodicBlock) -> bool:
        """Return whether the mirror image of a rod or sheet may be used."""
        if self.mirror is None:
            return not len(block.stereocenters)
        return self.mirror

    def node_group(self, slot: int) -> _Group:
        """Return the group of a finite block on a node."""
        ends, towards = zip(*self.at_node[slot], strict=True)
        return _Group(slot, list(ends), np.array(towards), False)

    def arrangements(self) -> list[_Arrangement]:
        """Return the arrangements that fit, the best one first.

        Raises
        ------
        PeriodicBuildError
            If none does.
        """
        found: list[tuple[float, int, _Draft, Wiring]] = []
        for draft in self.drafts():
            for wiring in draft.puzzle.solve():
                found.append(
                    (round(wiring.misfit, 3), len(found), draft, wiring)
                )
        found.sort(key=lambda item: item[:2])
        solved: list[_Arrangement] = []
        worst: Solution | None = None
        for _, _, draft, wiring in found[:N_SOLVED]:
            self.check()
            turns = [
                None if len(ends) == 2 and not len(rows) else turn
                for ends, rows, turn in zip(
                    wiring.net.ends,
                    wiring.net.periods,
                    wiring.turns,
                    strict=True,
                )
            ]
            solution = self.upright(
                solve(wiring.net, wiring.cell, wiring.centers, turns)
            )
            if not solution.is_joined:
                if worst is None or solution.strain < worst.strain:
                    worst = solution
                continue
            solved.append(self._arrangement(draft, wiring, solution))
        if not solved:
            if worst is None:
                raise PeriodicBuildError(
                    f"no way was found to join the blocks on {self.name}"
                )
            worst.check(self.name)
        return _ranked(solved)

    def _arrangement(
        self, draft: _Draft, wiring: Wiring, solution: Solution
    ) -> _Arrangement:
        """Collect what it takes to make a framework of a solution."""
        joint_edges = []
        for (edge, side), image in wiring.ends:
            cell = -np.array(image)
            if side == 1 or side == 3:
                cell = cell - self.net.edges[edge][2] * (side == 1)
            joint_edges.append((edge, cell))
        strand_nodes = {}
        for body, variant in enumerate(wiring.variants):
            if on_nodes := draft.origins[body].strand_nodes:
                for node, points in on_nodes[variant].items():
                    strand_nodes[node] = body, points
        return _Arrangement(
            self.net,
            solution,
            joint_edges,
            draft.origins,
            [
                origin.is_mirrored[variant]
                for origin, variant in zip(
                    draft.origins, wiring.variants, strict=True
                )
            ],
            strand_nodes,
        )

    def block_on(self, slot: int) -> Block:
        """Return the block of a slot that is not empty."""
        block = self.bbs[slot]
        if block is None:
            raise PeriodicBuildError(f"slot {slot} of {self.name} is empty")
        return block

    def reach(self, block: Block) -> float:
        """Return how far the connection points of a block are from its middle."""
        own = block.connection_points - block.connection_points.mean(axis=0)
        if isinstance(block, PeriodicBlock):
            own = own - own @ np.linalg.pinv(block.lattice) @ block.lattice
        return float(np.linalg.norm(own, axis=1).mean())

    def scale(self) -> float:
        """Return by how much the net has to grow for blocks to fit on it."""
        wanted, lengths = 0.0, 0.0
        for e, (i, j, _, vector) in self.net.edges.items():
            if e in self.strand_edges:
                continue
            wanted += self.reach(self.block_on(i)) + self.reach(
                self.block_on(j)
            )
            if (linker := self.bbs[e]) is not None:
                wanted += 2 * self.reach(linker)
            vector = vector + self.off_axis[j] - self.off_axis[i]
            lengths += float(np.linalg.norm(vector))
        return wanted / lengths

    def draft(
        self,
        endless: Sequence[_Endless],
        units: Sequence[_Group],
        shares: Mapping[int, list[list[int]]],
        *,
        cell: NDArray[np.float64],
        centers: Mapping[int, list[NDArray[np.float64]]],
        loose: NDArray[np.int64] | None = None,
    ) -> _Draft:
        """Make a puzzle of blocks and the ways to turn them.

        Parameters
        ----------
        endless : list of _Endless
            Every rod or sheet with the ways to turn it.
        units : list of _Group
            Every finite block.
        shares : dict
            For the slots of these a list with one entry per copy: how many
            connection points belong to each end.
        cell : numpy.ndarray of shape (3, 3)
        centers : dict
            For the slots of the units the place of every copy.
        loose : numpy.ndarray of int, shape (k, 3), optional
            The lattice vectors along which all blocks may be shifted against each
            other. By default, only the places along a rod may, where a linker
            holds on to it with several connection points.
        """
        bodies: list[Body] = []
        turns: list[list[Turn]] = []
        sizes: list[dict[End, int]] = []
        groups: list[_Group] = []
        members: list[list[int]] = []
        origins: list[_Origin] = []
        for each in endless:
            groups.append(each.group)
            members.append([len(bodies)])
            bodies.append(each.body)
            turns.append(each.turns)
            places = each.turns[0].places
            sizes.append({end: len(places[end]) for end in each.group.ends})
            origins.append(each.origin)
        for group in units:
            groups.append(group)
            members.append([])
            block = self.block_on(group.slot)
            divided: dict[tuple[int, ...], list[Division]] = {}
            for counts, center in zip(
                shares[group.slot], centers[group.slot], strict=True
            ):
                number = len(bodies)
                members[-1].append(number)
                bodies.append(
                    Body([block], np.zeros((0, 3), dtype=int), center)
                )
                key = tuple(counts)
                if key not in divided:
                    divided[key] = divide(block, counts, group.towards)
                turns.append(
                    [
                        Turn(
                            0,
                            matrix,
                            {
                                end: [Place(number, p) for p in points]
                                for end, points in zip(
                                    group.ends, parts, strict=True
                                )
                            },
                            misfit,
                        )
                        for parts, matrix, misfit in divided[key]
                    ]
                )
                sizes.append(dict(zip(group.ends, counts, strict=True)))
                origins.append(_Origin(group.slot, block))
        free = [
            body.periods
            if any(n > 1 for n in size.values())
            else np.zeros((0, 3), dtype=int)
            for body, size in zip(bodies, sizes, strict=True)
        ]
        puzzle = Puzzle(
            bodies,
            self._stages(groups, members, turns, sizes),
            self.edge_map,
            cell,
            free if loose is None else [loose] * len(bodies),
            self.check,
        )
        return _Draft(puzzle, origins)

    def _stages(
        self,
        groups: list[_Group],
        members: list[list[int]],
        turns: list[list[Turn]],
        sizes: list[dict[End, int]],
    ) -> list[TurnStage | BondStage]:
        """Return the choices in an order in which each has much to go by.

        Groups are added one by one, each next to one that is there: the one with
        the most edges to these.
        """
        owner = {end: g for g, group in enumerate(groups) for end in group.ends}
        partner = {end: owner[self.edge_map[end][0]] for end in owner}
        stages: list[TurnStage | BondStage] = []
        placed: list[int] = []
        while len(placed) < len(groups):
            left = [g for g in range(len(groups)) if g not in placed]
            joined = {
                g: sum(partner[end] in placed for end in groups[g].ends)
                for g in left
            }
            g = max(left, key=lambda g: (joined[g], groups[g].is_endless, -g))
            group = groups[g]
            alike = all(sizes[b] == sizes[members[g][0]] for b in members[g])
            for body in members[g]:
                stages.append(TurnStage(body, turns[body]))
                is_first = True
                for end in group.ends:
                    if partner[end] not in placed:
                        continue
                    for _ in range(sizes[body][end]):
                        stages.append(
                            BondStage(
                                end,
                                body,
                                is_first,
                                is_first
                                and alike
                                and not group.is_endless
                                and sizes[body][end] == 1,
                            )
                        )
                        is_first = False
            for end in group.ends:
                other = self.edge_map[end][0]
                if partner[end] == g and group.ends.index(
                    end
                ) < group.ends.index(other):
                    total = sum(sizes[body][end] for body in members[g])
                    stages += [BondStage(end, None)] * total
            placed.append(g)
        return stages


def _ranked(arrangements: list[_Arrangement]) -> list[_Arrangement]:
    """Sort arrangements and leave out copies."""
    order = sorted(
        range(len(arrangements)),
        key=lambda k: (
            (s := arrangements[k].solution).min_contact < CLASH_FRACTION,
            round(s.strain / SAME_STRAIN),
            round(-s.min_contact / SAME_CONTACT),
            round(abs(np.linalg.det(s.cell))),
            k,
        ),
    )
    kept: list[_Arrangement] = []
    for k in order:
        found = arrangements[k].solution
        if not any(_are_same(found, other.solution) for other in kept):
            kept.append(arrangements[k])
    return kept


def _are_same(one: Solution, other: Solution) -> bool:
    """Return whether two solutions are most likely the same."""
    volumes = [abs(np.linalg.det(s.cell)) for s in (one, other)]
    return (
        abs(one.strain - other.strain) < SAME_ARRANGEMENT * max(1.0, one.strain)
        and abs(one.min_contact - other.min_contact) < SAME_ARRANGEMENT
        and abs(volumes[0] / volumes[1] - 1.0) < SAME_ARRANGEMENT
    )


# --- Layers and chains --------------------------------------------------------


# The ways to turn a rod that give each of its neighbors as many connection points
# as the numbers say.
type _Kind = tuple[tuple[int, ...], list[Orientation]]


class _AlongBlocks(_Arranger):
    """Parallel rods or sheets with finite blocks between them."""

    def __init__(
        self,
        net: _SmallNet,
        bbs: Sequence[Block | None],
        mirror: bool | None,
        check: Callable[[], None],
    ) -> None:
        """Give all rods or sheets a common period."""
        super().__init__(net, bbs, mirror, check)
        rank = net.topology.periodicity
        self.loose = [2] if rank == 2 else [0, 1]
        self.net_axes = [k for k in range(3) if k not in self.loose]
        if self.strand_edges:
            raise PeriodicBuildError(
                f"edge slot {min(self.strand_edges)} of {self.name} holds a "
                "rod or sheet. In a net that does not repeat in three "
                "directions, they belong on nodes only"
            )
        # The rods or sheets as they were given.
        self.given = {
            i: block
            for i in net.nodes
            if isinstance(block := bbs[i], PeriodicBlock)
        }
        self.endless = list(self.given)
        for i, block in self.given.items():
            if block.periodicity != 3 - rank:
                raise PeriodicBuildError(
                    f"the net {self.name} repeats in {rank} direction(s), so "
                    f"blocks on its nodes are finite or repeat in the other "
                    f"{3 - rank}, but {block!r} on node slot {i} repeats in "
                    f"{block.periodicity}"
                )
        self.blocks, self.strains = with_common_period(self.given)

    def upright(self, solution: Solution) -> Solution:
        """Turn rods along the third axis, and sheets into the plane of two."""
        cell = solution.cell
        if len(self.loose) == 1:
            turn = onto_lattice(cell[[2]], np.array([[0.0, 0.0, 1.0]]))
        else:
            x = unit(cell[0])
            z = unit(np.cross(cell[0], cell[1]))
            turn = np.array([x, np.cross(z, x), z]).T
        return solution.turned(turn)

    def drafts(self) -> list[_Draft]:
        """Return a puzzle for every way to spread the bonds of the rods."""
        poses = {}
        for i in self.endless:
            towards = np.array([vector for _, vector in self.at_node[i]])
            towards[:, list(self.loose)] = 0.0
            kinds = defaultdict(list)
            for pose in find_orientations(
                self.blocks[i],
                towards,
                mirror=self.may_mirror(self.given[i]),
                slot=i,
                check=self.check,
            ):
                kinds[tuple(map(len, pose.ports))].append(pose)
            poses[i] = list(kinds.items())
        drafts: list[_Draft] = []
        error: PeriodicBuildError | None = None
        for spread in itertools.islice(
            itertools.product(*poses.values()), MAX_SPREADS
        ):
            try:
                drafts.append(self._draft_of(spread))
            except PeriodicBuildError as reason:
                error = error or reason
        if not drafts and error is not None:
            raise error
        return drafts

    def _draft_of(self, spread: tuple[_Kind, ...]) -> _Draft:
        """Return the puzzle for one spread of the bonds of the rods."""
        known = {
            end: size
            for i, (sizes, _) in zip(self.endless, spread, strict=True)
            for (end, _), size in zip(self.at_node[i], sizes, strict=True)
        }
        units = [
            self.node_group(i) for i in self.net.nodes if i not in self.endless
        ] + self.linkers
        # A sheet that is repeated has cells of another shape, and nothing says
        # which.
        most = MAX_REPEATS if len(self.loose) == 1 else 1
        error: PeriodicBuildError | None = None
        for times in range(1, most + 1):
            try:
                shares = self._shares(
                    units, {end: times * size for end, size in known.items()}
                )
                break
            except PeriodicBuildError as reason:
                error = error or reason
                if times == most:
                    raise error from None

        scale, topology = self.scale(), self.net.topology
        flat = np.eye(3) * scale
        flat[self.loose, self.loose] = 0.0
        cell = self.net.cell @ flat
        lattice = times * self.blocks[self.endless[0]].lattice
        cell[list(self.loose)] = lattice
        places = topology.atoms.positions @ flat
        endless = []
        for number, (i, (_, poses)) in enumerate(
            zip(self.endless, spread, strict=True)
        ):
            endless.append(
                self._rod(number, i, poses, times, lattice, places[i])
            )
        centers = {}
        for group in units:
            slot, copies = group.slot, shares[group.slot]
            place = places[slot]
            if slot in self.net.edges:
                i, *_, vector = self.net.edges[slot]
                place = places[i] + vector @ flat / 2
            centers[slot] = [
                place + k / len(copies) * lattice[0] for k in range(len(copies))
            ]
        return self.draft(
            endless,
            units,
            shares,
            cell=cell,
            centers=centers,
            loose=np.eye(3, dtype=int)[list(self.loose)],
        )

    def _rod(
        self,
        number: int,
        slot: int,
        poses: list[Orientation],
        times: int,
        lattice: NDArray[np.float64],
        center: NDArray[np.float64],
    ) -> _Endless:
        """Return a rod or sheet with the ways to turn it."""
        block = self.blocks[slot]
        n = block.n_connection_points
        repeats = [times] * len(lattice)
        if times > 1:
            block = block.fitted(repeats, lattice)
        variants, turns, is_mirrored = [], [], []
        for k, pose in enumerate(poses):
            whole = block.lattice @ pose.matrix @ np.linalg.pinv(block.lattice)
            variant, matrix = as_rotation(
                block, pose.matrix, np.rint(whole).astype(int)
            )
            variants.append(variant)
            is_mirrored.append(bool(np.linalg.det(pose.matrix) < 0))
            turns.append(
                Turn(
                    k,
                    matrix,
                    {
                        end: [
                            Place(number, p + n * copy)
                            for copy in range(times)
                            for p in port
                        ]
                        for (end, _), port in zip(
                            self.at_node[slot], pose.ports, strict=True
                        )
                    },
                    # The best one comes first, by a margin that is not known.
                    0.01 * k,
                )
            )
        ends, towards = zip(*self.at_node[slot], strict=True)
        given = np.linalg.norm(self.given[slot].lattice, axis=1)
        common = np.linalg.norm(lattice, axis=1)
        return _Endless(
            _Group(slot, list(ends), np.array(towards), True),
            Body(variants, np.eye(3, dtype=int)[list(self.loose)], center),
            turns,
            _Origin(
                slot,
                block,
                np.rint(common / given).astype(int).tolist(),
                is_mirrored,
            ),
        )

    def _shares(
        self, units: Sequence[_Group], known: Mapping[End, int]
    ) -> dict[int, list[list[int]]]:
        """Find out how many copies of each finite block there are per period.

        Parameters
        ----------
        units : list of _Group
        known : dict
            For the ends at rods or sheets, how many bonds they have per period.

        Returns
        -------
        dict
            For every slot a list with one entry per copy: how many of its
            connection points belong to each end.

        Raises
        ------
        PeriodicBuildError
            If no whole number of copies uses every connection point once.
        """
        bonds = dict(known)
        for end, size in known.items():
            other = self.edge_map[end][0]
            if bonds.setdefault(other, size) != size:
                raise PeriodicBuildError(
                    f"on edge slot {end[0]} of {self.name}, blocks with {size} "
                    f"and {bonds[other]} connection points per period face "
                    "each other"
                )
        shares: dict[int, list[list[int]]] = {}
        left = list(units)
        while left:
            group = next(
                (g for g in left if all(end in bonds for end in g.ends)), None
            )
            if group is None:
                group = next(
                    (g for g in left if any(end in bonds for end in g.ends)),
                    None,
                )
                if group is None:
                    raise PeriodicBuildError(
                        f"the blocks on slots {[g.slot for g in left]} of "
                        f"{self.name} are not joined to any rod or sheet"
                    )
                self._assume_even(group, bonds)
            left.remove(group)
            shares[group.slot] = self._share(group, bonds)
            for end in group.ends:
                other = self.edge_map[end][0]
                if bonds.setdefault(other, bonds[end]) != bonds[end]:
                    raise PeriodicBuildError(
                        f"on edge slot {end[0]} of {self.name}, blocks with "
                        f"{bonds[end]} and {bonds[other]} connection points "
                        "per period face each other"
                    )
        return shares

    def _assume_even(self, group: _Group, bonds: dict[End, int]) -> None:
        """Give a block the same number of bonds to each of its neighbors."""
        block = self.block_on(group.slot)
        rest = block.n_connection_points % len(group.ends)
        known = {bonds[end] for end in group.ends if end in bonds}
        if rest or len(known) > 1:
            raise PeriodicBuildError(
                f"{block.name} on slot {group.slot} of {self.name} has "
                f"{block.n_connection_points} connection points for "
                f"{len(group.ends)} neighbors, and it does not follow from the "
                "net how many belong to each"
            )
        for end in group.ends:
            bonds.setdefault(end, *known)

    def _share(
        self, group: _Group, bonds: Mapping[End, int]
    ) -> list[list[int]]:
        """Divide the bonds of a finite block among its copies."""
        block = self.block_on(group.slot)
        size, wanted = block.n_connection_points, [bonds[e] for e in group.ends]
        copies, rest = divmod(sum(wanted), size) if size else (0, 1)
        if rest or not copies:
            raise PeriodicBuildError(
                f"{block.name} on slot {group.slot} of {self.name} has {size} "
                f"connection points, but its neighbors offer {sum(wanted)} per "
                f"period, {wanted} on its edges; this has to be a multiple"
            )
        shares = [[n // copies for n in wanted] for _ in range(copies)]
        # What is left goes to one copy after the other.
        turn = 0
        for k, n in enumerate(wanted):
            for _ in range(n % copies):
                shares[turn % copies][k] += 1
                turn += 1
        return shares

    def _arrangement(
        self, draft: _Draft, wiring: Wiring, solution: Solution
    ) -> _Arrangement:
        """Add the strain of the common period."""
        found = super()._arrangement(draft, wiring, solution)
        for body, origin in enumerate(found.origins):
            if origin.slot in self.strains:
                solution.strains[body] += self.strains[origin.slot]
        return found


# --- Nets in three directions -------------------------------------------------


class _Strand(NamedTuple):
    """Nodes that are joined without end, and how they repeat."""

    slots: list[int]
    piece: Component


class _LaidRod(NamedTuple):
    """The block of a strand, and how many periods of it one of the strand has."""

    strand: _Strand
    block: PeriodicBlock
    times: int


class _OnStrands(_Arranger):
    """Rods on strands of a net that repeats in three directions."""

    def __init__(
        self,
        net: _SmallNet,
        bbs: Sequence[Block | None],
        mirror: bool | None,
        check: Callable[[], None],
    ) -> None:
        """Find the strands."""
        if not any(isinstance(bbs[e], PeriodicBlock) for e in net.edges):
            bbs = _mark_strands(net, bbs)
        super().__init__(net, bbs, mirror, check)
        # The rods or sheets on nodes.
        self.held = {
            i: block
            for i in net.nodes
            if isinstance(block := bbs[i], PeriodicBlock)
        }
        for e in sorted(self.strand_edges):
            for i in net.edges[e][:2]:
                if i not in self.held:
                    name = self.block_on(e).name
                    raise PeriodicBuildError(
                        f"edge slot {e} of {self.name} holds {name}, "
                        f"which goes on without end, but the block on node slot "
                        f"{i} at its end is finite"
                    )
        self.strands = _strands(net, list(self.held), self.strand_edges)
        for slots, piece in self.strands:
            positions = (
                net.topology.atoms.positions[slots] + piece.cells @ net.cell
            )
            offsets = positions.mean(axis=0) - positions
            rows = piece.lattice @ net.cell
            offsets = offsets - offsets @ np.linalg.pinv(rows) @ rows
            self.off_axis |= dict(zip(slots, offsets, strict=True))

    def upright(self, solution: Solution) -> Solution:
        """Turn a solution as a whole, so that it is only stretched against the net."""
        change = np.linalg.inv(self.net.cell) @ solution.cell
        left, _, right = np.linalg.svd(change)
        return solution.turned((left @ right).T)

    def drafts(self) -> list[_Draft]:
        """Return the puzzle, of which there is one."""
        topology = self.net.topology
        laid = [self._block_of(strand) for strand in self.strands]
        units = [
            self.node_group(i) for i in self.net.nodes if i not in self.held
        ] + self.linkers
        shares = {}
        for group in units:
            block = self.block_on(group.slot)
            wanted = [_bonds_on(self.bbs[end[0]]) for end in group.ends]
            if block.n_connection_points != sum(wanted):
                raise PeriodicBuildError(
                    f"{block.name} on slot {group.slot} of {self.name} has "
                    f"{block.n_connection_points} connection points, but its "
                    f"{len(wanted)} edges need {sum(wanted)}"
                )
            shares[group.slot] = [wanted]
        scale = self._stretch(laid)
        cell = self.net.cell @ scale
        places = topology.atoms.positions @ scale
        centers = {}
        for group in units:
            if group.slot in self.net.edges:
                i, *_, vector = self.net.edges[group.slot]
                centers[group.slot] = [places[i] + vector @ scale / 2]
            else:
                centers[group.slot] = [places[group.slot]]
        return [
            self.draft(
                [self._rod(k, rod, cell, places) for k, rod in enumerate(laid)],
                units,
                shares,
                cell=cell,
                centers=centers,
            )
        ]

    def _block_of(self, strand: _Strand) -> _LaidRod:
        """Find the block of a strand and how many periods of it are needed."""
        slots, piece = strand
        block = self.held[slots[0]]
        numbers = number_blocks(
            [self.bbs[i] for i in slots]
            + [
                self.bbs[e]
                for e in self.strand_edges
                if self.net.edges[e][0] in slots
            ]
        )
        if len(set(numbers)) > 1:
            raise PeriodicBuildError(
                f"the strand of {self.name} through node slot {slots[0]} holds "
                "different rods; all its nodes and edges need the same"
            )
        if block.periodicity != piece.periodicity:
            raise PeriodicBuildError(
                f"{block.name} repeats in {block.periodicity} direction(s), but "
                f"the edges of {self.name} that it is put on go on in "
                f"{piece.periodicity}"
            )
        if piece.copies != 1:
            raise PeriodicBuildError(
                f"the strands of {self.name} through node slot {slots[0]} are "
                "wound around each other, which rods cannot be"
            )
        offered = _n_bonds(self.net, self.bbs, slots, self.strand_edges)
        n = block.n_connection_points
        times, rest = divmod(offered, n)
        if rest or (times > 1 and block.periodicity > 1):
            raise PeriodicBuildError(
                f"{block.name} has {n} connection points per period, but the "
                f"strand of {self.name} through node slot {slots[0]} has "
                f"{offered} bonds per period along its edges; the block has to "
                "have as many or a part of them. If it has more, repeat the net "
                "along the strand"
            )
        return _LaidRod(strand, block, times)

    def _stretch(self, laid: list[_LaidRod]) -> NDArray[np.float64]:
        """Return the matrix that gives the net about the size it will have."""
        scale = self.scale() if self.edge_map else 1.0
        ratios, axes = [], []
        for (_, piece), block, times in laid:
            rows = piece.lattice @ self.net.cell
            lengths = times * np.linalg.norm(block.lattice, axis=1)
            ratios.append(np.mean(lengths / np.linalg.norm(rows, axis=1)))
            axes.append(np.linalg.pinv(rows) @ rows)
        if np.abs(np.array(axes) - axes[0]).max() < 1e-3:
            along = np.mean(ratios) * axes[0]
            change: NDArray[np.float64]
            change = scale * (np.eye(3) - axes[0]) + along
            return change
        # Rods in all directions leave no choice.
        return float(np.mean(ratios)) * np.eye(3)

    def _rod(
        self,
        number: int,
        laid: _LaidRod,
        cell: NDArray[np.float64],
        places: NDArray[np.float64],
    ) -> _Endless:
        """Return a rod with the ways to lay it on its strand."""
        (slots, piece), block, times = laid
        repeats = [times] * block.periodicity
        block = block.fitted(repeats, times * block.lattice)
        ends, points, nodes = [], [], []
        directions, homes = [], []
        for i, home in zip(slots, piece.cells, strict=True):
            for end, vector in self.at_node[i]:
                for _ in range(_bonds_on(self.bbs[end[0]])):
                    ends.append(end)
                    homes.append(home)
                    points.append(places[i] + home @ cell)
                    directions.append(vector)
                    nodes.append(i)
        towards, cells = np.array(directions), np.array(homes)
        poses = find_poses(
            block,
            np.array(points),
            towards,
            piece.lattice @ cell,
            self.may_mirror(block),
            ALONG if len(set(ends)) == len(ends) else SPREAD,
        )[:N_POSES]
        turns, strand_nodes = [], []
        for k, pose in enumerate(poses):
            images = -(cells + pose.steps @ piece.lattice)
            offered = [
                Place(number, int(p), tuple(image.tolist()))
                for p, image in zip(pose.points, images, strict=True)
            ]
            at_end = defaultdict(list)
            for end, place in zip(ends, offered, strict=True):
                at_end[end].append(place)
            turns.append(
                Turn(
                    k,
                    pose.turn,
                    at_end,
                    pose.misfit,
                )
            )
            on_node = defaultdict(list)
            for node, place in zip(nodes, offered, strict=True):
                on_node[node].append(place)
            strand_nodes.append(dict(on_node))
        return _Endless(
            _Group(slots[0], list(dict.fromkeys(ends)), towards, True),
            Body([p.block for p in poses], piece.lattice, poses[0].center),
            turns,
            _Origin(
                slots[0],
                block,
                repeats,
                [pose.is_mirrored for pose in poses],
                strand_nodes,
            ),
        )


def _strands(
    net: _SmallNet, nodes: list[int], edges: Iterable[int]
) -> list[_Strand]:
    """Return the strands or layers that some edges of a net form."""
    number = {slot: k for k, slot in enumerate(nodes)}
    ends = [
        (number[net.edges[e][0]], number[net.edges[e][1]])
        for e in sorted(edges)
    ]
    images = [net.edges[e][2] for e in sorted(edges)]
    graph = PeriodicGraph(
        len(nodes),
        np.array(ends, dtype=int).reshape(-1, 2),
        np.array(images, dtype=int).reshape(-1, 3),
    )
    return [
        _Strand([nodes[k] for k in piece.vertices.tolist()], piece)
        for piece in components(graph)
    ]


def find_strands(
    topology: Topology,
    node_types: Collection[int] | None = None,
    periodicity: int = 1,
) -> dict[tuple[int, ...], tuple[int, ...]]:
    """Find the edges of a net on which rods or sheets can lie.

    In a net whose nodes are points of extension, a rod lies on nodes and the edges
    between them that go on in one direction without end. This tells which classes
    of edges these can be, for the ``edge_bbs`` of
    :meth:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder.build_by_type`.

    Parameters
    ----------
    topology : Topology
        A net that repeats in three directions.
    node_types : iterable of int, optional
        The types of the nodes that lie on them, by default all.
    periodicity : int, optional
        1 for rods, 2 for sheets.

    Returns
    -------
    dict
        Maps tuples of edge classes, the negative numbers in
        ``topology.node_types``, to the numbers of connection points per period that
        a rod needs there. Choices of fewer classes come first.

    Examples
    --------
    >>> import pormake as pm
    >>> from pormake.rods_sheets.mixed_nets import find_strands
    >>> find_strands(pm.Database().get_topo("pcu"))
    {}
    """
    net = _SmallNet.of(topology, [None] * topology.n_slots, smallest=False)
    types = topology.node_types
    nodes = [
        i for i in net.nodes if node_types is None or types[i] in node_types
    ]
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
    net: _SmallNet, nodes: list[int], edges: Iterable[int], periodicity: int
) -> list[list[int]]:
    """Return the slots of the nodes of each strand if a rod can lie on all of them.

    ``periodicity`` is 2 for sheets.
    """
    strands = _strands(net, nodes, edges)
    if any(
        piece.periodicity != periodicity or piece.copies != 1
        for _, piece in strands
    ):
        return []
    return [slots for slots, _ in strands]


def _bonds_beside(
    net: _SmallNet, strands: list[list[int]], edges: Collection[int]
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
    net = _SmallNet.of(topology, [None] * topology.n_slots, smallest=False)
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


def _mark_strands(
    net: _SmallNet, bbs: Sequence[Block | None]
) -> list[Block | None]:
    """Put rods on the edges between their nodes if there is one way to do so."""
    topology = net.topology
    types = topology.node_types
    held = {
        i: block
        for i in net.nodes
        if isinstance(block := bbs[i], PeriodicBlock)
    }
    labels = dict(zip(held, number_blocks(held.values()), strict=True))
    block = next(iter(held.values()))
    choices = find_strands(
        topology, {int(types[i]) for i in held}, block.periodicity
    )
    empty = {
        e
        for e, (i, j, *_) in net.edges.items()
        if bbs[e] is None and i in labels and j in labels
    }
    fitting = []
    for chosen in choices:
        edges = {e for e in net.edges if types[e] in chosen}
        if edges <= empty and all(
            len({labels[i] for i in slots}) == 1
            and piece.periodicity == held[slots[0]].periodicity
            and _n_bonds(net, bbs, slots, edges)
            % held[slots[0]].n_connection_points
            == 0
            for slots, piece in _strands(net, list(held), edges)
        ):
            fitting.append(edges)
    if len(fitting) > 1:
        # Edges without a linker between two rods most likely belong to a rod.
        fitting = [edges for edges in fitting if edges == empty] or fitting
    if len(fitting) != 1:
        text = ", ".join(
            f"{list(chosen)} for {' or '.join(map(str, sizes))} connection "
            "points per period"
            for chosen, sizes in choices.items()
        )
        raise PeriodicBuildError(
            f"it is not clear on which edges of {topology.name} {block.name} "
            f"with {block.n_connection_points} connection points lies. Give it "
            "for these edges as well as for the nodes. "
            + (
                f"These classes of edges go on without end: {text}"
                if text
                else "But no edges of this net go on without end in "
                f"{block.periodicity} direction(s) only"
            )
        )
    marked = list(bbs)
    for e in fitting[0]:
        marked[e] = marked[net.edges[e].first]
    return marked


def _n_bonds(
    net: _SmallNet,
    bbs: Sequence[Block | None],
    slots: Collection[int],
    strand: Collection[int],
) -> int:
    """Return how many bonds the edges beside a strand have per period."""
    return sum(
        ((i in slots) + (j in slots)) * _bonds_on(bbs[e])
        for e, (i, j, *_) in net.edges.items()
        if e not in strand
    )


def _bonds_on(linker: Block | None) -> int:
    """Return how many bonds an edge with a linker has at each of its ends.

    A linker may hold on to a block with more than one connection point.
    """
    return 1 if linker is None else linker.n_connection_points // 2
