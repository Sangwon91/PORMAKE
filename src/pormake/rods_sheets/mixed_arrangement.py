"""Turn blocks that were joined on a net into a framework in the cell of that net."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..assembly.capping import cap_ends
from ..assembly.framework import Framework
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import PeriodicBlock
from ..nets.repeats import read_edges
from ..nets.topology import Topology
from .block_framework import Piece, lay_net, merge
from .block_net import Block, Solution
from .poses import with_lattice
from .small_net import SmallNet
from .wiring import Place


@dataclass(frozen=True, eq=False)
class Origin:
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
class Arrangement:
    """A solution, and what it takes to turn it into a framework.

    Attributes
    ----------
    net : SmallNet
    solution : Solution
    joint_edges : list of (int, numpy.ndarray)
        For every joint its edge, and the cell of the first node of that edge, seen
        from the first block of the joint.
    origins : list of Origin
        Where every body comes from.
    is_mirrored : list of bool
        For every body whether it is the mirror image of its original.
    strand_nodes : dict
        For the nodes of strands, the connection points of the rod that belong
        there: its body and a list of :class:`~pormake.rods_sheets.wiring.Place`.
    """

    net: SmallNet
    solution: Solution
    joint_edges: list[tuple[int, NDArray[np.int64]]]
    origins: list[Origin]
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
            # A rod or sheet can have several periods of the block that is missing.
            if other is None or (
                theirs % other.n_connection_points
                not in other.open_ends.tolist()
            ):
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
