"""Lay rods and sheets on the strands and layers of a net in three directions."""

from collections import defaultdict
from collections.abc import Callable, Collection, Sequence
from typing import NamedTuple, override

import numpy as np
from numpy.typing import NDArray

from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.repeats import number_blocks
from .arranger import Arranger, Draft, Endless, Group
from .block_net import PeriodicBuildError, Solution
from .mixed_arrangement import Origin
from .poses import ALONG, find_poses
from .small_net import SmallNet, Strand, strands_of
from .strand_choices import find_strands
from .wiring import Body, Place, Turn

# Ways to lay a rod on its strand that are tried, the best ones.
N_POSES = 12

# Replaces ALONG where a linker holds on to a rod with several connection points. All
# belong to one node of the net, but they are spread along the rod.
SPREAD = 0.2


class _LaidRod(NamedTuple):
    """The block of a strand, and how many periods of it one of the strand has."""

    strand: Strand
    block: PeriodicBlock
    times: int


class OnStrands(Arranger):
    """Rods on strands of a net that repeats in three directions."""

    def __init__(
        self,
        net: SmallNet,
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
                        f"edge slot {e} of {self.name} holds {name}, which is "
                        f"infinite, but the block on node slot {i} at its end "
                        "is finite"
                    )
        self.strands = strands_of(net, list(self.held), self.strand_edges)
        for slots, piece in self.strands:
            positions = (
                net.topology.atoms.positions[slots] + piece.cells @ net.cell
            )
            offsets = positions.mean(axis=0) - positions
            rows = piece.lattice @ net.cell
            offsets = offsets - offsets @ np.linalg.pinv(rows) @ rows
            self.off_axis |= dict(zip(slots, offsets, strict=True))

    @override
    def upright(self, solution: Solution) -> Solution:
        """Turn a solution as a whole, so that it is only stretched against the net."""
        change = np.linalg.inv(self.net.cell) @ solution.cell
        left, _, right = np.linalg.svd(change)
        return solution.turned((left @ right).T)

    @override
    def drafts(self) -> list[Draft]:
        """Return the puzzle, of which there is one."""
        topology = self.net.topology
        laid = [self._block_of(strand) for strand in self.strands]
        units = [
            self.node_group(i) for i in self.net.nodes if i not in self.held
        ] + self.linkers
        shares = {}
        for group in units:
            block = self.block_on(group.slot)
            wanted = [bonds_on(self.bbs[end[0]]) for end in group.ends]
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
                i, _, _, vector = self.net.edges[group.slot]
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

    def _block_of(self, strand: Strand) -> _LaidRod:
        """Find the block of a strand and how many periods of it are needed."""
        slots, piece = strand
        block = self.held[slots[0]]
        numbers = number_blocks(
            [self.bbs[i] for i in slots]
            + [
                self.bbs[e]
                for e in self.strand_edges
                if self.net.edges[e].first in slots
            ]
        )
        if len(set(numbers)) > 1:
            raise PeriodicBuildError(
                f"the strand of {self.name} through node slot {slots[0]} "
                "holds different rods; all its nodes and edges need the same "
                "rod"
            )
        if block.periodicity != piece.periodicity:
            raise PeriodicBuildError(
                f"{block.name} repeats in {block.periodicity} direction(s), "
                f"but the edges of {self.name} that it is placed on repeat in "
                f"{piece.periodicity} direction(s)"
            )
        if piece.copies != 1:
            raise PeriodicBuildError(
                f"the strands of {self.name} through node slot {slots[0]} are "
                "wound around each other, which rods cannot be"
            )
        offered = _n_bonds(self.net, self.bbs, slots, self.strand_edges)
        n = block.n_connection_points
        times, rest = divmod(offered, n)
        if block.periodicity == 2 and n != offered:
            raise PeriodicBuildError(
                f"{block.name} has {n} connection points per period, but a "
                f"sheet on {self.name} through node slot {slots[0]} needs "
                f"exactly {offered}, one for each bond of the layer"
            )
        if rest:
            raise PeriodicBuildError(
                f"{block.name} has {n} connection points per period, but the "
                f"strand of {self.name} through node slot {slots[0]} has "
                f"{offered} bonds per period along its edges; the block must "
                "have this number of connection points or a divisor of it. If "
                "it has more, repeat the net along the strand"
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
    ) -> Endless:
        """Return a rod with the ways to lay it on its strand."""
        (slots, piece), block, times = laid
        repeats = [times] * block.periodicity
        block = block.fitted(repeats, times * block.lattice)
        ends, points, nodes = [], [], []
        directions, homes = [], []
        for i, home in zip(slots, piece.cells, strict=True):
            for end, vector in self.at_node[i]:
                for _ in range(bonds_on(self.bbs[end[0]])):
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
            self.check,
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
        return Endless(
            Group(slots[0], list(dict.fromkeys(ends)), towards, True),
            Body([p.block for p in poses], piece.lattice, poses[0].center),
            turns,
            Origin(
                slots[0],
                block,
                repeats,
                [pose.is_mirrored for pose in poses],
                strand_nodes,
            ),
        )


def _mark_strands(
    net: SmallNet, bbs: Sequence[Block | None]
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
            for slots, piece in strands_of(net, list(held), edges)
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
            "for those edges as well as for the nodes. "
            + (
                f"These edge classes form infinite strands: {text}"
                if text
                else "But no edges of this net repeat in "
                f"{block.periodicity} direction(s) only"
            )
        )
    marked = list(bbs)
    for e in fitting[0]:
        marked[e] = marked[net.edges[e].first]
    return marked


def _n_bonds(
    net: SmallNet,
    bbs: Sequence[Block | None],
    slots: Collection[int],
    strand: Collection[int],
) -> int:
    """Return how many bonds the edges beside a strand have per period."""
    return sum(
        ((i in slots) + (j in slots)) * bonds_on(bbs[e])
        for e, (i, j, *_) in net.edges.items()
        if e not in strand
    )


def bonds_on(linker: Block | None) -> int:
    """Return how many bonds an edge with a linker has at each of its ends.

    A linker may hold on to a block with more than one connection point.
    """
    return 1 if linker is None else linker.n_connection_points // 2
