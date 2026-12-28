"""Find the ways to join rods, sheets and finite blocks that share a net.

:class:`Arranger` holds what layers, chains and nets in three directions have in
common. It wants to know from its subclasses how often each block is there, and in
which ways a rod or sheet may be turned.
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..assembly.contacts import CLASH_FRACTION
from ..assembly.twist import STRETCH_WEIGHT, unit
from ..blocks.periodic_block import Block, PeriodicBlock
from .block_net import PeriodicBuildError, Solution, solve
from .mixed_arrangement import Arrangement, Origin
from .periodic_joints import ranked
from .small_net import SmallNet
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
    Work,
    WorkLimit,
    divide,
)

# Two arrangements are the same if their strains, their closest contacts and
# their volumes (relative) agree this well.
SAME_ARRANGEMENT = 1e-3

# Closest contacts say which of two equally good arrangements comes first if they
# differ by more than this (relative to the van der Waals radii).
SAME_CONTACT = 0.01

# Strains that are equally good.
SAME_STRAIN = 1e-2


# Every edge has up to four ends: 0 is at its first node, 1 at its second one, 2 is
# the side of its linker towards the first node, and 3 that towards the second.


@dataclass(frozen=True, eq=False)
class Group:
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
class Draft:
    """A puzzle, and where each of its bodies comes from."""

    puzzle: Puzzle
    origins: list[Origin]


@dataclass(frozen=True, eq=False)
class Endless:
    """A rod or sheet with the ways to turn it."""

    group: Group
    body: Body
    turns: list[Turn]
    origin: Origin


class Arranger(ABC):
    """What both kinds of nets have in common."""

    @abstractmethod
    def upright(self, solution: Solution) -> Solution:
        """Turn a solution as a whole to where frameworks of its kind are."""

    @abstractmethod
    def drafts(self) -> list[Draft]:
        """Return the puzzles, each with its own way to share the bonds."""

    def __init__(
        self,
        net: SmallNet,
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
        self.linkers: list[Group] = []
        for e, (i, j, image, vector) in net.edges.items():
            if e in self.strand_edges:
                continue
            here = np.zeros(3, dtype=int)
            pairs = [((e, 0), (e, 1), image)]
            if bbs[e] is not None:
                pairs = [((e, 0), (e, 2), here), ((e, 3), (e, 1), image)]
                toward = unit(vector)
                self.linkers.append(
                    Group(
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

    def node_group(self, slot: int) -> Group:
        """Return the group of a finite block on a node."""
        ends, towards = zip(*self.at_node[slot], strict=True)
        return Group(slot, list(ends), np.array(towards), False)

    def _work(self) -> Work | None:
        """Limit the beam where every finite block bonds directly to rods."""
        if self.net.topology.periodicity != 2:
            return None
        rods = {
            i for i in self.net.nodes if isinstance(self.bbs[i], PeriodicBlock)
        }
        for edge, (i, j, _, _) in self.net.edges.items():
            if i in rods and j in rods:
                continue
            if self.bbs[edge] is not None or not {i, j} & rods:
                return None
        return Work()

    def arrangements(self) -> list[Arrangement]:
        """Return the arrangements that fit, the best one first.

        Raises
        ------
        PeriodicBuildError
            If none does.
        """
        found: list[tuple[Draft, Wiring]] = []
        # Whole groups of cut bonds give another way to wire a layer.
        # Keep completed drafts if the next one has too many choices.
        work = self._work()
        for draft in self.drafts():
            try:
                wirings = draft.puzzle.solve(work)
            except WorkLimit:
                if not found:
                    raise
                break
            found.extend((draft, wiring) for wiring in wirings)
        order = ranked(
            found,
            (lambda pair: pair[1].misfit + pair[1].strangeness, 1e-3),
            (lambda pair: pair[1].changes[0], 0),
            (lambda pair: pair[1].changes[1], 0),
        )
        solved: list[Arrangement] = []
        worst: Solution | None = None
        for draft, wiring in order[:N_SOLVED]:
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
        return best_first(solved)

    def _arrangement(
        self, draft: Draft, wiring: Wiring, solution: Solution
    ) -> Arrangement:
        """Collect what it takes to make a framework of a solution."""
        joint_edges = []
        for (edge, side), image in wiring.ends:
            cell = -np.array(image)
            if side == 1 or side == 3:
                cell = cell - self.net.edges[edge].image * (side == 1)
            joint_edges.append((edge, cell))
        strand_nodes = {}
        for body, variant in enumerate(wiring.variants):
            if on_nodes := draft.origins[body].strand_nodes:
                for node, points in on_nodes[variant].items():
                    strand_nodes[node] = body, points
        return Arrangement(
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
        """Return how far the connection points of a block are from its middle.

        For a rod it is the distance from its axis.
        """
        own = block.connection_points - block.connection_points.mean(axis=0)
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
        endless: Sequence[Endless],
        units: Sequence[Group],
        shares: Mapping[int, list[list[int]]],
        *,
        cell: NDArray[np.float64],
        centers: Mapping[int, list[NDArray[np.float64]]],
        loose: NDArray[np.int64] | None = None,
    ) -> Draft:
        """Make a puzzle of blocks and the ways to turn them.

        Parameters
        ----------
        endless : list of Endless
            Every rod or sheet with the ways to turn it.
        units : list of Group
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
        groups: list[Group] = []
        members: list[list[int]] = []
        origins: list[Origin] = []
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
                origins.append(Origin(group.slot, block))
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
        return Draft(puzzle, origins)

    def _stages(
        self,
        groups: list[Group],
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


def best_first(arrangements: list[Arrangement]) -> list[Arrangement]:
    """Sort arrangements and leave out copies."""
    order = ranked(
        arrangements,
        (lambda a: a.solution.min_contact < CLASH_FRACTION, 0),
        (
            lambda a: (
                a.solution.strain + STRETCH_WEIGHT * a.solution.strangeness
            ),
            SAME_STRAIN,
        ),
        (lambda a: -a.solution.min_contact, SAME_CONTACT),
        (lambda a: a.solution.changes[0], 0),
        (lambda a: a.solution.changes[1], 0),
        (lambda a: abs(np.linalg.det(a.solution.cell)), 1.0),
    )
    kept: list[Arrangement] = []
    for found in order:
        if not any(_are_same(found.solution, other.solution) for other in kept):
            kept.append(found)
    return kept


def _are_same(one: Solution, other: Solution) -> bool:
    """Return whether two solutions are most likely the same."""
    volumes = [abs(np.linalg.det(s.cell)) for s in (one, other)]
    return (
        abs(one.strain - other.strain) < SAME_ARRANGEMENT * max(1.0, one.strain)
        and abs(one.min_contact - other.min_contact) < SAME_ARRANGEMENT
        and abs(volumes[0] / volumes[1] - 1.0) < SAME_ARRANGEMENT
    )
