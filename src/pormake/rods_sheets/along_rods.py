"""Join parallel rods or sheets through the finite blocks between them.

The net is a layer or chain. It says nothing about places along the rods, so how many
finite blocks there are per period follows from the connection points of the rods.
"""

import itertools
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import override

import numpy as np
from numpy.typing import NDArray

from ..assembly.twist import unit
from ..blocks.periodic_block import Block, PeriodicBlock
from .arranger import Arranger, Draft, Endless, Group
from .block_net import PeriodicBuildError, Solution, onto_lattice
from .common_period import MAX_REPEATS, with_common_period
from .mixed_arrangement import Arrangement, Origin
from .poses import Orientation, as_rotation, find_orientations
from .small_net import SmallNet
from .wiring import Body, End, Place, Turn, Wiring

# Ways to spread the connection points of all rods over their neighbors.
MAX_SPREADS = 16


# The ways to turn a rod that give each of its neighbors as many connection points
# as the numbers say.
type _Kind = tuple[tuple[int, ...], list[Orientation]]


class AlongBlocks(Arranger):
    """Parallel rods or sheets with finite blocks between them."""

    def __init__(
        self,
        net: SmallNet,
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

    @override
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

    @override
    def drafts(self) -> list[Draft]:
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
        drafts: list[Draft] = []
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

    def _draft_of(self, spread: tuple[_Kind, ...]) -> Draft:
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
        times, shares = self._common_period(units, known, most)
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
                i, _, _, vector = self.net.edges[slot]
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

    def _common_period(
        self, units: Sequence[Group], known: Mapping[End, int], most: int
    ) -> tuple[int, dict[int, list[list[int]]]]:
        """Return the fewest periods for which there are whole copies.

        Parameters
        ----------
        units, known
            See :meth:`_shares`, with the bonds of one period.
        most : int
            How many periods are tried.

        Returns
        -------
        times : int
        shares : dict
            What :meth:`_shares` returns for them.

        Raises
        ------
        PeriodicBuildError
            If there are none. It tells what is wrong with one period.
        """
        errors: list[PeriodicBuildError] = []
        for times in range(1, most + 1):
            bonds = {end: times * size for end, size in known.items()}
            try:
                return times, self._shares(units, bonds)
            except PeriodicBuildError as reason:
                errors.append(reason)
        raise errors[0]

    def _rod(
        self,
        number: int,
        slot: int,
        poses: list[Orientation],
        times: int,
        lattice: NDArray[np.float64],
        center: NDArray[np.float64],
    ) -> Endless:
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
        return Endless(
            Group(slot, list(ends), np.array(towards), True),
            Body(variants, np.eye(3, dtype=int)[list(self.loose)], center),
            turns,
            Origin(
                slot,
                block,
                np.rint(common / given).astype(int).tolist(),
                is_mirrored,
            ),
        )

    def _shares(
        self, units: Sequence[Group], known: Mapping[End, int]
    ) -> dict[int, list[list[int]]]:
        """Find out how many copies of each finite block there are per period.

        Parameters
        ----------
        units : list of Group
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

    def _assume_even(self, group: Group, bonds: dict[End, int]) -> None:
        """Give a block the same number of bonds to each of its neighbors."""
        block = self.block_on(group.slot)
        rest = block.n_connection_points % len(group.ends)
        known = {bonds[end] for end in group.ends if end in bonds}
        if rest or len(known) > 1:
            raise PeriodicBuildError(
                f"{block.name} on slot {group.slot} of {self.name} has "
                f"{block.n_connection_points} connection points for "
                f"{len(group.ends)} neighbors, and the net does not determine "
                "how many belong to each"
            )
        for end in group.ends:
            bonds.setdefault(end, *known)

    def _share(self, group: Group, bonds: Mapping[End, int]) -> list[list[int]]:
        """Divide the bonds of a finite block among its copies."""
        block = self.block_on(group.slot)
        size, wanted = block.n_connection_points, [bonds[e] for e in group.ends]
        copies, rest = divmod(sum(wanted), size) if size else (0, 1)
        if rest or not copies:
            raise PeriodicBuildError(
                f"{block.name} on slot {group.slot} of {self.name} has {size} "
                f"connection points, but its neighbors offer {sum(wanted)} "
                f"per period, {wanted} on its edges; the total must be a "
                f"multiple of {size}"
            )
        shares = [[n // copies for n in wanted] for _ in range(copies)]
        # What is left goes to one copy after the other.
        turn = 0
        for k, n in enumerate(wanted):
            for _ in range(n % copies):
                shares[turn % copies][k] += 1
                turn += 1
        return shares

    @override
    def _arrangement(
        self, draft: Draft, wiring: Wiring, solution: Solution
    ) -> Arrangement:
        """Add the strain of the common period."""
        found = super()._arrangement(draft, wiring, solution)
        for body, origin in enumerate(found.origins):
            if origin.slot in self.strains:
                solution.strains[body] += self.strains[origin.slot]
        return found
