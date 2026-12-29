"""Know every atom of a finished framework by its block, and the bonds between them."""

from collections.abc import Collection, Iterable, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.topology import Topology
from .framework import Framework, bond_images_of, check_framework
from .owners import blocks_of, find_owners, find_periods, placed_blocks


class Cut(NamedTuple):
    """A bond from a missing block to an atom that stays.

    Attributes
    ----------
    atom : int
        The atom that stays, by its number in the whole framework.
    end : int
        The connection point of the missing block.
    place : numpy.ndarray of shape (3,)
        Where the atom is next to the placed block.
    """

    atom: int
    end: int
    place: NDArray[np.float64]


class OpenEnd(NamedTuple):
    """A cut whose partner is identified within its block, across atom renumbering."""

    partner: int
    atom: int
    end: int
    place: NDArray[np.float64]


class Whole:
    """A framework whose atoms are known one by one.

    Attributes
    ----------
    framework : Framework
    net : Topology
    blocks : list of (int, Block)
        All placed blocks with their slots, in the order of their atoms.
    owners : Owners
    block_of, atom_of : numpy.ndarray of int, shape (n_atoms,)
        The number of the block of every atom, and its own number in the block.
    is_stand_in : numpy.ndarray of bool, shape (n_slots,)
        Whether a block is missing, and only caps or open ends are there.
    open_ends : dict
        Former bonds of each block that can be capped later.
    """

    def __init__(self, framework: Framework) -> None:
        """Find out to which block every atom belongs."""
        check_framework(framework)
        # This says what is wrong if nobody knows.
        _ = framework.atom_slots
        owners = find_owners(framework)
        assert owners is not None
        self.framework, self.owners = framework, owners
        self.net: Topology = framework.info["topology"]
        self.blocks = placed_blocks(framework.info)
        real = [np.flatnonzero(b.atoms.numbers) for _, b in self.blocks]
        numbers = np.repeat(np.arange(len(real)), [len(own) for own in real])
        self.block_of = numbers[owners.order]
        self.atom_of = np.concatenate(real)[owners.order]
        self.is_stand_in = np.zeros(self.net.n_slots, dtype=bool)
        for slot, block in self.blocks:
            self.is_stand_in[slot] = block.caps is not None
        self.bonds = np.reshape(framework.bonds, (-1, 2)).astype(int)
        self.images = bond_images_of(framework)
        self.open_ends: dict[int, list[OpenEnd]] = dict(
            framework.info.get("_open_ends", {})
        )

    def rods_and_sheets(self) -> list[set[int]]:
        """Return the slots of the periods of each rod and sheet."""
        owners = self.owners
        return [
            set(owners.slots[owners.parts == part].tolist())
            for part in owners.lattices
        ]

    def spread(self, slots: Iterable[int]) -> set[int]:
        """Add the linkers of nodes, and all periods of rods and sheets."""
        chosen = set(slots)
        # The caps are separate molecules. Use the original rod or sheet
        # to find which slots still have to change together.
        first = find_periods(
            [block.replaces or block for _, block in self.blocks],
            self.net.atoms.cell.array,
        )
        groups = {
            group for k, group in first.items() if self.blocks[k][0] in chosen
        }
        chosen.update(
            self.blocks[k][0] for k, group in first.items() if group in groups
        )
        located = self.framework.info["located_bbs"]
        for slot in chosen.intersection(self.net.node_indices.tolist()):
            chosen.update(
                edge
                for edge in edges_of(self.net, slot)
                if blocks_of(located[edge])
            )
        return chosen

    def stand_ins_next_to(self, chosen: Collection[int]) -> set[int]:
        """Return the slots with caps on blocks that are taken out now."""
        ends = self.owners.slots[self.bonds]
        is_chosen = np.isin(ends, sorted(chosen))
        others = ends[:, ::-1][is_chosen & ~is_chosen[:, ::-1]]
        return {slot for slot in others.tolist() if self.is_stand_in[slot]}

    def find_capped(self, gone: NDArray[np.bool_]) -> set[int]:
        """Return the atoms that are bonded to a cap, and stay like the cap."""
        ends = self.bonds[~gone[self.bonds].any(axis=1)]
        is_cap = self.is_stand_in[self.owners.slots[ends]]
        return set(ends[is_cap[:, ::-1]].tolist())

    def find_cuts(
        self,
        gone: NDArray[np.bool_],
        capped: Collection[int],
        opened: Collection[int],
    ) -> dict[int, list[Cut]]:
        """Return the bonds between missing blocks and atoms that stay.

        Parameters
        ----------
        gone : numpy.ndarray of bool, shape (n_atoms,)
            Which atoms are taken out.
        capped : collection of int
            Blocks to replace with caps.
        opened : collection of int
            Blocks whose severed bonds to remember for a later call.

        Returns
        -------
        dict
            Maps the number of a block to its bonds.
        """
        cell = self.net.atoms.cell.array
        actual = self.framework.atoms.get_scaled_positions(wrap=False)
        places = self.owners.places
        found: dict[int, list[tuple[int, int, NDArray[np.float64]]]] = {}
        for bonds, images in (
            (self.bonds, self.images),
            (self.bonds[:, ::-1], -self.images),
        ):
            cut = gone[bonds[:, 0]] & ~gone[bonds[:, 1]]
            i, j = bonds[cut].T
            # The same bond, but between the atoms as the blocks were placed.
            ways = actual[j] + images[cut] - actual[i] - (places[j] - places[i])
            stops = (places[j] + np.rint(ways)) @ cell
            for a, b, stop in zip(i.tolist(), j.tolist(), stops, strict=True):
                found.setdefault(int(self.block_of[a]), []).append(
                    (int(self.atom_of[a]), b, stop)
                )
        for number in opened:
            if number not in found:
                # A missing node may have lost all its linkers in this call.
                caps = self.blocks[number][1].caps
                if caps is None or caps.on_metal:
                    self.open_ends[number] = []
                continue
            try:
                cuts = _match_ends(self.blocks[number][1], found[number])
            except ValueError:
                # A chelating joint can be left open but cannot take caps.
                continue
            self.open_ends[number] = [
                OpenEnd(
                    int(self.block_of[c.atom]),
                    int(self.atom_of[c.atom]),
                    c.end,
                    c.place,
                )
                for c in cuts
            ]

        cuts_now = {
            number: _match_ends(self.blocks[number][1], cuts)
            for number, cuts in found.items()
            if number in capped
        }
        if self.open_ends:
            cuts_now.update(self._reopen(gone, capped))
        return cuts_now

    def _reopen(
        self, gone: NDArray[np.bool_], capped: Collection[int]
    ) -> dict[int, list[Cut]]:
        """Recover only the ends whose partners are still present."""
        present = {
            (int(self.block_of[i]), int(self.atom_of[i])): int(i)
            for i in np.flatnonzero(~gone)
        }
        recovered = {}
        for number, ends in list(self.open_ends.items()):
            kept = [e for e in ends if (e.partner, e.atom) in present]
            if number in capped:
                recovered[number] = [
                    Cut(present[e.partner, e.atom], e.end, e.place)
                    for e in kept
                ]
                del self.open_ends[number]
            else:
                self.open_ends[number] = kept
        return recovered


def edges_of(net: Topology, node: int) -> set[int]:
    """Return the slots of the edges at a node."""
    return {neighbor.index for neighbor in net.neighbor_list[node]}


def _match_ends(
    block: Block, cuts: Sequence[tuple[int, int, NDArray[np.float64]]]
) -> list[Cut]:
    """Find the connection point of a block at which each bond was.

    One atom can hold several. Then they are given to its bonds in such a way that
    all are as close to the middles of the bonds as possible.

    Parameters
    ----------
    block : BuildingBlock or PeriodicBlock
        The placed block.
    cuts : list of (int, int, numpy.ndarray)
        Atom of the block, atom that stays, and where the latter is.
    """
    anchors, points = block.anchors, block.connection_points
    inner = inner_ends(block)
    held = np.array([atom for atom, _, _ in cuts])
    ways = np.array([stop for _, _, stop in cuts])
    ways = ways - block.atoms.positions[held]
    middles = inner + ways[:, None] / 2
    away = np.linalg.norm(middles - points, axis=2)
    # No bond is as long as this.
    away[held[:, None] != anchors] += 1e6
    rows, ends = linear_sum_assignment(away)
    if block.has_several_bonds and len(cuts) > len(points):
        raise ValueError(
            f"A connection point of {block.name} represents several bonds, and a "
            "cap closes only one. Use cap=None to leave them open"
        )
    if len(rows) < len(cuts) or away[rows, ends].max() > 1e5:
        raise ValueError(
            f"{block.name} has a bond where it has no connection point, so it "
            "is not known where to place the cap"
        )
    return [
        Cut(cuts[row][1], end, inner[end] + ways[row])
        for row, end in zip(rows.tolist(), ends.tolist(), strict=True)
    ]


def inner_ends(block: Block) -> NDArray[np.float64]:
    """Return where the atom behind each connection point is.

    In a rod or sheet, it can be in another period than the connection point.
    """
    match block:
        case PeriodicBlock():
            return block.connection_points + block.find_anchors()[1]
        case BuildingBlock():
            inner: NDArray[np.float64] = block.atoms.positions[block.anchors]
            return inner
