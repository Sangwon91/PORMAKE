"""Tell which slot of the net every atom of a framework belongs to.

A builder lists the atoms block by block. People may move, relax or sort them
afterwards, so they are compared with the blocks that were placed.
"""

import itertools
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import ase
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..blocks.periodic_block import PeriodicBlock
from .contacts import number_parts
from .edge_ends import Block

#: What lies on a slot: nothing, a block, or several linkers between two rods.
type Placed = Block | tuple[Block, ...] | None

# Atoms that have moved less than this relative to their block are where the
# builder put them (angstrom).
SAME_PLACE = 0.1
# An atom belongs to the block that the builder says as long as it has moved less
# than this relative to the other atoms of the block (angstrom).
MAX_DISPLACEMENT = 2.5
# If the atoms are listed in another order, each is taken for the one of the
# blocks that it is this close to. No two atoms are closer than twice this.
SAME_ATOM = 0.45


class Assembled(Protocol):
    """What has atoms, and an ``info`` that says how they came about.

    This is a :class:`~pormake.assembly.framework.Framework`, which needs this
    module itself.
    """

    atoms: ase.Atoms
    info: dict[str, Any]


def blocks_of(entry: Placed) -> tuple[Block, ...]:
    """Return the blocks on a slot: none, one, or a tuple between rods."""
    if entry is None:
        return ()
    return entry if isinstance(entry, tuple) else (entry,)


@dataclass(frozen=True)
class Owners:
    """Which slot each atom of a framework belongs to.

    Attributes
    ----------
    slots : numpy.ndarray of int, shape (n_atoms,)
        The slot of each atom.
    places : numpy.ndarray of shape (n_atoms, 3)
        Where the atom is in the placed block, in fractions of the cell of the
        net. This differs from its place in the framework by lattice vectors, and
        by whatever the user has done to the atoms since.
    parts : numpy.ndarray of int, shape (n_atoms,)
        A number for the block of each atom. Every cap has its own, and all periods
        of a rod or sheet share one.
    lattices : dict
        Maps the numbers of rods and sheets to the vectors along which they
        repeat, in fractions of the same cell.
    order : numpy.ndarray of int, shape (n_atoms,)
        The place of each atom in the list of the atoms of all blocks, as
        :func:`placed_blocks` returns them.
    """

    slots: NDArray[np.int64]
    places: NDArray[np.float64]
    parts: NDArray[np.int64]
    lattices: dict[int, NDArray[np.float64]]
    order: NDArray[np.int64]

    def joined(
        self, framework: Assembled, cells: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """Return cells from which every block is taken in one piece.

        Parameters
        ----------
        framework : Framework
        cells : numpy.ndarray of int, shape (n_atoms, 3)
            The cell from which each atom is taken so far. It stays the same
            for the first atom of every block.
        """
        _, first, group = np.unique(
            self.slots, return_index=True, return_inverse=True
        )
        first = first[group.ravel()]
        moves = self.places - framework.atoms.get_scaled_positions(wrap=False)
        joined: NDArray[np.int64] = cells[first] + np.rint(
            moves - moves[first]
        ).astype(int)
        return joined

    def as_placed(self, framework: Assembled) -> NDArray[np.int64]:
        """Return the cells from which atoms lie in the block of their own slot.

        Atoms that were folded into the cell may lie in the same block of another
        cell. Whatever all atoms have been moved by does not count.

        Parameters
        ----------
        framework : Framework

        Returns
        -------
        numpy.ndarray of int, shape (n_atoms, 3)
        """
        moves = self.places - framework.atoms.get_scaled_positions(wrap=False)
        moves = moves - moves[0] + np.rint(moves[0])
        return self.joined(framework, np.rint(moves).astype(int))


def slot_order(info: Mapping[str, Any]) -> NDArray[np.int64]:
    """Return the slots in the order in which a builder lists their atoms."""
    net = info["topology"]
    # PeriodicBuilder puts the blocks of the nodes first.
    if "junctions" in info:
        return np.concatenate([net.node_indices, net.edge_indices])
    return np.arange(net.n_slots)


def placed_blocks(info: Mapping[str, Any]) -> list[tuple[int, Block]]:
    """Return all blocks of a framework in the order in which their atoms are listed.

    Each comes with its slot.
    """
    return [
        (slot, block)
        for slot in slot_order(info).tolist()
        for block in blocks_of(info["located_bbs"][slot])
    ]


def find_owners(framework: Assembled) -> Owners | None:
    """Match the atoms of a framework with those of its blocks.

    Returns
    -------
    Owners or None
        ``None`` if there are no blocks, or if atoms were added, removed or moved
        so much that nobody can tell.
    """
    info = framework.info
    if info.get("topology") is None or info.get("located_bbs") is None:
        return None
    owner, elements, positions, blocks = [], [], [], []
    for slot, block in placed_blocks(info):
        blocks.append(block)
        real = block.atoms.numbers != 0
        elements.append(block.atoms.numbers[real])
        positions.append(block.atoms.positions[real])
        owner += [slot] * np.count_nonzero(real)
    if len(owner) != len(framework.atoms) or not owner:
        return None
    slots, numbers = np.array(owner), np.concatenate(elements)
    inverse = np.linalg.inv(info["topology"].atoms.cell.array)
    places = np.concatenate(positions) @ inverse
    actual = framework.atoms.get_scaled_positions(wrap=False)
    cell = framework.atoms.cell.array
    order = np.arange(len(slots))
    in_order = np.array_equal(numbers, framework.atoms.numbers)
    if not in_order or _displacement(actual - places, cell) > SAME_PLACE:
        # The atoms may have been listed in another order. Equal blocks that
        # changed places look right, unless all blocks are compared.
        found = next(
            find_translations(
                framework.atoms.numbers,
                actual @ cell,
                numbers,
                places @ cell,
                cell,
                SAME_ATOM,
            ),
            None,
        )
        if found is not None:
            order = found[1]
        elif not in_order:
            return None
        else:
            # Whole layers or nets may have slipped, but no block falls apart.
            _, first, group = np.unique(
                slots, return_index=True, return_inverse=True
            )
            moves = actual - places
            moves = moves - moves[first][group.ravel()]
            if _displacement(moves, cell) > MAX_DISPLACEMENT:
                return None
    parts, lattices = _number_parts(blocks, info["topology"].atoms.cell.array)
    return Owners(
        slots[order],
        places[order],
        parts[order],
        {part: rows @ inverse for part, rows in lattices.items()},
        order,
    )


def _number_parts(
    blocks: Sequence[Block], cell: NDArray[np.float64]
) -> tuple[NDArray[np.int64], dict[int, NDArray[np.float64]]]:
    """Number the parts of all blocks, and give the lattices of endless ones.

    In a larger cell, a rod has several periods, each on a slot of its own.
    """
    numbers = number_parts(blocks)
    ends = np.cumsum([0, *(block.n_atoms for block in blocks)])
    lattices = {}
    for period, first in _find_periods(blocks, cell).items():
        block = blocks[period]
        assert isinstance(block, PeriodicBlock)
        numbers[ends[period] : ends[period + 1]] = numbers[ends[first]]
        lattices[int(numbers[ends[first]])] = block.lattice
    real = np.concatenate([block.atoms.numbers for block in blocks]) != 0
    return numbers[real], lattices


def _find_periods(
    blocks: Sequence[Block], cell: NDArray[np.float64]
) -> dict[int, int]:
    """Tell which blocks are periods of the same rod or sheet.

    Parameters
    ----------
    blocks : list
        The placed blocks.
    cell : numpy.ndarray of shape (3, 3)
        The cell of the framework.

    Returns
    -------
    dict
        Maps every period of a rod or sheet to the first one of the same rod.
        Those that are missing, and their caps, are left out.
    """
    starts = {
        k: block.atoms.positions[0]
        for k, block in enumerate(blocks)
        if isinstance(block, PeriodicBlock) and block.replaces is None
    }
    if not starts:
        return {}
    numbers = np.array(list(starts))
    places, inverse = np.array(list(starts.values())), np.linalg.inv(cell)
    first: dict[int, int] = {}
    for start in starts:
        if start in first:
            continue
        first[start] = start
        waiting = [start]
        for k in waiting:
            block = blocks[k]
            assert isinstance(block, PeriodicBlock)
            for row in block.lattice:
                away = (places - starts[k] - row) @ inverse
                away = (away - np.rint(away)) @ cell
                following = np.linalg.norm(away, axis=1) < SAME_PLACE
                for other in numbers[following].tolist():
                    if other not in first:
                        first[other] = start
                        waiting.append(other)
    return first


def _displacement(
    moves: NDArray[np.float64], cell: NDArray[np.float64]
) -> float:
    """Return how far an atom has moved at most, apart from what all have.

    Parameters
    ----------
    moves : numpy.ndarray of shape (n, 3)
        In fractions of the cell. Whole numbers do not count.
    cell : numpy.ndarray of shape (3, 3)
    """
    moves = moves - moves[0]
    moves = moves - np.rint(moves)
    moves = moves - np.median(moves, axis=0)
    largest: float = np.linalg.norm(moves @ cell, axis=1).max()
    return largest


def find_translations(
    numbers: NDArray[np.int64],
    points: NDArray[np.float64],
    others: NDArray[np.int64],
    places: NDArray[np.float64],
    lattice: NDArray[np.float64],
    tolerance: float,
) -> Iterator[tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]]:
    """Find the translations that map atoms onto others of the same element.

    Those that move the atoms least come first.

    Parameters
    ----------
    numbers, others : numpy.ndarray of int, shape (n,)
        Atomic numbers, or any other labels.
    points, places : numpy.ndarray of shape (n, 3)
        Positions of both sets.
    lattice : numpy.ndarray of shape (k, 3)
        The vectors along which they repeat.
    tolerance : float
        Largest mismatch of a pair.

    Yields
    ------
    shift : numpy.ndarray of shape (3,)
        ``points + shift`` lie on ``places[partners] + images @ lattice``.
    partners : numpy.ndarray of int, shape (n,)
    images : numpy.ndarray of int, shape (n, k)
    """
    if sorted(numbers) != sorted(others):
        return
    kinds, counts = np.unique(numbers, return_counts=True)
    rare = kinds[np.argmin(counts)]
    origin = points[np.flatnonzero(numbers == rare)[0]]
    inverse = np.linalg.pinv(lattice)
    home = np.floor(places @ inverse)
    copies, cells = images_around(
        places - home @ lattice, lattice, 2 * tolerance
    )
    tree = cKDTree((places - home @ lattice)[copies] + cells @ lattice)
    shifts = places[others == rare] - origin
    for shift in shifts[np.argsort(_shortest(shifts, lattice), kind="stable")]:
        moved = points + shift
        cell_of = np.floor(moved @ inverse)
        distances, found = tree.query(moved - cell_of @ lattice)
        if distances.max() > tolerance:
            continue
        partners = copies[found]
        if (others[partners] != numbers).any():
            continue
        if len(np.unique(partners)) < len(partners):
            continue
        images = cells[found] - home[partners] + cell_of
        yield shift, partners, images.astype(int)


def _shortest(
    vectors: NDArray[np.float64], lattice: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the lengths of vectors, up to translations of a lattice."""
    vectors = vectors - np.rint(vectors @ np.linalg.pinv(lattice)) @ lattice
    steps = [*itertools.product((-1, 0, 1), repeat=len(lattice))]
    images = vectors[:, np.newaxis] + np.array(steps) @ lattice
    # Rounded, so that noise does not decide which of equal ones comes first.
    lengths: NDArray[np.float64] = np.round(
        np.linalg.norm(images, axis=2).min(axis=1), 3
    )
    return lengths


def images_around(
    points: NDArray[np.float64], lattice: NDArray[np.float64], margin: float
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """List the images of points in a cell and within a margin around it.

    Returns
    -------
    indices : numpy.ndarray of int, shape (m,)
    cells : numpy.ndarray of int, shape (m, k)
    """
    inverse = np.linalg.pinv(lattice)
    fractional = points @ inverse
    margins = margin * np.linalg.norm(inverse, axis=0)
    indices, cells = [], []
    for cell in itertools.product(
        *(range(-n, n + 1) for n in np.ceil(margins).astype(int))
    ):
        moved = fractional + cell
        near = np.all((moved >= -margins) & (moved <= 1 + margins), axis=1)
        indices.append(np.flatnonzero(near))
        cells.append(np.tile(cell, (len(indices[-1]), 1)))
    return np.concatenate(indices), np.concatenate(cells)
