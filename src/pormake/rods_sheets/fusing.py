"""Merge placed blocks into one crystal, and find the closest contact in it."""

import itertools
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import ase
import ase.neighborlist
import numpy as np
from numpy.typing import NDArray

from ..assembly.contacts import (
    CLASH_FRACTION,
    clash_radii,
    has_room,
    number_parts,
)
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from .layouts import Solution
from .parallel_task import ParallelTask
from .placed_blocks import Located, find_ends, layers_of
from .sites import distinct_bonds


@dataclass(frozen=True)
class Merged:
    """The atoms of all placed blocks, joined by bonds.

    ``vectors`` point from the first to the second atom of every bond, which
    tells which of its periodic images an atom is bonded to. ``owners`` numbers
    the block of every atom. Every cap has its own. ``is_endless`` marks the
    atoms of rods and sheets.
    """

    atoms: ase.Atoms
    bonds: NDArray[np.int64]
    vectors: NDArray[np.float64]
    bond_types: list[str]
    owners: NDArray[np.int64]
    is_endless: NDArray[np.bool_]

    @cached_property
    def near(self) -> set[tuple[int, ...]]:
        """set of tuple: Pairs of atoms at most two bonds apart.

        Two atoms may be joined through several images, so the three numbers
        of the cell of the second atom follow the two indices.
        """
        first, second = self.atoms.positions[self.bonds.T]
        inverse = np.linalg.inv(self.atoms.cell.array)
        cells = np.rint((self.vectors - second + first) @ inverse).astype(int)
        bonded = defaultdict(list)
        for (i, j), cell in zip(
            self.bonds.tolist(), cells.tolist(), strict=True
        ):
            bonded[i].append((j, *cell))
            bonded[j].append((i, *(-n for n in cell)))
        pairs: set[tuple[int, ...]] = {
            (i, *other) for i, others in bonded.items() for other in others
        }
        for others in bonded.values():
            for (i, *from_i), (j, *from_j) in itertools.permutations(others, 2):
                cell = (n - m for m, n in zip(from_i, from_j, strict=True))
                pairs.add((i, j, *cell))
        return pairs


def fuse(task: ParallelTask, solution: Solution, located: Located) -> Merged:
    """Merge all blocks, replacing connection points by bonds."""
    layers = range(len(task.steps))
    pieces: list[Block] = []
    offsets: dict[int, NDArray[np.int64]] = {}
    total = 0
    for i in task.nodes:
        starts = []
        for k in layers:
            pieces.append(located.nodes[task.slots[i, k]])
            starts.append(total)
            total += pieces[-1].n_atoms
        offsets[i] = np.array(starts)

    fused, reaches = [], []
    for edge in task.edges:
        q = task.linkers[edge.slot].size
        for k, n in itertools.product(
            layers, range(len(solution.links[edge.slot]))
        ):
            placed = located.linkers.get(task.slots[edge.slot, k])
            ends = find_ends(task, edge, n, k, solution, located)
            is_bond = (ends.own >= 0) & (ends.others >= 0)
            others = ends.others + [
                offsets[edge.nodes[c // q]][layer]
                for c, layer in enumerate(ends.layers)
            ]
            if placed is None:
                # Both ends stand for the same bond.
                is_bond[1:] = False
                own = others[::-1]
            else:
                own = ends.own + total
                pieces.append(placed[n])
                total += placed[n].n_atoms
            fused.append(np.column_stack([others, own])[is_bond])
            reaches.append((ends.own_places - ends.places)[is_bond])

    atoms = ase.Atoms(cell=full_cell(task, solution), pbc=True)
    bonds, vectors = [], []
    bond_types: list[str] = []
    rods = [i for i in task.nodes for _ in layers]
    for number, piece in enumerate(pieces):
        match piece:
            case BuildingBlock():
                own, types = distinct_bonds(piece)
                first, second = piece.atoms.positions[own.T]
                vectors.append(second - first)
                bonds.append(own + len(atoms))
            case PeriodicBlock():
                types = piece.bond_types
                vectors.append(piece.bond_vectors)
                first, second = piece.bonds.T
                rod = rods[number]
                # The second atom may lie in the next period.
                further = layers_of(
                    task,
                    located.nodes[rod],
                    second,
                    piece.atoms.positions[first] + piece.bond_vectors,
                )
                bonds.append(
                    np.column_stack(
                        [first + len(atoms), second + offsets[rod][further]]
                    )
                )
        bond_types += types
        part = piece.atoms.copy()
        part.info = {}
        atoms += part
    bond_types += ["S"] * sum(map(len, fused))
    pairs = np.vstack([*bonds, *fused])
    reach = np.vstack([*vectors, *reaches])

    # Every connection point has one bond, which the fused bonds replace.
    real = np.flatnonzero(atoms.numbers != 0)
    renumbered = np.full(len(atoms), -1)
    renumbered[real] = np.arange(len(real))
    pairs = renumbered[pairs]
    kept = (pairs >= 0).all(axis=1)
    owners: NDArray[np.int64] = number_parts(pieces)
    is_endless = np.zeros(len(atoms), dtype=bool)
    for i, begins in offsets.items():
        rod_or_sheet = located.nodes[i]
        if rod_or_sheet.replaces is None:
            # All periods of a rod or sheet are one part.
            end = begins[0] + len(begins) * rod_or_sheet.n_atoms
            is_endless[begins[0] : end] = True
            owners[begins[0] : end] = owners[begins[0]]
    return Merged(
        atoms=atoms[real],
        bonds=pairs[kept],
        vectors=reach[kept],
        bond_types=[t for t, k in zip(bond_types, kept, strict=True) if k],
        owners=owners[real],
        is_endless=is_endless[real],
    )


def full_cell(task: ParallelTask, solution: Solution) -> NDArray[np.float64]:
    """Return the unit cell with all layers that are built."""
    cell = solution.cell.copy()
    cell[task.block_axes] *= np.array(task.counts)[:, np.newaxis]
    return cell


def closest(task: ParallelTask, merged: Merged) -> float:
    """Return the closest contact between blocks, 1 at most.

    It is 0 if the cell is far too small for the atoms.
    """
    if not has_room(len(merged.atoms), merged.atoms.cell.array):
        return 0.0
    return float(np.min(contacts(task, merged, 1.0), initial=1.0))


def contacts(
    task: ParallelTask, merged: Merged, limit: float
) -> NDArray[np.float64]:
    """Return how close the atoms of different blocks come.

    Blocks are rigid, so what is close inside one of them says nothing
    about the arrangement: it may be a pair of acids with hydrogen bonds.
    A rod or sheet is one block however far it goes on, but not the same
    as its images next to it. Atoms at most two bonds apart are left out,
    too.

    Returns
    -------
    numpy.ndarray
        The distance of every pair relative to the sum of the van der
        Waals radii if it is below ``limit``, in both directions.
    """
    radii = clash_radii(merged.atoms.numbers) / CLASH_FRACTION
    first, second, distances, cells = ase.neighborlist.neighbor_list(
        "ijdS", merged.atoms, limit * radii
    )
    owners = merged.owners
    beyond = cells != 0
    beyond[np.ix_(merged.is_endless[first], task.block_axes)] = False
    near = merged.near
    chosen = [
        k
        for k in np.flatnonzero(
            (owners[first] != owners[second]) | beyond.any(axis=1)
        )
        if (first[k], second[k], *cells[k]) not in near
    ]
    sums = radii[first[chosen]] + radii[second[chosen]]
    relative: NDArray[np.float64] = distances[chosen] / sums
    return relative
