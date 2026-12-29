"""Merge placed blocks into one crystal, and find the closest contact in it."""

import itertools
from dataclasses import dataclass
from functools import cached_property

import ase
import numpy as np
from numpy.typing import NDArray

from ..assembly.contacts import (
    CLASH_FRACTION,
    clash_radii,
    has_room,
    number_parts,
    pairs_within_two_bonds,
    row_codes,
    touching_pairs,
)
from ..assembly.joint_types import common_type, types_at_points
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from .layouts import Solution
from .parallel_task import ParallelTask
from .placed_blocks import Located, find_ends, layers_of, locate
from .sites import distinct_bonds


@dataclass(frozen=True)
class Merged:
    """The atoms of all placed blocks, joined by bonds.

    ``vectors`` point from the first to the second atom of every bond, which
    tells which of its periodic images an atom is bonded to. ``owners`` numbers
    the block of every atom. Every cap has its own. ``is_endless`` marks the
    atoms of rods and sheets.

    ``linkers`` lists the edge slot of each linker, its number there, and the layer.
    ``carriers`` says to which of them every atom belongs, -1 for none.
    """

    atoms: ase.Atoms
    bonds: NDArray[np.int64]
    vectors: NDArray[np.float64]
    bond_types: list[str]
    owners: NDArray[np.int64]
    is_endless: NDArray[np.bool_]
    linkers: list[tuple[int, int, int]]
    carriers: NDArray[np.int64]

    @cached_property
    def bond_images(self) -> NDArray[np.int64]:
        """numpy.ndarray of shape (n_bonds, 3): Cell of the second atom of every bond."""
        first, second = self.atoms.positions[self.bonds.T]
        inverse = np.linalg.inv(self.atoms.cell.array)
        cells = (self.vectors - second + first) @ inverse
        return np.rint(cells).astype(int)

    @cached_property
    def near(self) -> NDArray[np.int64]:
        """numpy.ndarray of shape (n, 5): Pairs of atoms at most two bonds apart.

        Two atoms may be joined through several images, so the three numbers
        of the cell of the second atom follow the two indices.
        """
        return pairs_within_two_bonds(self.bonds, self.bond_images)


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
    joint_types = []
    at_nodes = {i: types_at_points(located.nodes[i]) for i in task.nodes}
    linkers: list[tuple[int, int, int]] = []
    n_blocks = len(pieces)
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
            link = solution.links[edge.slot][n][0]
            points = link.first + link.second
            node_types = [
                at_nodes[edge.nodes[c // q]].get((point, int(ends.others[c])))
                for c, point in enumerate(points)
            ]
            if placed is None:
                # Both ends stand for the same bond.
                is_bond[1:] = False
                own = others[::-1]
                facing = node_types[::-1]
            else:
                own = ends.own + total
                at_linker = types_at_points(placed[n])
                facing = [
                    at_linker.get((point, int(ends.own[c])))
                    for c, point in enumerate(link.order)
                ]
                pieces.append(placed[n])
                linkers.append((edge.slot, n, k))
                total += placed[n].n_atoms
            joint_types.extend(
                common_type(node_types[c], facing[c])
                for c in np.flatnonzero(is_bond)
            )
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
    bond_types += joint_types
    pairs = np.vstack([*bonds, *fused])
    reach = np.vstack([*vectors, *reaches])

    # Every connection point has one bond, which the fused bonds replace.
    real = np.flatnonzero(atoms.numbers != 0)
    renumbered = np.full(len(atoms), -1)
    renumbered[real] = np.arange(len(real))
    pairs = renumbered[pairs]
    kept = (pairs >= 0).all(axis=1)
    owners: NDArray[np.int64] = number_parts(pieces)
    numbers = np.maximum(np.arange(len(pieces)) - n_blocks, -1)
    carriers = np.repeat(numbers, [piece.n_atoms for piece in pieces])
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
        linkers=linkers,
        carriers=carriers[real],
    )


class Crowd:
    """The atoms of an arrangement, while its linkers turn.

    What is bonded stays the same then, so the blocks are merged only once.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    solution : Solution
        The arrangement before any turn.
    """

    def __init__(self, task: ParallelTask, solution: Solution) -> None:
        """Merge the blocks."""
        self.task = task
        self.merged = fuse(task, solution, locate(task, solution))
        # Without linkers, nothing turns.
        if self.merged.linkers:
            self._matrices, self._shifts = self._places(solution)

    def closest(self, turned: Solution) -> float:
        """Return the closest contact after a turn, see :func:`closest`."""
        self.task.check_time()
        if not self.merged.linkers:
            return closest(self.task, self.merged)
        matrices, shifts = self._places(turned)
        turns = self._matrices.swapaxes(1, 2) @ matrices
        moves = shifts - (self._shifts[:, np.newaxis] @ turns)[:, 0]
        of_linkers = self.merged.carriers >= 0
        carriers = self.merged.carriers[of_linkers]
        positions = self.merged.atoms.positions.copy()
        positions[of_linkers] = (
            np.einsum("na,nab->nb", positions[of_linkers], turns[carriers])
            + moves[carriers]
        )
        return closest(self.task, self.merged, positions)

    def _places(
        self, solution: Solution
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the rotations of all linkers and their translations."""
        laid = [solution.links[slot][n] for slot, n, _ in self.merged.linkers]
        layers = [layer for _, _, layer in self.merged.linkers]
        steps = self.task.steps[layers]
        return (
            np.array([each.matrix for each in laid]),
            np.array([each.shift for each in laid]) + steps @ self.task.lattice,
        )


def full_cell(task: ParallelTask, solution: Solution) -> NDArray[np.float64]:
    """Return the unit cell with all layers that are built.

    A net without a third dimension can be laid on the rods with either face up.
    Left-handed vectors would show the mirror image in a CIF file, which has only
    their lengths and angles. The net does not say which way a rod runs, so turning
    this vector around keeps the images that the net gives to its edges. Of a sheet
    all vectors are turned around, to keep the angle between its own.
    """
    cell = solution.cell.copy()
    cell[task.block_axes] *= np.array(task.counts)[:, np.newaxis]
    if np.linalg.det(cell) < 0:
        cell[
            task.block_axes if len(task.block_axes) == 1 else slice(None)
        ] *= -1
    return cell


def closest(
    task: ParallelTask,
    merged: Merged,
    positions: NDArray[np.float64] | None = None,
) -> float:
    """Return the closest contact between blocks, 1 at most.

    It is 0 if the cell is far too small for the atoms. The other parameters are those
    of :func:`contacts`.
    """
    if not has_room(len(merged.atoms), merged.atoms.cell.array):
        return 0.0
    return float(np.min(contacts(task, merged, 1.0, positions), initial=1.0))


def contacts(
    task: ParallelTask,
    merged: Merged,
    limit: float,
    positions: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return how close the atoms of different blocks come.

    Blocks are rigid, so what is close inside one of them says nothing
    about the arrangement: it may be a pair of acids with hydrogen bonds.
    A rod or sheet is one block however far it goes on, but not the same
    as its images next to it. Atoms at most two bonds apart are left out,
    too.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    merged : Merged
        The atoms.
    limit : float
        How close a pair has to be, relative to the sum of the van der Waals radii.
    positions : numpy.ndarray of shape (n_atoms, 3), optional
        Where the atoms are, if some have moved.

    Returns
    -------
    numpy.ndarray
        The distance of every pair relative to the sum of the van der
        Waals radii if it is below ``limit``, in both directions.
    """
    radii = clash_radii(merged.atoms.numbers) / CLASH_FRACTION
    first, second, distances, cells = touching_pairs(
        merged.atoms.positions if positions is None else positions,
        merged.atoms.cell.array,
        limit * radii,
    )
    owners = merged.owners
    beyond = cells != 0
    beyond[np.ix_(merged.is_endless[first], task.block_axes)] = False
    apart = (owners[first] != owners[second]) | beyond.any(axis=1)
    near = merged.near
    codes = row_codes(
        np.vstack([near, np.column_stack([first, second, cells])])
    )
    apart &= ~np.isin(codes[len(near) :], codes[: len(near)])
    first, second = first[apart], second[apart]
    relative: NDArray[np.float64] = distances[apart] / (
        radii[first] + radii[second]
    )
    return relative
