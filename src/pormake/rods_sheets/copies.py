"""Find out which arrangements are the same crystal, and keep one of each.

Nets and blocks have symmetries, so most arrangements that a search finds are copies of
others, moved or mirrored as a whole.
"""

import itertools
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from ase.geometry import minkowski_reduce
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..blocks.periodic_block import SAME_PLACE
from .layouts import SCORE_TOLERANCE, Layout
from .parallel_task import ParallelTask

# Lattices are the same if their vectors agree this well (relative).
LATTICE_TOLERANCE = 5e-3

# Atoms are compared only if the scores and the volumes per cell (relative) agree
# this well.
VOLUME_TOLERANCE = 1e-3

# Joints that fit badly can span a cell that is flat. Its volume, relative to
# that of a box with the same edges, is then zero but for rounding errors.
FLAT_CELL = 1e-6


@dataclass(frozen=True)
class Crystal:
    """A periodic arrangement of atoms that can be compared with another."""

    cell: NDArray[np.float64]
    numbers: NDArray[np.int64]
    positions: NDArray[np.float64]

    @cached_property
    def reduced_cell(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (3, 3): The shortest lattice vectors."""
        reduced: NDArray[np.float64]
        reduced = np.asarray(minkowski_reduce(self.cell)[0])
        return reduced

    @cached_property
    def tree(self) -> cKDTree:
        """scipy.spatial.cKDTree: Finds atoms by fractional coordinates."""
        return cKDTree(self._wrapped(self.positions), boxsize=1.0)

    def _wrapped(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return fractional coordinates from 0 to below 1."""
        x = positions @ np.linalg.inv(self.cell)
        x -= np.floor(x)
        # A tiny negative number is rounded up to exactly 1.
        return np.where(x >= 1.0, 0.0, x)

    def is_copy_of(self, other: "Crystal") -> bool:
        """Return whether this is the other crystal, moved or mirrored.

        Both must have the same atoms per unit cell.
        """
        kinds, counts = np.unique(self.numbers, return_counts=True)
        rare = kinds[np.argmin(counts)]
        anchor = np.argmax(self.numbers == rare)
        images = other.positions[other.numbers == rare]
        matrices = _isometries(self.reduced_cell, other.reduced_cell)
        shifts = images - (self.positions[anchor] @ matrices)[:, np.newaxis]
        # A few atoms, taken from all blocks, rule out nearly all movements.
        few = slice(None, None, len(self.numbers) // 8 + 1)
        moved = (self.positions[few] @ matrices)[:, np.newaxis]
        points = moved + shifts[:, :, np.newaxis]
        return any(
            other._holds(
                self.numbers, (self.positions @ matrices[k] + shift)[np.newaxis]
            )[0]
            for k, found in enumerate(other._holds(self.numbers[few], points))
            for shift in shifts[k, found]
        )

    def _holds(
        self, numbers: NDArray[np.int64], points: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        """Return whether all points of each group fall on its atoms.

        Parameters
        ----------
        numbers : numpy.ndarray of int, shape (n,)
            Atomic numbers of the points.
        points : numpy.ndarray of shape (..., n, 3)
            Any number of groups of points.

        Returns
        -------
        numpy.ndarray of bool, shape (...)
        """
        _, found = self.tree.query(self._wrapped(points))
        offsets = (points - self.positions[found]) @ np.linalg.inv(self.cell)
        offsets = (offsets - np.rint(offsets)) @ self.cell
        close = np.linalg.norm(offsets, axis=-1) < SAME_PLACE
        is_held: NDArray[np.bool_] = (
            close & (self.numbers[found] == numbers)
        ).all(axis=-1)
        return is_held


def _isometries(
    cell: NDArray[np.float64], other: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the rotations and reflections between two reduced lattices."""
    # The reduced vectors of one lattice are short vectors of the other.
    steps = np.array(list(itertools.product((-1, 0, 1), repeat=3))) @ other
    lengths = np.linalg.norm(steps, axis=1)
    candidates = [
        steps[np.abs(lengths - length) < SAME_PLACE]
        for length in np.linalg.norm(cell, axis=1)
    ]
    images = np.array(list(itertools.product(*candidates)))
    matrices = np.linalg.inv(cell) @ images.reshape(-1, 3, 3)
    u, stretches, vt = np.linalg.svd(matrices)
    rigid = np.abs(stretches - 1.0).max(axis=1) < LATTICE_TOLERANCE
    rotations: NDArray[np.float64] = u[rigid] @ vt[rigid]
    return rotations


def distinct[Kind: Layout](
    task: ParallelTask, layouts: Iterable[Kind], limit: int | None = None
) -> list[Kind]:
    """Return layouts without those that are copies of earlier ones.

    A copy may be mirrored as a whole. Layouts with a flat cell, which
    holds no crystal, are left out, too.
    """
    kept: list[Kind] = []
    crystals: list[Crystal] = []
    for layout in layouts:
        if len(kept) == limit:
            break
        volume = abs(np.linalg.det(layout.cell))
        box = np.prod(np.linalg.norm(layout.cell, axis=1))
        if volume <= FLAT_CELL * box:
            continue
        crystal = _crystal_of(task, layout)
        if not any(
            abs(layout.score - other.score) < SCORE_TOLERANCE
            and abs(volume / abs(np.linalg.det(other.cell)) - 1.0)
            < VOLUME_TOLERANCE
            and crystal.is_copy_of(other_crystal)
            for other, other_crystal in zip(kept, crystals, strict=True)
        ):
            kept.append(layout)
            crystals.append(crystal)
    return kept


def _crystal_of(task: ParallelTask, layout: Layout) -> Crystal:
    """Return all atoms of a layout, linkers included."""
    elements, positions = [], []
    for i in task.nodes:
        atoms = task.blocks[i].atoms
        elements.append(atoms.numbers)
        positions.append(
            atoms.positions @ layout.matrices[i] + layout.positions[i]
        )
    for slot, laid in layout.links.items():
        if (bb := task.linker_bbs[slot]) is None:
            continue
        for _, _, matrix, shift in laid:
            elements.append(bb.atoms.numbers)
            positions.append(bb.atoms.positions @ matrix + shift)
    numbers = np.concatenate(elements)
    real = numbers != 0
    return Crystal(layout.cell, numbers[real], np.concatenate(positions)[real])
