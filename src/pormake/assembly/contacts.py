"""Measure how much atoms that are not bonded overlap.

Two atoms count as overlapping when they are closer than
``CLASH_FRACTION`` of the sum of their van der Waals radii. The neighboring
hydrogens of two coplanar aromatic rings, which do occur in crystals, stay
just above that limit, while a chlorine atom pushed into a carboxylate falls
below it.
"""

import math
from collections.abc import Iterable, Iterator, Mapping
from typing import NamedTuple

import ase
import numpy as np
from ase.data import vdw_radii
from ase.geometry import minkowski_reduce
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..blocks.periodic_block import Block
from ..platform.ase_values import cell_of

CLASH_FRACTION = 0.75

# Used for the metals whose radius is not tabulated.
DEFAULT_RADIUS = 2.0

# An image this close (angstrom) to where a rod or sheet goes on is part of it.
SAME_BLOCK = 0.1

# Pairs whose fractions differ by less are equally close.
SAME_FRACTION = 1e-4

# No sound structure has lattice planes this close (angstrom) or this many
# atoms per cubic angstrom, diamond has 0.18. In such a cell every atom has an
# unlimited number of others nearby, so contacts must not be searched for.
MIN_CELL_HEIGHT = 2.0
MAX_DENSITY = 0.3


class ClosePair(NamedTuple):
    """Two atoms that are not bonded.

    Attributes
    ----------
    first, second : int
        Their numbers.
    distance : float
        In angstrom.
    fraction : float
        The same as a fraction of the sum of their van der Waals radii.
    """

    first: int
    second: int
    distance: float
    fraction: float


def clash_radii(numbers: NDArray[np.int64]) -> NDArray[np.float64]:
    """Return per-atom radii whose sums are the smallest tolerated distances.

    Parameters
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers.

    Returns
    -------
    numpy.ndarray
        One radius (angstrom) per atom.
    """
    radii = vdw_radii[numbers]
    return CLASH_FRACTION * np.where(np.isnan(radii), DEFAULT_RADIUS, radii)


def number_parts(
    blocks: Iterable[Block],
) -> NDArray[np.int64]:
    """Number the parts of several blocks one after the other.

    Parameters
    ----------
    blocks : iterable of BuildingBlock or PeriodicBlock

    Returns
    -------
    numpy.ndarray of int, shape (n_atoms_of_all,)
        Atoms with the same number are close on purpose. Those of a block
        follow after those of the blocks before.
    """
    numbers, n = [np.zeros(0, dtype=int)], 0
    for block in blocks:
        numbers.append(block.parts + n)
        n = numbers[-1].max(initial=n - 1) + 1
    return np.concatenate(numbers)


def has_room(n_atoms: int, cell: NDArray[np.float64]) -> bool:
    """Return whether a unit cell is large enough for its atoms.

    The answer does not depend on which vectors describe the lattice.

    Parameters
    ----------
    n_atoms : int
        Number of atoms in the cell.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    """
    volume = abs(np.linalg.det(cell))
    if not volume or n_atoms > MAX_DENSITY * volume:
        return False
    if _smallest_height(cell) > MIN_CELL_HEIGHT:
        return True
    # The planes of a skewed cell are close to each other, whatever the lattice.
    reduced = np.asarray(minkowski_reduce(cell)[0])
    return _smallest_height(reduced) > MIN_CELL_HEIGHT


def _smallest_height(cell: NDArray[np.float64]) -> float:
    """Return the distance of the closest lattice planes that bound a cell."""
    faces = np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]])
    volume = abs(cell[0] @ faces[0])
    return float(volume / np.linalg.norm(faces, axis=1).max())


def total_overlap(
    atoms: ase.Atoms,
    bonds: ArrayLike,
    bond_images: ArrayLike,
    blocks: ArrayLike | None = None,
) -> float:
    """Return how much the atoms of a framework overlap in total.

    Atoms at most two bonds apart are left out, as they are close anyway.
    This does not hold for other periodic images of the same atoms.

    Parameters
    ----------
    atoms : ase.Atoms
        Periodic structure.
    bonds : array_like of int, shape (n_bonds, 2)
        Bonded pairs.
    bond_images : array_like of int, shape (n_bonds, 3)
        Lattice translation of the copy of the second atom that is bonded to
        the first one.
    blocks : array_like of int, shape (n_atoms,), optional
        The building block each atom belongs to. Atoms of the same block are
        left out as well, since whoever made it wanted them there: a block may
        be a pair of molecules held by hydrogen bonds. Caps are no such pair,
        so each needs its own number. The atoms of a block must lie together
        and not be wrapped into the cell. Its periodic images count.

    Returns
    -------
    float
        Sum of the squared relative penetrations of all clashing pairs,
        infinite if the cell has no room for the atoms.
    """
    if not has_room(len(atoms), cell_of(atoms)):
        return np.inf
    fractions = _contacts(
        atoms, bonds, bond_images, blocks, CLASH_FRACTION
    ).fractions
    # Every pair is listed in both directions.
    return 0.5 * float(np.sum((1.0 - fractions / CLASH_FRACTION) ** 2))


def closest_contact(
    atoms: ase.Atoms,
    bonds: ArrayLike,
    bond_images: ArrayLike,
    blocks: ArrayLike | None = None,
    lattices: Mapping[int, NDArray[np.float64]] | None = None,
) -> float:
    """Return the shortest distance between atoms that are not bonded.

    The other parameters, and which pairs count, are those of
    :func:`total_overlap`.

    Parameters
    ----------
    lattices : dict, optional
        For blocks that go on through the crystal, the vectors along which they
        repeat, as rows. Images along these are the same block.

    Returns
    -------
    float
        A fraction of the sum of the van der Waals radii, 1 at most. Values
        below ``CLASH_FRACTION`` mean that atoms overlap. 0 if the cell has no
        room for the atoms.
    """
    if not has_room(len(atoms), cell_of(atoms)):
        return 0.0
    found = _contacts(atoms, bonds, bond_images, blocks, 1.0, lattices)
    return float(np.min(found.fractions, initial=1.0))


def closest_pair(
    atoms: ase.Atoms,
    bonds: ArrayLike,
    bond_images: ArrayLike,
    blocks: ArrayLike | None = None,
    lattices: Mapping[int, NDArray[np.float64]] | None = None,
) -> ClosePair | None:
    """Return the atoms that :func:`closest_contact` is about.

    The parameters are the same. Of pairs that are equally close, the one with the
    lowest numbers is taken.

    Returns
    -------
    ClosePair or None
        ``None`` if no atoms are closer than the sum of their radii, or if the cell has
        no room for them.
    """
    if not has_room(len(atoms), cell_of(atoms)):
        return None
    found = _contacts(atoms, bonds, bond_images, blocks, 1.0, lattices)
    if not found.fractions.size:
        return None
    equal = np.flatnonzero(
        found.fractions <= found.fractions.min() + SAME_FRACTION
    )
    k = equal[np.lexsort((found.second[equal], found.first[equal]))[0]]
    return ClosePair(
        int(found.first[k]),
        int(found.second[k]),
        float(found.distances[k]),
        float(found.fractions[k]),
    )


class _Contacts(NamedTuple):
    """Close pairs of atoms that are not bonded, one entry of each array for a pair."""

    first: NDArray[np.int64]
    second: NDArray[np.int64]
    distances: NDArray[np.float64]
    fractions: NDArray[np.float64]


def _contacts(
    atoms: ase.Atoms,
    bonds: ArrayLike,
    bond_images: ArrayLike,
    blocks: ArrayLike | None,
    limit: float,
    lattices: Mapping[int, NDArray[np.float64]] | None = None,
) -> _Contacts:
    """Return all close pairs that are not bonded, each in both directions.

    Those below ``limit`` are listed, a fraction of the sum of the van der Waals radii.
    """
    radii = clash_radii(atoms.numbers) * (limit / CLASH_FRACTION)
    first, second, distances, images = touching_pairs(
        atoms.positions, cell_of(atoms), radii
    )
    if not distances.size:
        return _Contacts(first, second, distances, distances)
    near = pairs_within_two_bonds(
        np.reshape(bonds, (-1, 2)), np.reshape(bond_images, (-1, 3))
    )
    pairs = np.column_stack([first, second, images])
    keys = row_codes(np.vstack([near, pairs]))
    apart = ~np.isin(keys[len(near) :], keys[: len(near)])
    if blocks is not None:
        blocks = np.asarray(blocks)
        away = images.any(axis=1)
        for block, lattice in (lattices or {}).items():
            own = np.flatnonzero(away & (blocks[first] == block))
            steps = images[own] @ cell_of(atoms)
            outside = steps - steps @ np.linalg.pinv(lattice) @ lattice
            away[own] = np.linalg.norm(outside, axis=1) > SAME_BLOCK
        apart &= (blocks[first] != blocks[second]) | away
    first, second, distances = first[apart], second[apart], distances[apart]
    fractions = limit * distances / (radii[first] + radii[second])
    return _Contacts(first, second, distances, fractions)


def row_codes(rows: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return one integer for each row, the same one only for equal rows.

    They are much faster to look up than the rows themselves.
    """
    # The default integers of some platforms are too short.
    rows = rows.astype(np.int64)
    rows -= rows.min(axis=0)
    sizes = rows.max(axis=0) + 1
    strides = np.append(np.cumprod(sizes[:0:-1])[::-1], 1)
    codes: NDArray[np.int64] = rows @ strides
    return codes


def touching_pairs(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    radii: NDArray[np.float64],
    once: bool = False,
) -> tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]
]:
    """Return all pairs of overlapping spheres in a crystal.

    It does the same as ``ase.neighborlist.neighbor_list``, whose memory grows
    with the volume of the cell. Frameworks have much empty space.

    Parameters
    ----------
    positions : numpy.ndarray of shape (n, 3)
        Centers of the spheres.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    radii : numpy.ndarray of shape (n,)
        Radii of the spheres.
    once : bool, optional
        Whether to list every pair in one direction only, which takes less
        time.

    Returns
    -------
    first, second : numpy.ndarray of int
        Every pair is listed in both directions by default.
    distances : numpy.ndarray
        Distances between their centers.
    images : numpy.ndarray of int, shape (n, 3)
        Lattice translations of the second spheres.
    """
    return next(touching_batches(positions, cell, radii, once=once))


def touching_batches(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    radii: NDArray[np.float64],
    *,
    once: bool = False,
    max_images: int | None = None,
    max_pairs: int | None = None,
) -> Iterator[
    tuple[
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int64],
    ]
]:
    """Yield the rows of touching_pairs in batches, by default all at once.

    Limit the copies during expansion and the possible matches before
    querying either tree. Even a small tree can match every point in another.
    """
    inverse = np.linalg.inv(cell)
    fractional = positions @ inverse
    # Keep the platform integer type of touching_pairs. A bounded search
    # can reach translations beyond the range of a browser's array indices.
    if max_pairs is not None:
        max_images = min(max_images or max_pairs, max_pairs)
    dtype = int if max_images is None else np.int64
    home = np.floor(fractional).astype(dtype)
    fractional -= home
    centers = fractional @ cell
    reach = 2 * np.max(radii)
    margin = reach * np.linalg.norm(inverse, axis=0)

    n = len(positions)
    size = max_images or n
    for lo in range(0, n, size):
        indices = np.arange(lo, min(lo + size, n))
        zeros = np.zeros((len(indices), 3), dtype=dtype)
        for copies, shifts in _image_batches(
            fractional, margin, indices, zeros, once, max_images
        ):
            tree = cKDTree((fractional[copies] + shifts) @ cell)
            rows = (
                size
                if max_pairs is None
                else min(size, max_pairs // len(copies))
            )
            for start in range(0, n, rows):
                pairs = cKDTree(
                    centers[start : start + rows]
                ).sparse_distance_matrix(tree, reach, output_type="ndarray")
                first = pairs["i"]
                if start:
                    first = first + start
                second, distances = copies[pairs["j"]], pairs["v"]
                shifted = shifts.any(axis=1)[pairs["j"]]
                others = first < second if once else first != second
                keep = np.flatnonzero(
                    (distances < radii[first] + radii[second])
                    & (shifted | others)
                )
                first, second = first[keep], second[keep]
                images = shifts[pairs["j"][keep]] + home[first] - home[second]
                yield first, second, distances[keep], images


def _image_batches(
    fractional: NDArray[np.float64],
    margin: NDArray[np.float64],
    copies: NDArray[np.int64],
    shifts: NDArray[np.int64],
    once: bool,
    limit: int | None,
    axis: int = 0,
) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Yield copies in the cell or within reach of its faces, one axis at a time."""
    if axis == 3:
        yield copies, shifts
        return
    width = margin[axis]
    extent = math.ceil(width)
    count = 2 * extent + 1
    # Bound the broadcast even when one axis alone exceeds the budget.
    size = count if limit is None else limit // len(copies)
    for lo in range(0, count, size):
        steps = np.arange(lo, min(lo + size, count), dtype=np.int64)
        if size < count:
            # Visit nearby images first when the range is split.
            steps = np.where(steps % 2, -(steps // 2) - 1, steps // 2)
        else:
            steps -= extent
        moved = fractional[copies, axis] + steps[:, None]
        inside = (moved >= -width) & (moved <= 1 + width)
        if once:
            # Of two opposite shifts, the first number that is not 0 is
            # positive in one.
            inside &= shifts.any(axis=1) | (steps[:, None] >= 0)
        step, near = np.nonzero(inside)
        if len(near):
            images = shifts[near]
            images[:, axis] = steps[step]
            yield from _image_batches(
                fractional, margin, copies[near], images, once, limit, axis + 1
            )


def pairs_within_two_bonds(
    bonds: NDArray[np.int64], images: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Return rows of two atoms and the image of the second one.

    Every pair that is bonded or has a common neighbor is listed in both
    directions.
    """
    steps = np.vstack(
        [np.hstack([bonds, images]), np.hstack([bonds[:, ::-1], -images])]
    )
    steps = steps[np.argsort(steps[:, 0], kind="stable")]
    # Combine all steps that leave from the same atom.
    first = np.searchsorted(steps[:, 0], steps[:, 0], side="left")
    counts = np.searchsorted(steps[:, 0], steps[:, 0], side="right") - first
    left = np.repeat(np.arange(len(steps)), counts)
    right = np.arange(len(left)) - np.repeat(
        np.cumsum(counts) - counts - first, counts
    )
    angles = np.hstack(
        [
            steps[left, 1:2],
            steps[right, 1:2],
            steps[right, 2:] - steps[left, 2:],
        ]
    )
    return np.vstack([steps, angles])
