"""Measure how much atoms that are not bonded overlap.

Two atoms count as overlapping when they are closer than
``CLASH_FRACTION`` of the sum of their van der Waals radii. The neighboring
hydrogens of two coplanar aromatic rings, which do occur in crystals, stay
just above that limit, while a chlorine atom pushed into a carboxylate falls
below it.
"""

from itertools import product

import ase.neighborlist
import numpy as np
import scipy.sparse
from ase.data import vdw_radii

CLASH_FRACTION = 0.75

# Used for the metals whose radius is not tabulated.
DEFAULT_RADIUS = 2.0


def clash_radii(numbers):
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


def atoms_within(center, radius, positions, cell):
    """Find all periodic images of atoms inside a sphere.

    Parameters
    ----------
    center : numpy.ndarray of shape (3,)
        Center of the sphere.
    radius : float
        Its radius.
    positions : numpy.ndarray of shape (n, 3)
        Atoms of one unit cell.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.

    Returns
    -------
    indices : numpy.ndarray of int, shape (m,)
        Which atom each hit is an image of.
    images : numpy.ndarray of shape (m, 3)
        Positions of the hits.
    """
    inverse_cell = np.linalg.inv(cell)
    fractional = (positions - center) @ inverse_cell
    fractional -= np.rint(fractional)

    # The spacing of the lattice planes is the inverse length of the columns
    # of the inverse cell.
    reach = radius * np.linalg.norm(inverse_cell, axis=0)
    counts = np.floor(reach + 0.5).astype(int)
    shifts = np.array(
        list(product(*(range(-count, count + 1) for count in counts)))
    )

    offsets = (fractional + shifts[:, np.newaxis]) @ cell
    shift, index = np.nonzero(np.sum(offsets**2, axis=-1) < radius**2)
    return index, center + offsets[shift, index]


def overlap(points, radii, others, other_radii, ignored=None):
    """Return how much one group of atoms overlaps with another.

    Parameters
    ----------
    points : numpy.ndarray of shape (..., n, 3)
        One or more placements of the first group.
    radii : numpy.ndarray of shape (n,)
        Its radii from :func:`clash_radii`.
    others : numpy.ndarray of shape (m, 3)
        Atoms of the second group.
    other_radii : numpy.ndarray of shape (m,)
        Their radii.
    ignored : numpy.ndarray of bool, shape (n, m), optional
        Pairs to leave out, for example because they are bonded.

    Returns
    -------
    numpy.ndarray of shape (...)
        Sum over all pairs of the squared relative penetration, 0 without
        any clash.
    """
    offsets = points[..., :, np.newaxis, :] - others
    distances = np.linalg.norm(offsets, axis=-1)
    limits = radii[:, np.newaxis] + other_radii
    if ignored is not None:
        limits = np.where(ignored, 1e-9, limits)
    return np.sum(np.maximum(1.0 - distances / limits, 0.0) ** 2, axis=(-2, -1))


def total_overlap(atoms, bonds):
    """Return how much the atoms of a framework overlap in total.

    Atoms at most two bonds apart are left out, as they are close anyway.

    Parameters
    ----------
    atoms : ase.Atoms
        Periodic structure.
    bonds : numpy.ndarray of int, shape (n_bonds, 2)
        Bonded pairs.

    Returns
    -------
    float
        Sum of the squared relative penetrations of all clashing pairs.
    """
    radii = clash_radii(atoms.numbers)
    first, second, distances = ase.neighborlist.neighbor_list(
        "ijd", atoms, radii
    )

    n = len(atoms)
    adjacency = scipy.sparse.coo_array(
        (np.ones(len(bonds), dtype=int), (bonds[:, 0], bonds[:, 1])), (n, n)
    ).tocsr()
    adjacency = adjacency + adjacency.T
    near = scipy.sparse.coo_array(adjacency + adjacency @ adjacency)
    apart = ~np.isin(
        first.astype(np.int64) * n + second,
        near.row.astype(np.int64) * n + near.col,
    )

    limits = radii[first[apart]] + radii[second[apart]]
    # Every pair is listed in both directions.
    return 0.5 * float(np.sum((1.0 - distances[apart] / limits) ** 2))
