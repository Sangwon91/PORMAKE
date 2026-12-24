"""Measure how much atoms that are not bonded overlap.

Two atoms count as overlapping when they are closer than
``CLASH_FRACTION`` of the sum of their van der Waals radii. The neighboring
hydrogens of two coplanar aromatic rings, which do occur in crystals, stay
just above that limit, while a chlorine atom pushed into a carboxylate falls
below it.
"""

import ase.neighborlist
import numpy as np
from ase.data import vdw_radii

CLASH_FRACTION = 0.75

# Used for the metals whose radius is not tabulated.
DEFAULT_RADIUS = 2.0

# No sound structure has lattice planes this close (angstrom) or this many
# atoms per cubic angstrom, diamond has 0.18. In such a cell every atom has an
# unlimited number of others nearby, so contacts must not be searched for.
MIN_CELL_HEIGHT = 2.0
MAX_DENSITY = 0.3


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


def has_room(n_atoms, cell):
    """Return whether a unit cell is large enough for its atoms.

    Parameters
    ----------
    n_atoms : int
        Number of atoms in the cell.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    """
    a, b, c = cell
    faces = [np.cross(b, c), np.cross(c, a), np.cross(a, b)]
    volume = abs(a @ faces[0])
    return bool(
        volume > MIN_CELL_HEIGHT * np.linalg.norm(faces, axis=1).max()
        and n_atoms <= MAX_DENSITY * volume
    )


def total_overlap(atoms, bonds, bond_images):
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

    Returns
    -------
    float
        Sum of the squared relative penetrations of all clashing pairs,
        infinite if the cell has no room for the atoms.
    """
    if not has_room(len(atoms), atoms.cell[:]):
        return np.inf

    radii = clash_radii(atoms.numbers)
    first, second, distances, images = ase.neighborlist.neighbor_list(
        "ijdS", atoms, radii
    )
    near = _pairs_within_two_bonds(
        np.reshape(bonds, (-1, 2)), np.reshape(bond_images, (-1, 3))
    )
    pairs = np.column_stack([first, second, images])
    _, labels = np.unique(np.vstack([near, pairs]), axis=0, return_inverse=True)
    labels = labels.ravel()
    apart = ~np.isin(labels[len(near) :], labels[: len(near)])

    limits = radii[first[apart]] + radii[second[apart]]
    # Every pair is listed in both directions.
    return 0.5 * float(np.sum((1.0 - distances[apart] / limits) ** 2))


def _pairs_within_two_bonds(bonds, images):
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
