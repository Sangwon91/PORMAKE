"""Find the operations that map the atoms of a finished structure onto each other.

The operations of a net say what a structure of ideal blocks could have, and
those of the joints what it could have when it settles. This module looks at the
atoms themselves, so it needs neither, and it does not matter how the structure
was made.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from ase.geometry import minkowski_reduce
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..blocks.building_block import BuildingBlock
from ..nets.operations import (
    NetGroup,
    Operations,
    lattice_rotations,
    primitive_basis,
    wrap_into_cell,
)

# An operation counts if it brings every atom this close (angstrom) to an equal
# one. The first value whose operations form a group is used. Blocks from crystals
# deviate by some hundredths of an angstrom from the symmetry that they are
# meant to have.
TOLERANCES = (0.1, 0.02, 0.004)
# An atom stays where it is if it moves by less than this (angstrom). It is more
# than the errors above, and less than half of any distance between atoms.
SAME_ATOM = 0.3
# So many bonds around an atom tell which atoms can be equal to it.
KIND_RADIUS = 4
# How many atoms are looked at first. Most operations fail for one of them.
N_PROBES = 8


def atom_kinds(bbs: Sequence[BuildingBlock]) -> list[NDArray[np.int64]]:
    """Number the atoms of blocks so that only equal ones can be images.

    Parameters
    ----------
    bbs : list of BuildingBlock

    Returns
    -------
    list of numpy.ndarray of int, shape (n_atoms,)
        One for each block. Atoms with the same number are of one element, and
        so are the atoms that they are bonded to, and those behind them.
    """
    bonded: list[list[int]] = []
    for bb in bbs:
        start = len(bonded)
        bonded += [[] for _ in range(bb.n_atoms)]
        for i, j in np.asarray(bb.bonds, dtype=int).reshape(-1, 2).tolist():
            bonded[start + i].append(start + j)
            bonded[start + j].append(start + i)
    kinds = np.concatenate([bb.atoms.numbers for bb in bbs]).tolist()
    for _ in range(KIND_RADIUS):
        around = [
            (kinds[i], *sorted(kinds[j] for j in others))
            for i, others in enumerate(bonded)
        ]
        number = {kind: n for n, kind in enumerate(sorted(set(around)))}
        kinds = [number[kind] for kind in around]
    ends = np.cumsum([bb.n_atoms for bb in bbs])[:-1]
    return np.split(np.array(kinds), ends)


class PrimitiveCell(NamedTuple):
    """The smallest cell of a structure.

    Attributes
    ----------
    cell : numpy.ndarray of shape (3, 3)
        Its lattice vectors as rows.
    first : numpy.ndarray of int, shape (n,)
        For each atom of the larger cell the first one that is its copy. Those
        that are their own are the atoms of the smallest cell.
    """

    cell: NDArray[np.float64]
    first: NDArray[np.int64]


class PlacedAtoms:
    """Atoms in a cell.

    Parameters
    ----------
    positions : numpy.ndarray of shape (n, 3)
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    kinds : numpy.ndarray of int, shape (n,)
        Only atoms with the same number can be images of each other.
    """

    def __init__(
        self,
        positions: NDArray[np.float64],
        cell: NDArray[np.float64],
        kinds: NDArray[np.int64],
    ) -> None:
        """Prepare the search for the atom at some place."""
        self.cell, self.kinds = cell, kinds
        inverse = np.linalg.inv(cell)
        self.x = positions @ inverse
        self._tree = cKDTree(wrap_into_cell(self.x), boxsize=1.0)
        # The search in fractional coordinates has to include all atoms within
        # a distance. The distance itself is checked after.
        self._stretch = np.linalg.norm(inverse, 2)
        numbers, counts = np.unique(kinds, return_counts=True)
        self._rarest = np.flatnonzero(kinds == numbers[np.argmin(counts)])

    def primitive(self) -> PrimitiveCell:
        """Return the :class:`PrimitiveCell`."""
        for tolerance in TOLERANCES:
            found = self._translations(tolerance)
            if found is not None:
                shifts, images = found
                cell, _ = minkowski_reduce(primitive_basis(shifts) @ self.cell)
                return PrimitiveCell(np.asarray(cell), images.min(axis=0))
        return PrimitiveCell(self.cell, np.arange(len(self.x)))

    def equal_mirror_image(self, tolerance: float) -> bool:
        """Return whether the atoms can be laid on their mirror image.

        Parameters
        ----------
        tolerance : float
            How far (angstrom) an atom of one may be from that of the other.

        Returns
        -------
        bool
            Whether an operation that mirrors maps the atoms onto each other. If
            not, they are chiral.
        """
        cell, first = self.primitive()
        own = np.unique(first)
        # A larger cell can lack symmetry that the crystal has.
        atoms = PlacedAtoms((self.x @ self.cell)[own], cell, self.kinds[own])
        everything = np.arange(len(own))
        for rotation in lattice_rotations(cell, tolerance):
            if np.linalg.det(rotation) > 0:
                continue
            for offset in atoms._offsets(
                rotation, atoms._rarest[0], atoms._rarest, 2 * tolerance
            ):
                # One atom gives the offset, and it can be off itself.
                match = atoms._match(
                    rotation, offset, everything, 2 * tolerance
                )
                if match is not None and atoms._match(
                    rotation, offset - match[1], everything, tolerance
                ):
                    return True
        return False

    def symmetry(self, chosen: NDArray[np.int64]) -> NetGroup:
        """Return the group of all operations and what they do to some atoms.

        Parameters
        ----------
        chosen : numpy.ndarray of int
            The atoms that the group is to act on. All their images have to be
            among them.

        Returns
        -------
        pormake.nets.operations.NetGroup
            Its slots are the chosen atoms.
        """
        for tolerance in TOLERANCES:
            group = self._group(chosen, tolerance)
            if group is not None:
                return group
        identity = np.eye(3, dtype=int)[None], np.zeros((1, 3))
        same = [np.arange(len(chosen))]
        operations = Operations(*identity, np.zeros((1, 3)))
        return NetGroup(operations, None, (same, same))

    def count_fixed(self, group: NetGroup) -> NDArray[np.int64]:
        """Return how many atoms stay where they are under each operation.

        By Burnside's lemma, the mean of these numbers over a group is the
        number of atoms that it leaves different.

        Parameters
        ----------
        group : pormake.nets.operations.NetGroup
            What :meth:`symmetry` returned.

        Returns
        -------
        numpy.ndarray of int, shape (g,)
        """
        rotations, offsets, shifts = group.operations
        counts = np.empty((len(rotations), len(shifts)), dtype=int)
        for p, (rotation, offset) in enumerate(
            zip(rotations, offsets, strict=True)
        ):
            moves = self.x @ (rotation - np.eye(3)).T + offset
            for t, shift in enumerate(shifts):
                away = moves + shift
                away = (away - np.rint(away)) @ self.cell
                near = np.einsum("ni,ni->n", away, away) < SAME_ATOM**2
                counts[p, t] = np.count_nonzero(near)
        return counts.ravel()

    def _group(
        self, chosen: NDArray[np.int64], tolerance: float
    ) -> NetGroup | None:
        """Return the group for one tolerance, None if there is none."""
        translations = self._translations(tolerance)
        if translations is None:
            return None
        shifts, images = translations
        number = np.full(len(self.x), -1)
        number[chosen] = np.arange(len(chosen))

        # Atoms that are copies of others behave as these do.
        first = np.flatnonzero(images.min(axis=0) == np.arange(len(self.x)))
        anchor, targets = self._rarest[0], np.intersect1d(self._rarest, first)
        identity = np.eye(3, dtype=int)
        found = [(identity, np.zeros(3), np.arange(len(chosen)))]
        for rotation in lattice_rotations(self.cell, tolerance):
            if (rotation == identity).all():
                continue
            for offset in self._offsets(rotation, anchor, targets, tolerance):
                match = self._match(rotation, offset, first, tolerance)
                if match is None:
                    continue
                offset = offset - match[1]
                # The copies are off by the errors of the translations, too.
                match = self._match(rotation, offset, chosen, 2 * tolerance)
                if match is not None:
                    found.append((rotation, offset, number[match[0]]))
                    break
        rotations, offsets, moved = zip(*found, strict=True)
        operations = Operations(np.array(rotations), np.array(offsets), shifts)
        moved_by_shifts = list(number[images[:, chosen]])
        try:
            group = NetGroup(operations, None, (list(moved), moved_by_shifts))
            _ = group.product, group.excess, group.rotated
        except KeyError:
            # A product of two operations is not among them.
            return None
        return group

    def _match(
        self,
        rotation: NDArray[np.int64],
        offset: NDArray[np.float64],
        rows: NDArray[np.int64],
        tolerance: float,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]] | None:
        """Return the images of some atoms and the mean of their errors.

        None if one of them has no image, or two of them have the same. The
        latter happens if atoms are closer to each other than the tolerance.
        """
        x = self.x[rows] @ rotation.T + offset
        distances, found = self._tree.query(
            wrap_into_cell(x), distance_upper_bound=tolerance * self._stretch
        )
        if not np.isfinite(distances).all():
            return None
        if (self.kinds[found] != self.kinds[rows]).any():
            return None
        if len(np.unique(found)) < len(found):
            return None
        errors = x - self.x[found]
        errors -= np.rint(errors)
        if np.linalg.norm(errors @ self.cell, axis=1).max() > tolerance:
            return None
        return found, errors.mean(axis=0)

    def _offsets(
        self,
        rotation: NDArray[np.int64],
        anchor: int | np.integer,
        targets: NDArray[np.int64],
        tolerance: float,
    ) -> NDArray[np.float64]:
        """Return the offsets that may complete a rotation to an operation."""
        offsets = self.x[targets] - rotation @ self.x[anchor]
        probes = np.linspace(0, len(self.x) - 1, N_PROBES).astype(int)
        distances, _ = self._tree.query(
            wrap_into_cell(self.x[probes] @ rotation.T + offsets[:, None]),
            distance_upper_bound=tolerance * self._stretch,
        )
        likely: NDArray[np.float64] = offsets[
            np.isfinite(distances).all(axis=1)
        ]
        return likely

    def _translations(
        self, tolerance: float
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]] | None:
        """Return all translations and the images of all atoms under them.

        None if they are no group.
        """
        everything, identity = np.arange(len(self.x)), np.eye(3, dtype=int)
        anchor = self._rarest[0]
        shifts, images = np.zeros((1, 3)), everything[None]
        for offset in self._offsets(identity, anchor, self._rarest, tolerance):
            known = self.x[images[:, anchor]] - self.x[anchor] - offset
            known -= np.rint(known)
            if (np.abs(known) < 1e-9).all(axis=1).any():
                continue
            match = self._match(identity, offset, everything, tolerance)
            if match is None:
                continue
            step, error = match
            # Its multiples come along, each together with all known ones.
            image, more_images, more_shifts = step, [images], [shifts]
            while not (images[:, anchor] == image[anchor]).any():
                more_shifts.append(shifts + len(more_shifts) * (offset - error))
                more_images.append(image[images])
                image = step[image]
            shifts = np.concatenate(more_shifts)
            images = np.concatenate(more_images)
        # A translation as often as there are translations is a lattice vector.
        n = len(shifts)
        exact = np.rint(shifts * n) / n
        errors = np.linalg.norm((shifts - exact) @ self.cell, axis=1)
        if errors.max() > 2 * tolerance or not np.isclose(
            n * abs(np.linalg.det(primitive_basis(exact % 1.0))), 1.0
        ):
            return None
        return exact % 1.0, images
