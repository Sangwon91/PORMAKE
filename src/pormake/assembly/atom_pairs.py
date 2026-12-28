"""List the atoms of rigid blocks that touch or nearly do.

A search through the whole cell takes long. So atoms are listed that are a little
farther apart than what counts, and the list is used until they may have moved
that far.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .contacts import clash_radii, has_room, touching_pairs
from .moving_vectors import UNIT, Arrangement, Ends, lengths_of

# Overlapping atoms are looked for up to this distance (angstrom) beyond their
# contact, so that the list stays valid for a few steps.
SKIN = 0.8

# They are chosen from a list that reaches this far, which holds for many steps.
# It is not worth its time if distances change by more than this in one of them.
WIDE_SKIN = 3.0
SMALL_DRIFT = 0.8


class Pairs(NamedTuple):
    """Atoms that touch or may do so soon.

    Attributes
    ----------
    first, second : numpy.ndarray of int, shape (m,)
        The atoms of each pair, which is listed once.
    images : numpy.ndarray of int, shape (m, 3)
        Lattice translations of the second one.
    sums : numpy.ndarray of shape (m,)
        The smallest distances that are tolerated.
    positions : numpy.ndarray of shape (n_atoms, 3)
        Where all atoms were when the list was made.
    cell : numpy.ndarray of shape (3, 3)
        The cell then.
    skin : float
        How much farther (angstrom) than their contact the atoms were at most.
    """

    first: NDArray[np.int64]
    second: NDArray[np.int64]
    images: NDArray[np.int64]
    sums: NDArray[np.float64]
    positions: NDArray[np.float64]
    cell: NDArray[np.float64]
    skin: float


class AtomPairs:
    """The atoms of rigid blocks, and which of them may overlap.

    Parameters
    ----------
    atoms : Ends
        The vectors to all atoms from the centers of their blocks.
    numbers : numpy.ndarray of int, shape (k,)
        Their atomic numbers.
    bonded : numpy.ndarray of int, shape (b, 5)
        Two atoms and the lattice translation of the second one, for all pairs
        that are too close by bonds to overlap.
    periods : list of numpy.ndarray of int, shape (d, 3)
        For every block the lattice translations along which it repeats.

    Attributes
    ----------
    listed : Pairs or None
        What :meth:`find` found last.
    """

    def __init__(
        self,
        atoms: Ends,
        numbers: NDArray[np.int64],
        bonded: NDArray[np.int64],
        periods: list[NDArray[np.int64]],
    ) -> None:
        """Prepare the search for overlap between all atoms."""
        self.atoms = atoms
        self._radii = clash_radii(numbers)
        self._periods = periods
        self._endless = [body for body, rows in enumerate(periods) if len(rows)]
        codes = self._pair_codes(bonded[:, 0], bonded[:, 1], bonded[:, 2:])
        # The last one is larger than any other, so there always is a next one.
        self._near = np.append(np.unique(codes), np.iinfo(np.int64).max)
        self.listed: Pairs | None = None
        self._wide: Pairs | None = None
        # The arrangement whose positions were asked for last, and these.
        self._latest: tuple[Arrangement, NDArray[np.float64]] | None = None
        # Pairs that may be closer than others, and how close.
        self._accepted: tuple[NDArray[np.int64], NDArray[np.float64]] | None
        self._accepted = None

    def accept(
        self, arrangement: Arrangement, bodies: NDArray[np.bool_]
    ) -> None:
        """Tolerate how close the atoms of some blocks are to each other.

        Parameters
        ----------
        arrangement : Arrangement
            Where they are.
        bodies : numpy.ndarray of bool, shape (n,)
            The blocks. Atoms of all others keep their distance.
        """
        if not self.find(arrangement, 1.0) or self.listed is None:
            return
        first, second, images, sums, positions, cell, _ = self.listed
        apart = lengths_of(positions[second] - positions[first] + images @ cell)
        owners = self.atoms.bodies
        close = (apart < sums) & bodies[owners[first]] & bodies[owners[second]]
        first, second, images = first[close], second[close], images[close]
        codes = np.concatenate(
            [
                self._pair_codes(first, second, images),
                self._pair_codes(second, first, -images),
            ]
        )
        order = np.argsort(codes)
        # As in the list of bonded atoms, there always is a next one.
        self._accepted = (
            np.append(codes[order], np.iinfo(np.int64).max),
            np.append(np.tile(apart[close], 2)[order], np.inf),
        )
        self.listed = self._wide = None

    def positions(self, arrangement: Arrangement) -> NDArray[np.float64]:
        """Return the positions of all atoms without connection points."""
        # The same ones are often asked for again.
        if self._latest is not None and self._latest[0] is arrangement:
            return self._latest[1]
        centers, rotations, _ = arrangement
        bodies = self.atoms.bodies
        positions: NDArray[np.float64] = centers[bodies] + np.einsum(
            "mi,mij->mj", self.atoms.vectors, rotations[bodies]
        )
        self._latest = arrangement, positions
        return positions

    def find(self, arrangement: Arrangement, clearance: float) -> bool:
        """List the atoms that touch or nearly do.

        Parameters
        ----------
        arrangement : Arrangement
            Where the blocks are.
        clearance : float
            As for :class:`~pormake.assembly.rigid_blocks.RigidBlocks`. With 0,
            no atoms are listed.

        Returns
        -------
        bool
            Whether the cell has room for the atoms at all.
        """
        positions, cell = self.positions(arrangement), arrangement.cell
        latest, self.listed = self.listed, None
        if not has_room(len(positions), cell):
            return False
        if not clearance:
            return True
        # A list that reaches far is worth its time once atoms move little.
        drift = np.inf if latest is None else self._drift(latest, arrangement)
        first, second, images, sums = self._near_pairs(
            arrangement, WIDE_SKIN if drift < SMALL_DRIFT else SKIN
        )
        apart = positions[second] - positions[first] + images @ cell
        close = np.flatnonzero(
            np.einsum("mi,mi->m", apart, apart) < (sums + SKIN) ** 2
        )
        pairs = first[close], second[close], images[close], sums[close]
        self.listed = Pairs(*pairs, positions, cell, SKIN)
        return True

    def _near_pairs(
        self, arrangement: Arrangement, skin: float
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.float64],
    ]:
        """List the atoms that may touch before they have moved far.

        Searching the whole cell takes much longer than looking through a list
        that reaches far, which stays valid for many steps.

        Parameters
        ----------
        arrangement : Arrangement
            Where the blocks are.
        skin : float
            How much farther (angstrom) than their contact atoms may be if a
            new list is needed.

        Returns
        -------
        first, second : numpy.ndarray of int, shape (m,)
        images : numpy.ndarray of int, shape (m, 3)
        sums : numpy.ndarray of shape (m,)
            The smallest distances that are tolerated.
        """
        wide = self._wide
        if wide and self._drift(wide, arrangement) < wide.skin - SKIN:
            return wide[:4]
        positions, cell = self.positions(arrangement), arrangement.cell
        first, second, _, images = touching_pairs(
            positions, cell, self._radii + skin / 2, once=True
        )
        bodies = self.atoms.bodies
        # Most neighbors in a large molecule belong to the same rigid
        # block. Do not look them up among the bonds between blocks.
        x, y, z = images.T
        keep = (bodies[first] != bodies[second]) | ((x | y | z) != 0)
        between = np.flatnonzero(keep)
        codes = self._pair_codes(
            first[between], second[between], images[between]
        )
        # Looking them up in a sorted list is faster than numpy.isin.
        places = np.searchsorted(self._near, codes)
        keep[between] = self._near[places] != codes
        if self._endless:
            # A rod does not overlap with itself further on.
            same = np.flatnonzero(keep & (bodies[first] == bodies[second]))
            keep[same] = ~self._inside(bodies[first[same]], images[same])
        first, second, images = first[keep], second[keep], images[keep]
        sums = self._radii[first] + self._radii[second]
        if self._accepted is not None:
            known, distances = self._accepted
            codes = self._pair_codes(first, second, images)
            places = np.searchsorted(known, codes)
            is_known = known[places] == codes
            sums[is_known] = distances[places[is_known]]
        pairs = Pairs(first, second, images, sums, positions, cell, skin)
        if skin > SKIN:
            self._wide = pairs
        return pairs[:4]

    def _inside(
        self, bodies: NDArray[np.int64], images: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        """Return whether lattice translations map blocks onto themselves.

        Parameters
        ----------
        bodies : numpy.ndarray of int, shape (m,)
        images : numpy.ndarray of int, shape (m, 3)
        """
        inside = np.zeros(len(bodies), dtype=bool)
        for body in self._endless:
            rows = np.flatnonzero(bodies == body)
            steps = images[rows] @ np.linalg.pinv(self._periods[body])
            left = np.rint(steps) @ self._periods[body] - images[rows]
            inside[rows] = (np.abs(left) < 1e-6).all(axis=1)
        return inside

    def closest(self) -> float:
        """Return how close the listed atoms came to each other.

        Returns
        -------
        float
            The smallest distance as a fraction of what is tolerated, infinite
            if none are listed.
        """
        assert self.listed is not None
        first, second, images, sums, positions, cell, _ = self.listed
        apart = positions[second] + images @ cell - positions[first]
        return float(np.min(lengths_of(apart) / sums, initial=np.inf))

    def _pair_codes(
        self,
        first: NDArray[np.int64],
        second: NDArray[np.int64],
        images: NDArray[np.int64],
    ) -> NDArray[np.int64]:
        """Return an integer for each pair of atoms and lattice translation.

        Only translations by up to 511 cells differ, which is far more than
        any two neighbors are apart.
        """
        # The default integers of some platforms are too short.
        strides = np.array([1 << 20, 1 << 10, 1], dtype=np.int64)
        pairs = first.astype(np.int64) * len(self._radii) + second
        codes: NDArray[np.int64] = pairs * (1 << 30) + (images + 512) @ strides
        return codes

    def _drift(self, pairs: Pairs, arrangement: Arrangement) -> float:
        """Return by how much distances can have changed since a list was made.

        Parameters
        ----------
        pairs : Pairs
            The list. Only distances that it reaches to are looked at.
        arrangement : Arrangement
            Where the blocks are now.
        """
        # What all atoms do together with the cell changes a distance by no
        # larger fraction than the strain.
        strain = np.linalg.solve(pairs.cell, arrangement.cell)
        moved = self.positions(arrangement) - pairs.positions @ strain
        moved -= moved.mean(axis=0)
        stretch = np.linalg.norm(strain - UNIT)
        reach = 2 * self._radii.max() + pairs.skin
        return float(2 * lengths_of(moved).max() + stretch * reach)

    def is_outdated(self, arrangement: Arrangement, clearance: float) -> bool:
        """Return whether atoms may touch that are not in the list of pairs."""
        if not clearance:
            return False
        if self.listed is None:
            return True
        beyond = (clearance - 1) * 2 * self._radii.max()
        return bool(self._drift(self.listed, arrangement) > SKIN - beyond)
