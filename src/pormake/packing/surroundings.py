"""Tell how much room there is between a piece of a structure and copies of it.

Arrangements are compared by it, so the rules for equally good ones are here, too.
"""

import itertools
from collections.abc import Iterator
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..assembly.contacts import CLASH_FRACTION, clash_radii
from ..assembly.owners import images_around

# Arrangements are equally good if their room differs by less than this, or
# their contact by less than this fraction. Both are well above the noise in the
# coordinates of a built framework. Among equal ones a fixed rule decides.
SAME_ROOM = 2e-3
SAME_CONTACT = 1e-2

# Contact of two layers: the sum of (radii / distance) to this power over all
# pairs of atoms that are closer than this (angstrom).
CONTACT_POWER = 12
CONTACT_REACH = 9.0

# Atoms with which arrangements are compared before all atoms are.
_SAMPLE_SIZES = (1, 4, 12, 48)


class Surroundings:
    """The atoms of a piece with all its images, asked for its nearest atoms.

    Parameters
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers.
    positions : numpy.ndarray of shape (n, 3)
        Cartesian positions.
    lattice : numpy.ndarray of shape (k, 3)
        The vectors along which the piece repeats.
    """

    def __init__(
        self,
        numbers: NDArray[np.int64],
        positions: NDArray[np.float64],
        lattice: NDArray[np.float64],
    ) -> None:
        self.positions = positions
        self.radii = clash_radii(numbers) / CLASH_FRACTION
        self.lattice = lattice
        self.inverse = np.linalg.pinv(lattice)
        self.home = self._folded(positions)
        # No point is farther from the nearest image of an atom, measured along
        # the lattice, than half the diagonal of a box with these edges.
        edges = np.diagonal(np.linalg.qr(lattice.T)[1])
        self.reach = np.linalg.norm(edges) / 2 + 1e-6
        self.trees = self._trees(self.reach)

    def _folded(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Move points into the cell."""
        return points - np.floor(points @ self.inverse) @ self.lattice

    def _trees(self, margin: float) -> list[tuple[float, cKDTree]]:
        """Return a search tree for the atoms of every radius."""
        trees = []
        for radius in np.unique(self.radii):
            own = self.home[self.radii == radius]
            indices, cells = images_around(own, self.lattice, margin)
            points = own[indices] + cells @ self.lattice
            trees.append((float(radius), cKDTree(points)))
        return trees

    def ratios(
        self,
        points: NDArray[np.float64],
        radii: NDArray[np.float64],
        limit: float = np.inf,
    ) -> NDArray[np.float64]:
        """Return the distance of points to the nearest atoms over the radii.

        It is infinite where it exceeds ``limit``, which saves time.
        """
        folded = self._folded(points)
        best = np.full(len(points), np.inf)
        for radius, tree in self.trees:
            bound = limit * (np.max(radii) + radius)
            distances, _ = tree.query(folded, distance_upper_bound=bound)
            np.minimum(best, distances / (radii + radius), out=best)
        return best

    def room(
        self,
        shifts: NDArray[np.float64],
        atoms: NDArray[np.int64] | None = None,
        sign: int = 1,
        limit: float = np.inf,
    ) -> NDArray[np.float64]:
        """Return the room between the piece and moved copies of it.

        Parameters
        ----------
        shifts : numpy.ndarray of shape (m, 3)
            Where the copies go.
        atoms : numpy.ndarray of int, optional
            Look at these atoms of the copy only, which gives an upper bound.
        sign : int, optional
            -1 for copies that are inverted through the origin first.
        limit : float, optional
            Room above this need not be known, and is returned as infinite.

        Returns
        -------
        numpy.ndarray of shape (m,)
        """
        chosen = slice(None) if atoms is None else atoms
        own, radii = sign * self.positions[chosen], self.radii[chosen]
        at_once = max(1, 200_000 // len(own))
        rooms = [np.empty(0)]
        for k in range(0, len(shifts), at_once):
            part = shifts[k : k + at_once]
            points = (part[:, np.newaxis] + own).reshape(-1, 3)
            ratios = self.ratios(points, np.tile(radii, len(part)), limit)
            rooms.append(ratios.reshape(len(part), -1).min(axis=1))
        return np.concatenate(rooms)

    def samples(self) -> Iterator[NDArray[np.int64]]:
        """Yield a few atoms, then more, to sort out what has no room."""
        n = len(self.positions)
        for size in _SAMPLE_SIZES:
            if size < n:
                yield np.linspace(0, n - 1, size).astype(int)

    @cached_property
    def _all(self) -> tuple[cKDTree, NDArray[np.float64]]:
        """Tree of all atoms, whatever their radius, and the radii."""
        indices, cells = images_around(self.home, self.lattice, CONTACT_REACH)
        points = self.home[indices] + cells @ self.lattice
        return cKDTree(points), self.radii[indices]

    def contact(self, shift: NDArray[np.float64]) -> float:
        """Return how much a moved copy presses against the piece.

        It grows steeply when atoms come closer and says more than the room, which
        depends on a single pair.
        """
        tree, radii = self._all
        pairs = cKDTree(
            self._folded(self.positions + shift)
        ).sparse_distance_matrix(tree, CONTACT_REACH, output_type="ndarray")
        distances = np.maximum(pairs["v"], 0.5)
        sums = self.radii[pairs["i"]] + radii[pairs["j"]]
        return float(np.sum((sums / distances) ** CONTACT_POWER))

    def pushes(
        self,
        points: NDArray[np.float64],
        radii: NDArray[np.float64],
        limit: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the vectors to points from all atoms that are close to them.

        Returns
        -------
        vectors : numpy.ndarray of shape (m, 3)
        sums : numpy.ndarray of shape (m,)
            Sums of the radii. Pairs farther apart than ``limit`` times the sum
            are left out.
        """
        folded = self._folded(points)
        # The trees hold images up to ``reach`` around the cell, and pairs
        # beyond the nearest image may be farther away.
        reach = limit * (radii.max() + self.radii.max())
        trees = self.trees if reach <= self.reach else self._trees(reach)
        vectors, sums = [], []
        for radius, tree in trees:
            near = tree.query_ball_point(folded, limit * (radii + radius))
            counts = np.array([len(found) for found in near])
            rows = np.repeat(np.arange(len(points)), counts)
            found = np.array(list(itertools.chain(*near)), dtype=int)
            vectors.append(folded[rows] - tree.data[found])
            sums.append(radii[rows] + radius)
        return np.vstack(vectors), np.concatenate(sums)


def centered(fractions: NDArray[np.float64]) -> NDArray[np.float64]:
    """Move fractions by integers to -0.5 < x <= 0.5, 0.5 +- noise to 0.5."""
    return fractions - np.ceil(fractions - 0.5 - 1e-6)


def simplest(fractions: ArrayLike) -> int:
    """Return the index of the vector that a fixed rule prefers.

    It is the one with the smallest components, and among those the one that goes
    along the first cell vector first.
    """
    near = centered(np.asarray(fractions))
    # Simple fractions such as 1/16 end in a 5. The small number keeps noise from
    # deciding how they are rounded.
    size = np.round(np.abs(near).sum(axis=1) + 1.7e-4, 3)
    keys = np.round(near + 1.7e-4, 3)
    return int(np.lexsort([*-keys.T[::-1], size])[0])
