"""Hold the positions of a crystal, of which not all can be there at once.

Which two of them exclude each other, or are bonded, follows from their distance, their
elements and their occupancies.
"""

from collections import defaultdict
from collections.abc import Callable, Collection, Sequence
from typing import Literal, NamedTuple

import numpy as np
from ase.data import covalent_radii
from numpy.typing import ArrayLike, NDArray

from ..assembly.contacts import touching_pairs
from .elements import CARBON, HYDROGEN, is_metal
from .graph import Cell

# An atom with at least this occupancy is always there.
FULL = 0.99

# Bonds are between these multiples of the sum of the covalent radii. The
# shortest real ones (0.77 in cyanide, 0.67 in uranyl) are accepted between
# atoms that are always there, but two positions of a disordered ring can be as
# close as that.
MIN_BOND = 0.6
_MIN_BOND_DISORDERED = 0.82
MAX_BOND = 1.2

# Atoms at least this far apart (angstrom) need not be bonded, unless their
# bonds are longer: any two elements, carbon and hydrogen, two hydrogen atoms.
_APART = 2.05
_APART_CH = 1.7
_APART_HH = 1.2
# The positions of a molecule with less symmetry than its place are averages
# and may be closer. At this share of the distances they exclude each other.
_AVERAGED = 0.85
# Metal atoms in alternative positions are closer than this multiple of the sum
# of their radii, those of one cluster are not.
_METALS_APART = 0.8

# The most neighbors that a disordered atom can have. Metal atoms count for
# carbon and nitrogen only.
MOST_NEIGHBORS = {1: 1, 5: 4, 6: 4, 7: 4, 8: 3, 9: 1, 17: 4, 35: 4, 53: 4}
COUNT_METALS = (6, 7)

# How two positions get along.
type Meeting = Literal["excluded", "bonded", "apart"]
# The same, and from 0 to 1 how much is wrong with having both.
type Relation = tuple[Meeting, float]


class Near(NamedTuple):
    """A position close to another one.

    Attributes
    ----------
    position : int
        Its number.
    image : tuple of int
        Its unit cell.
    distance : float
        How far it is (angstrom).
    ratio : float
        The same as a multiple of the sum of the covalent radii.
    """

    position: int
    image: Cell
    distance: float
    ratio: float


class Positions:
    """The positions of a crystal while some are left out.

    Parameters
    ----------
    numbers, fractional, cell, occupancies, groups, labels, copies
        See :func:`~pormake.decomposer.disorder.choose_arrangement`.

    Attributes
    ----------
    shares : numpy.ndarray
        Occupancies among the positions that are still open.
    kept : numpy.ndarray of bool
        Whether each position is still there.
    reasons : dict
        For every position that was left out, why.
    open : set of int
        Positions among which nothing was chosen yet.
    overlaid : set of int
        Atoms that are always there according to the file, which cannot be.
    near : dict
        For every position the ones around it.
    """

    def __init__(
        self,
        numbers: ArrayLike,
        fractional: ArrayLike,
        cell: ArrayLike,
        occupancies: ArrayLike,
        groups: Sequence[tuple[str, int] | None],
        labels: Sequence[str],
        copies: Sequence[set[int]] | None,
    ) -> None:
        self.numbers: NDArray[np.int64] = np.asarray(numbers)
        self.fractional = np.asarray(fractional, dtype=float)
        self.cell = np.asarray(cell, dtype=float)
        self.occupancies = np.asarray(occupancies, dtype=float)
        # Occupancies among the positions that are still open.
        self.shares = self.occupancies.copy()
        self.groups = groups
        self.labels = labels
        self.copies = copies
        self.kept = np.ones(len(self.numbers), dtype=bool)
        self.reasons: dict[int, str] = {}
        # Positions among which nothing was chosen yet.
        self.open: set[int] = set()
        # Atoms that are always there according to the file, which cannot be.
        self.overlaid: set[int] = set()

        radii = covalent_radii[self.numbers]
        # Wide enough for two atoms that are apart without being bonded.
        reach = np.maximum(MAX_BOND * radii, _APART / 2)
        first, second, distances, images = touching_pairs(
            self.fractional @ self.cell, self.cell, reach
        )
        self.near: defaultdict[int, list[Near]] = defaultdict(list)
        for i, j, distance, (a, b, c) in zip(
            first.tolist(),
            second.tolist(),
            distances.tolist(),
            images.tolist(),
            strict=True,
        ):
            ratio = distance / (radii[i] + radii[j])
            self.near[i].append(Near(j, (a, b, c), distance, ratio))

    def drop(self, i: int, reason: str) -> None:
        """Leave an atom out."""
        self.kept[i] = False
        self.reasons[i] = reason

    def is_partial(self, i: int) -> bool:
        """Return whether an atom is missing in some unit cells."""
        return bool(self.occupancies[i] < FULL)

    def names_of(self, atoms: Sequence[int]) -> str:
        """Return the distinct labels of some atoms, shortened to a few."""
        names = list(dict.fromkeys(self.labels[i] for i in atoms))
        more = f" and {len(names) - 6} more" if len(names) > 6 else ""
        return ", ".join(names[:6]) + more

    def regions(
        self, atoms: Collection[int], joined: Callable[[int, int], bool]
    ) -> list[list[int]]:
        """Return the connected sets of some atoms that lie close together.

        Only atoms belong together for which ``joined`` is true.
        """
        regions: list[list[int]] = []
        seen: set[int] = set()
        for start in sorted(atoms):
            if start in seen:
                continue
            seen.add(start)
            region = [start]
            for i in region:
                for j, *_ in self.near[i]:
                    if j in atoms and j not in seen and joined(i, j):
                        seen.add(j)
                        region.append(j)
            regions.append(sorted(region))
        return regions

    def relation(
        self, i: int, j: int, distance: float, ratio: float
    ) -> Relation:
        """Return how two positions get along.

        Returns
        -------
        kind : {"excluded", "bonded", "apart"}
            Whether both can be there, and are bonded then.
        cost : float
            How much is wrong with having both, from 0 to 1.
        """
        pair = {int(self.numbers[i]), int(self.numbers[j])}
        metals = sum(is_metal(int(self.numbers[k])) for k in (i, j))
        if pair == {HYDROGEN}:
            return _if_closer(distance, _APART_HH)
        partial = all(self.is_partial(k) or k in self.overlaid for k in (i, j))
        shortest = MIN_BOND
        if partial and metals != 1:
            shortest = _METALS_APART if metals else _MIN_BOND_DISORDERED
        if ratio < shortest:
            return "excluded", 1.0
        if ratio <= MAX_BOND:
            if self._are_separate_copies(i, j):
                return "excluded", 1.0
            if metals == 2 and partial:
                return "apart", max(0.0, (1.0 - ratio) / (1.0 - shortest))
            return "bonded", 0.0
        if metals:
            return "apart", 0.0
        if pair == {HYDROGEN, CARBON}:
            return _if_closer(distance, _APART_CH)
        if HYDROGEN in pair:
            return "apart", 0.0
        return _if_closer(distance, _APART)

    def _are_separate_copies(self, i: int, j: int) -> bool:
        """Return whether symmetry made two atoms that are not bonded.

        Files mark atoms by a negative group if they are disordered around a
        symmetry element. Copies of them that touch are alternatives.
        """
        group = self.groups[i]
        return (
            self.copies is not None
            and group is not None
            and group == self.groups[j]
            and group[1] < 0
            and self.copies[i].isdisjoint(self.copies[j])
        )

    def partners(self, i: int, others: Collection[int]) -> list[int]:
        """Return the atoms bonded to one that are there, or are `others`."""
        return [
            j
            for j, _, _, ratio in self.near[i]
            if MIN_BOND <= ratio <= MAX_BOND
            and (self.kept[j] or j in others)
            and self.numbers[j] != HYDROGEN
        ]


def _if_closer(distance: float, limit: float) -> Relation:
    """Return the relation of two atoms that are not bonded."""
    if distance >= limit:
        return "apart", 0.0
    cost = (1.0 - distance / limit) / (1.0 - _AVERAGED)
    return ("excluded", 1.0) if cost > 1.0 else ("apart", cost)
