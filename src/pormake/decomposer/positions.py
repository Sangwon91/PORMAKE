"""Hold the positions of a crystal, of which not all can be there at once.

Which two of them exclude each other, or are bonded, follows from their distance, their
elements and their occupancies.
"""

from collections import defaultdict
from collections.abc import Callable, Collection, Iterator, Sequence
from typing import Literal, NamedTuple

import numpy as np
from ase.data import covalent_radii
from numpy.typing import ArrayLike, NDArray

from ..assembly.contacts import touching_pairs
from .elements import (
    BORON,
    CARBON,
    HALOGEN_BOND_SCALE,
    HEAVY_HALOGENS,
    HYDROGEN,
    OXYGEN,
    is_metal,
)
from .graph import Cell, Copy, add

# An atom with at least this occupancy is always there.
FULL = 0.99

# Bonds are between these multiples of the sum of the covalent radii. The
# shortest real ones (0.77 in cyanide, 0.64 in uranyl) are accepted between
# atoms that are always there, but two positions of a disordered ring can be as
# close as that.
MIN_BOND = 0.6
MIN_BOND_DISORDERED = 0.82
# C≡N and C≡C can be this short, with a nearly straight third bond.
_MIN_TRIPLE = 0.75
_LINEAR = np.cos(np.deg2rad(160))
MAX_BOND = 1.2
# Even the short axial bonds in uranyl are longer than this.
MIN_METAL_OXYGEN = 0.63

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
        For every position the ones close enough to affect the choice.
        Long contacts between like heavy halogens cannot give a bond or
        exclude either position.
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
            if (
                ratio > HALOGEN_BOND_SCALE
                and self.numbers[i] == self.numbers[j]
                and self.numbers[i] in HEAVY_HALOGENS
            ):
                continue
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

    def metal_oxygen(self, i: int, j: int) -> bool:
        """Return whether one site is oxygen and the other a metal."""
        a, b = int(self.numbers[i]), int(self.numbers[j])
        return (a == OXYGEN and is_metal(b)) or (b == OXYGEN and is_metal(a))

    def too_short(self, i: int, j: int, ratio: float) -> bool:
        """Return whether two sites overlap even for a multiple bond."""
        # Two halogens of the same element cannot form a multiple bond.
        # Even sites listed at full occupancy can be alternatives.
        if (
            self.numbers[i] == self.numbers[j]
            and self.numbers[i] in HEAVY_HALOGENS
        ):
            return ratio < MIN_BOND_DISORDERED
        return ratio < MIN_BOND or (
            ratio < MIN_METAL_OXYGEN and self.metal_oxygen(i, j)
        )

    def _full_neighbors(
        self, i: int, low: float, high: float = MAX_BOND
    ) -> list[Copy]:
        """Return the atoms at some distance that are always there.

        Metal atoms and hydrogen are left out. The distances are multiples of the sum of
        the covalent radii.
        """
        return [
            (j, image)
            for j, image, _, ratio in self.near[i]
            if self.kept[j]
            and not self.is_partial(j)
            and low <= ratio <= high
            and self.numbers[j] != HYDROGEN
            and not is_metal(int(self.numbers[j]))
        ]

    def cage_vertex(self, i: int, neighbors: Collection[Copy]) -> bool:
        """Find two triangular faces sharing an edge to boron.

        Each face needs at least two borons. A B–B edge can have carbon
        at either opposite corner, a C–B edge needs two boron corners.
        Only the given images may support the faces.
        """
        boron = {
            (j, image) for j, image in neighbors if self.numbers[j] == BORON
        }
        if len(boron) < 3:
            return False
        corners = boron.copy()
        if self.numbers[i] == BORON:
            corners.update(
                (j, image)
                for j, image in neighbors
                if self.numbers[j] == CARBON
            )
        for j, image in boron:
            adjacent = {
                (k, add(image, step))
                for k, step, distance, ratio in self.near[j]
                if (k, add(image, step)) in corners
                and self.relation(j, k, distance, ratio)[0] == "bonded"
            }
            if len(adjacent) >= 2:
                return True
        return False

    def _find_crowds(self) -> dict[int, set[Copy]]:
        """Find crowded sites, testing cage faces on the retained atoms.

        At a possible cage carbon, count metal neighbors just as during
        selection. A discarded boron cannot justify a fifth bond there.
        """
        crowds = {}
        for i in np.flatnonzero(self.kept).tolist():
            element = int(self.numbers[i])
            most = MOST_NEIGHBORS.get(element)
            if most is None or element == HYDROGEN:
                continue
            neighbors = {
                (j, image)
                for j, image, _, ratio in self.near[i]
                if self.kept[j] and ratio <= MAX_BOND
            }
            if len(neighbors) <= most:
                continue
            has_boron = any(self.numbers[j] == BORON for j, _ in neighbors)
            if element != CARBON or not has_boron:
                neighbors = {
                    (j, image)
                    for j, image in neighbors
                    if not is_metal(int(self.numbers[j]))
                }
            if len(neighbors) > most and not (
                element in (BORON, CARBON)
                and has_boron
                and len(neighbors) <= 6
                and self.cage_vertex(i, neighbors)
            ):
                crowds[i] = neighbors
        return crowds

    def _mark_overlapping_carbons(self) -> None:
        """Mark full carbon sites that cannot coexist in one triangle.

        Two short distances alone can occur in the reported coordinates
        of a ring. Require both below the triple bond range. Check
        that the third side closes in the same periodic image.
        """
        for i in np.flatnonzero(self.kept & (self.numbers == CARBON)).tolist():
            if self.is_partial(i):
                continue
            short = {
                (j, image)
                for j, image in self._full_neighbors(i, MIN_BOND, _MIN_TRIPLE)
                if self.numbers[j] == CARBON
            }
            if len(short) < 2:
                continue
            for j, image in short:
                for k, step in self._full_neighbors(j, MIN_BOND):
                    if (k, add(image, step)) in short:
                        self.overlaid.update((i, j, k))

    def oxygen_pairs(self) -> Iterator[tuple[int, int, float, float]]:
        """Yield retained O–O pairs within bonding distance in both directions."""
        oxygen = self.kept & (self.numbers == OXYGEN)
        for i in np.flatnonzero(oxygen).tolist():
            for j, _, distance, ratio in self.near[i]:
                if oxygen[j] and ratio <= MAX_BOND:
                    yield i, j, distance, ratio

    def oxygen_alternatives(self, i: int, j: int, ratio: float) -> bool:
        """Return whether two oxygens within bonding distance cannot coexist."""
        return (
            ratio < MIN_BOND_DISORDERED
            or self._is_water(i)
            or self._is_water(j)
        )

    def _is_water(self, i: int) -> bool:
        """Return whether two hydrogens belong to this oxygen.

        A proton shared equally between two oxygens does not establish
        water at either one. For a split hydrogen, count the surviving
        position once and include its alternatives in the occupancy.
        """
        hydrogens = [
            j
            for j, _, _, ratio in self.near[i]
            if self.numbers[j] == HYDROGEN
            and MIN_BOND <= ratio <= MAX_BOND
            and not any(
                k != i and round(other, 4) <= round(ratio, 4)
                for k, other in self._nonmetal_carriers(j)
            )
        ]
        return (
            sum(bool(self.kept[j]) for j in hydrogens) >= 2
            and sum(self.occupancies[j] for j in hydrogens) >= 2 * FULL
        )

    def _nonmetal_carriers(self, hydrogen: int) -> Iterator[tuple[int, float]]:
        """Yield possible nonmetal carriers and relative bond lengths."""
        for j, _, _, ratio in self.near[hydrogen]:
            if (
                self.kept[j]
                and self.numbers[j] != HYDROGEN
                and not is_metal(self.numbers[j])
                and MIN_BOND <= ratio <= MAX_BOND
            ):
                yield j, ratio

    def follows(self, hydrogen: int, i: int) -> bool:
        """Return whether a hydrogen may belong to position i.

        As when choosing bonds, a metal can hold a hydride, but a nearby
        hydrogen on a nonmetal goes with that atom instead. A full
        hydrogen cannot depend on a carrier that is only sometimes
        present. Keep the metal as a possibility until that choice is made.
        """
        return not is_metal(self.numbers[i]) or not any(
            j not in self.open
            or not self.is_partial(j)
            or self.is_partial(hydrogen)
            for j, _ in self._nonmetal_carriers(hydrogen)
        )

    def continuations(self, i: int, j: int) -> list[int]:
        """Return possible anchors of a nearly linear C–C≡C or C–C≡N end.

        The short bond runs from i to j. Use both neighbors' images
        relative to i, including when the chain crosses a cell face.
        """
        if self.numbers[i] != CARBON or self.numbers[j] not in (CARBON, 7):
            return []
        anchors = []
        origin = self.fractional[i]
        for k, image, length, ratio in self.near[i]:
            if k != j or not _MIN_TRIPLE <= ratio < MIN_BOND_DISORDERED:
                continue
            u = (self.fractional[j] + image - origin) @ self.cell
            for m, step, distance, other in self.near[i]:
                if (
                    self.numbers[m] == CARBON
                    and self.kept[m]
                    and MIN_BOND_DISORDERED <= other <= MAX_BOND
                ):
                    v = (self.fractional[m] + step - origin) @ self.cell
                    if u @ v < _LINEAR * length * distance:
                        anchors.append(m)
        return anchors

    def relation(
        self, i: int, j: int, distance: float, ratio: float
    ) -> Relation:
        """Return how two positions get along.

        A full site near a split one can have a short triple bond.
        Only allow it below the disorder cutoff with a carbon in line.

        Returns
        -------
        kind : {"excluded", "bonded", "apart"}
            Whether both can be there, and are bonded then.
        cost : float
            How much is wrong with having both, from 0 to 1.
        """
        # Inversion and cell translations can round an inclusive limit
        # differently in two copies of the same selected pair.
        ratio = round(ratio, 12)
        pair = {int(self.numbers[i]), int(self.numbers[j])}
        metals = sum(is_metal(int(self.numbers[k])) for k in (i, j))
        if pair == {HYDROGEN}:
            return _if_closer(distance, _APART_HH)
        partial = all(self.is_partial(k) or k in self.overlaid for k in (i, j))
        shortest = MIN_BOND
        triple = (
            _MIN_TRIPLE <= ratio < MIN_BOND_DISORDERED
            and i in self.overlaid
            and j in self.overlaid
            and bool(self.continuations(i, j) or self.continuations(j, i))
        )
        if (
            partial
            and metals != 1
            and not triple
            and not self._selected_short_pair(i, j, ratio)
        ):
            shortest = _METALS_APART if metals else MIN_BOND_DISORDERED
        if ratio < shortest or self.too_short(i, j, ratio):
            return "excluded", 1.0
        if ratio <= MAX_BOND:
            # Until either oxygen is up for selection, both still count
            # when testing a third site for a ring of three. Otherwise a
            # carbon between two oxygen positions can fit next to both.
            if self._are_separate_copies(i, j) or (
                pair == {OXYGEN}
                and (i in self.open or j in self.open)
                and self.oxygen_alternatives(i, j, ratio)
            ):
                return "excluded", 1.0
            if metals and HYDROGEN in pair:
                h, m = (i, j) if self.numbers[i] == HYDROGEN else (j, i)
                if not self.follows(h, m):
                    return "apart", 0.0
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

    def _selected_short_pair(self, i: int, j: int, ratio: float) -> bool:
        """A selected disorder group can have a short, bent C–N bond.

        The original occupancies remain partial after the choice. Trust
        the effective shares only within one copy of a positive group.
        """
        if not _MIN_TRIPLE <= ratio < MIN_BOND_DISORDERED:
            return False
        group = self.groups[i]
        return (
            group is not None
            and group == self.groups[j]
            and group[1] > 0
            and {self.numbers[i], self.numbers[j]} == {CARBON, 7}
            and self.copies is not None
            and self.copies[i] == self.copies[j]
            and len(self.copies[i]) == 1
            and self.is_partial(i)
            and bool(self.occupancies[i] == self.occupancies[j])
            and bool(self.shares[i] == self.shares[j] == 1)
        )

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
            if ratio <= MAX_BOND
            and not self.too_short(i, j, ratio)
            and (self.kept[j] or j in others)
            and self.numbers[j] != HYDROGEN
        ]


def _if_closer(distance: float, limit: float) -> Relation:
    """Return the relation of two atoms that are not bonded."""
    if distance >= limit:
        return "apart", 0.0
    cost = (1.0 - distance / limit) / (1.0 - _AVERAGED)
    return ("excluded", 1.0) if cost > 1.0 else ("apart", cost)


def count_impossible(
    numbers: NDArray[np.int64],
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
) -> int:
    """Return how much of a structure cannot exist.

    Parameters
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers.
    positions : numpy.ndarray of shape (n, 3)
        Cartesian coordinates in angstrom.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.

    Returns
    -------
    int
        Number of atoms that overlap with others or have more neighbors than
        their element can have.
    """
    radii = covalent_radii[numbers]
    first, second, distances, _ = touching_pairs(
        positions, cell, MAX_BOND * radii
    )
    metal = np.array([is_metal(n) for n in numbers.tolist()], dtype=bool)
    counted = ~metal[second] | np.isin(numbers[first], COUNT_METALS)
    neighbors = np.bincount(first[counted], minlength=len(numbers))
    limits = np.array(
        [MOST_NEIGHBORS.get(n, len(numbers)) for n in numbers.tolist()]
    )
    overlaps = distances < MIN_BOND * (radii[first] + radii[second])
    wrong = neighbors > limits
    wrong[first[overlaps]] = True
    return int(wrong.sum())
