"""Choose one arrangement of the atoms where a crystal has several.

A disordered crystal lists all positions that an atom takes in some of the unit
cells. No single unit cell can hold them all, so some have to be left out. In
this order of preference:

1. The disorder groups of the file say which positions belong together. Of the
   groups that exclude each other, the one with the highest occupancy stays.
2. Without groups, positions exclude each other if two atoms there would be
   closer than a bond, too far for a bond but too close for anything else, or
   would close a ring of three. Starting from the position with the highest
   occupancy, atoms are added along bonds as long as they fit.

Whether the outcome is certain is measured, not assumed: the number of atoms
that were kept has to match the sum of the occupancies.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from ase.data import chemical_symbols, covalent_radii

from ..contacts import touching_pairs
from .elements import CARBON, HYDROGEN, is_metal
from .graph import HOME, add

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
# and may be closer. This share of the distances is tried if they are too few.
_AVERAGED = (1.0, 0.92, 0.85)

# Positions this close (angstrom) are the same place.
_SAME_PLACE = 0.1
# Two full atoms this close (angstrom) can only be one atom listed twice.
_SAME_ATOM = 0.5

# The most neighbors that a disordered atom can have. Metal atoms count for
# carbon and nitrogen only.
_MOST_NEIGHBORS = {1: 1, 5: 4, 6: 4, 7: 4, 8: 3, 9: 1, 17: 4, 35: 4, 53: 4}
_COUNT_METALS = (6, 7)

# Arrangements that are tried for one set of positions, and the largest set for
# which all second positions are tried as well.
_MAX_STARTS = 12
_SMALL_REGION = 60


@dataclass(frozen=True)
class Choice:
    """Which of the given atoms make up one arrangement.

    Attributes
    ----------
    kept : numpy.ndarray of bool
        Whether each atom stays.
    reasons : dict
        For every atom that was left out, why.
    warnings : list of str
        Where the file leaves a doubt.
    conflicts : list of (list of int, str)
        Sets of atoms, among those that were kept, that do not agree with
        their occupancies, with a sentence that says how.
    """

    kept: np.ndarray
    reasons: dict
    warnings: list
    conflicts: list


def choose_arrangement(numbers, fractional, cell, occupancies, groups, labels):
    """Choose atoms that can exist at the same time.

    Parameters
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers of all positions in the unit cell.
    fractional : numpy.ndarray of shape (n, 3)
        Fractional coordinates.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    occupancies : numpy.ndarray
        Occupancy of each position.
    groups : list of ((str, int) or None)
        Disorder assembly and group of each position.
    labels : list of str
        Names for messages.

    Returns
    -------
    Choice
        The atoms that stay.
    """
    work = _Arrangement(numbers, fractional, cell, occupancies, groups, labels)
    work.merge_same_atoms()
    work.choose_groups()
    work.choose_by_geometry()
    work.drop_lone_hydrogen()
    work.compare_composition()
    conflicts = [
        ([i for i in atoms if work.kept[i]], text)
        for text, atoms in work.conflicts.items()
    ]
    return Choice(work.kept, work.reasons, work.warnings, conflicts)


class _Arrangement:
    """The positions of a crystal while some are left out."""

    def __init__(self, numbers, fractional, cell, occupancies, groups, labels):
        self.numbers = np.asarray(numbers)
        self.occupancies = np.asarray(occupancies, dtype=float)
        # Occupancies among the positions that are still open.
        self.shares = self.occupancies.copy()
        self.groups = groups
        self.labels = labels
        self.kept = np.ones(len(self.numbers), dtype=bool)
        self.reasons = {}
        self.warnings = []
        self.conflicts = defaultdict(list)

        # Share of the distances between atoms that are apart.
        self._scale = 1.0

        radii = covalent_radii[self.numbers]
        # Wide enough for two atoms that are apart without being bonded.
        reach = np.maximum(MAX_BOND * radii, _APART / 2)
        first, second, distances, images = touching_pairs(
            np.asarray(fractional) @ cell, cell, reach
        )
        self.near = defaultdict(list)
        for i, j, distance, image in zip(
            first.tolist(),
            second.tolist(),
            distances.tolist(),
            images.tolist(),
            strict=True,
        ):
            ratio = distance / (radii[i] + radii[j])
            self.near[i].append((j, tuple(image), distance, ratio))

    def _drop(self, i, reason):
        """Leave an atom out."""
        self.kept[i] = False
        self.reasons[i] = reason

    def _is_partial(self, i):
        """Return whether an atom is missing in some unit cells."""
        return self.occupancies[i] < FULL

    def _names(self, atoms):
        """Return the distinct labels of some atoms, shortened to a few."""
        names = list(dict.fromkeys(self.labels[i] for i in atoms))
        more = f" and {len(names) - 6} more" if len(names) > 6 else ""
        return ", ".join(names[:6]) + more

    # Atoms that are listed twice.

    def merge_same_atoms(self):
        """Leave out copies of atoms at the same place."""
        order = sorted(
            range(len(self.numbers)), key=lambda i: -self.occupancies[i]
        )
        mixed = Counter()
        for i in order:
            if not self.kept[i]:
                continue
            for j, _, distance, _ in self.near[i]:
                if j == i or not self.kept[j]:
                    continue
                full = not self._is_partial(i) and not self._is_partial(j)
                same = self.numbers[i] == self.numbers[j]
                if same and distance < (_SAME_ATOM if full else _SAME_PLACE):
                    self._drop(j, f"at the same place as {self.labels[i]}")
                elif distance < _SAME_PLACE and self.numbers[j] != HYDROGEN:
                    self._drop(j, f"shares its place with {self.labels[i]}")
                    mixed[self._place(i), self._place(j)] += 1
        for (kept, left), count in mixed.items():
            self.warnings.append(
                f"{kept} and {left} share one place in the crystal "
                f"({count} in the unit cell). It was given to the first."
            )

    def _place(self, i):
        """Describe an atom with its element and occupancy."""
        symbol = chemical_symbols[self.numbers[i]]
        return f"{self.labels[i]} ({symbol}, {self.occupancies[i]:.2f})"

    # Disorder groups of the file.

    def choose_groups(self):
        """Keep the most frequent of the groups that exclude each other."""
        labelled = {
            i
            for i, g in enumerate(self.groups)
            if g is not None and self.kept[i]
        }
        for region in self._regions(labelled, self._same_assembly):
            members = defaultdict(list)
            for i in region:
                members[self.groups[i]].append(i)
            if len(members) < 2:
                continue
            shares = {
                group: float(np.mean(self.occupancies[atoms]))
                for group, atoms in members.items()
            }
            order = sorted(shares, key=lambda g: (-round(shares[g], 3), g[1]))
            best = order[0]
            if shares[best] - shares[order[1]] < 0.02:
                text = (
                    f"The positions {self._names(members[best])} and "
                    f"{self._names(members[order[1]])} are equally frequent. "
                    "The first ones were kept."
                )
                if text not in self.warnings:
                    self.warnings.append(text)
            for group in order[1:]:
                for i in members[group]:
                    self._drop(i, "second position of a disordered part")
            # Now they are always there.
            self.shares[members[best]] = 1.0

    def _same_assembly(self, i, j, ratio):
        """Return whether two labelled atoms belong to one disordered part."""
        return self.groups[i][0] == self.groups[j][0]

    def _regions(self, atoms, joined):
        """Return the connected sets of some atoms that lie close together."""
        regions, seen = [], set()
        for start in sorted(atoms):
            if start in seen:
                continue
            seen.add(start)
            region = [start]
            for i in region:
                for j, _, _, ratio in self.near[i]:
                    if j in atoms and j not in seen and joined(i, j, ratio):
                        seen.add(j)
                        region.append(j)
            regions.append(sorted(region))
        return regions

    # Geometry.

    def relation(self, i, j, distance, ratio):
        """Return whether two atoms are bonded, exclude each other, or neither."""
        pair = {int(self.numbers[i]), int(self.numbers[j])}
        if pair == {HYDROGEN}:
            return self._if_closer(distance, _APART_HH)
        partial = self._is_partial(i) and self._is_partial(j)
        disordered = partial and not any(map(is_metal, pair))
        if ratio < (_MIN_BOND_DISORDERED if disordered else MIN_BOND):
            return "excluded"
        if ratio <= MAX_BOND:
            return "bonded"
        if any(map(is_metal, pair)):
            return None
        if pair == {HYDROGEN, CARBON}:
            return self._if_closer(distance, _APART_CH)
        if HYDROGEN in pair:
            return None
        return self._if_closer(distance, _APART)

    def _if_closer(self, distance, limit):
        """Return the relation of two atoms that are not bonded."""
        return "excluded" if distance < self._scale * limit else None

    def choose_by_geometry(self):
        """Settle everything that the groups of the file leave open."""
        open_atoms = {
            i for i in np.flatnonzero(self.kept).tolist() if self._is_partial(i)
        }
        # Full atoms can only be in doubt if they are too close to others.
        for i in np.flatnonzero(self.kept).tolist():
            for j, _, _, ratio in self.near[i]:
                if self.kept[j] and ratio < MIN_BOND:
                    open_atoms |= {i, j}
        if not open_atoms:
            return
        for region in self._regions(open_atoms, lambda i, j, ratio: True):
            self._settle(region)

    def _settle(self, region):
        """Choose among positions that touch each other."""
        best = None
        for self._scale in _AVERAGED:
            chosen = self._arrange(region)
            if chosen is None:
                return
            surplus = self._difference(region, chosen)
            error = sum(abs(kept - wanted) for _, kept, wanted in surplus)
            if best is None or error < best[0]:
                best = error, chosen, surplus
            if not surplus:
                break
        self._scale = 1.0
        _, chosen, surplus = best
        for i in region:
            if i not in chosen:
                self._drop(i, "second position of a disordered part")
        if surplus:
            counts = ", ".join(
                f"{kept} {symbol} instead of {wanted:.1f}"
                for symbol, kept, wanted in surplus
            )
            self.conflicts[
                f"The file does not say which of the positions "
                f"{self._names(region)} are taken together. Those that fit "
                f"to each other amount to {counts} according to the "
                "occupancies."
            ] += sorted(chosen)

    def _arrange(self, region):
        """Return positions of a region that fit to each other.

        The result is ``None`` if there is nothing to choose.
        """
        puzzle = _Puzzle(self, region)
        if not puzzle.has_choice:
            return None
        starts = [(i,) for i in puzzle.order[:_MAX_STARTS]]
        if len(region) <= _SMALL_REGION:
            # Where many positions are alike, the first two decide the rest.
            starts += [(puzzle.order[0], i) for i in puzzle.order[1:]]
        return max(map(puzzle.solve, starts), key=lambda result: result[1])[0]

    def _difference(self, region, chosen):
        """Compare the number of atoms with the occupancies.

        Returns
        -------
        list of (str, int, float)
            Elements whose number is off, with the number of atoms that were
            chosen and the sum of the occupancies.
        """
        expected, kept = Counter(), Counter()
        for i in region:
            expected[int(self.numbers[i])] += self.shares[i]
            kept[int(self.numbers[i])] += i in chosen
        return [
            (chemical_symbols[n], kept[n], expected[n])
            for n in expected
            if n != HYDROGEN
            and abs(kept[n] - expected[n]) > max(0.6, 0.15 * expected[n])
        ]

    def drop_lone_hydrogen(self):
        """Leave out hydrogen atoms whose carriers were left out."""
        for i in np.flatnonzero(self.kept).tolist():
            if self.numbers[i] != HYDROGEN:
                continue
            carriers = [
                j
                for j, _, _, ratio in self.near[i]
                if self.numbers[j] != HYDROGEN and ratio <= MAX_BOND
            ]
            if carriers and not self.kept[carriers].any():
                self._drop(i, "belongs to a position that was left out")

    def compare_composition(self):
        """Report elements of which the arrangement has too few or too many."""
        kept, expected = Counter(), Counter()
        for number, occupancy, stays in zip(
            self.numbers.tolist(),
            self.occupancies.tolist(),
            self.kept.tolist(),
            strict=True,
        ):
            expected[number] += occupancy
            kept[number] += stays
        off = [
            f"{kept[n]} {chemical_symbols[n]} instead of {expected[n]:.1f}"
            for n in sorted(expected)
            if n != HYDROGEN
            and abs(kept[n] - expected[n]) > max(0.6, 0.05 * expected[n])
        ]
        if off:
            self.warnings.append(
                "One arrangement of the disordered atoms was chosen for all "
                "unit cells. It does not have the composition of the crystal: "
                + ", ".join(off)
                + " per unit cell."
            )


class _Puzzle:
    """A set of positions of which some exclude each other.

    Parameters
    ----------
    crystal : _Arrangement
        All positions that are still there.
    region : list of int
        The positions to choose from.

    Attributes
    ----------
    order : list of int
        The positions, those to begin with first.
    has_choice : bool
        Whether not all of them can stay.
    """

    def __init__(self, crystal, region):
        self.crystal = crystal
        self.inside = set(region)
        self.excluded = defaultdict(set)
        self.bonds = {}
        for i in region:
            self.bonds[i] = self._bonds_of(i)
        numbers, shares = crystal.numbers, crystal.occupancies
        # Hydrogen atoms follow the atoms that carry them, if these are open.
        self.followers = {
            i
            for i in region
            if numbers[i] == HYDROGEN
            and any(j in self.inside for j, _ in self.bonds[i])
        }
        self.order = sorted(
            region,
            key=lambda i: (
                i in self.followers,
                -round(shares[i], 2),
                -len(self.bonds[i]),
                i,
            ),
        )
        self.has_choice = any(
            not self.excluded[i].isdisjoint(self.inside)
            or not self._has_room(i, self.inside - {i})
            for i in region
        )

    def _bonds_of(self, i):
        """Return the bonds of an atom, and remember what it excludes."""
        crystal, bonds = self.crystal, []
        for j, image, distance, ratio in crystal.near[i]:
            if not crystal.kept[j]:
                continue
            relation = crystal.relation(i, j, distance, ratio)
            if relation == "excluded":
                self.excluded[i].add(j)
            elif relation == "bonded":
                bonds.append((j, image))
        return bonds

    def _present(self, i, chosen):
        """Return the bonds of an atom to those that are chosen or fixed."""
        if i not in self.bonds:
            self.bonds[i] = self._bonds_of(i)
        numbers = self.crystal.numbers
        with_metals = numbers[i] in _COUNT_METALS
        return [
            (j, image)
            for j, image in self.bonds[i]
            if (j in chosen or j not in self.inside)
            and (with_metals or not is_metal(numbers[j]))
        ]

    def _has_room(self, i, chosen):
        """Return whether an atom fits to the neighbors it would get."""
        numbers = self.crystal.numbers
        mine = self._present(i, chosen)
        if len(mine) > _MOST_NEIGHBORS.get(int(numbers[i]), 6):
            return False
        for j, image in mine:
            if is_metal(numbers[j]):
                continue
            others = [
                (k, there)
                for k, there in self._present(j, chosen)
                if (k, add(image, there)) != (i, HOME)
            ]
            if len(others) >= _MOST_NEIGHBORS.get(int(numbers[j]), 6):
                return False
            # A third atom bonded to both would close a ring of three.
            if any(
                (k, add(image, there)) in mine and not is_metal(numbers[k])
                for k, there in others
            ):
                return False
        return True

    def solve(self, start):
        """Add atoms along bonds, beginning with some, until none fits.

        Returns
        -------
        chosen : set of int
            The atoms of this arrangement.
        score : tuple
            Larger for better arrangements.
        """
        crystal = self.crystal
        chosen, blocked, frontier = set(), set(), set(start)
        rank = {i: k for k, i in enumerate(self.order)}
        repulsion, bonds = 0.0, 0

        def closeness(i):
            """Return how close the atom comes to those that were chosen."""
            return sum(
                (1.0 / distance**2)
                for j, _, distance, _ in crystal.near[i]
                if j in chosen and j not in linked[i]
            )

        linked = {i: {j for j, _ in self.bonds[i]} for i in self.inside}
        for waiting in (self.inside - self.followers, set(self.followers)):
            while waiting:
                pool = frontier & waiting or {min(waiting, key=rank.get)}
                fitting = {
                    i: round(closeness(i), 3)
                    for i in pool
                    if i not in blocked
                    and i not in self.excluded[i]
                    and self._has_room(i, chosen)
                }
                waiting -= pool - set(fitting)
                if not fitting:
                    continue
                best = min(
                    fitting,
                    key=lambda i: (
                        -round(crystal.occupancies[i], 2),
                        fitting[i],
                        rank[i],
                    ),
                )
                waiting.discard(best)
                bonds += len(self._present(best, chosen))
                repulsion += fitting[best]
                chosen.add(best)
                blocked |= self.excluded[best]
                frontier |= linked[best] & self.inside
        weight = sum(crystal.occupancies[i] for i in sorted(chosen))
        return chosen, (round(weight, 2), bonds, -round(repulsion, 3))


def count_impossible(numbers, positions, cell):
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
    counted = ~metal[second] | np.isin(numbers[first], _COUNT_METALS)
    neighbors = np.bincount(first[counted], minlength=len(numbers))
    limits = np.array(
        [_MOST_NEIGHBORS.get(n, len(numbers)) for n in numbers.tolist()]
    )
    overlaps = distances < MIN_BOND * (radii[first] + radii[second])
    wrong = neighbors > limits
    wrong[first[overlaps]] = True
    return int(wrong.sum())
