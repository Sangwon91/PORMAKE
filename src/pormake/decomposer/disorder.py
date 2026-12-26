"""Choose one arrangement of the atoms where a crystal has several.

A disordered crystal lists all positions that an atom takes in some of the unit
cells. No single unit cell can hold them all, so some have to be left out. In
this order of preference:

1. The disorder groups of the file say which positions belong together. Of the
   groups that exclude each other, the one with the highest occupancy stays.
2. Without groups, positions exclude each other if two atoms there would be
   closer than a bond, too far for a bond but too close for anything else, or
   would close a ring of three. Among all selections in which nothing collides,
   the one is taken in which every site of the file is occupied as often as its
   occupancy says. Of several such selections, the atoms of the best one are
   bonded to each other and stay away from the others.
3. If symmetry copies of a place could be arranged in several equally good ways,
   they are arranged alike, so that as much symmetry as possible is left. See
   :mod:`~pormake.decomposer.common_symmetry`.

Whether the outcome is certain is measured, not assumed: the number of atoms
that were kept has to match the sum of the occupancies, and no atom may have more
neighbors than its element can have. If a file lists two positions of the same part
as if both were always there, one of them is left out with a warning.
"""

import copy
import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from ase.data import chemical_symbols, covalent_radii
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array

from ..assembly.contacts import touching_pairs
from .common_symmetry import Place, arrange
from .elements import BORON, CARBON, HYDROGEN, is_metal
from .graph import add
from .selection import Problem, select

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

# Positions this close (angstrom) are the same place.
_SAME_PLACE = 0.1
# Two full atoms this close (angstrom) can only be one atom listed twice.
_SAME_ATOM = 0.5

# The most neighbors that a disordered atom can have. Metal atoms count for
# carbon and nitrogen only.
_MOST_NEIGHBORS = {1: 1, 5: 4, 6: 4, 7: 4, 8: 3, 9: 1, 17: 4, 35: 4, 53: 4}
_COUNT_METALS = (6, 7)

# What a selection of positions costs: an atom more or less than the occupancy
# of its site says, the same among the neighbors of an atom that is always there,
# two atoms as close as they can just be without excluding each other. Hydrogen
# atoms count for a share of that. Bonds between chosen atoms are worth something,
# but less if the occupancies of the two differ.
_COST_COUNT = 10.0
_COST_AROUND = 3.0
_HYDROGEN = 0.1
_COST_CLOSE = 5.0
_GAIN_BOND = 0.5
_GAIN_UNEQUAL = 0.3
# Bonds longer than this multiple of the radii count less, down to nothing.
_LONG_BOND = 1.05
# Occupancies that differ by less are equal.
_SAME_SHARE = 0.02
# So many more positions than atoms leave a choice.
_SURPLUS = 0.7
# Those of all alternatives for one place add up to 1 up to this.
_ALL_SHARES = 0.05
# Two parts are equal if their atoms are up to this many bonds away.
_ROUNDS = 8
# What changes in an arrangement while atoms are left out.
_CHANGED = {"shares", "kept", "reasons", "warnings", "surplus", "twins"}
# How far (angstrom) atoms of different places affect each other when equally
# symmetric arrangements are compared.
_FAR = 12.0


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


def choose_arrangement(
    numbers,
    fractional,
    cell,
    occupancies,
    groups,
    labels,
    copies=None,
    symmetry=None,
):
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
        Names for messages. Positions with the same label belong to one site.
    copies : list of set of int, optional
        Numbers of the symmetry operations that made each position from its
        site.
    symmetry : PositionSymmetry, optional
        How the operations move the positions. Without it, every place is
        arranged by itself.

    Returns
    -------
    Choice
        The atoms that stay.
    """
    work = _Arrangement(
        numbers, fractional, cell, occupancies, groups, labels, copies
    )
    work.merge_same_atoms()
    work.choose_groups()
    other = work.branch()
    work.choose_among_ends()
    work.choose_by_geometry()
    work.finish()
    if (
        symmetry is not None
        and not symmetry.is_kept_by(work.kept)
        and other.choose_by_symmetry(symmetry, work.kept)
    ):
        other.finish()
        if other.is_as_good_as(work):
            work = other
    work.report()
    return Choice(
        work.kept, work.reasons, work.warnings, work.describe_conflicts()
    )


class _Arrangement:
    """The positions of a crystal while some are left out."""

    def __init__(
        self, numbers, fractional, cell, occupancies, groups, labels, copies
    ):
        self.numbers = np.asarray(numbers)
        self.fractional = np.asarray(fractional, dtype=float)
        self.cell = np.asarray(cell, dtype=float)
        self.occupancies = np.asarray(occupancies, dtype=float)
        # Occupancies among the positions that are still open.
        self.shares = self.occupancies.copy()
        self.groups = groups
        self.labels = labels
        self.copies = copies
        self.kept = np.ones(len(self.numbers), dtype=bool)
        self.reasons = {}
        self.warnings = []
        # Sets of positions by what is wrong with those that were chosen.
        self.conflicts = defaultdict(list)
        # Atoms with more neighbors than their elements can have.
        self.crowded = {}
        # Sets of positions for which there may be a better selection.
        self.given_up = []
        # Atoms that are always there according to the file, which cannot be.
        self.overlaid = set()
        # Atoms that were left out, and others that stand for them.
        self.twins = {}
        # Atoms that the file lists although the crystal does not have them.
        self.surplus = set()

        radii = covalent_radii[self.numbers]
        # Wide enough for two atoms that are apart without being bonded.
        reach = np.maximum(MAX_BOND * radii, _APART / 2)
        first, second, distances, images = touching_pairs(
            self.fractional @ self.cell, self.cell, reach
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

    def branch(self):
        """Return a copy in which other atoms can be left out."""
        other = copy.copy(self)
        for name, value in vars(self).items():
            if name in _CHANGED:
                setattr(other, name, value.copy())
        other.conflicts, other.given_up = defaultdict(list), []
        return other

    def finish(self):
        """Correct what the choice of positions leaves behind."""
        self.thin_out_crowds()
        self.drop_lone_hydrogen()

    def report(self):
        """Say where the file leaves a doubt."""
        self.compare_composition()
        self.report_twins()
        self.report_given_up()

    def is_as_good_as(self, other):
        """Return whether this agrees with the file as well as another one."""

        def count(work):
            return Counter(work.numbers[work.kept].tolist())

        def doubts(work):
            return sum(map(len, work.conflicts.values())) + len(work.crowded)

        return count(self) == count(other) and doubts(self) <= doubts(other)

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
                    if full:
                        self.surplus.add(j)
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
            # They are always there now, unless there are other alternatives,
            # such as copies of them by symmetry.
            others = {sum(shares[group] for group in order[1:])}
            for group in order[1:]:
                others.update(self.occupancies[members[group]].tolist())
            for i in members[best]:
                if any(
                    abs(self.occupancies[i] + other - 1.0) < _ALL_SHARES
                    for other in others
                ):
                    self.shares[i] = 1.0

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

    def choose_among_ends(self):
        """Keep one of the single atoms that share the places at another one.

        The chloride at the iron atom of a porphyrin lies on either side of it.
        Both positions are far apart, so only their occupancies say that they
        are the same atom: together they make up one.
        """
        for atoms in self._find_ends():
            best = min(atoms, key=lambda i: (-round(self.shares[i], 3), i))
            self.shares[best] = 1.0
            for i in atoms:
                if i != best:
                    self._drop(i, "second position of a disordered part")

    def _find_ends(self):
        """Yield the sets of positions of a single atom at another one."""
        for center in np.flatnonzero(self.kept).tolist():
            if self._is_partial(center):
                continue
            ends = defaultdict(list)
            for i, _, _, ratio in self.near[center]:
                if (
                    self._is_partial(i)
                    and MIN_BOND <= ratio <= MAX_BOND
                    and self.numbers[i] != HYDROGEN
                    and self._partners(i, ()) == [center]
                ):
                    ends[int(self.numbers[i])].append(i)
            for atoms in ends.values():
                if (
                    len(set(atoms)) > 1
                    and abs(sum(self.shares[atoms]) - 1.0) <= _ALL_SHARES
                ):
                    yield atoms

    def relation(self, i, j, distance, ratio):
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
        partial = all(self._is_partial(k) or k in self.overlaid for k in (i, j))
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

    def _are_separate_copies(self, i, j):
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

    def choose_by_geometry(self):
        """Settle everything that the groups of the file leave open."""
        for region in self._open(self._find_open()):
            self._compare(region, *self._settle(region))

    def _find_open(self):
        """Return the atoms that are partly there or too close to others."""
        open_atoms = {
            i for i in np.flatnonzero(self.kept).tolist() if self._is_partial(i)
        }
        # Full atoms can only be in doubt if they are too close to others.
        for i in np.flatnonzero(self.kept).tolist():
            for j, _, _, ratio in self.near[i]:
                if self.kept[j] and ratio < MIN_BOND:
                    open_atoms |= {i, j}
        return open_atoms

    def _compare(self, region, chosen, is_best):
        """Note where a selection does not agree with the occupancies."""
        surplus = self._difference(region, chosen)
        if surplus and not self._stand_for_others(region, chosen):
            self.conflicts[surplus, is_best].append((region, sorted(chosen)))

    def choose_by_symmetry(self, symmetry, kept):
        """Settle the same with all copies of a place arranged alike.

        Parameters
        ----------
        symmetry : PositionSymmetry
            How the operations move the positions.
        kept : numpy.ndarray of bool
            The atoms that stay if every place is arranged by itself.

        Returns
        -------
        bool
            Whether this was possible, and leaves no less symmetry than `kept`.
        """
        images = symmetry.images
        if images is None or not symmetry.is_kept_by(self.kept):
            return False
        # Some may have been left out with their group.
        ends = [atoms for atoms in self._find_ends() if self.kept[atoms].all()]
        regions = _unite(self._open(self._find_open()), ends)
        places, place_of = self._find_places(symmetry, regions, ends)
        if not places:
            return False
        result = arrange(symmetry, places, self._closeness(), self.cell)
        if result is None:
            return False
        chosen, arranged = result
        for region, place in zip(regions, place_of, strict=True):
            if place is None:
                stay = set(region)
            else:
                stays = chosen if place in arranged else kept
                stay = {i for i in region if stays[i]}
                if not place.is_best:
                    self.given_up.append(region)
            for i in region:
                if i not in stay:
                    self._drop(i, "second position of a disordered part")
            self.open.difference_update(region)
            self._compare(region, stay, place is None or place.is_best)

        def n_operations(stays):
            return (stays[images] == stays).all(axis=1).sum()

        return n_operations(self.kept) >= n_operations(kept)

    def _find_places(self, symmetry, regions, ends):
        """Return one place of each kind, and that of every region.

        Returns
        -------
        places : list of Place
            One for all regions that the operations map to each other. There is
            none if an operation tears a region apart.
        place_of : list of Place or None
            The place for every region, ``None`` where nothing is to be chosen.
        """
        number = np.full(len(self.kept), -1)
        for k, region in enumerate(regions):
            number[region] = k
        places, place_of = [], [None] * len(regions)
        seen = set()
        for k, region in enumerate(regions):
            if k in seen:
                continue
            moved = number[symmetry.images[:, region]]
            if (moved != moved[:, :1]).any():
                return [], place_of
            seen.update(moved[:, 0].tolist())
            puzzle = _Puzzle(self, region)
            here = [atoms for atoms in ends if number[atoms[0]] == k]
            puzzle.take_one_of_each(here)
            if puzzle.has_choice:
                places.append(Place(symmetry, region, puzzle.problem))
                for j in np.unique(moved[:, 0]):
                    place_of[j] = places[-1]
        return places, place_of

    def _closeness(self):
        """Return how close the open positions are to each other."""
        atoms = np.array(sorted(self.open))
        first, second, distances, _ = touching_pairs(
            self.fractional[atoms] @ self.cell,
            self.cell,
            np.full(len(atoms), _FAR / 2),
        )
        # It falls to zero without a step.
        weights = (1.0 - (distances / _FAR) ** 2) ** 2
        weights /= np.maximum(distances, 0.5) ** 6
        n = len(self.kept)
        return csr_array((weights, (atoms[first], atoms[second])), shape=(n, n))

    def _open(self, atoms):
        """Open some atoms and return those that touch each other as sets."""
        # Their hydrogen atoms come and go with them.
        self.open = atoms | {
            j
            for i in atoms
            for j, _, _, ratio in self.near[i]
            if self.numbers[j] == HYDROGEN
            and self.kept[j]
            and ratio <= MAX_BOND
        }
        return self._regions(set(self.open), lambda i, j, ratio: True)

    def _settle(self, region):
        """Choose among positions that touch each other.

        Returns
        -------
        chosen : set of int
            Those that stay.
        is_best : bool
            Whether there is certainly no better selection.
        """
        puzzle = _Puzzle(self, region)
        chosen, is_best = set(region), True
        if puzzle.has_choice:
            selection, is_best = select(puzzle.problem)
            if not is_best:
                self.given_up.append(region)
            chosen = {
                i for i, stays in zip(region, selection, strict=True) if stays
            }
            for i in region:
                if i not in chosen:
                    self._drop(i, "second position of a disordered part")
        self.open.difference_update(region)
        return chosen, is_best

    def _stand_for_others(self, region, chosen):
        """Return whether it does not matter which of the atoms were chosen."""
        twins = self._find_twins(region, chosen)
        if twins is None:
            twins = self._find_equal_part(region, chosen)
        if twins is None:
            return False
        self.twins |= twins
        self.surplus.update(i for i in region if i not in chosen)
        return True

    def thin_out_crowds(self):
        """Look for second positions where atoms have too many neighbors.

        If a file lists several positions of an atom as if it were always in
        each of them, and they are not so close that this is impossible, they
        seem to be bonded. Then an atom next to them has more neighbors than its
        element can have. One of two equal parts can be left out. Otherwise all
        atoms stay, because there is no telling what is wrong with the file.
        """
        crowds = self._find_crowds()
        self.overlaid = {
            j
            for around in crowds.values()
            for j, image in around
            for m, there, distance, ratio in self.near[j]
            if (m, add(image, there)) in around
            and not (self._is_partial(j) or self._is_partial(m))
            and self.relation(j, m, distance, ratio) != ("apart", 0.0)
        }
        for region in self._open(set(self.overlaid)):
            chosen, _ = self._settle(region)
            if self._difference(region, chosen) and not self._stand_for_others(
                region, chosen
            ):
                for i in region:
                    if i not in chosen:
                        self.kept[i] = True
                        del self.reasons[i]
        self.crowded = {
            i: len(around) for i, around in self._find_crowds().items()
        }

    def _find_crowds(self):
        """Return the neighbors of all atoms that have too many.

        Neighbors are given as ``(atom, image)``. Metal atoms do not count.
        Boron has more neighbors in the cages of boranes, and so has carbon
        next to it.
        """
        crowds = {}
        for i in np.flatnonzero(self.kept).tolist():
            most = _MOST_NEIGHBORS.get(int(self.numbers[i]))
            if most is None or self.numbers[i] in (HYDROGEN, BORON):
                continue
            around = {
                (j, image)
                for j, image, _, ratio in self.near[i]
                if self.kept[j]
                and ratio <= MAX_BOND
                and not is_metal(int(self.numbers[j]))
            }
            elements = {int(self.numbers[j]) for j, _ in around}
            if len(around) > most and BORON not in elements:
                crowds[i] = around
        return crowds

    def _find_twins(self, region, chosen):
        """Return atoms that stand for all those that were left out.

        If a file lists both positions of a disordered atom as if they were
        there at the same time, it does not matter which one is taken, as long
        as those that stay have all the bonds of the others.

        Returns
        -------
        dict or None
            Maps every atom that was left out to one that was chosen. ``None``
            if there is not one for each, or if the file says that some of the
            atoms are missing in some unit cells. Hydrogen atoms do not count.
        """
        if any(map(self._is_partial, region)):
            return None
        twins = {}
        for i in region:
            if i in chosen or self.numbers[i] == HYDROGEN:
                continue
            closest = [
                (distance, j)
                for j, _, distance, _ in self.near[i]
                if j in chosen and self.numbers[j] == self.numbers[i]
            ]
            if not closest:
                return None
            twins[i] = min(closest)[1]
        if len(set(twins.values())) < len(twins):
            return None
        for i, twin in twins.items():
            bonds = {twins.get(j, j) for j in self._partners(i, twins)}
            if not bonds - {twin} <= set(self._partners(twin, twins)):
                return None
        return twins

    def _find_equal_part(self, region, chosen):
        """Return chosen atoms for those left out if both make up the same part.

        A ring that is turned over puts a sulfur atom where a carbon atom was.
        If a file lists both ways in full, the two parts consist of the same
        atoms with the same bonds, and hold the same atoms around them.

        Returns
        -------
        dict or None
            See :meth:`_find_twins`.
        """
        if any(map(self._is_partial, region)):
            return None
        heavy = [i for i in region if self.numbers[i] != HYDROGEN]
        gone = {i for i in heavy if i not in chosen}
        elements = set(self.numbers[list(gone)].tolist())
        part = {i for i in heavy if i in chosen and self.numbers[i] in elements}
        names = {}
        here, around = self._sort_by_surroundings(part, gone, names)
        left, around_left = self._sort_by_surroundings(gone, part, names)
        if (
            around != around_left
            or here.keys() != left.keys()
            or any(len(here[key]) != len(left[key]) for key in here)
        ):
            return None
        twins = {}
        for key, atoms in left.items():
            gaps = (
                self.fractional[atoms, np.newaxis] - self.fractional[here[key]]
            )
            gaps = (gaps - np.rint(gaps)) @ self.cell
            _, order = linear_sum_assignment(np.linalg.norm(gaps, axis=-1))
            twins |= {
                i: here[key][k] for i, k in zip(atoms, order, strict=True)
            }
        return twins

    def _sort_by_surroundings(self, part, others, names):
        """Sort atoms by their elements and those up to a few bonds away.

        Parameters
        ----------
        part : set of int
            The atoms to sort.
        others : set of int
            Atoms that are there instead of them.
        names : dict
            Numbers the surroundings, and grows with new ones. Groups with the
            same `names` can be compared.

        Returns
        -------
        groups : dict
            Lists of atoms with the same surroundings.
        around : set of int
            The atoms that hold the part.
        """
        bonds = {
            i: [j for j in self._partners(i, part) if j not in others]
            for i in part
        }
        around = {j for near in bonds.values() for j in near} - part
        # Atoms outside of the part have the element with a minus sign.
        colors = {
            i: names.setdefault(int(self.numbers[i]), len(names)) for i in bonds
        }
        for _ in range(_ROUNDS):
            colors = {
                i: names.setdefault(
                    (
                        colors[i],
                        *sorted(
                            colors.get(j, -int(self.numbers[j]))
                            for j in bonds[i]
                        ),
                    ),
                    len(names),
                )
                for i in bonds
            }
        groups = defaultdict(list)
        for i in sorted(bonds):
            groups[colors[i]].append(i)
        return groups, around

    def _partners(self, i, others):
        """Return the atoms bonded to one that are there, or are `others`."""
        return [
            j
            for j, _, _, ratio in self.near[i]
            if MIN_BOND <= ratio <= MAX_BOND
            and (self.kept[j] or j in others)
            and self.numbers[j] != HYDROGEN
        ]

    def report_twins(self):
        """Say which atoms are listed twice."""
        if not self.twins:
            return
        pairs = np.array(list(self.twins.items()))
        gaps = self.fractional[pairs[:, 0]] - self.fractional[pairs[:, 1]]
        distances = np.linalg.norm((gaps - np.rint(gaps)) @ self.cell, axis=1)
        first = next(iter(self.twins.items()))
        self.warnings.append(
            f"{len(self.twins)} atoms are only {min(distances):.2f} to "
            f"{max(distances):.2f} Å from others of the same element that "
            f"take their place, for example {self.labels[first[0]]} from "
            f"{self.labels[first[1]]}. The file seems to list both positions "
            "of disordered atoms, so one of each two was left out."
        )

    def report_given_up(self):
        """Say where the best selection was not found."""
        if not self.given_up:
            return
        places = len(self.given_up)
        self.warnings.append(
            "The search for the best arrangement of the disordered positions "
            f"{self._names(self.given_up[0])}"
            + (f" and at {places - 1} other places" if places > 1 else "")
            + " was given up after a fixed amount of work. Another one may "
            "agree better with the file."
        )

    def describe_conflicts(self):
        """Return the conflicts with a sentence or two for each kind."""
        described = []
        for (surplus, is_best), places in self.conflicts.items():
            counts = ", ".join(
                f"{kept} {symbol} instead of {wanted:.1f}"
                for symbol, kept, wanted in surplus
            )
            text = (
                f"The file does not say which of the positions "
                f"{self._names(places[0][0])} are taken together. Those that "
                f"fit to each other amount to {counts} according to the "
                "occupancies."
            )
            if len(places) > 1:
                text += f" There are {len(places)} such places."
            if not is_best:
                text += " The search for a better selection was given up."
            atoms = [i for _, chosen in places for i in chosen if self.kept[i]]
            described.append((atoms, text))
        if self.crowded:
            i = max(self.crowded, key=self.crowded.get)
            text = (
                f"{self.labels[i]} has {self.crowded[i]} neighbors, more than "
                f"{chemical_symbols[self.numbers[i]]} can have"
            )
            if len(self.crowded) > 1:
                text += f" (one of {len(self.crowded)} such atoms)"
            described.append(
                (
                    sorted(self.crowded),
                    text + ". The file seems to list several positions of "
                    "disordered atoms as if they were always there, without "
                    "saying which of them are taken together.",
                )
            )
        return described

    def _difference(self, region, chosen):
        """Compare the number of atoms with the occupancies.

        Returns
        -------
        tuple of (str, int, float)
            Elements whose number is off, with the number of atoms that were
            chosen and the sum of the occupancies.
        """
        expected, kept = Counter(), Counter()
        for i in region:
            expected[int(self.numbers[i])] += self.shares[i]
            kept[int(self.numbers[i])] += i in chosen
        return tuple(
            (chemical_symbols[n], kept[n], round(expected[n], 1))
            for n in expected
            if n != HYDROGEN
            and abs(kept[n] - expected[n]) > max(0.6, 0.15 * expected[n])
        )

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
        for i, number in enumerate(self.numbers.tolist()):
            if i not in self.surplus:
                expected[number] += float(self.occupancies[i])
                kept[number] += int(self.kept[i])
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


def _unite(regions, ends):
    """Unite the regions that hold positions of the same atom."""
    number = {i: k for k, region in enumerate(regions) for i in region}
    united = {k: list(region) for k, region in enumerate(regions)}
    for first, *others in ends:
        for i in others:
            here, there = number[first], number[i]
            if here != there:
                moved = united.pop(there)
                united[here] += moved
                number.update(dict.fromkeys(moved, here))
    return [sorted(region) for region in united.values()]


def _if_closer(distance, limit):
    """Return the relation of two atoms that are not bonded."""
    if distance >= limit:
        return "apart", 0.0
    cost = (1.0 - distance / limit) / (1.0 - _AVERAGED)
    return ("excluded", 1.0) if cost > 1.0 else ("apart", cost)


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
    problem : Problem
        The same with numbers from zero.
    has_choice : bool
        Whether not all of them can stay.
    """

    def __init__(self, crystal, region):
        self.crystal = crystal
        self.index = {i: k for k, i in enumerate(region)}
        self._bonds = {}
        self.problem = Problem(np.zeros(len(region)))
        sites = defaultdict(list)
        for i in region:
            sites[crystal.labels[i]].append(i)
        for atoms in sites.values():
            self._expect(atoms, _COST_COUNT)
        # The most positions of a site that are too many.
        self.surplus = max(
            len(atoms) - crystal.shares[atoms].sum() for atoms in sites.values()
        )
        for i in region:
            self._add_neighbors(i)
        self._add_rings(region)
        self._add_limits(region)
        self.has_choice = self._collides()

    def take_one_of_each(self, ends):
        """Demand that one atom of each set is there."""
        for atoms in ends:
            things = sorted({self.index[i] for i in atoms})
            self.problem.clashes += itertools.combinations(things, 2)
            self.problem.counts.append((things, 1.0, _COST_COUNT))
            self.has_choice = True

    def _expect(self, atoms, cost):
        """Ask for as many of some atoms as their occupancies say."""
        crystal = self.crystal
        if crystal.numbers[atoms[0]] == HYDROGEN:
            cost *= _HYDROGEN
        self.problem.counts.append(
            (
                [self.index[i] for i in atoms],
                float(crystal.shares[atoms].sum()),
                cost,
            )
        )

    def _bonds_of(self, i):
        """Return the bonds of an atom to positions that are still there."""
        if i not in self._bonds:
            crystal = self.crystal
            self._bonds[i] = [
                (j, image)
                for j, image, distance, ratio in crystal.near[i]
                if crystal.kept[j]
                and (j in self.index or j not in crystal.open)
                and crystal.relation(i, j, distance, ratio)[0] == "bonded"
            ]
        return self._bonds[i]

    def _add_neighbors(self, i):
        """Add what one position has to do with those around it."""
        crystal, problem, k = self.crystal, self.problem, self.index[i]
        for j, _, distance, ratio in crystal.near[i]:
            other = self.index.get(j)
            if not crystal.kept[j] or (other is None and j in crystal.open):
                continue
            if other is not None and other < k:
                continue
            kind, cost = crystal.relation(i, j, distance, ratio)
            if kind == "excluded":
                clash = (k,) if other in (None, k) else (k, other)
                problem.clashes.append(clash)
                continue
            worth = -_COST_CLOSE * cost
            if kind == "bonded":
                worth += self._gain(i, j, ratio)
            if worth == 0.0 or other == k:
                continue
            if other is None:
                problem.value[k] += worth
            else:
                pair = (k, other)
                problem.pairs[pair] = problem.pairs.get(pair, 0.0) + worth

    def _gain(self, i, j, ratio):
        """Return what a bond is worth."""
        crystal = self.crystal
        if HYDROGEN in (crystal.numbers[i], crystal.numbers[j]):
            return 0.0
        shares = crystal.occupancies[[i, j]]
        partial = max(shares) < FULL
        gain = _GAIN_BOND
        if partial and abs(shares[0] - shares[1]) > _SAME_SHARE:
            gain = _GAIN_UNEQUAL
        return gain * min(1.0, (MAX_BOND - ratio) / (MAX_BOND - _LONG_BOND))

    def _add_rings(self, region):
        """Exclude rings of three atoms."""
        numbers = self.crystal.numbers
        for i in region:
            bonds = [
                (j, image)
                for j, image in self._bonds_of(i)
                if not is_metal(numbers[j])
            ]
            if is_metal(numbers[i]):
                continue
            around = set(bonds)
            for j, image in bonds:
                for m, there in self._bonds_of(j):
                    if (m, add(image, there)) not in around or m <= j:
                        continue
                    ring = {self.index[x] for x in (i, j, m) if x in self.index}
                    self.problem.clashes.append(tuple(sorted(ring)))

    def _add_limits(self, region):
        """Limit the neighbors of every atom, and leave none alone."""
        numbers = self.crystal.numbers
        around = {j for i in region for j, _ in self._bonds_of(i)}
        for i in sorted(around | set(region)):
            if is_metal(numbers[i]):
                continue
            element = int(numbers[i])
            bonds = [j for j, _ in self._bonds_of(i)]
            counted = [
                j
                for j in bonds
                if element in _COUNT_METALS or not is_metal(numbers[j])
            ]
            open_ones = [self.index[j] for j in counted if j in self.index]
            most = _MOST_NEIGHBORS.get(element, 6)
            left = most - (len(counted) - len(open_ones))
            if len(open_ones) > left:
                here = self.index.get(i)
                if here is not None and left < 0:
                    self.problem.clashes.append((here,))
                else:
                    self.problem.limits.append((here, open_ones, max(left, 0)))
            if i not in self.index:
                elements = defaultdict(list)
                for j in dict.fromkeys(bonds):
                    if j in self.index:
                        elements[int(numbers[j])].append(j)
                for atoms in elements.values():
                    if len(atoms) > 1:
                        self._expect(atoms, _COST_AROUND)
            else:
                carriers = [j for j in bonds if numbers[j] != HYDROGEN]
                if carriers and all(j in self.index for j in carriers):
                    self.problem.needs.append(
                        (self.index[i], [self.index[j] for j in carriers])
                    )

    def _collides(self):
        """Return whether something is wrong with keeping all positions."""
        problem = self.problem
        if problem.clashes or any(
            len(others) > limit for _, others, limit in problem.limits
        ):
            return True
        # Positions that are just possible together, but too many of them.
        return (
            self.surplus > _SURPLUS
            and min(problem.pairs.values(), default=0.0) < 0.0
        )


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
