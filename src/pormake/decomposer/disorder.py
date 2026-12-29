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
4. If the choice leaves only molecules, try paths between the atoms on either
   side of each disordered part. Such an arrangement is always uncertain.

Whether the outcome is certain is measured, not assumed: the number of atoms
that were kept has to match the sum of the occupancies, and no atom may have more
neighbors than its element can have. If a file lists two positions of the same part
as if both were always there, one of them is left out with a warning.
"""

import copy
from collections import Counter, defaultdict
from collections.abc import Collection, Hashable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from ase.data import chemical_symbols
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_array

from ..assembly.contacts import touching_pairs
from .common_symmetry import Place, PositionSymmetry, arrange
from .connecting import connect, repeats
from .elements import BORON, CARBON, HYDROGEN, OXYGEN, is_metal
from .equal_parts import find_equal_atoms
from .graph import Copy, add
from .positions import (
    MAX_BOND,
    MIN_BOND,
    MIN_BOND_DISORDERED,
    MOST_NEIGHBORS,
    Positions,
)
from .positions import count_impossible as count_impossible
from .puzzle import Puzzle
from .selection import Problem, select

# Positions this close (angstrom) are the same place.
_SAME_PLACE = 0.1
# Two full atoms this close (angstrom) can only be one atom listed twice.
_SAME_ATOM = 0.5
# Below the length of dioxygen (angstrom), check even retained positions.
_SHORT_OXYGEN = 1.2

# Those of all alternatives for one place add up to 1 up to this.
_ALL_SHARES = 0.05
# What changes in an arrangement while atoms are left out.
_CHANGED = {
    "shares",
    "kept",
    "reasons",
    "warnings",
    "surplus",
    "twins",
    "overlaid",
}
# How far (angstrom) atoms of different places affect each other when equally
# symmetric arrangements are compared.
_FAR = 12.0

# Elements with the number of atoms that were chosen and the sum of the occupancies.
type _Surplus = tuple[tuple[str, int, float], ...]
type _Selections = dict[tuple[bool, Hashable], NDArray[np.bool_]]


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

    kept: NDArray[np.bool_]
    reasons: dict[int, str]
    warnings: list[str]
    conflicts: list[tuple[list[int], str]]


def choose_arrangement(
    numbers: ArrayLike,
    fractional: ArrayLike,
    cell: ArrayLike,
    occupancies: ArrayLike,
    groups: Sequence[tuple[str, int] | None],
    labels: Sequence[str],
    copies: Sequence[set[int]] | None = None,
    symmetry: PositionSymmetry | None = None,
) -> Choice:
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
    original = _Arrangement(
        numbers, fractional, cell, occupancies, groups, labels, copies
    )
    original.merge_same_atoms()
    original.choose_groups()
    work = original.branch()
    work.choose_among_ends()
    work.choose_by_geometry()
    work.finish()
    if symmetry is not None and not symmetry.is_kept_by(work.kept):
        other = original.branch()
        if other.choose_by_symmetry(symmetry, work.kept):
            other.finish()
            if other.is_as_good_as(work):
                work = other
    if (
        len(work.reasons) > len(original.reasons)
        and not repeats(work)
        and original.reconnect(work.kept)
    ):
        work = original
    work.report()
    short_oxygen = work.report_short_oxygen()
    return Choice(
        work.kept,
        work.reasons,
        work.warnings,
        work.describe_conflicts(short_oxygen),
    )


class _Arrangement(Positions):
    """The positions of a crystal while one after the other is left out."""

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
        super().__init__(
            numbers, fractional, cell, occupancies, groups, labels, copies
        )
        self.warnings: list[str] = []
        # Sets of positions by what is wrong with those that were chosen.
        self.conflicts: defaultdict[
            tuple[_Surplus, bool], list[tuple[list[int], list[int]]]
        ] = defaultdict(list)
        # Atoms with more neighbors than their elements can have.
        self.crowded: dict[int, int] = {}
        # Sets of positions for which there may be a better selection.
        self.given_up: list[list[int]] = []
        # Atoms that were left out, and others that stand for them.
        self.twins: dict[int, int] = {}
        # Atoms that the file lists although the crystal does not have them.
        self.surplus: set[int] = set()
        self.reconnected = False

    def branch(self) -> "_Arrangement":
        """Return a copy in which other atoms can be left out."""
        other = copy.copy(self)
        for name, value in vars(self).items():
            if name in _CHANGED:
                setattr(other, name, value.copy())
        other.conflicts, other.given_up = defaultdict(list), []
        return other

    def finish(self) -> None:
        """Correct what the choice of positions leaves behind."""
        self.choose_oxygen()
        self.thin_out_crowds()
        self.drop_lone_hydrogen()

    def report(self) -> None:
        """Say where the file leaves a doubt."""
        self.compare_composition()
        self.report_twins()
        self.report_given_up()

    def is_as_good_as(self, other: "_Arrangement") -> bool:
        """Return whether this agrees with the file as well as another one."""

        def count(work: "_Arrangement") -> Counter[int]:
            return Counter(work.numbers[work.kept].tolist())

        def doubts(work: "_Arrangement") -> int:
            return sum(map(len, work.conflicts.values())) + len(work.crowded)

        return count(self) == count(other) and doubts(self) <= doubts(other)

    # Atoms that are listed twice.

    def merge_same_atoms(self) -> None:
        """Leave out copies of atoms at the same place."""
        order = sorted(
            range(len(self.numbers)), key=lambda i: -self.occupancies[i]
        )
        mixed: Counter[tuple[str, str]] = Counter()
        for i in order:
            if not self.kept[i]:
                continue
            for j, _, distance, _ in self.near[i]:
                if j == i or not self.kept[j]:
                    continue
                full = not self.is_partial(i) and not self.is_partial(j)
                same = self.numbers[i] == self.numbers[j]
                if same and distance < (_SAME_ATOM if full else _SAME_PLACE):
                    self.drop(j, f"at the same place as {self.labels[i]}")
                    if full:
                        self.surplus.add(j)
                elif distance < _SAME_PLACE and self.numbers[j] != HYDROGEN:
                    self.drop(j, f"shares its place with {self.labels[i]}")
                    mixed[self._place(i), self._place(j)] += 1
        for (kept, left), count in mixed.items():
            self.warnings.append(
                f"{kept} and {left} share a site in the crystal ({count} in "
                "the unit cell). The first was kept."
            )

    def _place(self, i: int) -> str:
        """Describe an atom with its element and occupancy."""
        symbol = chemical_symbols[self.numbers[i]]
        return f"{self.labels[i]} ({symbol}, {self.occupancies[i]:.2f})"

    # Disorder groups of the file.

    def choose_groups(self) -> None:
        """Keep the most frequent of the groups that exclude each other."""
        group_of = {
            i: g
            for i, g in enumerate(self.groups)
            if g is not None and self.kept[i]
        }
        for region in self.regions(
            group_of, lambda i, j: group_of[i][0] == group_of[j][0]
        ):
            members = defaultdict(list)
            for i in region:
                members[group_of[i]].append(i)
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
                    f"The positions {self.names_of(members[best])} and "
                    f"{self.names_of(members[order[1]])} have equal "
                    "occupancies. The first ones were kept."
                )
                if text not in self.warnings:
                    self.warnings.append(text)
            for group in order[1:]:
                for i in members[group]:
                    self.drop(i, "second position of a disordered part")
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

    # Geometry.

    def choose_among_ends(self) -> None:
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
                    self.drop(i, "second position of a disordered part")

    def _find_ends(self) -> Iterator[list[int]]:
        """Yield the sets of positions of a single atom at another one."""
        for center in np.flatnonzero(self.kept).tolist():
            if self.is_partial(center):
                continue
            ends = defaultdict(list)
            for i, _, _, ratio in self.near[center]:
                if (
                    self.is_partial(i)
                    and MIN_BOND <= ratio <= MAX_BOND
                    and self.numbers[i] != HYDROGEN
                    and self.partners(i, ()) == [center]
                ):
                    ends[int(self.numbers[i])].append(i)
            for atoms in ends.values():
                if (
                    len(set(atoms)) > 1
                    and abs(sum(self.shares[atoms]) - 1.0) <= _ALL_SHARES
                ):
                    yield atoms

    def choose_by_geometry(self) -> None:
        """Settle everything that the groups of the file leave open."""
        lost: set[int] = set()
        for region in self._open(self._find_open()):
            chosen, is_best = self._settle(region)
            if self._leaves_a_gap(region, chosen):
                lost.update(region)
            else:
                self._compare(region, chosen, is_best)
        if not lost:
            return
        # What is around these places cannot be right either.
        for i in lost:
            self.kept[i] = True
            self.reasons.pop(i, None)
        answers: _Selections = {}
        for region in self._open(lost | self._find_overlaid(lost)):
            self._compare(region, *self._settle(region, answers))

    def reconnect(self, previous: NDArray[np.bool_]) -> bool:
        """Try paths through the alternatives when only molecules remain."""
        self.choose_among_ends()
        opened = self._find_open()
        if not opened:
            return False
        opened |= self._find_overlaid(opened)
        # A short bond beside a split site can be the triple bond of the
        # linker itself. Use the stricter distances only between positions
        # for which there is direct evidence of an alternative.
        self.overlaid = {
            i
            for i in opened
            if any(
                j in opened
                and self.too_short(i, j, ratio)
                and self.numbers[j] != HYDROGEN
                for j, _, _, ratio in self.near[i]
            )
        }
        # A hydrogen can exclude a carbon even beyond bonding distance.
        opened |= {
            j
            for i in opened
            for j, _, distance, ratio in self.near[i]
            if self.kept[j]
            and self.numbers[j] == HYDROGEN
            and self.relation(i, j, distance, ratio)[0] == "excluded"
        }
        for region in self._open(opened):
            chosen = connect(self, region)
            if chosen is None:
                return False
            for i in region:
                if i not in chosen:
                    self.drop(i, "second position of a disordered part")
            self.open.difference_update(region)
            self._compare(region, chosen, False)
        self.finish()
        # Explicit fractional occupancies can describe substitution. Do
        # not turn a minority element into the majority to obtain a net.
        partial = [i for i in opened if self.is_partial(i)]
        before = Counter(int(self.numbers[i]) for i in partial if previous[i])
        after = Counter(int(self.numbers[i]) for i in partial if self.kept[i])
        if before != after or not repeats(self):
            return False
        self.reconnected = True
        return True

    def _leaves_a_gap(
        self, region: Sequence[int], chosen: Collection[int]
    ) -> bool:
        """Return whether two atoms at one place were left out, and nothing took it."""
        return any(
            not self.is_partial(i)
            and not self.is_partial(j)
            and self.too_short(i, j, ratio)
            and HYDROGEN not in (self.numbers[i], self.numbers[j])
            and not any(
                k in chosen and self.too_short(m, k, close)
                for m in (i, j)
                for k, _, _, close in self.near[m]
            )
            for i in region
            if i not in chosen
            for j, _, _, ratio in self.near[i]
            if j in region and j not in chosen
        )

    def _find_open(self) -> set[int]:
        """Open partial and clashing sites, marking overlapping carbons."""
        open_atoms = {
            i for i in np.flatnonzero(self.kept).tolist() if self.is_partial(i)
        }
        # A partly occupied site and two positions of one oxygen can
        # look like a ring of three. Choose the sites together before
        # such a ring would force us to leave the partial atom out.
        for i in list(open_atoms):
            if is_metal(self.numbers[i]) or self.numbers[i] == HYDROGEN:
                continue
            around = set(self._full_neighbors(i, MIN_BOND))
            for j, image in around:
                if self.numbers[j] != OXYGEN:
                    continue
                for k, step, _, ratio in self.near[j]:
                    if (
                        self.numbers[k] == OXYGEN
                        and ratio < MIN_BOND_DISORDERED
                        and (k, add(image, step)) in around
                    ):
                        open_atoms.update((j, k))
        # Full atoms can only be in doubt if they are too close to others.
        for i in np.flatnonzero(self.kept).tolist():
            for j, _, _, ratio in self.near[i]:
                if self.kept[j] and self.too_short(i, j, ratio):
                    open_atoms |= {i, j}
        self._mark_overlapping_carbons()
        return open_atoms | self.overlaid

    def _find_overlaid(self, open_atoms: Collection[int]) -> set[int]:
        """Return full atoms next to open ones that are in doubt with them.

        Where a ring is listed in two positions, some of its atoms are far enough from
        their second position for a bond. They are alternatives like the others if they
        are closer than two positions of a disordered part can be, or would close a ring
        of three with an open atom.
        """
        found: set[int] = set()
        around = [i for i in open_atoms if not self.is_partial(i)]
        for i in around:
            bonded = set(self._full_neighbors(i, MIN_BOND))
            for j, image in bonded:
                pairs = self._full_neighbors(j, MIN_BOND, MIN_BOND_DISORDERED)
                both = {k for k, _ in pairs}
                both |= {
                    k
                    for k, there in self._full_neighbors(j, MIN_BOND)
                    if (k, add(image, there)) in bonded
                }
                if both:
                    new = (both | {j}).difference(found, open_atoms)
                    found |= new
                    around += new
        self.overlaid |= found
        return found

    def _compare(
        self, region: list[int], chosen: Collection[int], is_best: bool
    ) -> None:
        """Note where a selection does not agree with the occupancies."""
        surplus = self._difference(region, chosen)
        if surplus and not self._stand_for_others(region, chosen):
            self.conflicts[surplus, is_best].append((region, sorted(chosen)))

    def choose_by_symmetry(
        self, symmetry: PositionSymmetry, kept: NDArray[np.bool_]
    ) -> bool:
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
        places, place_of = self._find_places(symmetry, images, regions, ends)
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
                    self.drop(i, "second position of a disordered part")
            self.open.difference_update(region)
            self._compare(region, stay, place is None or place.is_best)

        def n_operations(stays: NDArray[np.bool_]) -> int:
            return int((stays[images] == stays).all(axis=1).sum())

        return n_operations(self.kept) >= n_operations(kept)

    def _find_places(
        self,
        symmetry: PositionSymmetry,
        images: NDArray[np.int64],
        regions: Sequence[list[int]],
        ends: Sequence[list[int]],
    ) -> tuple[list[Place], list[Place | None]]:
        """Return one place of each kind, and that of every region.

        Parameters
        ----------
        symmetry : PositionSymmetry
            How the operations move the positions.
        images : numpy.ndarray of int
            Its images, which exist.
        regions : list of list of int
            Positions that touch each other.
        ends : list of list of int
            Positions of a single atom, see :meth:`_find_ends`.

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
        places: list[Place] = []
        place_of: list[Place | None] = [None] * len(regions)
        seen: set[int] = set()
        for k, region in enumerate(regions):
            if k in seen:
                continue
            moved = number[images[:, region]]
            if (moved != moved[:, :1]).any():
                return [], place_of
            seen.update(moved[:, 0].tolist())
            puzzle = Puzzle(self, region)
            here = [atoms for atoms in ends if number[atoms[0]] == k]
            puzzle.take_one_of_each(here)
            if puzzle.has_choice:
                places.append(Place(symmetry, region, puzzle.problem))
                for j in np.unique(moved[:, 0]).tolist():
                    place_of[j] = places[-1]
        return places, place_of

    def _closeness(self) -> csr_array:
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

    def _open(self, atoms: set[int]) -> list[list[int]]:
        """Open some atoms and return those that touch each other as sets."""
        # Their hydrogen atoms come and go with them.
        self.open = atoms | {
            j
            for i in atoms
            for j, _, _, ratio in self.near[i]
            if self.numbers[j] == HYDROGEN
            and self.kept[j]
            and ratio <= MAX_BOND
            and self.follows(j, i)
        }
        return self.regions(set(self.open), lambda i, j: True)

    def _choose_copy(
        self, region: list[int], problem: Problem, answers: _Selections
    ) -> tuple[NDArray[np.bool_], bool]:
        """Solve equal problems once, including copies across cell faces.

        Coordinates relative to the circular mean suggest a correspondence.
        Only equal programs can share an answer. Keep the preference for
        earlier atoms whenever the search finished.
        """
        # A shared count can stand for neighbors of a fixed atom outside
        # this region. Matching the count does not identify that atom or
        # the other regions touching it. Leave those choices independent.
        if any(len(things) > 1 for things, _, _ in problem.counts):
            return select(problem)
        ordered = True, problem.key(np.arange(len(region), dtype=np.int64))
        if ordered in answers:
            return answers[ordered], True
        x = self.fractional[region]
        center = np.angle(np.mean(np.exp(2j * np.pi * x), axis=0)) / (2 * np.pi)
        relative = x - center
        relative -= np.rint(relative)
        order = np.lexsort(relative.round(8).T).astype(np.int64)
        key = False, problem.key(order)
        if key in answers:
            return answers[key][order.argsort()], False
        chosen, best = select(problem)
        if best:
            answers[ordered] = chosen
        else:
            answers[key] = chosen[order]
        return chosen, best

    def _settle(
        self, region: list[int], answers: _Selections | None = None
    ) -> tuple[set[int], bool]:
        """Choose among positions that touch each other.

        Returns
        -------
        chosen : set of int
            Those that stay.
        is_best : bool
            Whether there is certainly no better selection.
        """
        puzzle = Puzzle(self, region)
        chosen, is_best = set(region), True
        if puzzle.has_choice:
            if answers is None:
                selection, is_best = select(puzzle.problem)
            else:
                selection, is_best = self._choose_copy(
                    region, puzzle.problem, answers
                )
            if not is_best:
                self.given_up.append(region)
            chosen = {
                i for i, stays in zip(region, selection, strict=True) if stays
            }
            for i in region:
                if i not in chosen:
                    self.drop(i, "second position of a disordered part")
        self.open.difference_update(region)
        return chosen, is_best

    def _stand_for_others(
        self, region: Sequence[int], chosen: Collection[int]
    ) -> bool:
        """Return whether it does not matter which of the atoms were chosen."""
        twins = find_equal_atoms(self, region, chosen)
        if twins is None:
            return False
        self.twins |= twins
        self.surplus.update(i for i in region if i not in chosen)
        return True

    def choose_oxygen(self) -> None:
        """Check apparent O-O bonds after the sites around them are settled.

        A split metal site can determine which oxygen position fits, and
        which hydrogen atoms remain determines whether an oxygen is water.
        """
        atoms = {
            i
            for i, j, _, ratio in self.oxygen_pairs()
            if self.oxygen_alternatives(i, j, ratio)
        }
        if not atoms:
            return
        # Report earlier choices separately, so the example in the next
        # warning names the oxygen sites even in a disordered cluster.
        self.report_twins()
        self.twins.clear()
        for region in self._open(atoms):
            # A split hydrogen was already chosen. Its position now
            # counts once if the oxygen carrying it stays.
            for i in region:
                if self.numbers[i] == HYDROGEN:
                    self.shares[i] = 1.0
            if self.copies is None:
                # ASE has no site labels to settle ties independently
                # of input order. Retain the original atom indices.
                region.sort(key=lambda i: tuple(self.fractional[i] % 1))
            chosen, best = self._settle(region)
            # Name the oxygen sites before their hydrogens in the warning.
            region.sort(key=lambda i: self.numbers[i] == HYDROGEN)
            self._compare(region, chosen, best)

    def thin_out_crowds(self) -> None:
        """Look for second positions where atoms have too many neighbors.

        If a file lists several positions of an atom as if it were always in
        each of them, and they are not so close that this is impossible, they
        seem to be bonded. Then an atom next to them has more neighbors than its
        element can have. One of two equal parts can be left out. Otherwise all
        atoms stay, because there is no telling what is wrong with the file.
        """
        crowds = self._find_crowds()
        # A discarded boron may have supplied a face of a putative cage.
        # Reconsider the remaining partial sites with the ordinary limit.
        partial = {
            j
            for i, around in crowds.items()
            if self.numbers[i] in (CARBON, BORON)
            and any(self.numbers[k] == BORON for k, _ in around)
            for j, _ in around
            if self.is_partial(j)
        }
        for region in self._open(partial):
            self._compare(region, *self._settle(region))
        if partial:
            crowds = self._find_crowds()
        self.overlaid = {
            j
            for around in crowds.values()
            for j, image in around
            for m, there, distance, ratio in self.near[j]
            if (m, add(image, there)) in around
            and not (self.is_partial(j) or self.is_partial(m))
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

    def _find_crowds(self) -> dict[int, set[Copy]]:
        """Return the neighbors of all atoms that have too many.

        Neighbors are given as ``(atom, image)``. Metal atoms do not count.
        Boron has more neighbors in the cages of boranes, and so has carbon
        next to it.
        """
        crowds = {}
        for i in np.flatnonzero(self.kept).tolist():
            most = MOST_NEIGHBORS.get(int(self.numbers[i]))
            if most is None or self.numbers[i] == HYDROGEN:
                continue
            around = {
                (j, image)
                for j, image, _, ratio in self.near[i]
                if self.kept[j]
                and ratio <= MAX_BOND
                and not is_metal(int(self.numbers[j]))
            }
            if len(around) <= most:
                continue
            if (
                self.numbers[i] in (CARBON, BORON)
                and len(around) <= 6
                and self.cage_vertex(around)
            ):
                continue
            crowds[i] = around
        return crowds

    def report_twins(self) -> None:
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
            "of disordered atoms, so one of each pair was omitted."
        )

    def report_given_up(self) -> None:
        """Say where the best selection was not found."""
        if not self.given_up:
            return
        places = len(self.given_up)
        self.warnings.append(
            "The search for the best arrangement of the disordered positions "
            f"{self.names_of(self.given_up[0])}"
            + (f" and at {places - 1} other places" if places > 1 else "")
            + " stopped after a fixed amount of work. Another arrangement "
            "may agree better with the file."
        )

    def report_short_oxygen(self) -> set[int]:
        """Name unusually close oxygen pairs that could still be bonded."""
        pairs = [
            (i, j, distance)
            for i, j, distance, _ in self.oxygen_pairs()
            if i < j and distance < _SHORT_OXYGEN
        ]
        if pairs:
            i, j, distance = min(pairs, key=lambda pair: pair[2])
            text = (
                f"{self.labels[i]} and {self.labels[j]} are only {distance:.2f} Å "
                "apart, shorter than a bond in dioxygen. Both positions were "
                "kept, but they may be alternatives."
            )
            if len(pairs) > 1:
                text += f" There are {len(pairs)} such pairs."
            self.warnings.append(text)
        return {atom for i, j, _ in pairs for atom in (i, j)}

    def describe_conflicts(
        self, short_oxygen: set[int]
    ) -> list[tuple[list[int], str]]:
        """Return the conflicts with a sentence or two for each kind."""
        described = []
        if self.reconnected:
            described.append(
                (
                    np.flatnonzero(self.kept).tolist(),
                    "The first choice of positions left only molecules. "
                    "Positions were chosen to keep the framework connected. "
                    "The file does not establish this arrangement.",
                )
            )
        for (surplus, is_best), places in self.conflicts.items():
            counts = ", ".join(
                f"{kept} {symbol} instead of {wanted:.1f}"
                for symbol, kept, wanted in surplus
            )
            atoms = [i for _, chosen in places for i in chosen if self.kept[i]]
            compatible = (
                "are compatible and " if short_oxygen.isdisjoint(atoms) else ""
            )
            text = (
                "The file does not say which of the positions "
                f"{self.names_of(places[0][0])} occur together. The positions "
                f"that were kept {compatible}contain {counts} "
                "according to the occupancies."
            )
            if len(places) > 1:
                text += f" There are {len(places)} such places."
            if not is_best and not self.reconnected:
                text += " The search for a better selection stopped early."
            described.append((atoms, text))
        if self.crowded:
            i = max(self.crowded, key=self.crowded.__getitem__)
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
                    "disordered atoms as if they were always present, "
                    "without saying which of them occur together.",
                )
            )
        return described

    def _difference(
        self, region: Sequence[int], chosen: Collection[int]
    ) -> _Surplus:
        """Compare the number of atoms with the occupancies.

        Returns
        -------
        tuple of (str, int, float)
            Elements whose number is off, with the number of atoms that were
            chosen and the sum of the occupancies.
        """
        expected: defaultdict[int, float] = defaultdict(float)
        kept: Counter[int] = Counter()
        for i in region:
            expected[int(self.numbers[i])] += self.shares[i]
            kept[int(self.numbers[i])] += i in chosen
        return tuple(
            (chemical_symbols[n], kept[n], round(expected[n], 1))
            for n in expected
            if n != HYDROGEN
            and abs(kept[n] - expected[n]) > max(0.6, 0.15 * expected[n])
        )

    def drop_lone_hydrogen(self) -> None:
        """Leave out hydrogen atoms whose carriers were left out."""
        for i in np.flatnonzero(self.kept).tolist():
            if self.numbers[i] != HYDROGEN:
                continue
            carriers = [
                j
                for j, _, _, ratio in self.near[i]
                if self.numbers[j] != HYDROGEN
                and ratio <= MAX_BOND
                and self.follows(i, j)
            ]
            if carriers and not self.kept[carriers].any():
                self.drop(i, "belongs to a position that was left out")

    def compare_composition(self) -> None:
        """Report elements of which the arrangement has too few or too many."""
        expected: defaultdict[int, float] = defaultdict(float)
        kept: Counter[int] = Counter()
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


def _unite(
    regions: Sequence[list[int]], ends: Sequence[list[int]]
) -> list[list[int]]:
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
