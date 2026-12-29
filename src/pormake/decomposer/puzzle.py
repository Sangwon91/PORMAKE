"""Say which of some positions exclude each other, and what the others are worth.

This puts the chemistry into a :class:`~pormake.decomposer.selection.Problem`, which knows
nothing about atoms.
"""

import itertools
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .elements import BORON, CARBON, HYDROGEN, OXYGEN, is_metal
from .graph import Copy, add
from .positions import (
    COUNT_METALS,
    FULL,
    MAX_BOND,
    MIN_BOND,
    MIN_METAL_OXYGEN,
    MOST_NEIGHBORS,
    Positions,
)
from .selection import Problem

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
# Full credit for a metal–oxygen bond shared with another atom starts here.
_SHARED_OXYGEN = 0.72
# Occupancies that differ by less are equal.
_SAME_SHARE = 0.02
# So many more positions than atoms leave a choice.
_SURPLUS = 0.7


class Puzzle:
    """A set of positions of which some exclude each other.

    Parameters
    ----------
    positions : Positions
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

    def __init__(self, positions: Positions, region: Sequence[int]) -> None:
        self.positions = positions
        self.index = {i: k for k, i in enumerate(region)}
        self._bonds: dict[int, list[Copy]] = {}
        self.problem = Problem(np.zeros(len(region)))
        sites = defaultdict(list)
        for i in region:
            sites[positions.labels[i]].append(i)
        for atoms in sites.values():
            self._expect(atoms, _COST_COUNT)
        # The most positions of a site that are too many.
        self.surplus = max(
            len(atoms) - positions.shares[atoms].sum()
            for atoms in sites.values()
        )
        for i in region:
            self._add_neighbors(i)
        self._add_rings(region)
        self._add_limits(region)
        self.has_choice = self._collides()

    def take_one_of_each(self, ends: Sequence[list[int]]) -> None:
        """Demand that one atom of each set is there."""
        for atoms in ends:
            things = sorted({self.index[i] for i in atoms})
            self.problem.clashes += itertools.combinations(things, 2)
            self.problem.counts.append((things, 1.0, _COST_COUNT))
            self.has_choice = True

    def _expect(self, atoms: Sequence[int], cost: float) -> None:
        """Ask for as many of some atoms as their occupancies say."""
        positions = self.positions
        if positions.numbers[atoms[0]] == HYDROGEN:
            cost *= _HYDROGEN
        self.problem.counts.append(
            (
                [self.index[i] for i in atoms],
                float(positions.shares[atoms].sum()),
                cost,
            )
        )

    def _bonds_of(self, i: int) -> list[Copy]:
        """Return the bonds of an atom to positions that are still there."""
        if i not in self._bonds:
            positions = self.positions
            self._bonds[i] = [
                (j, image)
                for j, image, distance, ratio in positions.near[i]
                if positions.kept[j]
                and (j in self.index or j not in positions.open)
                and positions.relation(i, j, distance, ratio)[0] == "bonded"
            ]
        return self._bonds[i]

    def _add_neighbors(self, i: int) -> None:
        """Add what one position has to do with those around it."""
        positions, problem, k = self.positions, self.problem, self.index[i]
        for j, _, distance, ratio in positions.near[i]:
            other = self.index.get(j)
            if not positions.kept[j] or (other is None and j in positions.open):
                continue
            if other is not None and other < k:
                continue
            kind, cost = positions.relation(i, j, distance, ratio)
            worth = -_COST_CLOSE * cost
            match kind:
                case "excluded":
                    clash = (k,) if other in (None, k) else (k, other)
                    problem.clashes.append(clash)
                    continue
                case "bonded":
                    worth += self._gain(i, j, ratio)
                case "apart":
                    pass
            if worth == 0.0 or other == k:
                continue
            if other is None:
                problem.value[k] += worth
            else:
                pair = (k, other)
                problem.pairs[pair] = problem.pairs.get(pair, 0.0) + worth

    def _gain(self, i: int, j: int, ratio: float) -> float:
        """Return what a bond is worth."""
        positions = self.positions
        if HYDROGEN in (positions.numbers[i], positions.numbers[j]):
            return 0.0
        shares = positions.occupancies[[i, j]]
        partial = max(shares) < FULL
        gain = _GAIN_BOND
        if partial and abs(shares[0] - shares[1]) > _SAME_SHARE:
            gain = _GAIN_UNEQUAL
        # A short terminal oxo bond is normal in uranyl and vanadyl.
        # Discount it only if another fixed atom also binds the oxygen
        # at a normal distance. A long contact to a counterion can coexist
        # with an oxo bond.
        if ratio < _SHARED_OXYGEN and positions.metal_oxygen(i, j):
            oxygen, metal = (i, j) if positions.numbers[i] == OXYGEN else (j, i)
            if any(
                k != metal
                and k not in self.index
                and other <= _LONG_BOND
                and (k, image) in self._bonds_of(oxygen)
                for k, image, _, other in positions.near[oxygen]
            ):
                return (
                    gain
                    * (ratio - MIN_METAL_OXYGEN)
                    / (_SHARED_OXYGEN - MIN_METAL_OXYGEN)
                )
        return gain * min(1.0, (MAX_BOND - ratio) / (MAX_BOND - _LONG_BOND))

    def _in_cage(self, i: int) -> bool:
        """Look for two triangular faces sharing an edge from i to boron."""
        numbers = self.positions.numbers
        boron = {
            (j, image) for j, image in self._bonds_of(i) if numbers[j] == BORON
        }
        if len(boron) < 3:
            return False
        for j, image in boron:
            adjacent = {(k, add(image, step)) for k, step in self._bonds_of(j)}
            if len(boron & adjacent) >= 2:
                return True
        return False

    def _add_rings(self, region: Sequence[int]) -> None:
        """Exclude three-membered rings except faces of boron cages."""
        numbers = self.positions.numbers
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
                    face = [numbers[i], numbers[j], numbers[m]]
                    if (
                        face.count(BORON) >= 2
                        and set(face) <= {BORON, CARBON}
                        and self._in_cage(i)
                    ):
                        continue
                    ring = {self.index[x] for x in (i, j, m) if x in self.index}
                    self.problem.clashes.append(tuple(sorted(ring)))

    def _carriers(self, i: int, bonds: list[int]) -> list[int]:
        """Return heavy neighbors of which at least one must stay with i.

        A nitrile or alkyne needs its own continuation into the linker.
        A hydrogen within reach of two overlapping boron positions
        belongs to the closer one. Equidistant positions stay open.
        """
        p = self.positions
        carriers = [j for j in bonds if p.numbers[j] != HYDROGEN]
        if p.numbers[i] == CARBON and i in p.overlaid:
            anchors = [
                m
                for j in carriers
                if j in p.overlaid
                for m in p.continuations(i, j)
                if m in carriers
            ]
            if anchors:
                return anchors
        if p.numbers[i] == HYDROGEN and len(carriers) == 2:
            a, b = carriers
            if p.numbers[a] == p.numbers[b] == BORON and any(
                j == b and ratio < MIN_BOND for j, _, _, ratio in p.near[a]
            ):
                lengths = [
                    (round(ratio, 4), j)
                    for j, _, _, ratio in p.near[i]
                    if j in carriers
                ]
                best = min(lengths)[0]
                return [j for length, j in lengths if length == best]
        return carriers

    def _coordination(self, i: int, bonds: list[int]) -> tuple[list[int], int]:
        """Return the neighbors to count and their upper limit.

        A cage vertex can have five cage neighbors and one external
        bond. A terminal acetylide can coordinate several metal ions.
        """
        numbers = self.positions.numbers
        element = int(numbers[i])
        most = MOST_NEIGHBORS.get(element, 6)
        if element in (CARBON, BORON) and self._in_cage(i):
            most = 6
        nonmetals = [j for j in bonds if not is_metal(numbers[j])]
        if (
            element == CARBON
            and len(nonmetals) == 1
            and self.positions.continuations(nonmetals[0], i)
        ):
            return nonmetals, most
        return (bonds if element in COUNT_METALS else nonmetals), most

    def _add_limits(self, region: Sequence[int]) -> None:
        """Limit coordination and require a carrier for each open site."""
        numbers = self.positions.numbers
        around = {j for i in region for j, _ in self._bonds_of(i)}
        for i in sorted(around | set(region)):
            if is_metal(numbers[i]):
                continue
            bonds = [j for j, _ in self._bonds_of(i)]
            counted, most = self._coordination(i, bonds)
            open_ones = [self.index[j] for j in counted if j in self.index]
            left = most - (len(counted) - len(open_ones))
            if len(open_ones) > left:
                here = self.index.get(i)
                if here is not None and left < 0:
                    self.problem.clashes.append((here,))
                else:
                    # If the others are in doubt, they are no reason to leave out all.
                    least = int(not self.positions.overlaid.isdisjoint(bonds))
                    self.problem.limits.append(
                        (here, open_ones, max(left, least))
                    )
            if i not in self.index:
                elements = defaultdict(list)
                for j in dict.fromkeys(bonds):
                    if j in self.index:
                        elements[int(numbers[j])].append(j)
                for atoms in elements.values():
                    if len(atoms) > 1:
                        self._expect(atoms, _COST_AROUND)
            else:
                carriers = self._carriers(i, bonds)
                if carriers and all(j in self.index for j in carriers):
                    self.problem.needs.append(
                        (self.index[i], [self.index[j] for j in carriers])
                    )

    def _collides(self) -> bool:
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
