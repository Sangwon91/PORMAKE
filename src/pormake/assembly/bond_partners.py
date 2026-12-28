"""Compare a proposed bond with the cuts at its two ends."""

from collections import Counter
from collections.abc import Iterable
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from ..blocks.building_block import BuildingBlock
from ..blocks.partners import PARTNERS, surroundings
from ..blocks.periodic_block import Block, PeriodicBlock


class End(NamedTuple):
    """The atom here and the atom across the cut, if known."""

    own: str
    partner: str = ""

    def difference(self, other: "End") -> tuple[int, int]:
        """Count changes of element first, then of other neighbors."""
        if not self.partner or self.partner == other.own:
            return 0, 0
        if element(self.partner) != element(other.own):
            return 1, 0
        return 0, 1


def element(atom: str) -> str:
    """Return the element alone, without its neighbors."""
    return atom.partition(".")[0]


class Point(NamedTuple):
    """One end per bond and the multiplicities of the atoms behind it."""

    ends: tuple[End, ...]
    counts: tuple[int, ...]


def points_of(block: Block) -> list[Point]:
    """Describe the points in block order, their ends in holder order."""
    atoms = block.atoms
    records = atoms.arrays.get(PARTNERS)
    symbols = atoms.get_chemical_symbols()
    neighbors: list[list[str]] = [[] for _ in symbols]
    listed: list[list[int]] = [[] for _ in symbols]
    for i, j in block.bonds.tolist():
        if atoms.numbers[i] and atoms.numbers[j]:
            neighbors[i].append(symbols[j])
            neighbors[j].append(symbols[i])
        elif atoms.numbers[i] or atoms.numbers[j]:
            x, atom = (i, j) if not atoms.numbers[i] else (j, i)
            listed[x].append(atom)
    match block:
        case BuildingBlock():
            holders = block.holders
        case PeriodicBlock():
            holders = [[i] for i in block.anchors.tolist()]
    result = []
    for x, held in zip(block.connection_point_indices, holders, strict=True):
        saved = str(records[x]) if records is not None else ""
        own = [surroundings(symbols[i], neighbors[i]) for i in held if i >= 0]
        ends = _restore(own, saved, listed[x])
        counts = tuple(sorted(Counter(held).values(), reverse=True))
        result.append(Point(ends, counts))
    return result


def _restore(own: list[str], saved: str, listed: list[int]) -> tuple[End, ...]:
    """Put the recorded bonds in holder order, even after renumbering."""
    partners = [pair.split("-")[1] for pair in saved.split(",") if pair]
    # Someone who edits a block can give a point other bonds. The record
    # then no longer says which atom had which partner.
    if len(partners) != len(own):
        return tuple(End(atom) for atom in own)
    # Entries follow the bonds to this X. Holders follow atom numbers.
    if len(partners) > 1:
        order = sorted(range(len(listed)), key=listed.__getitem__)
        partners = [partners[i] for i in order]
    return tuple(map(End, own, partners))


def differences(a: Point, b: Point) -> NDArray[np.int64]:
    """Rate all pairings, giving element changes priority over surroundings."""
    costs = []
    for one in a.ends:
        row = []
        for other in b.ends:
            x, y = one.difference(other)
            u, v = other.difference(one)
            row.append((x + u) * (2 * len(a.ends) + 1) + y + v)
        costs.append(row)
    return np.array(costs, dtype=np.int64)


def on_bonds(
    point: Point, holders: list[int], actual: list[int], others: list[str]
) -> list[End]:
    """Match repeated occurrences of one holder to its actual neighbors."""
    if len(holders) == 1:
        return [point.ends[0]] * len(actual)
    costs = np.array(
        [
            [
                int(atom != h) * (len(actual) + 1)
                + end.difference(End(other))[0]
                for h, end in zip(holders, point.ends, strict=True)
            ]
            for atom, other in zip(actual, others, strict=True)
        ]
    )
    _, order = linear_sum_assignment(costs)
    return [point.ends[k] for k in order]


def describe_changes(
    bonds: Iterable[tuple[End, End]], *, periodic: bool = False
) -> list[str]:
    """Name each changed bond once, even if both blocks record the cut."""
    changes: Counter[tuple[str, str]] = Counter()
    for a, b in bonds:
        old = {
            _bond(here.own, here.partner)
            for here, there in ((a, b), (b, a))
            if here.difference(there)[0]
        }
        if old:
            changes[_bond(a.own, b.own), " and ".join(sorted(old))] += 1
    if not changes:
        return []
    details = ", ".join(
        f"{count} {new} (formerly {old})"
        for (new, old), count in sorted(changes.items())
    )
    advice = "Use parts.build() to keep the bonds of the original crystal"
    if not periodic:
        advice += " or specify permutations to choose the connections"
    return [
        f"Compared with the source blocks, changes in bond partners affect "
        f"{details}. {advice}."
    ]


def _bond(a: str, b: str) -> str:
    """Name a pair the same way from either side."""
    return "-".join(sorted([element(a), element(b)]))
