"""Compare a proposed bond with the cuts at its two ends."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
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
    copies: tuple[str, ...] = ()
    holder: tuple[int, int] | None = None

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


def _holders(block: Block) -> Sequence[Sequence[int]]:
    """Atoms at each point in holder order, excluding open ends."""
    match block:
        case BuildingBlock():
            return block.holders
        case PeriodicBlock():
            return [[i] if i >= 0 else [] for i in block.anchors.tolist()]


def points_of(block: Block, *, slot: int | None = None) -> list[Point]:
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
    holders = _holders(block)
    result = []
    for x, held in zip(block.connection_point_indices, holders, strict=True):
        saved = str(records[x]) if records is not None else ""
        own = [surroundings(symbols[i], neighbors[i]) for i in held if i >= 0]
        raw = _restore(own, saved, listed[x])
        ends = tuple(
            _in_slot(end, slot, i) for end, i in zip(raw, held, strict=True)
        )
        counts = tuple(sorted(Counter(held).values(), reverse=True))
        result.append(Point(ends, counts))
    return result


def _in_slot(end: End, slot: int | None, atom: int) -> End:
    """Only reporting needs the other copies and which atom holds a bond."""
    first, *others = end.partner.split("~")
    if slot is None or not first:
        return End(end.own, first)
    return End(end.own, first, (element(first), *others), (slot, atom))


def _restore(own: list[str], saved: str, listed: list[int]) -> tuple[End, ...]:
    """Put the recorded bonds in holder order, even after renumbering."""
    pairs = [pair.split("-") for pair in saved.split(",") if pair]
    partners = [pair[1] for pair in pairs]
    # Someone who edits a block can give a point other bonds. The record
    # then no longer says which atom had which partner.
    if len(partners) != len(own):
        return tuple(End(atom) for atom in own)
    # Entries follow the bonds to this X. Holders follow atom numbers.
    if len(partners) > 1:
        order = sorted(range(len(listed)), key=listed.__getitem__)
        # Reserve exact matches before matching edited surroundings by
        # element. Only file order distinguishes indistinguishable atoms.
        found: dict[int, int] = {}
        for key in (str, element):
            available: dict[str, list[int]] = defaultdict(list)
            for i in reversed(order):
                if i not in found.values():
                    available[key(pairs[i][0])].append(i)
            for k, atom in enumerate(own):
                if k not in found and (options := available[key(atom)]):
                    found[k] = options.pop()
        left = (i for i in order if i not in found.values())
        partners = [
            partners[found[k] if k in found else next(left)]
            for k in range(len(own))
        ]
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
    point: Point, holders: Sequence[int], actual: list[int], others: list[str]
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


def paired_ends(
    one: Block,
    first: Point,
    p: int,
    other: Block,
    second: Point,
    q: int,
    pairs: list[tuple[int, int]],
) -> list[tuple[End, End]]:
    """Pair the remembered ends in the order of the actual bonds."""
    if (
        one.caps is not None
        or other.caps is not None
        or not first.ends
        or not second.ends
        or not pairs
    ):
        return []
    if len(first.ends) == len(second.ends) == 1:
        return [(first.ends[0], second.ends[0])]
    left, right = _holders(one)[p], _holders(other)[q]
    xs, ys = map(list, zip(*pairs, strict=True))
    ends = on_bonds(first, left, xs, [other.atoms[y].symbol for y in ys])
    partners = on_bonds(second, right, ys, [one.atoms[x].symbol for x in xs])
    return list(zip(ends, partners, strict=True))


def recounted(
    one: Block,
    first: Point,
    other: Block,
    second: Point,
    pairs: list[tuple[int, int]],
) -> str:
    """Name the bonds of a joint that has more or fewer than were cut there.

    A cut bond is recorded at both its ends, so the points of a crystal
    agree. If one oxygen between two metal atoms meets a point with one
    bond, it bonds to that atom with both.
    """
    if one.caps is not None or other.caps is not None or not pairs:
        return ""
    if all(
        len(point.ends) in (0, len(pairs))
        or not any(end.partner for end in point.ends)
        for point in (first, second)
    ):
        return ""
    names = {
        _bond(one.atoms[i].symbol, other.atoms[j].symbol) for i, j in pairs
    }
    return " and ".join(sorted(names))


def describe_counts(joints: Iterable[str]) -> list[str]:
    """Say at how many joints :func:`recounted` gives a name."""
    counts = Counter(filter(None, joints))
    if not counts:
        return []
    details = ", ".join(f"{n} {name}" for name, n in sorted(counts.items()))
    return [
        "Compared with the source blocks, the number of bonds changes at some "
        f"joints ({details}). Atoms there have more or fewer neighbors than in "
        "the original crystal."
    ]


def _originals(
    bonds: list[tuple[End, End]],
) -> dict[tuple[int, int], str]:
    """Match actual neighbors to the distribution on equivalent source atoms.

    A unit can stand for, e.g., equal numbers of Ag bonded to two C and
    Ag bonded to two N. An exchange between them can leave the totals
    unchanged. Compare sets of neighbors of individual atoms first.
    """
    atoms = defaultdict(list)
    for k, pair in enumerate(bonds):
        for side, end in enumerate(pair):
            if end.holder is not None:
                atoms[end.holder].append((k, side))
    groups = defaultdict(list)
    for entries in atoms.values():
        copies = [bonds[k][s].copies for k, s in entries]
        size = max(map(len, copies))
        columns = [c * size if len(c) == 1 else c for c in copies]
        wanted = tuple(
            sorted(tuple(sorted(row)) for row in zip(*columns, strict=True))
        )
        actual = tuple(sorted(element(bonds[k][1 - s].own) for k, s in entries))
        own = bonds[entries[0][0]][entries[0][1]].own
        # Either end of a symmetric linker can be numbered first. Pool
        # equivalent atoms that have the same possible environments.
        groups[own, frozenset(wanted), size].append((actual, entries, wanted))
    original = {}
    for (_, _, size), observed in groups.items():
        counts = Counter(w for _, _, copies in observed for w in copies)
        # A smaller cell, a different net or a vacancy need not admit
        # the original proportions. Then accept any known environment.
        exact = all(count % size == 0 for count in counts.values())
        left = {w: c // size for w, c in counts.items()}
        for actual, entries, _ in sorted(
            observed, key=lambda item: item[0] not in counts
        ):
            best = min(
                (w for w in left if not exact or left[w]),
                key=lambda w: (Counter(w) - Counter(actual)).total(),
            )
            left[best] -= 1
            missing = list(best)
            changed = []
            for k, s in entries:
                symbol = element(bonds[k][1 - s].own)
                if symbol in missing:
                    missing.remove(symbol)
                    original[k, s] = symbol
                else:
                    changed.append((k, s))
            original.update(zip(changed, missing, strict=True))
    return original


def describe_changes(
    bonds: Iterable[tuple[End, End]], *, periodic: bool = False
) -> list[str]:
    """Name each changed bond once, even if both blocks record the cut."""
    changes: Counter[tuple[str, str]] = Counter()
    pairs = list(bonds)
    original = _originals(pairs)
    for k, (a, b) in enumerate(pairs):
        old = set()
        for s, (here, there) in enumerate(((a, b), (b, a))):
            expected = original.get((k, s), here.partner)
            if expected and element(expected) != element(there.own):
                old.add(_bond(here.own, expected))
        if old:
            changes[_bond(a.own, b.own), " and ".join(sorted(old))] += 1
    if not changes:
        return []
    details = ", ".join(
        f"{count} {new} (formerly {old})"
        for (new, old), count in sorted(changes.items())
    )
    advice = "Use parts.build() to keep the bonds of the original crystal"
    if any(len(end.copies) > 1 for pair in pairs for end in pair):
        details += ". One block represents copies with different partners"
    if not periodic:
        advice += " or specify permutations to choose the connections"
    return [
        f"Compared with the source blocks, changes in bond partners affect "
        f"{details}. {advice}."
    ]


def _bond(a: str, b: str) -> str:
    """Name a pair the same way from either side."""
    return "-".join(sorted([element(a), element(b)]))
