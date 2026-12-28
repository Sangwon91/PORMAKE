"""The elements on both sides of each cut, carried by its X atom."""

from collections.abc import Iterable, Sequence

import ase
import numpy as np
from ase.data import atomic_numbers

# ASE moves this array with the atoms, including when their order changes.
PARTNERS = "pormake_partners"


def surroundings(symbol: str, neighbors: Iterable[str]) -> str:
    """Describe an atom by its element and neighbors within its block."""
    return ".".join([symbol, *sorted(neighbors)])


def remember(atoms: ase.Atoms, cuts: Iterable[tuple[int, str, str]]) -> None:
    """Record the two ends of each cut bond, grouped by connection point."""
    points: list[list[str]] = [[] for _ in range(atoms.symbols.count("X"))]
    for point, own, other in cuts:
        points[point].append(f"{own}-{other}")
    if points:
        _store(atoms, [",".join(ends) for ends in points])


def _store(atoms: ase.Atoms, points: Sequence[str]) -> None:
    """Attach one record to each X, leaving real atoms unmarked."""
    indices = np.flatnonzero(atoms.numbers == 0)
    if len(indices) != len(points):
        raise ValueError(
            f"{len(indices)} points but {len(points)} sets of partners"
        )
    values = np.array(points)
    records = np.full(len(atoms), "", dtype=values.dtype)
    records[indices] = values
    atoms.new_array(PARTNERS, records)


def _counts(
    atoms: ase.Atoms,
    bonds: Iterable[Iterable[int]] | None,
    several: bool,
) -> list[int]:
    """Count the bonds used at each X, including older single-bond files."""
    counts = [0] * len(atoms)
    if bonds is not None:
        for i, j in bonds:
            if atoms.numbers[i] or atoms.numbers[j]:
                counts[i] += 1
                counts[j] += 1
    return [
        1 if bonds is None else counts[i] if several else min(counts[i], 1)
        for i in np.flatnonzero(atoms.numbers == 0)
    ]


def read_partners(
    atoms: ase.Atoms,
    comment: str,
    bonds: Iterable[Iterable[int]] | None,
    several: bool,
) -> None:
    """Read the optional record. An empty point carries no information."""
    entries = [
        word for word in comment.split() if word.startswith(PARTNERS + "=")
    ]
    if not entries:
        return
    error = (
        f"Invalid bond partners. Remove {PARTNERS}= or give one pair per "
        "bond and one group per X."
    )
    points = entries[0].split("=", 1)[1].split("/")
    counts = _counts(atoms, bonds, several)
    if len(entries) != 1 or len(points) != len(counts):
        raise ValueError(error)
    copies = set()
    for point, count in zip(points, counts, strict=True):
        if not point:
            continue
        pairs = point.split(",")
        if len(pairs) != count:
            raise ValueError(error)
        for pair in pairs:
            own, _, partner = pair.partition("-")
            if "~" in partner:
                copies.add(partner.count("~"))
            if "~" in own or any(
                not atomic_numbers.get(s)
                for s in (own + "." + partner.replace("~", ".")).split(".")
            ):
                raise ValueError(error)
    if len(copies) > 1:
        raise ValueError(error)
    _store(atoms, points)


def with_partners(
    atoms: ase.Atoms,
    comment: str,
    bonds: Iterable[Iterable[int]],
    several: bool,
) -> str:
    """Omit records that no longer describe the number of bonds written."""
    if PARTNERS not in atoms.arrays:
        return comment
    saved = atoms.arrays[PARTNERS][atoms.numbers == 0]
    counts = _counts(atoms, bonds, several)
    points = [
        p if len(p.split(",")) == n else ""
        for p, n in zip(saved, counts, strict=True)
    ]
    if any(points):
        return f"{comment} {PARTNERS}={'/'.join(points)}"
    return comment
