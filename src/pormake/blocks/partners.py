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


def read_partners(atoms: ase.Atoms, comment: str) -> None:
    """Read and check the optional entry in the second line of a block."""
    for word in comment.split():
        if word.startswith(PARTNERS + "="):
            points = word.split("=", 1)[1].split("/")
            for point in points:
                for pair in point.split(","):
                    ends = pair.split("-")
                    if len(ends) != 2 or any(
                        not atomic_numbers.get(s)
                        for end in ends
                        for s in end.split(".")
                    ):
                        raise ValueError(f"Invalid pair of partners: {pair}")
            _store(atoms, points)


def with_partners(atoms: ase.Atoms, comment: str) -> str:
    """Add the partners in file order if the block came from a crystal."""
    if PARTNERS in atoms.arrays:
        points = atoms.arrays[PARTNERS][atoms.numbers == 0]
        if len(points):
            return f"{comment} {PARTNERS}={'/'.join(points)}"
    return comment
