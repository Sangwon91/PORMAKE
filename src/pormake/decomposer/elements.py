"""What the decomposer knows about elements."""

from collections import Counter
from collections.abc import Iterable

import numpy as np
from ase.data import atomic_numbers, chemical_symbols

from ..blocks.metals import METAL_LIKE

# These form covalent bonds in the linkers of a framework, like the boron of a
# boronic ester and the silicon of a silane, and are treated like carbon.
_COVALENT = {"B", "Si", "As"}

HYDROGEN = 1
BORON = 5
CARBON = 6

METALS = frozenset(
    atomic_numbers[symbol] for symbol in METAL_LIKE if symbol not in _COVALENT
)


def is_metal(number: int | np.integer) -> bool:
    """Return whether an atomic number belongs to a metal atom."""
    return int(number) in METALS


def formula(numbers: Iterable[int | np.integer]) -> str:
    """Return a chemical formula with carbon and hydrogen first.

    Parameters
    ----------
    numbers : iterable of int
        Atomic numbers. Connection points are left out.

    Returns
    -------
    str
        For example ``"C8H4O4"``.
    """
    counts = Counter(int(n) for n in numbers if n)
    order = sorted(
        counts,
        key=lambda n: (n != CARBON, n != HYDROGEN, chemical_symbols[n]),
    )
    return "".join(
        chemical_symbols[n] + (str(counts[n]) if counts[n] > 1 else "")
        for n in order
    )
