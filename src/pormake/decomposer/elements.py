"""What the decomposer knows about elements."""

from collections import Counter
from collections.abc import Iterable

import numpy as np
from ase.data import chemical_symbols

from ..blocks.metals import METALS as METALS
from ..blocks.metals import is_metal as is_metal

HYDROGEN = 1
BORON = 5
CARBON = 6
OXYGEN = 8
PHOSPHORUS = 15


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
