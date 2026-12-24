"""What the decomposer knows about elements."""

from ase.data import atomic_numbers

from ..utils import METAL_LIKE

# These form covalent bonds in the linkers of a framework, like the boron of a
# boronic ester and the silicon of a silane, and are treated like carbon.
_COVALENT = {"B", "Si", "As"}

HYDROGEN = 1
CARBON = 6

METALS = frozenset(
    atomic_numbers[symbol] for symbol in METAL_LIKE if symbol not in _COVALENT
)


def is_metal(number):
    """Return whether an atomic number belongs to a metal atom."""
    return int(number) in METALS
