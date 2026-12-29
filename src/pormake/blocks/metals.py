"""The elements that count as metals when blocks are told apart."""

import numpy as np
from ase.data import atomic_numbers

# Bonds between metal atoms are shorter: the wide limit would join the metal
# atoms of an oxide cluster across the oxygen atoms between them.
METAL_BOND_SCALE = 1.1
MAX_METAL_BOND = 3.4

# Metal species.
METAL_LIKE = [
    "Li",
    "Be",
    "B",
    "Na",
    "Mg",
    "Al",
    "Si",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
]

# These form covalent bonds in the linkers of a framework, like the boron of a
# boronic ester and the silicon of a silane, and are treated like carbon.
_COVALENT = {"B", "Si", "As"}

METALS = frozenset(
    atomic_numbers[symbol] for symbol in METAL_LIKE if symbol not in _COVALENT
)


def is_metal(number: int | np.integer) -> bool:
    """Return whether an atomic number belongs to a metal atom."""
    return int(number) in METALS


# More elements that form ordinary covalent bonds with carbon and hydrogen, as in
# tetraphenyltin. Whether they do so in a crystal, their neighbors tell.
_WITHOUT_DONORS = {*_COVALENT, "Ge", "Sb", "Te", "Sn", "Pb", "Bi", "Po", "Hg"}


def is_element(symbol: str) -> bool:
    """Return whether a symbol is that of an element, which ``X`` is not.

    ASE knows ``X`` as well, with the atomic number 0.
    """
    return atomic_numbers.get(symbol, 0) > 0


def needs_donor(symbol: str) -> bool:
    """Return whether an element is one whose ions bind donor atoms, such as Zn.

    Carbon and hydrogen on such an atom are most likely a mistake.
    """
    return symbol in METAL_LIKE and symbol not in _WITHOUT_DONORS
