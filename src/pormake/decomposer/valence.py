"""Charges and missing hydrogen atoms, as far as valences tell them.

The charge of a molecule or a ligand follows from its bonds: every atom has a number
of bonds that it usually forms, double bonds are placed such that as few atoms as
possible lack one, and whatever then lacks a bond is a negative charge. Metal atoms
do not count, so an oxygen atom between metal atoms is an oxide.

Files often lack hydrogen atoms. A carbon atom shows it by its shape, and only
these are counted. Nitrogen and oxygen atoms do not: water, hydroxide and oxide on a
metal atom look the same without hydrogen.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .elements import CARBON, HYDROGEN, is_metal

NITROGEN, OXYGEN = 7, 8

# Usual number of bonds of an atom.
_VALENCES = {1: 1, 5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 14: 4, 15: 3, 16: 2, 17: 1}
_VALENCES |= {33: 3, 34: 2, 35: 1, 52: 2, 53: 1}
# These can form more, mostly to oxygen.
_CHALCOGENS, _PNICTOGENS, _HALOGENS = {16, 34, 52}, {15, 33}, {17, 35, 53}
# These take up an extra bond as an anion (BF4, SiF6, PF6), nitrogen and oxygen
# as a cation (ammonium).
_ANIONIC = {5, 14, 15, 33}

# Largest molecule whose double bonds are placed, and the time for it (s).
_MAX_ATOMS = 600
_MAX_SECONDS = 2.0

# The bonds of a carbon atom, by which its hydrogen atoms are counted: lengths
# in angstrom, angles in degrees, and how far it lies above its three neighbors.
_TRIPLE_BOND = 1.26
_DOUBLE_BOND = 1.42
_LINEAR = 160.0
_TRIGONAL = 117.0
_PYRAMID = 0.25

# Coordinated ketones and amides stay below this length, phenolates above it.
_DOUBLE_BOND_TO_OXYGEN = 1.29

CH_BOND = 1.09


@dataclass(frozen=True)
class Charge:
    """The charge of a molecule or ligand.

    Attributes
    ----------
    value : int
        In units of the elementary charge.
    n_open_carbon : int
        Carbon atoms that lack a bond. The charge is right for an anion like
        cyanide, but usually hydrogen atoms are missing.
    """

    value: int
    n_open_carbon: int


def formal_charge(numbers, bonds, lengths=None):
    """Return the charge of a molecule or of a ligand without its metal atoms.

    Parameters
    ----------
    numbers : sequence of int
        Atomic numbers. There must be no metal atom among them.
    bonds : iterable of (int, int)
        All bonds between them.
    lengths : sequence of float, optional
        Their lengths (angstrom). They tell a phenolate from a quinone, which
        would otherwise be taken for the latter.

    Returns
    -------
    Charge or None
        ``None`` if the valences of the atoms do not tell.
    """
    numbers = [int(n) for n in numbers]
    bonds = [tuple(bond) for bond in bonds]
    if len(numbers) > _MAX_ATOMS:
        return None
    if sorted(numbers) == [CARBON, OXYGEN] and bonds:
        return Charge(0, 0)  # Carbon monoxide has a triple bond.
    near = [[] for _ in numbers]
    for i, j in bonds:
        near[i].append(j)
        near[j].append(i)

    charge, lacking = 0, []
    for i, number in enumerate(numbers):
        if number not in _VALENCES:
            return None
        n = len(near[i])
        valence = _VALENCES[number]
        if number in _CHALCOGENS:
            valence = {0: 2, 1: 2, 2: 2, 3: 4}.get(n, 6)
        elif number in _PNICTOGENS:
            valence = 3 if n < 4 else 5
        elif number in _HALOGENS and n > 1:
            valence = 2 * n - 1  # The central atom of an oxoanion.
        elif number == NITROGEN:
            ends = {numbers[j] for j in near[i] if len(near[j]) == 1}
            if (n == 3 and OXYGEN in ends) or (n == 2 and NITROGEN in ends):
                valence = 5  # Nitro groups, nitrate, azide.
        if number in (5, 6) and n > 4:
            return None  # Boranes and carbocations have no such formula.
        missing = valence - n
        if missing < 0:
            charge += missing if number in _ANIONIC else -missing
        lacking.append(max(missing, 0))

    single = set()
    for k, length in enumerate(() if lengths is None else lengths):
        i, j = sorted(bonds[k], key=lambda i: numbers[i])
        if (numbers[i], numbers[j]) == (CARBON, OXYGEN) and (
            length > _DOUBLE_BOND_TO_OXYGEN
            and [numbers[m] for m in near[i]].count(OXYGEN) == 1
        ):
            single.add(k)
    left = _place_double_bonds(numbers, bonds, lacking, single)
    if left is None:
        return None
    open_carbon = sum(
        1 for n, k in zip(numbers, left, strict=True) if n == CARBON and k
    )
    return Charge(charge - sum(left), open_carbon)


def _place_double_bonds(numbers, bonds, lacking, single):
    """Return how many bonds every atom lacks after placing double bonds.

    Carbon atoms come first, and then as many are placed as possible. Bonds
    in ``single`` become double only if a carbon atom has no other choice.
    """
    pairs = [
        k for k, (i, j) in enumerate(bonds) if lacking[i] > 0 and lacking[j] > 0
    ]
    if not pairs:
        return lacking
    matrix = np.zeros((len(numbers), len(pairs)))
    gain = np.ones(len(pairs))
    for column, k in enumerate(pairs):
        gain[column] -= 4 * (k in single)
        for i in bonds[k]:
            matrix[i, column] += 1
            gain[column] += 10 * (numbers[i] == CARBON)
    limits = np.array(lacking, dtype=float)
    result = milp(
        -gain,
        constraints=LinearConstraint(matrix, -np.inf, limits),
        integrality=np.ones(len(pairs)),
        bounds=Bounds(0, 2),
        options={"time_limit": _MAX_SECONDS},
    )
    if result.x is None or not result.success:
        return None
    left = limits - matrix @ np.rint(result.x)
    return np.rint(left).astype(int).tolist()


@dataclass(frozen=True, eq=False)
class MissingHydrogen:
    """Hydrogen atoms that a carbon atom should have and the file does not.

    Attributes
    ----------
    atom : int
        The carbon atom.
    count : int
        How many are missing.
    directions : numpy.ndarray of shape (count, 3) or None
        Unit vectors to them. ``None`` if the shape does not define them, as
        for a methyl group.
    """

    atom: int
    count: int
    directions: np.ndarray | None


def find_missing_hydrogen(crystal):
    """Find the carbon atoms whose shape asks for more hydrogen atoms.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.

    Returns
    -------
    list of MissingHydrogen
        In the order of the atoms.
    """
    numbers = crystal.atoms.numbers
    vectors = [[] for _ in numbers]
    near = [[] for _ in numbers]
    for (i, j), vector in zip(
        crystal.bonds.tolist(), crystal.bond_vectors, strict=True
    ):
        vectors[i].append(vector)
        vectors[j].append(-vector)
        near[i].append(j)
        near[j].append(i)
    missing = []
    for atom in np.flatnonzero(numbers == CARBON).tolist():
        others = [int(numbers[j]) for j in near[atom]]
        # The bonds of carbonyl, cyanide and carbide on metal atoms are special.
        if not others or any(is_metal(n) for n in others):
            continue
        found = _hydrogen_of_carbon(np.array(vectors[atom]), others)
        if found is not None:
            missing.append(MissingHydrogen(atom, *found))
    return missing


def _hydrogen_of_carbon(vectors, others):
    """Return number and directions of the hydrogen atoms carbon lacks."""
    lengths = np.linalg.norm(vectors, axis=1)
    units = vectors / lengths[:, np.newaxis]
    heavy = lengths[np.array(others) != HYDROGEN]
    if len(others) == 1:
        if others == [HYDROGEN]:
            return None
        if lengths[0] > _DOUBLE_BOND or (
            others[0] in (NITROGEN, OXYGEN) and lengths[0] > 1.35
        ):
            return 3, None
        if others[0] != CARBON:
            return None
        return (1, -units) if lengths[0] < _TRIPLE_BOND else (2, None)
    if len(others) == 2:
        angle = np.degrees(np.arccos(np.clip(units[0] @ units[1], -1, 1)))
        if angle > _LINEAR:
            return None
        middle = -(units[0] + units[1])
        middle /= np.linalg.norm(middle)
        if angle > _TRIGONAL or heavy.min(initial=9.0) < _DOUBLE_BOND:
            return 1, middle[np.newaxis]
        return 2, _pair_across(units, middle)
    if len(others) == 3:
        normal = np.cross(vectors[1] - vectors[0], vectors[2] - vectors[0])
        height = vectors[0] @ normal / np.linalg.norm(normal)
        if abs(height) < _PYRAMID:
            return None
        direction = -units.sum(axis=0)
        return 1, (direction / np.linalg.norm(direction))[np.newaxis]
    return None


def _pair_across(units, middle):
    """Return the directions of the two hydrogen atoms of a CH2 group."""
    across = np.cross(units[0], units[1])
    across /= np.linalg.norm(across)
    half = np.radians(109.47 / 2)
    return np.array(
        [
            np.cos(half) * middle + sign * np.sin(half) * across
            for sign in (1, -1)
        ]
    )
