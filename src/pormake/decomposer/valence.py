"""Charges and missing hydrogen atoms, as far as valences tell them.

The charge of a molecule or a ligand follows from its bonds: every atom has a number
of bonds that it usually forms, double bonds are placed such that as few atoms as
possible lack one, and whatever then lacks a bond is a negative charge. Metal atoms
do not count, so an oxygen atom between metal atoms is an oxide.

Some ligands can be written in two ways, as an aromatic anion or as a neutral
quinone. Rings of six carbon atoms are taken as aromatic, unless short bonds to oxygen
speak against it, and the other way is remembered as the highest charge.

Files often lack hydrogen atoms. A carbon atom shows it by its shape, and only
these are counted. Nitrogen and oxygen atoms do not: water, hydroxide and oxide on a
metal atom look the same without hydrogen. A nitrogen or oxygen atom that lacks a
bond although no metal atom is next to it raises the highest charge, too.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, milp

from .elements import CARBON, HYDROGEN, is_metal
from .elements import OXYGEN as OXYGEN

NITROGEN = 7

# Usual number of bonds of an atom.
_ELEMENTS_BY_VALENCE = {
    1: (1, 9, 17, 35, 53),
    2: (8, 16, 34, 52),
    3: (5, 7, 15, 33),
    4: (6, 14),
}
_VALENCES = {
    number: valence
    for valence, numbers in _ELEMENTS_BY_VALENCE.items()
    for number in numbers
}
# These can form more, mostly to oxygen.
_CHALCOGENS, _PNICTOGENS, _HALOGENS = {16, 34, 52}, {15, 33}, {17, 35, 53}
# These take up an extra bond as an anion (BF4, SiF6, PF6), nitrogen and oxygen
# as a cation (ammonium).
_ANIONIC = {5, 14, 15, 33}

# Largest molecule whose double bonds are placed, and the most branches of this search.
_MAX_ATOMS = 600
_MAX_BRANCHES = 1000

# The bonds of a carbon atom, by which its hydrogen atoms are counted: lengths
# in angstrom, angles in degrees, and how far it lies above its three neighbors.
_TRIPLE_BOND = 1.26
_DOUBLE_BOND = 1.42
_LINEAR = 160.0
_TRIGONAL = 117.0
_PYRAMID = 0.25

# What double bonds are worth when they are placed: carbon atoms come first, then
# ketones, aromatic rings, the number of bonds, and atoms that no metal atom needs.
_PER_BOND, _PER_CARBON, _PER_KETONE, _PER_RING = 1.0, 10.0, 3.0, 2.5
_PER_UNBOUND = 0.1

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
    highest : int
        The highest charge that these atoms can have. It is above ``value``
        if there is another way to write the double bonds, or if hydrogen atoms
        may be missing on nitrogen or oxygen.
    n_open_nitrogen : int
        Amines that lack a bond although no metal atom is next to them.
    """

    value: int
    n_open_carbon: int
    highest: int
    n_open_nitrogen: int = 0


def formal_charge(
    numbers: Iterable[int | np.integer],
    bonds: Iterable[tuple[int, int]],
    lengths: Iterable[float] | None = None,
    bound: Collection[int] | None = None,
) -> Charge | None:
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
    bound : collection of int, optional
        Atoms that are bonded to metal atoms. Without it nothing is said about
        hydrogen atoms that may be missing on the others.

    Returns
    -------
    Charge or None
        ``None`` if the valences of the atoms do not tell.
    """
    numbers = [int(n) for n in numbers]
    bonds = [(i, j) for i, j in bonds]
    if len(numbers) > _MAX_ATOMS:
        return None
    if sorted(numbers) == [CARBON, OXYGEN] and bonds:
        return Charge(0, 0, 0)  # Carbon monoxide has a triple bond.
    near: list[list[int]] = [[] for _ in numbers]
    for i, j in bonds:
        near[i].append(j)
        near[j].append(i)

    charge = 0
    lacking: list[int] = []
    for i, number in enumerate(numbers):
        if number not in _VALENCES:
            return None
        n = len(near[i])
        ends = {numbers[j] for j in near[i] if len(near[j]) == 1}
        if number in (5, 6) and n > 4:
            return None  # Boranes and carbocations have no such formula.
        missing = _valence(number, n, ends) - n
        if missing < 0:
            charge += missing if number in _ANIONIC else -missing
        lacking.append(max(missing, 0))

    single = _single_bonds_to_oxygen(numbers, bonds, near, lengths)
    rings = _rings_of_carbon(numbers, near, lacking)
    held = bound or ()
    place = partial(_place_double_bonds, numbers, bonds, lacking, single, held)
    left = place(rings)
    if left is None:
        return None
    value = highest = charge - sum(left)
    if rings and sum(left) > 1 and (other := place([])) is not None:
        highest = max(value, charge - sum(other))
    n_open_nitrogen = 0
    for i in np.flatnonzero(left).tolist() if bound is not None else ():
        on_carbon = any(
            numbers[j] == CARBON and len(near[j]) > 2 for j in near[i]
        )
        if i in held or numbers[i] == CARBON or not on_carbon:
            continue
        # An amine can take up one more as a cation.
        highest += left[i] + (numbers[i] == NITROGEN)
        n_open_nitrogen += numbers[i] == NITROGEN
    n_open_carbon = sum(
        1 for n, k in zip(numbers, left, strict=True) if n == CARBON and k
    )
    return Charge(value, n_open_carbon, highest, n_open_nitrogen)


def _valence(number: int, n: int, ends: set[int]) -> int:
    """Return how many bonds an atom forms, double bonds counted twice.

    Parameters
    ----------
    number : int
        Its atomic number.
    n : int
        Number of its neighbors.
    ends : set of int
        Atomic numbers of those neighbors that have no other one.
    """
    if number in _CHALCOGENS:
        return {0: 2, 1: 2, 2: 2, 3: 4}.get(n, 6)
    if number in _PNICTOGENS:
        return 3 if n < 4 else 5
    if number in _HALOGENS and n > 1:
        return 2 * n - 1  # The central atom of an oxoanion.
    if number == NITROGEN and (
        (n == 3 and OXYGEN in ends) or (n == 2 and NITROGEN in ends)
    ):
        return 5  # Nitro groups, nitrate, azide.
    return _VALENCES[number]


def _single_bonds_to_oxygen(
    numbers: Sequence[int],
    bonds: Sequence[tuple[int, int]],
    near: Sequence[Sequence[int]],
    lengths: Iterable[float] | None,
) -> set[int]:
    """Return the bonds from carbon to oxygen that are too long to be double."""
    single = set()
    for k, length in enumerate(() if lengths is None else lengths):
        i, j = sorted(bonds[k], key=lambda i: numbers[i])
        if (numbers[i], numbers[j]) == (CARBON, OXYGEN) and (
            length > _DOUBLE_BOND_TO_OXYGEN
            and [numbers[m] for m in near[i]].count(OXYGEN) == 1
        ):
            single.add(k)
    return single


def _rings_of_carbon(
    numbers: Sequence[int],
    near: Sequence[Sequence[int]],
    lacking: Sequence[int],
) -> list[tuple[int, ...]]:
    """Return the rings of six carbon atoms that all lack a bond."""
    open_carbon = {
        i for i, n in enumerate(numbers) if n == CARBON and lacking[i]
    }
    return sorted({tuple(sorted(p)) for p in _six_rings(near, open_carbon)})


def _six_rings(
    near: Sequence[Sequence[int]], eligible: set[int]
) -> Iterable[tuple[int, ...]]:
    """Go around each ring once, starting at its lowest numbered atom."""
    paths: list[tuple[int, ...]] = [(i,) for i in eligible]
    while paths:
        path = paths.pop()
        if len(path) == 6:
            if path[1] < path[-1] and path[0] in near[path[-1]]:
                yield path
            continue
        paths.extend(
            (*path, j)
            for j in near[path[-1]]
            if j in eligible and j > path[0] and j not in path
        )


def _place_double_bonds(
    numbers: Sequence[int],
    bonds: Sequence[tuple[int, int]],
    lacking: list[int],
    single: Collection[int],
    bound: Collection[int],
    rings: Sequence[tuple[int, ...]],
) -> list[int] | None:
    """Return how many bonds every atom lacks after placing double bonds.

    Carbon atoms come first, and then as many are placed as possible. Bonds
    in ``single`` become double only if a carbon atom has no other choice. The
    ``rings`` have three double bonds each if that costs a single bond only.
    """
    pairs = [
        k for k, (i, j) in enumerate(bonds) if lacking[i] > 0 and lacking[j] > 0
    ]
    if not pairs:
        return lacking
    # One unknown per bond, and one per ring that says whether it is aromatic.
    n = len(pairs)
    matrix = np.zeros((len(numbers) + len(rings), n + len(rings)))
    gain = np.full(n + len(rings), _PER_RING)
    for column, k in enumerate(pairs):
        ends = {numbers[i] for i in bonds[k]}
        gain[column] = _PER_BOND - 4 * (k in single)
        if ends == {CARBON, OXYGEN} and k not in single:
            gain[column] += _PER_KETONE
        for i in bonds[k]:
            matrix[i, column] = 1
            gain[column] += _PER_CARBON * (numbers[i] == CARBON)
            gain[column] += _PER_UNBOUND * (i not in bound)
    for row, ring in enumerate(rings):
        matrix[len(numbers) + row, n + row] = 3
        for column, k in enumerate(pairs):
            if set(bonds[k]) <= set(ring):
                matrix[len(numbers) + row, column] = -1
    limits = np.array(lacking, dtype=float)
    result = milp(
        -gain,
        constraints=LinearConstraint(
            matrix, -np.inf, np.append(limits, np.zeros(len(rings)))
        ),
        integrality=np.ones(len(gain), dtype=int),
        bounds=Bounds(0, np.append(np.full(n, 2), np.ones(len(rings)))),
        options={"node_limit": _MAX_BRANCHES},
    )
    if result.x is None or not result.success:
        return None
    rest = limits - matrix[: len(numbers), :n] @ np.rint(result.x[:n])
    left: list[int] = np.rint(rest).astype(int).tolist()
    return left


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
    directions: NDArray[np.float64] | None


def _phenyl_carbons(
    numbers: NDArray[np.integer],
    near: list[list[int]],
    vectors: list[list[NDArray[np.float64]]],
) -> set[int]:
    """Find short, flat carbon rings even if one corner looks tetrahedral."""
    eligible = {
        i
        for i in np.flatnonzero(numbers == CARBON).tolist()
        if 2 <= len(near[i]) <= 3 and len(set(near[i])) == len(near[i])
    }
    found = set()
    for ring in _six_rings(near, eligible):
        if all(len(near[i]) == 3 for i in ring):
            continue
        steps = np.array(
            [
                vectors[i][near[i].index(j)]
                for i, j in zip(ring, ring[1:] + ring[:1], strict=True)
            ]
        )
        # A periodic chain can lead to another copy of the starting atom.
        if not np.allclose(steps.sum(axis=0), 0):
            continue
        if np.linalg.norm(steps, axis=1).mean() >= _DOUBLE_BOND:
            continue
        points = steps.cumsum(axis=0)
        spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
        if spread[-1] < _PYRAMID:
            found.update(ring)
    return found


def find_missing_hydrogen(
    numbers: NDArray[np.integer],
    bonds: NDArray[np.int64],
    bond_vectors: NDArray[np.float64],
) -> list[MissingHydrogen]:
    """Find the carbon atoms whose shape asks for more hydrogen atoms.

    Parameters
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers.
    bonds : numpy.ndarray of int, shape (m, 2)
        The two atoms of each bond.
    bond_vectors : numpy.ndarray of shape (m, 3)
        From the first atom of each bond to the second one.

    Returns
    -------
    list of MissingHydrogen
        In the order of the atoms.
    """
    vectors: list[list[NDArray[np.float64]]] = [[] for _ in numbers]
    near: list[list[int]] = [[] for _ in numbers]
    for (i, j), vector in zip(bonds.tolist(), bond_vectors, strict=True):
        vectors[i].append(vector)
        vectors[j].append(-vector)
        near[i].append(j)
        near[j].append(i)
    phenyl = _phenyl_carbons(numbers, near, vectors)
    missing = []
    for atom in np.flatnonzero(numbers == CARBON).tolist():
        others = [int(numbers[j]) for j in near[atom]]
        # The bonds of carbonyl, cyanide and carbide on metal atoms are special.
        if not others or any(is_metal(n) for n in others):
            continue
        found = _hydrogen_of_carbon(
            np.array(vectors[atom]), others, atom in phenyl
        )
        if found is not None:
            missing.append(MissingHydrogen(atom, *found))
    return missing


def _hydrogen_of_carbon(
    vectors: NDArray[np.float64], others: list[int], phenyl: bool
) -> tuple[int, NDArray[np.float64] | None] | None:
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
        if phenyl or angle > _TRIGONAL or heavy.min(initial=9.0) < _DOUBLE_BOND:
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


def _pair_across(
    units: NDArray[np.float64], middle: NDArray[np.float64]
) -> NDArray[np.float64]:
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
