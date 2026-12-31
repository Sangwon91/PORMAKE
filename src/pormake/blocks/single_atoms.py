"""Single atoms as nodes or linkers, of any element and in the usual coordinations.

A name says what to make: ``N_octahedral_Fe`` is an iron atom with six
connection points at the corners of an octahedron.
:meth:`Database.get_building_block <pormake.database.Database.get_building_block>`
makes it on demand unless there is a file of that name, so no list of elements
limits the choice.

A connection point is where the bond to a linker leaves the atom. Its distance is
measured: :data:`~pormake.blocks.metal_bonds.BONDS` has the lengths of bonds in crystals,
and the covalent radius [1]_ of the nitrogen or oxygen atom on the other side is taken
off. So a zinc atom has 1.29 angstrom in a tetrahedron and 1.44 in an octahedron. Its
covalent radius is 1.22 in both, and that of a zirconium atom is even 0.2 too long. An element
without measured bonds has its covalent radius. Give ``arm`` if the length is known.

References
----------
.. [1] B. Cordero et al., Covalent radii revisited, Dalton Trans. 2832 (2008).
"""

import math
import re
from collections.abc import Sequence

import ase
import numpy as np
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from numpy.typing import ArrayLike

from .building_block import BuildingBlock
from .metal_bonds import BONDS
from .metals import is_element

NAME = re.compile(r"N_([a-z_]+)_([A-Z][a-z]?)")

#: The elements with a covalent radius. ASE gives the others a stand-in, which
#: happens to be the radius of Pa.
ELEMENTS = chemical_symbols[1:97]


def _ring(
    n: int, height: float = 0.0, start: float = 0.0
) -> list[tuple[float, float, float]]:
    """Return directions around the third axis, all at one height."""
    angles = np.radians(start) + 2 * np.pi * np.arange(n) / n
    radius = np.sqrt(1 - height**2)
    return [(radius * np.cos(a), radius * np.sin(a), height) for a in angles]


_BISCHELATE = "bischelate"
# Low-spin Ni-N measures 1.84 A (10.1021/acscatal.7b02647).
_CHELATE_ARMS = {"Ni": 1.84 - 0.71}

_POLES = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
# All edges of the prism are equally long.
_PRISM = np.sqrt(3 / 7)
# The same for the antiprism.
_ANTIPRISM = 1 / np.sqrt(1 + 2 * np.sqrt(2))

GEOMETRIES: dict[str, Sequence[ArrayLike]] = {
    "linear": _POLES,
    _BISCHELATE: _POLES,
    "trigonal": _ring(3),
    "tetrahedral": [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)],
    "square": _ring(4),
    "square_pyramidal": _ring(4) + _POLES[:1],
    "trigonal_bipyramidal": _ring(3) + _POLES,
    "octahedral": _ring(4) + _POLES,
    "trigonal_prismatic": _ring(3, _PRISM) + _ring(3, -_PRISM),
    "pentagonal_bipyramidal": _ring(5) + _POLES,
    "cubic": [(x, y, z) for x in (1, -1) for y in (1, -1) for z in (1, -1)],
    "square_antiprismatic": (
        _ring(4, _ANTIPRISM) + _ring(4, -_ANTIPRISM, start=45)
    ),
    "tricapped_trigonal_prismatic": (
        _ring(3, _PRISM) + _ring(3, -_PRISM) + _ring(3, start=60)
    ),
    "cuboctahedral": [
        np.roll((x, y, 0), k)
        for k in range(3)
        for x in (1, -1)
        for y in (1, -1)
    ],
    "icosahedral": [
        np.roll((x, y * (1 + np.sqrt(5)) / 2, 0), k)
        for k in range(3)
        for x in (1, -1)
        for y in (1, -1)
    ],
}


def single_atom(
    symbol: str, geometry: str, arm: float | None = None
) -> BuildingBlock:
    """Return a node that consists of one atom.

    Parameters
    ----------
    symbol : str
        The element.
    geometry : str
        Where the connection points are: ``"linear"``, ``"trigonal"``,
        ``"tetrahedral"``, ``"square"``, ``"square_pyramidal"``,
        ``"trigonal_bipyramidal"``, ``"octahedral"``,
        ``"trigonal_prismatic"``, ``"pentagonal_bipyramidal"``, ``"cubic"``,
        ``"square_antiprismatic"``, ``"tricapped_trigonal_prismatic"``,
        ``"cuboctahedral"``, ``"icosahedral"`` or ``"bischelate"``.
        With ``"bischelate"`` the atom goes on an edge between two pairs of
        donors in a square plane, with one point for each pair.
    arm : float, optional
        Distance in angstrom of the connection points from the atom. By
        default it is that of :func:`usual_arm`.

    Returns
    -------
    BuildingBlock

    Raises
    ------
    ValueError
        If the geometry or the element is not known, if the element has no
        tabulated radius and ``arm`` is not given, or if ``arm`` is not
        positive and finite.
    """
    if geometry not in GEOMETRIES:
        raise ValueError(
            f"unknown geometry {geometry!r}, choose one of: "
            + ", ".join(GEOMETRIES)
        )
    if not is_element(symbol):
        raise ValueError(f"unknown element: {symbol!r}")
    if arm is None:
        if symbol not in ELEMENTS:
            raise ValueError(f"the radius of {symbol} is not known; pass arm")
        arm = usual_arm(symbol, geometry)
    if not 0 < arm < math.inf:
        raise ValueError(f"arm must be a positive length: {arm}")

    points = np.array(GEOMETRIES[geometry], dtype=float)
    points *= arm / np.linalg.norm(points, axis=1, keepdims=True)
    n = len(points)
    pairs = geometry == _BISCHELATE
    bonds = [[0, i] for i in range(1, n + 1)]
    return BuildingBlock.from_atoms(
        ase.Atoms([symbol] + ["X"] * n, np.vstack([np.zeros(3), points])),
        f"N_{geometry}_{symbol}",
        bonds=np.array(bonds * 2 if pairs else bonds),
        joint_bonds=pairs,
    )


def usual_arm(symbol: str, geometry: str) -> float:
    """Return how far a connection point is from an atom in crystals.

    Parameters
    ----------
    symbol : str
        The element, one of :data:`ELEMENTS`.
    geometry : str
        One of :data:`GEOMETRIES`. If no bonds are known for it, those of the
        coordination with the closest number of neighbors count.

    Returns
    -------
    float
        Distance in angstrom. With the covalent radius of a nitrogen or oxygen
        atom it adds up to a bond. If both are known, it is the mean of what
        follows from them, which differs from either by 0.05 at most in 56 of 66 cases.
        For an element without measured bonds, it is its covalent radius.
        For a bischelate the distance is projected onto the bisector of
        two bonds in a square.
    """
    if geometry == _BISCHELATE:
        arm = _CHELATE_ARMS.get(symbol) or usual_arm(symbol, "square")
        return float(arm / np.sqrt(2))
    known = BONDS.get(symbol)
    if not known:
        return float(covalent_radii[atomic_numbers[symbol]])
    n = len(GEOMETRIES[geometry])
    closest = min(
        known,
        key=lambda name: (name != geometry, abs(len(GEOMETRIES[name]) - n)),
    )
    arms = [
        length - covalent_radii[atomic_numbers[donor]]
        for donor, length in zip("NO", known[closest], strict=True)
        if length is not None
    ]
    return float(np.mean(arms))


def explain(name: str) -> str:
    """Say what is wrong with a name that almost describes a single atom.

    Returns
    -------
    str
        A sentence, or an empty string if the name has another form.
    """
    found = NAME.fullmatch(name)
    if found is None or not is_element(found[2]):
        return ""
    if found[1] in GEOMETRIES:
        return (
            f"The radius of {found[2]} is not known, so use "
            f"pormake.single_atom({found[2]!r}, {found[1]!r}, arm=...)."
        )
    return (
        "A name of this form is a single atom in one of these coordinations: "
        + ", ".join(GEOMETRIES)
        + "."
    )


def from_name(name: str) -> BuildingBlock | None:
    """Return the node that a name describes, or None if it describes none."""
    found = NAME.fullmatch(name)
    if found is None or found[1] not in GEOMETRIES or found[2] not in ELEMENTS:
        return None
    return single_atom(found[2], found[1])
