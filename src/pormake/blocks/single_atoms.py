"""Single atoms as nodes, of any element and in the usual coordinations.

A name says what to make: ``N_octahedral_Fe`` is an iron atom with six
connection points at the corners of an octahedron.
:meth:`Database.get_building_block <pormake.database.Database.get_building_block>`
makes it on demand unless there is a file of that name, so no list of elements
limits the choice.

A connection point is at the covalent radius of the atom [1]_. With the radius
of the donor atom on the other side it adds up to a bond of about the right
length: 1.93 angstrom for Zn-N, where crystals have 1.99. For the largest atoms
it can be too long by a tenth. Give ``arm`` if the length is known.

References
----------
.. [1] B. Cordero et al., Covalent radii revisited, Dalton Trans. 2832 (2008).
"""

import re
from collections.abc import Sequence

import ase
import numpy as np
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from numpy.typing import ArrayLike

from .building_block import BuildingBlock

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


_POLES = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
# All edges of the prism are equally long.
_PRISM = np.sqrt(3 / 7)
# The same for the antiprism.
_ANTIPRISM = 1 / np.sqrt(1 + 2 * np.sqrt(2))

GEOMETRIES: dict[str, Sequence[ArrayLike]] = {
    "linear": _POLES,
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
        Where the connection points are: one of :data:`GEOMETRIES`.
    arm : float, optional
        Distance in angstrom of the connection points from the atom. By
        default it is the covalent radius.

    Returns
    -------
    BuildingBlock

    Raises
    ------
    ValueError
        If the geometry or the element is not known, if the element has no
        tabulated radius and ``arm`` is not given, or if ``arm`` is not
        positive.
    """
    if geometry not in GEOMETRIES:
        raise ValueError(
            f"unknown geometry {geometry!r}, choose one of: "
            + ", ".join(GEOMETRIES)
        )
    if symbol == "X" or symbol not in atomic_numbers:
        raise ValueError(f"unknown element: {symbol!r}")
    if arm is None:
        if symbol not in ELEMENTS:
            raise ValueError(f"the radius of {symbol} is not known, give arm")
        arm = covalent_radii[atomic_numbers[symbol]]
    if not arm > 0:
        raise ValueError(f"arm must be positive: {arm}")

    points = np.array(GEOMETRIES[geometry], dtype=float)
    points *= arm / np.linalg.norm(points, axis=1, keepdims=True)
    n = len(points)
    return BuildingBlock.from_atoms(
        ase.Atoms([symbol] + ["X"] * n, np.vstack([np.zeros(3), points])),
        f"N_{geometry}_{symbol}",
        bonds=[(0, i) for i in range(1, n + 1)],
    )


def explain(name: str) -> str:
    """Say what is wrong with a name that almost describes a single atom.

    Returns
    -------
    str
        A sentence, or an empty string if the name has another form.
    """
    found = NAME.fullmatch(name)
    if found is None or found[2] not in atomic_numbers or found[2] == "X":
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
