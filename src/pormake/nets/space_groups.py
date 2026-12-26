"""Look up the symmetry operations of a space group by its symbol.

``space_groups.txt`` lists them for every symbol and setting that
``pymatgen`` knows, in its order. A generator would be shorter, but the order
decides the numbers of the slots, and a list shows it. The file is checked
against ``spglib``, which knows all settings but does not exist for web browsers.
"""

import functools
import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_TABLE = Path(__file__).with_name("space_groups.txt")

# One term of a coordinate such as "-x+1/2".
_TERM = re.compile(r"([+-]?)(?:([xyz])|(\d+)(?:/(\d+))?)")


def symmetry_operations(
    symbol: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the operations ``x -> rotations @ x + translations`` of a group.

    Parameters
    ----------
    symbol : str
        Hermann-Mauguin symbol, short or full, e.g. ``"Fd-3m:2"`` or
        ``"P12_1/c1"``. ``:1`` and ``:2`` select the origin, ``:H`` and ``:R``
        the axes of a rhombohedral group; its bare symbol means ``:H``. Blanks
        do not matter.

    Returns
    -------
    rotations : numpy.ndarray of shape (n, 3, 3)
    translations : numpy.ndarray of shape (n, 3)

    Raises
    ------
    ValueError
        If there is no such group or setting.
    """
    name = symbol
    # "R-3mH" is accepted as well.
    if name.endswith(("H", "R")) and name[-2:-1] != ":":
        name = f"{name[:-1]}:{name[-1]}"
    operations = _table().get(name.replace(" ", ""))
    if operations is None:
        raise ValueError(f"unknown space group {symbol!r}")
    matrices = np.array([_affine_matrix(op) for op in operations.split(" ")])
    return matrices[:, :3, :3], matrices[:, :3, 3]


@functools.cache
def _table() -> dict[str, str]:
    """Read the operations of every symbol, still as text."""
    table = {}
    for line in _TABLE.read_text(encoding="ascii").splitlines():
        if line.startswith("#"):
            continue
        symbols, operations = line.split("\t")
        table.update(dict.fromkeys(symbols.split(" "), operations))
    return table


def _affine_matrix(operation: str) -> NDArray[np.float64]:
    """Turn an operation such as ``x+1/2,-y,z`` into a matrix."""
    matrix = np.eye(4)
    for i, coordinate in enumerate(operation.split(",")):
        matrix[i] = 0.0
        for sign, axis, numerator, denominator in _TERM.findall(coordinate):
            factor = -1.0 if sign == "-" else 1.0
            if axis:
                matrix[i, "xyz".index(axis)] = factor
            else:
                matrix[i, 3] = factor * int(numerator) / int(denominator or 1)
    return matrix
