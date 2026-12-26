"""Look up the symmetry operations of a space group by its symbol.

``space_groups.txt`` lists them for every symbol and setting that
``pymatgen`` knows, in its order. A generator would be shorter, but the order
decides the numbers of the slots, and a list shows it. The file is checked
against ``spglib``, which knows all settings but does not exist for web browsers.

``space_group_settings.txt`` lists what else the settings are called, because files of
other programs use many names.
"""

import functools
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

_TABLE = Path(__file__).with_name("space_groups.txt")
_SETTINGS = Path(__file__).with_name("space_group_settings.txt")

# One term of a coordinate such as "-x+1/2".
_TERM = re.compile(r"([+-]?)(?:([xyz])|(\d+)(?:/(\d+))?)")


class Setting(NamedTuple):
    """A space group with a choice of axes and origin.

    Attributes
    ----------
    number : int
        Number of the group in the International Tables.
    hall_symbol : str
        Such as ``"-F 4vw 2vw 3"``. No two settings have the same.
    symbol : str
        The symbol that :func:`symmetry_operations` takes, such as ``"Fd-3m:2"``.
    names : tuple of str
        Hermann-Mauguin symbols without blanks, underscores and the mark of the
        setting, such as ``"Fd-3m"``. Several settings can share one.
    """

    number: int
    hall_symbol: str
    symbol: str
    names: tuple[str, ...]

    @property
    def mark(self) -> str:
        """str: The origin or the kind of axes, such as ``"2"`` or ``"H"``."""
        return self.symbol.partition(":")[2]

    @property
    def is_usual(self) -> bool:
        """bool: Whether the axes and the origin are in the International Tables."""
        # The Hall symbols of the others have the new axes, as in "(x+1/4,y,z)".
        return "," not in self.hall_symbol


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
    if name.endswith(("H", "R")) and not name.endswith((":H", ":R")):
        name = f"{name[:-1]}:{name[-1]}"
    operations = _table().get(name.replace(" ", ""))
    if operations is None:
        raise ValueError(f"unknown space group {symbol!r}")
    matrices = np.array([_affine_matrix(op) for op in operations.split(" ")])
    return matrices[:, :3, :3], matrices[:, :3, 3]


@functools.cache
def space_group_settings() -> tuple[Setting, ...]:
    """Return all settings, the usual ones of every group in front.

    The usual ones are those in the International Tables. The others have only one name.

    Returns
    -------
    tuple of Setting
    """
    settings = []
    for number, hall_symbol, symbols in _rows(_SETTINGS):
        symbol, *names = symbols.split(" ")
        names = [symbol.partition(":")[0], *names]
        settings.append(Setting(int(number), hall_symbol, symbol, tuple(names)))
    return tuple(settings)


@functools.cache
def _table() -> dict[str, str]:
    """Read the operations of every symbol, still as text."""
    table = {}
    for symbols, operations in _rows(_TABLE):
        table.update(dict.fromkeys(symbols.split(" "), operations))
    return table


def _rows(path: Path) -> list[list[str]]:
    """Return the columns of every line that is no comment."""
    lines = path.read_text(encoding="ascii").splitlines()
    return [line.split("\t") for line in lines if not line.startswith("#")]


def _affine_matrix(operation: str) -> NDArray[np.float64]:
    """Turn an operation such as ``x+1/2,-y,z`` into a matrix."""
    matrix = np.eye(4)
    for i, coordinate in enumerate(operation.split(",")):
        matrix[i] = 0.0
        for sign, axis, numerator, denominator in _TERM.findall(coordinate):
            factor = float(f"{sign}1")
            if axis:
                matrix[i, "xyz".index(axis)] = factor
            else:
                matrix[i, 3] = factor * int(numerator) / int(denominator or 1)
    return matrix
