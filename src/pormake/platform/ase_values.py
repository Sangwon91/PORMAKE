"""What ASE keeps, with a type.

ASE says of a cell and of symbols that they can be one of several things, because its
setters accept them all. What its attributes return is always the same.
"""

import ase
import numpy as np
from numpy.typing import NDArray


def cell_of(atoms: ase.Atoms) -> NDArray[np.float64]:
    """Return the lattice vectors, one in each row.

    Parameters
    ----------
    atoms : ase.Atoms
        They keep their cell. The array is the one that they hold.

    Returns
    -------
    numpy.ndarray of shape (3, 3)
        Zeros for vectors that the atoms do not have.
    """
    return np.asarray(atoms.cell)


def symbols_of(atoms: ase.Atoms) -> list[str]:
    """Return the chemical symbol of every atom.

    Parameters
    ----------
    atoms : ase.Atoms
        In their order.

    Returns
    -------
    list of str
        ``X`` for connection points.
    """
    return [str(symbol) for symbol in atoms.get_chemical_symbols()]
