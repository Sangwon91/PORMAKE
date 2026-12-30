"""Look for bonds inside a block that point to a slip in its file.

A block with a wrong coordinate can still be placed. The atom then lies in the
wrong place of every structure, and nothing else would say so.
"""

import ase
import numpy as np
from ase.data import covalent_radii
from numpy.typing import ArrayLike, NDArray

from ..platform.input_checks import refuse_two_types
from ..platform.log import logger

# A bond inside a block may be this many times as long as the sum of the
# covalent radii. The longest of all bundled blocks is 1.32 times as long.
LONGEST_BOND = 1.5


def drop_repeated_bonds(
    name: str,
    atoms: ase.Atoms,
    bonds: NDArray[np.int64],
    types: list[str],
) -> tuple[NDArray[np.int64], list[str]]:
    """Return every bond of a finite block once.

    Some programs write a bond from both of its atoms. The structures would then
    have it twice. A connection point that stands for several bonds is listed
    once for each of them, and all of these stay.

    Parameters
    ----------
    name : str
        Name of the block, for the message.
    atoms : ase.Atoms
        Its atoms, with connection points.
    bonds : numpy.ndarray of int, shape (n, 2)
        Pairs of indices of atoms.
    types : list of str
        Type of each bond.

    Raises
    ------
    ValueError
        If the same bond has two types.
    """
    pairs = bonds.reshape(-1, 2)
    refuse_two_types(pairs, types, name)
    seen: set[tuple[int, int]] = set()
    kept = []
    for k, (i, j) in enumerate(np.sort(pairs).tolist()):
        if (i, j) not in seen or 0 in atoms.numbers[[i, j]]:
            kept.append(k)
        seen.add((i, j))
    return bonds[kept], [types[k] for k in kept]


def given_vectors(
    atoms: ase.Atoms, bonds: NDArray[np.int64], images: ArrayLike
) -> NDArray[np.float64]:
    """Use translations in the periodic directions after aligning a rod or sheet."""
    lattice = atoms.cell.array[atoms.pbc]
    shifts = np.asarray(images)
    if shifts.shape != (len(bonds), len(lattice)) or not np.issubdtype(
        shifts.dtype, np.integer
    ):
        raise ValueError(
            f"bond images need {len(lattice)} integer columns and "
            f"{len(bonds)} rows, one per bond"
        )
    i, j = bonds.T
    vectors: NDArray[np.float64] = (
        atoms.positions[j] - atoms.positions[i] + shifts @ lattice
    )
    return vectors


def warn_about_long_bonds(
    name: str,
    atoms: ase.Atoms,
    bonds: NDArray[np.int64],
    vectors: NDArray[np.float64],
) -> None:
    """Log a warning if atoms with a bond are far away from each other.

    Bonds to connection points do not count. How long the bond to the next
    block becomes is checked when the structure is built.

    Parameters
    ----------
    name : str
        Name of the block.
    atoms : ase.Atoms
        Its atoms, with connection points.
    bonds : numpy.ndarray of int, shape (n, 2)
        Pairs of indices of atoms.
    vectors : numpy.ndarray of shape (n, 3)
        From the first to the second atom of each bond.
    """
    numbers = atoms.numbers[bonds]
    lengths = np.linalg.norm(vectors, axis=1)
    typical = covalent_radii[numbers].sum(axis=1)
    long = np.flatnonzero(
        (lengths > LONGEST_BOND * typical) & (numbers != 0).all(axis=1)
    )
    if not long.size:
        return
    worst = long[np.argmax(lengths[long] / typical[long])]
    first, second = bonds[worst]
    logger.warning(
        "%s: %d bonds are much longer than usual. Atoms %d (%s) and %d (%s) "
        "are %.2f angstrom apart. Check their coordinates and the list of "
        "bonds.",
        name,
        long.size,
        first,
        atoms.symbols[first],
        second,
        atoms.symbols[second],
        lengths[worst],
    )


def warn_about_unbonded_atoms(
    name: str, atoms: ase.Atoms, bonds: NDArray[np.int64]
) -> None:
    """Log a warning if atoms other than connection points have no bond."""
    lonely = np.setdiff1d(np.flatnonzero(atoms.numbers), bonds)
    if lonely.size:
        logger.warning(
            "There are unbonded atoms: %s, %s.",
            name,
            [(int(i), atoms.symbols[i]) for i in lonely],
        )
