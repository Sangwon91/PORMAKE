"""Refuse atoms, bonds and objects that no function can work with.

Users make atoms and bonds of their own, or change those of a framework. A bond of
an atom that does not exist, or an atom without a position, would otherwise come to
light much later, as an error of NumPy or as a file that no program can read. The
same holds for the name of a block or net in place of the block or net.
"""

import reprlib
from collections.abc import Iterable

import ase
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .log import logger

# No atom is farther away than this (angstrom). Distances would lose the digits
# that matter, and the number is a mistake in any case.
FARTHEST = 1e6

# What CIF files have as the type of a bond: single, double, triple, quadruple,
# aromatic, polymeric, delocalized, and pi.
BOND_TYPES = frozenset("SDTQACEP")
SINGLE = "S"


def check_type(
    given: object, kinds: type | tuple[type, ...], wanted: str
) -> None:
    """Refuse an argument of another type.

    Parameters
    ----------
    given : object
        What the caller passed.
    kinds : type or tuple of type
        What it may be.
    wanted : str
        The same in words, and how to get it.

    Raises
    ------
    TypeError
        If it is none of these.
    """
    if not isinstance(given, kinds):
        raise TypeError(
            f"pass {wanted}, not {type(given).__name__} {reprlib.repr(given)}"
        )


def check_function(given: object, wanted: str) -> None:
    """Refuse what cannot be called, when it is given and not when it is used.

    Raises
    ------
    TypeError
        If it is no function, nor anything that can be called like one.
    """
    if not callable(given):
        raise TypeError(
            f"pass {wanted}, not {type(given).__name__} {reprlib.repr(given)}"
        )


def check_stream(given: object) -> None:
    """Refuse a place to print to that takes no text, such as the name of a file.

    Raises
    ------
    TypeError
        If it is neither ``None`` nor has a method ``write``.
    """
    if given is not None and not hasattr(given, "write"):
        raise TypeError(
            "pass an open file, such as sys.stdout, not "
            f"{type(given).__name__} {reprlib.repr(given)}"
        )


def check_atoms(given: object) -> None:
    """Refuse what is no ``ase.Atoms``, such as the name of a file.

    Raises
    ------
    TypeError
        If it is something else than ``ase.Atoms``.
    """
    check_type(given, ase.Atoms, 'ase.Atoms, such as ase.io.read("MOF.cif")')


def check_positions(positions: NDArray[np.float64], owner: str) -> None:
    """Refuse atoms without a position, or with one that is far too large.

    Parameters
    ----------
    positions : numpy.ndarray of shape (n, 3)
        Coordinates of the atoms.
    owner : str
        What they are the atoms of, for the message.

    Raises
    ------
    ValueError
        If there are no atoms, or a coordinate is infinite, not a number, or
        beyond ``FARTHEST``.
    """
    if not len(positions):
        raise ValueError(f"{owner} has no atoms")
    lost = np.flatnonzero(~np.isfinite(positions).all(axis=1))
    if lost.size:
        raise ValueError(
            f"{owner}: atom {lost[0]} has no position, its coordinates are "
            f"{positions[lost[0]].tolist()}"
        )
    far = np.flatnonzero((np.abs(positions) > FARTHEST).any(axis=1))
    if far.size:
        raise ValueError(
            f"{owner}: atom {far[0]} is too far away, its coordinates are "
            f"{positions[far[0]].tolist()} angstrom"
        )


def read_turn(matrix: ArrayLike) -> NDArray[np.float64]:
    """Return the matrix of a rotation or reflection after checking it.

    Any other matrix would stretch what it is applied to.

    Parameters
    ----------
    matrix : array_like of shape (3, 3)
        What the caller passed.

    Returns
    -------
    numpy.ndarray of shape (3, 3)

    Raises
    ------
    ValueError
        If it is no orthogonal matrix.
    """
    turn = np.asarray(matrix)
    if (
        turn.shape != (3, 3)
        or not np.issubdtype(turn.dtype, np.number)
        or not np.allclose(turn @ turn.T, np.eye(3), atol=1e-3)
    ):
        raise ValueError(
            "a rotation or reflection must be an orthogonal matrix of shape "
            f"(3, 3), not {reprlib.repr(matrix)}"
        )
    return turn


def read_bonds(
    bonds: ArrayLike, n_atoms: int, owner: str, advice: str = ""
) -> NDArray[np.int64]:
    """Return the ends of bonds after checking that there are such atoms.

    Parameters
    ----------
    bonds : array_like of int, shape (n, 2)
        Indices of the two atoms of each bond.
    n_atoms : int
        Number of atoms.
    owner : str
        What they are the bonds of, for the message.
    advice : str, optional
        What to do about a bond of an atom that does not exist.

    Returns
    -------
    numpy.ndarray of shape (n, 2)

    Raises
    ------
    ValueError
        If these are no pairs of integers, or an atom does not exist.
    """
    pairs = np.asarray(bonds)
    if not pairs.size:
        return np.zeros((0, 2), dtype=int)
    if pairs.shape[1:] != (2,) or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError(
            f"{owner}: bonds must be pairs of atom indices, not an array of "
            f"shape {pairs.shape} and type {pairs.dtype}"
        )
    unknown = np.flatnonzero(((pairs < 0) | (pairs >= n_atoms)).any(axis=1))
    if unknown.size:
        i, j = pairs[unknown[0]].tolist()
        raise ValueError(
            f"{owner}: bond {unknown[0]} joins the atoms {i} and {j}, but the "
            f"{n_atoms} atoms are numbered from 0 to {n_atoms - 1}. "
            f"{advice}".strip()
        )
    return pairs.astype(int)


def bond_word(name: object, k: int, owner: str) -> str:
    """Return one printable word for bond k. CIF files hold only ASCII."""
    word = name.strip() if isinstance(name, str) else ""
    if not (word.isascii() and word.isprintable() and len(word.split()) == 1):
        raise ValueError(
            f"{owner}: the type of bond {k} must be one word of printable "
            f"ASCII characters like 'S', 'D', 'T' or 'A', not {name!r}"
        )
    return word


def read_bond_types(
    bond_types: Iterable[object] | None, n_bonds: int, owner: str
) -> list[str]:
    """Return the types of bonds after checking that a file can hold them.

    A type that CIF files do not have is kept, and a warning is logged.

    Parameters
    ----------
    bond_types : iterable of str or None
        One type per bond. All bonds are single by default.
    n_bonds : int
        Number of bonds.
    owner : str
        What they are the bonds of, for the message.

    Raises
    ------
    ValueError
        If the number is wrong, or a type is no single word.
    """
    if bond_types is None:
        return ["S"] * n_bonds
    types = list(bond_types)
    if len(types) != n_bonds:
        raise ValueError(
            f"{owner}: {len(types)} bond types were given for {n_bonds} bonds"
        )
    words = [bond_word(name, k, owner) for k, name in enumerate(types)]
    if unknown := sorted(set(words) - BOND_TYPES):
        logger.warning(
            "%s: %s is no usual type of a bond. Programs that read CIF files "
            "know S (single), D (double), T (triple), Q (quadruple) and "
            "A (aromatic).",
            owner,
            ", ".join(map(repr, unknown)),
        )
    return words


def read_block_bonds(
    bonds: ArrayLike,
    bond_types: Iterable[object] | None,
    n_atoms: int,
    owner: str,
) -> tuple[NDArray[np.int64], list[str]]:
    """Return the bonds of a molecule, a rod or a sheet after checking them.

    Unlike in a crystal, no atom has a bond to another copy of itself, and two
    atoms have one bond. Both would end up in a file, and in every structure.

    Parameters
    ----------
    bonds, n_atoms, owner
        As for :func:`read_bonds`.
    bond_types
        As for :func:`read_bond_types`.

    Raises
    ------
    ValueError
        If the bonds or their types are refused by these functions, an atom is
        bonded to itself, or the same bond has two types.
    """
    pairs = read_bonds(bonds, n_atoms, owner)
    types = read_bond_types(bond_types, len(pairs), owner)
    loops = np.flatnonzero(pairs[:, 0] == pairs[:, 1])
    if loops.size:
        raise ValueError(
            f"{owner}: bond {loops[0]} joins the atom {pairs[loops[0], 0]} to "
            "itself"
        )
    refuse_two_types(pairs, types, owner)
    return pairs, types


def refuse_two_types(
    pairs: NDArray[np.int64], types: Iterable[str], owner: str
) -> None:
    """Raise a ``ValueError`` if a bond is listed again with another type."""
    first: dict[tuple[int, int], str] = {}
    for (i, j), name in zip(np.sort(pairs).tolist(), types, strict=True):
        if first.setdefault((i, j), name) != name:
            raise ValueError(
                f"{owner}: the bond between the atoms {i} and {j} is listed as "
                f"{first[i, j]} and as {name}"
            )
