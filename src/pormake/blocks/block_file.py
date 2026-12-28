"""Read and write the ``.xyz`` files of building blocks."""

from collections.abc import Iterable
from pathlib import Path

import ase
import numpy as np
from ase.data import atomic_numbers
from ase.io.extxyz import key_val_str_to_dict
from numpy.typing import NDArray

from ..platform.log import logger
from .partners import read_partners, with_partners

# Older blocks may list all close atoms, even when just one is wanted.
JOINT_BONDS = "pormake=joint-bonds"


def read_building_block_xyz(bb_file: str | Path) -> ase.Atoms:
    """Parse a building-block ``.xyz`` file into an :class:`ase.Atoms`.

    Reads an extended ``.xyz`` describing a molecular building block:
    each atom line carries an element symbol, Cartesian position, and an
    optional partial charge. Dummy ``"X"`` atoms mark the connection
    points where the fragment attaches to neighboring blocks, and their
    indices are recorded so the assembly step can align them onto a
    topology slot. Any lines beyond the atom block are parsed as bonds
    (atom-index pairs plus a bond type) for CIF export.

    Parameters
    ----------
    bb_file : str or pathlib.Path
        Path to the building-block ``.xyz`` file.

    Returns
    -------
    ase.Atoms
        The building block, whose ``info`` dict holds the connection
        point indices (``"cpi"``), name, and optional ``bonds`` and
        ``bond_types``. Per-atom partial charges are stored as the
        atoms' initial charges.

    Raises
    ------
    ValueError
        If the file does not have this form. The message names the line.
    """
    name = Path(bb_file).stem

    with Path(bb_file).open(encoding="utf-8") as f:
        lines = f.readlines()

    n_atoms = _read_count(lines, name)

    symbols = []
    positions = []
    charges = []
    connection_point_indices = []
    for i, line in enumerate(lines[2 : n_atoms + 2]):
        symbol, position, charge = _read_atom(line, f"{name}: line {i + 3}")

        symbols.append(symbol)
        positions.append(position)
        charges.append(charge)
        if symbol == "X":
            connection_point_indices.append(i)

    bonds = None
    bond_types = None
    if len(lines) > n_atoms + 2:
        logger.debug("Found bonds in building block xyz file; reading them.")
        pairs = []
        types = []

        for number, line in enumerate(lines[n_atoms + 2 :], n_atoms + 3):
            tokens = line.split()
            if len(tokens) < 3:
                logger.debug("%s: len(line.split()) < 3 %s", bb_file, line)
                continue

            where = f"{name}: line {number}"
            pairs.append(_read_bond(tokens, where, n_atoms))
            types.append(tokens[2])
        # Without any, as after an empty last line, they are worked out later.
        bonds = np.array(pairs) if pairs else None
        bond_types = types or None

    info: dict[str, object] = {}
    if JOINT_BONDS in lines[1].split():
        if bonds is None:
            raise ValueError(f"{JOINT_BONDS} needs an explicit list of bonds")
        info["joint_bonds"] = True
    info["cpi"] = connection_point_indices
    info["name"] = name
    info["bonds"] = bonds
    info["bond_types"] = bond_types

    atoms = ase.Atoms(
        symbols=symbols, positions=positions, charges=charges, info=info
    )

    read_partners(atoms, lines[1], bonds, bool(info.get("joint_bonds")))
    return atoms


def _read_count(lines: list[str], name: str) -> int:
    """Return the number of atoms after checking that there are as many."""
    count = lines[0].split() if lines else []
    if len(count) != 1 or not count[0].isdecimal() or not int(count[0]):
        raise ValueError(
            f"{name}: line 1 must be the number of atoms, not "
            f"{' '.join(count)!r}"
        )
    n_atoms = int(count[0])
    if len(lines) < n_atoms + 2:
        raise ValueError(
            f"{name}: line 1 says that there are {n_atoms} atoms, but only "
            f"{max(len(lines) - 2, 0)} lines come after the second one"
        )
    return n_atoms


def _read_atom(line: str, where: str) -> tuple[str, list[float], float]:
    """Return the symbol, the position and the charge of an atom."""
    symbol, *numbers = line.split() or [""]
    try:
        position = [float(v) for v in numbers[:3]]
        charge = float(numbers[3]) if len(numbers) == 4 else 0.0
    except ValueError:
        position, charge = [], 0.0
    if len(position) != 3 or symbol not in atomic_numbers:
        raise ValueError(
            f"{where} must be the symbol of an element, or X, and three "
            f"coordinates, such as 'C 0.0 1.2 0.5', not {line.strip()!r}"
        )
    return symbol, position, charge


def _read_bond(tokens: list[str], where: str, n_atoms: int) -> tuple[int, int]:
    """Return the indices of two bonded atoms."""
    try:
        i, j = int(tokens[0]), int(tokens[1])
    except ValueError:
        raise ValueError(
            f"{where} must be the indices of two bonded atoms and a type, "
            f"such as '0 1 S', not {' '.join(tokens)!r}"
        ) from None
    if min(i, j) < 0 or max(i, j) >= n_atoms:
        raise ValueError(
            f"{where} joins the atoms {i} and {j}, but the {n_atoms} atoms "
            f"are numbered from 0 to {n_atoms - 1}"
        )
    return i, j


def read_lattice(
    line: str, name: str
) -> tuple[NDArray[np.float64], NDArray[np.bool_], dict[str, object]]:
    """Read the second line of the file of a rod or sheet.

    Parameters
    ----------
    line : str
        It holds entries like ``Lattice="..."`` of the extended XYZ format.
    name : str
        Name of the block, for the messages.

    Returns
    -------
    lattice : numpy.ndarray of shape (3, 3)
        The lattice vectors as rows.
    pbc : numpy.ndarray of bool, shape (3,)
        In which directions the block repeats.
    header : dict
        All entries.

    Raises
    ------
    ValueError
        If the lattice or ``pbc`` is missing or damaged.
    """
    if "Lattice=" not in line:
        raise ValueError(f"{name}: the second line has no Lattice entry")
    try:
        header: dict[str, object] = key_val_str_to_dict(line)
        # The format stores the lattice vectors as columns.
        lattice = np.asarray(header["Lattice"], dtype=float).T
    except ValueError:
        lattice = np.array(np.nan)
        header = {}
    if not np.isfinite(lattice).all():
        raise ValueError(
            f"{name}: Lattice in the second line must be nine numbers"
        )
    try:
        pbc = np.broadcast_to(np.asarray(header.get("pbc", True)), 3)
    except ValueError:
        pbc = np.array("")
    if pbc.dtype.kind not in "bi":
        raise ValueError(
            f"{name}: pbc in the second line must be three letters, 'F F T' "
            "for a rod or 'T T F' for a sheet"
        )
    return lattice, pbc.astype(bool), header


def write_building_block_xyz(
    filename: str | Path,
    atoms: ase.Atoms,
    bonds: NDArray[np.int64] | Iterable[Iterable[int]],
    bond_types: Iterable[str],
    comment: str,
) -> None:
    """Write what :func:`read_building_block_xyz` reads.

    Parameters
    ----------
    filename : str or pathlib.Path
        Output path.
    atoms : ase.Atoms
        Atoms of the block. Their initial charges are written unless all of
        them are zero.
    bonds : array_like of int, shape (n_bonds, 2)
        Indices of bonded atoms.
    bond_types : sequence of str
        One type per bond.
    comment : str
        The second line of the file.
    """
    charges = atoms.get_initial_charges()
    suffixes = [f" {q:9.6f}" if charges.any() else "" for q in charges]
    bonds = list(bonds)
    header = with_partners(
        atoms, comment, bonds, JOINT_BONDS in comment.split()
    )
    lines = [str(len(atoms)), header]
    lines += [
        f"{symbol:<2} {x:12.6f} {y:12.6f} {z:12.6f}{suffix}"
        for symbol, (x, y, z), suffix in zip(
            atoms.symbols, atoms.positions, suffixes, strict=True
        )
    ]
    lines += [
        f"{i:4d} {j:4d} {t}"
        for (i, j), t in zip(bonds, bond_types, strict=True)
    ]
    Path(filename).write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
