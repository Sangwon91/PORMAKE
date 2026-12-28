"""Read and write the ``.xyz`` files of building blocks."""

from collections.abc import Iterable
from pathlib import Path

import ase
import numpy as np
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
    """
    name = Path(bb_file).stem

    with Path(bb_file).open(encoding="utf-8") as f:
        lines = f.readlines()

    n_atoms = int(lines[0])

    symbols = []
    positions = []
    charges = []
    connection_point_indices = []
    for i, line in enumerate(lines[2 : n_atoms + 2]):
        tokens = line.split()
        symbol = tokens[0]
        position = [float(v) for v in tokens[1:4]]
        charge = float(tokens[4]) if len(tokens) == 5 else 0.0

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

        for line in lines[n_atoms + 2 :]:
            tokens = line.split()
            if len(tokens) < 3:
                logger.debug("%s: len(line.split()) < 3 %s", bb_file, line)
                continue

            i = int(tokens[0])
            j = int(tokens[1])
            t = tokens[2]
            pairs.append((i, j))
            types.append(t)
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
