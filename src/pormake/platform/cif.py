"""Write periodic structures as P1 CIF files.

One writer for frameworks, molecules and abstract nets. The caller
supplies the geometry and the bonds, including the lattice image each
bond reaches into; nothing is derived here.

The whole document is assembled before the file is opened, so inconsistent
input leaves an existing file untouched and never leaves a partial one.
"""

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.cell import Cell
from numpy.typing import ArrayLike, NDArray

from .input_checks import (
    bond_word,
    check_atoms,
    check_positions,
    read_block_bonds,
)

#: Site symmetry codes count cell translations from 555, one digit per axis.
_ORIGIN = 5

# Other words have a meaning of their own in a CIF file, such as "#" and "loop_".
_PLAIN_WORD = re.compile(r"(?!(data|loop|save|stop|global)_)[A-Za-z0-9][^'\"]*")


@dataclass(frozen=True)
class Bond:
    """A bond from atom ``i`` to a periodic image of atom ``j``.

    Parameters
    ----------
    i, j : int
        Indices of the two atoms.
    length : float
        Bond length in angstrom.
    image : tuple of int, optional
        Lattice translation applied to atom ``j``, in cells.
    type : str, optional
        CCDC bond type: ``"S"``, ``"D"``, ``"T"`` or ``"A"``.
    """

    i: int
    j: int
    length: float
    image: tuple[int, int, int] = (0, 0, 0)
    type: str = "S"


def cif_path(filename: str | Path) -> Path:
    """Return ``filename`` as an absolute path ending in ``.cif``.

    The suffix is only ever added: what follows a dot may belong to the name,
    as in ``MOF-1.5``, and replacing it could overwrite another file.
    """
    path = Path(filename).resolve()
    if path.suffix.lower() != ".cif":
        path = path.with_name(path.name + ".cif")
    return path


def _quoted(word: str) -> str:
    """Return a word as a CIF file has to hold it, in quotes if needed."""
    if _PLAIN_WORD.fullmatch(word):
        return word
    quote = '"' if "'" in word else "'"
    return f"{quote}{word}{quote}"


def _site_symmetry(image: tuple[int, int, int]) -> str:
    """Encode a lattice image as a CIF site symmetry code."""
    digits = [_ORIGIN + int(n) for n in image]
    if digits == [_ORIGIN] * 3:
        return "."
    if not all(0 <= digit <= 9 for digit in digits):
        raise ValueError(f"lattice image {image} has no CIF symmetry code")
    return "1_" + "".join(map(str, digits))


def write_cif(
    path: str | Path,
    *,
    name: str,
    cell: ArrayLike,
    symbols: Sequence[str],
    fractional: Iterable[Iterable[float]],
    charges: Iterable[float] | None = None,
    bonds: Sequence[Bond] = (),
    comments: Sequence[str] = (),
) -> None:
    """Write a P1 CIF file.

    Atoms are labelled with their symbol and index (``"Zn0"``).

    Parameters
    ----------
    path : str or pathlib.Path
        Output file, used as given; see :func:`cif_path`.
    name : str
        Data block name. Whitespace is replaced by underscores.
    cell : array_like
        Cell vectors (3 x 3) or the six cell parameters.
    symbols : sequence of str
        Chemical symbol of each atom.
    fractional : array_like
        Fractional coordinates, shape ``(n_atoms, 3)``.
    charges : array_like, optional
        Partial charge of each atom. Zero if omitted.
    bonds : sequence of Bond, optional
        Bonds in the order they are written.
    comments : sequence of str, optional
        Lines written as ``#`` comments ahead of the data block.

    Raises
    ------
    ValueError
        If the atom arrays differ in length, a charge is no finite number, a
        bond names a missing atom, a bond type is not one printable ASCII word,
        or a lattice image is too far to be encoded.
    OSError
        If the file cannot be written.
    """
    if charges is None:
        charges = [0.0] * len(symbols)

    lines = [
        f"# {line}" for comment in comments for line in comment.splitlines()
    ]
    lines += [
        "data_" + "_".join(name.split()),
        "_symmetry_space_group_name_H-M    P1",
        "_symmetry_Int_Tables_number       1",
        "_symmetry_cell_setting            triclinic",
        "loop_",
        "_symmetry_equiv_pos_as_xyz",
        "'x, y, z'",
    ]

    a, b, c, alpha, beta, gamma = Cell.new(cell).cellpar()
    lines += [
        f"_cell_length_a     {a:.3f}",
        f"_cell_length_b     {b:.3f}",
        f"_cell_length_c     {c:.3f}",
        f"_cell_angle_alpha  {alpha:.3f}",
        f"_cell_angle_beta   {beta:.3f}",
        f"_cell_angle_gamma  {gamma:.3f}",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_type_partial_charge",
    ]

    labels = [f"{symbol}{i}" for i, symbol in enumerate(symbols)]
    for label, symbol, (x, y, z), charge in zip(
        labels, symbols, fractional, charges, strict=True
    ):
        if not math.isfinite(charge):
            raise ValueError(
                f"the charge of the atom {label} is {charge}; a CIF file needs "
                "a number for every atom"
            )
        lines.append(f"{label} {symbol} {x:.5f} {y:.5f} {z:.5f} {charge:.5f}")

    if bonds:
        lines += [
            "loop_",
            "_geom_bond_atom_site_label_1",
            "_geom_bond_atom_site_label_2",
            "_geom_bond_distance",
            "_geom_bond_site_symmetry_2",
            "_ccdc_geom_bond_type",
        ]
    for k, bond in enumerate(bonds):
        if not (0 <= bond.i < len(labels) and 0 <= bond.j < len(labels)):
            raise ValueError(f"{bond} names an atom that does not exist")
        lines.append(
            f"{labels[bond.i]} {labels[bond.j]} {bond.length:.3f} "
            f"{_site_symmetry(bond.image)} {_quoted(bond_word(bond.type, k, name))}"
        )

    Path(path).write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )


def write_molecule_cif(
    filename: str | Path,
    atoms: Atoms,
    bond_pairs: Iterable[Iterable[int]],
    bond_types: Iterable[str],
) -> None:
    """Write a single molecule to a P1 CIF file with bonds.

    Places the molecule, centered on its center of mass, inside a cubic
    ``P1`` cell sized to comfortably enclose it, then writes fractional
    coordinates, partial charges, and the supplied bond list. This is
    used to export an individual building block or fragment for
    inspection in crystallographic viewers.

    Parameters
    ----------
    filename : str or pathlib.Path
        Output path; a ``.cif`` suffix is enforced.
    atoms : ase.Atoms
        The molecule to write.
    bond_pairs : list of tuple of int
        Bonded atom-index pairs ``(i, j)``.
    bond_types : list of str
        Bond type for each pair, one of ``"S"``, ``"D"``, ``"T"``, or
        ``"A"`` (single, double, triple, aromatic).

    Raises
    ------
    ValueError
        If an atom lacks a position, a bond names a missing atom, joins an atom
        to itself or has two types, or a type is no single word.
    OSError
        If the file cannot be written.
    """
    path = cif_path(filename)
    check_atoms(atoms)
    check_positions(atoms.positions, path.stem)
    listed = np.array([(i, j) for i, j in bond_pairs])
    pairs, types = read_block_bonds(listed, bond_types, len(atoms), path.stem)
    symbols = atoms.get_chemical_symbols()
    positions: NDArray[np.float64] = atoms.get_positions()
    com: NDArray[np.float64] = atoms.get_center_of_mass()

    box_length = 2 * np.max(np.linalg.norm(positions - com, axis=1)) + 4
    bonds = [
        Bond(i, j, np.linalg.norm(positions[i] - positions[j]), type=t)
        for (i, j), t in zip(pairs.tolist(), types, strict=True)
    ]

    write_cif(
        path,
        name=path.stem,
        cell=[box_length] * 3 + [90.0] * 3,
        symbols=symbols,
        # The center of mass sits in the middle of the box.
        fractional=(positions - com) / box_length + 0.5,
        charges=atoms.get_initial_charges(),
        bonds=bonds,
    )
