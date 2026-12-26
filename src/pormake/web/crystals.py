"""Take a crystal apart: read its CIF file, name its bonds, cut them.

The functions run in a process with limits, as neither the time nor the
memory that a file needs can be told in advance. For the same reason they
return an error for the user instead of raising it.
"""

import io
import tempfile
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TypedDict

import ase
import ase.io
from ase.data import chemical_symbols, covalent_radii

from ..blocks.periodic_block import cut_blocks, find_bonds
from ..platform.cif import Bond, write_cif
from .catalog import block_files, block_structure, describe_block
from .messages import Facts, SelectionError, collect_warnings
from .python_code import quote, wrap

#: Larger crystals are no use on the page and take long to search for bonds.
MAX_CRYSTAL_ATOMS = 5000
#: Atoms closer than this part of a usual bond cannot both be there.
_TOO_CLOSE = 0.6
#: Different units that are shown.
_MAX_KINDS = 60


class _Kind(TypedDict):
    """Bonds whose ends look the same.

    Attributes
    ----------
    ends : list of str
        The atom at each end, with those next to it.
    pairs : list of list of int
        The atoms of every bond.
    n : int
        How many there are.
    length : float
        Of the last one.
    """

    ends: list[str]
    pairs: list[list[int]]
    n: int
    length: float


def read_crystal(name: str, text: str) -> Facts | SelectionError:
    """Describe a crystal and all of its bonds.

    Bonds that look the same from both of their ends, however far one
    follows the bonds from there, are of one kind.
    """
    try:
        crystal = _parse(name, text)
    except SelectionError as error:
        return error
    bonds = find_bonds(crystal)
    pairs = [(bond.i, bond.j) for bond in bonds]
    labels = _label_atoms(crystal.numbers.tolist(), pairs)
    surroundings = _surroundings(crystal.numbers.tolist(), pairs)
    kinds: dict[tuple[tuple[str, int], ...], _Kind] = {}
    for bond in bonds:
        ends = sorted((surroundings[i], labels[i]) for i in (bond.i, bond.j))
        kind = kinds.setdefault(
            tuple(ends),
            {
                "ends": [text for text, _ in ends],
                "pairs": [],
                "n": 0,
                "length": 0.0,
            },
        )
        kind["n"] += 1
        kind["length"] = bond.length
        kind["pairs"].append([bond.i, bond.j])
    return {
        "name": Path(name).stem,
        "formula": crystal.get_chemical_formula(),
        "n_atoms": len(crystal),
        "cell": crystal.cell.cellpar().round(3).tolist(),
        "cif": crystal_cif(crystal, bonds),
        "kinds": sorted(
            (
                {**kind, "length": round(kind["length"], 3)}
                for kind in kinds.values()
            ),
            key=lambda kind: (kind["ends"], kind["n"]),
        ),
        "warnings": _find_disorder(crystal, bonds),
    }


def cut_crystal(
    name: str, text: str, cuts: Sequence[tuple[int, int]]
) -> Facts | SelectionError:
    """Cut bonds of a crystal and describe the blocks that come out.

    Of units that are bonded in the same way, only the first is described.
    """
    try:
        crystal = _parse(name, text)
        with collect_warnings() as found:
            units = cut_blocks(crystal, cuts)
    except SelectionError as error:
        return error
    except ValueError as error:
        if "still repeats" in str(error):
            return SelectionError(
                "A part of the crystal still goes on in all three "
                "directions. Choose more bonds to cut."
            )
        return SelectionError(f"The crystal cannot be cut: {error}")
    first: dict[tuple[int, ...], int] = {}
    members = Counter[tuple[int, ...]]()
    for number, unit in enumerate(units):
        pairs = [(int(i), int(j)) for i, j in unit.bonds]
        key = tuple(sorted(_label_atoms(unit.atoms.numbers.tolist(), pairs)))
        first.setdefault(key, number)
        members[key] += 1
    described = []
    for key, number in list(first.items())[:_MAX_KINDS]:
        unit = units[number]
        described.append(
            describe_block(unit)
            | block_structure(unit)
            | {
                "number": number,
                "count": members[key],
                "text": block_files(unit)["xyz"],
            }
        )
    return {
        "units": described,
        "n_units": len(units),
        "warnings": list(dict.fromkeys(found)),
    }


def crystal_code(
    filename: str,
    cuts: Iterable[tuple[int, int]],
    names: dict[int, str],
) -> str:
    """Write the script that cuts the same blocks and saves them.

    Parameters
    ----------
    filename : str
        File of the crystal.
    cuts : iterable of (int, int)
        Pairs of atoms to separate.
    names : dict of int to str
        File name of every unit that is to be written.
    """
    pairs = wrap(sorted(cuts), indent=len("cuts = "))
    lines = [
        "import ase.io",
        "",
        "from pormake.blocks.periodic_block import cut_blocks",
        "",
        f"crystal = ase.io.read({quote(filename)})",
        "# Pairs of bonded atoms to separate, counted from 0.",
        f"cuts = {pairs}",
        "blocks = cut_blocks(crystal, cuts)",
        *(
            f"blocks[{number}].write({quote(name)})"
            for number, name in sorted(names.items())
        ),
    ]
    return "\n".join(lines) + "\n"


def _parse(name: str, text: str) -> ase.Atoms:
    """Read the atoms of a CIF file."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # One structure, unless a list of them is asked for.
            crystal: ase.Atoms = ase.io.read(io.StringIO(text), format="cif")  # type: ignore[assignment]
    except Exception as error:  # the reader raises all kinds
        raise SelectionError(
            f"{name} is not a readable CIF file ({type(error).__name__}: "
            f"{error})."
        ) from error
    if not len(crystal) or crystal.cell.rank < 3:
        raise SelectionError(f"{name} has no atoms or no unit cell.")
    if len(crystal) > MAX_CRYSTAL_ATOMS:
        raise SelectionError(
            f"{name} has {len(crystal)} atoms per cell. The web page takes "
            f"at most {MAX_CRYSTAL_ATOMS}; use the Python code instead."
        )
    return crystal


def _label_atoms(numbers: list[int], pairs: list[tuple[int, int]]) -> list[int]:
    """Give atoms the same label if their surroundings are bonded alike.

    Every round takes the labels of the neighbors into account, until no
    more atoms are told apart.
    """
    neighbors: list[list[int]] = [[] for _ in numbers]
    for i, j in pairs:
        neighbors[i].append(j)
        neighbors[j].append(i)
    labels = list(numbers)
    n_labels = len(set(labels))
    while True:
        seen = [
            hash((labels[i], tuple(sorted(labels[j] for j in near))))
            for i, near in enumerate(neighbors)
        ]
        n_seen = len(set(seen))
        labels = seen
        if n_seen == n_labels:
            return labels
        n_labels = n_seen


def _surroundings(
    numbers: list[int], pairs: list[tuple[int, int]]
) -> list[str]:
    """Write every atom with the atoms next to it, such as ``C(CO2)``."""
    neighbors = [Counter[str]() for _ in numbers]
    for i, j in pairs:
        neighbors[i][chemical_symbols[numbers[j]]] += 1
        neighbors[j][chemical_symbols[numbers[i]]] += 1
    return [
        chemical_symbols[number]
        + "("
        + "".join(
            symbol + (str(n) if n > 1 else "")
            for symbol, n in sorted(near.items())
        )
        + ")"
        for number, near in zip(numbers, neighbors, strict=True)
    ]


def _find_disorder(crystal: ase.Atoms, bonds: list[Bond]) -> list[str]:
    """Say what suggests that not all atoms are there at the same time."""
    found = []
    occupancy = crystal.info.get("occupancy") or {}
    if any(
        sum(site.values()) < 0.999 or len(site) > 1
        for site in occupancy.values()
    ):
        found.append(
            "Some atoms are there only in a part of all cells (occupancy "
            "below 1). Here every one of them counts, so remove what does "
            "not belong together from the file first."
        )
    radii = covalent_radii[crystal.numbers]
    n_close = sum(
        bond.length < _TOO_CLOSE * (radii[bond.i] + radii[bond.j])
        for bond in bonds
    )
    if n_close:
        found.append(
            f"{n_close} pairs of atoms are too close to each other, so the "
            "file probably lists several positions of a disordered part. "
            "Keep only one of them."
        )
    return found


def crystal_cif(crystal: ase.Atoms, bonds: list[Bond]) -> str:
    """Return the crystal with its bonds as the 3D view reads it."""
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        path = Path(directory) / "crystal.cif"
        write_cif(
            path,
            name="crystal",
            cell=crystal.cell.array,
            symbols=crystal.get_chemical_symbols(),
            fractional=crystal.get_scaled_positions(wrap=False),
            bonds=bonds,
        )
        return path.read_text(encoding="utf-8")
