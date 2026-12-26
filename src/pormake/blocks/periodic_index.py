"""The bundled rods and sheets: find one without reading the files, and load it.

There are many of them, and nobody knows them by name. The file ``index.tsv`` next to
them has a line for each with its composition, its connection points and the crystals in
which it was found. ``.github/scripts/add_periodic_blocks.py`` writes it.
"""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ase.data import atomic_numbers

from .building_block import BuildingBlock
from .metals import METAL_LIKE
from .periodic_block import PeriodicBlock, is_periodic_file

# Bundled rods and sheets, and the linkers that belong to them.
BLOCK_DIR = Path(__file__).parents[1] / "database" / "periodic_bbs"

INDEX = BLOCK_DIR / "index.tsv"

COLUMNS = (
    "name",
    "kind",
    "formula",
    "connection_points",
    "periods",
    "nets",
    "linkers",
    "crystals",
    "refcode",
    "doi",
)

KINDS = ("linker", "rod", "sheet")


@dataclass(frozen=True)
class PeriodicBlockEntry:
    """What the index knows about a bundled rod, sheet, or linker of one.

    Attributes
    ----------
    name : str
        Its name for :func:`load_periodic_block` and :meth:`Database.get_bb`.
    kind : str
        ``"rod"``, ``"sheet"``, or ``"linker"`` for a finite block between them.
    formula : str
        The atoms of one period, without connection points.
    n_connection_points : int
        Connection points of one period.
    periods : tuple of float
        Lengths of the lattice vectors (angstrom): one of a rod, two of a sheet.
    nets : tuple of str
        Nets in which its copies are joined in crystals, the most common one first.
        That of parallel rods is the flat net that one sees along them.
    linkers : tuple of str
        Bundled building blocks that join it to others in crystals.
    n_crystals : int
        In how many of the crystals that were searched it was found.
    refcode : str
        Name of the crystal from which it was cut in the Cambridge Structural
        Database, empty if it comes from elsewhere.
    doi : str
        Of the article about that crystal, empty if unknown.
    """

    name: str
    kind: str
    formula: str
    n_connection_points: int
    periods: tuple[float, ...]
    nets: tuple[str, ...]
    linkers: tuple[str, ...]
    n_crystals: int
    refcode: str
    doi: str

    @property
    def composition(self) -> dict[str, int]:
        """dict: The number of atoms of each element in one period."""
        found = re.findall(r"([A-Z][a-z]?)(\d*)", self.formula)
        return {symbol: int(number or 1) for symbol, number in found}

    @property
    def n_atoms(self) -> int:
        """int: Atoms of one period without connection points."""
        return sum(self.composition.values())

    @property
    def metals(self) -> tuple[str, ...]:
        """tuple of str: Its metals, in alphabetical order."""
        return tuple(sorted(set(self.composition) & set(METAL_LIKE)))

    @property
    def atom_counts(self) -> dict[int, int]:
        """dict: The number of atoms by atomic number, 0 for connection points."""
        counts = Counter(
            {atomic_numbers[s]: n for s, n in self.composition.items()}
        )
        counts[0] = self.n_connection_points
        return dict(+counts)

    def load(self) -> PeriodicBlock | BuildingBlock:
        """Return the block itself.

        Returns
        -------
        PeriodicBlock or BuildingBlock
            A finite linker is an ordinary ``BuildingBlock``.
        """
        return load_periodic_block(self.name)


@lru_cache(maxsize=1)
def periodic_block_index() -> dict[str, PeriodicBlockEntry]:
    """Return what is known about every bundled rod, sheet and linker of one.

    Returns
    -------
    dict
        A :class:`PeriodicBlockEntry` by name, in the order of the names.
    """
    header, *lines = INDEX.read_text(encoding="utf-8").splitlines()
    if tuple(header.split("\t")) != COLUMNS:
        raise ValueError(f"{INDEX} has other columns than expected")
    entries = {}
    for line in lines:
        name, kind, formula, points, periods, nets, linkers, n, *source = (
            line.split("\t")
        )
        entries[name] = PeriodicBlockEntry(
            name,
            kind,
            formula,
            int(points),
            tuple(map(float, periods.split())),
            tuple(nets.split()),
            tuple(linkers.split()),
            int(n),
            *source,
        )
    return entries


def periodic_block_names() -> list[str]:
    """Return the names of the bundled rods, sheets and their linkers.

    Returns
    -------
    list of str
        Names to use with :func:`load_periodic_block`. ``R`` and a number is a rod,
        ``S`` and a number a sheet;
        :func:`find_periodic_blocks` says what they
        are made of.
    """
    return list(periodic_block_index())


def load_periodic_block(name: str) -> PeriodicBlock | BuildingBlock:
    """Load a bundled rod or sheet, or a linker that belongs to one.

    Parameters
    ----------
    name : str
        One of :func:`periodic_block_names`.

    Returns
    -------
    PeriodicBlock or BuildingBlock
        The block; a finite linker is an ordinary ``BuildingBlock``.

    Raises
    ------
    KeyError
        If there is no such block.
    """
    if name not in periodic_block_index():
        raise KeyError(
            f"no periodic block {name!r}, find_periodic_blocks lists those that "
            "there are"
        )
    path = BLOCK_DIR / f"{name}.xyz"
    if is_periodic_file(path):
        return PeriodicBlock(path)
    return BuildingBlock(path)


def find_periodic_blocks(
    *,
    kind: str | None = None,
    metals: str | Iterable[str] | None = None,
    n_connection_points: int | None = None,
    net: str | None = None,
    linker: str | None = None,
) -> list[PeriodicBlockEntry]:
    """Find bundled rods and sheets by what they are made of and where they occur.

    Parameters
    ----------
    kind : str, optional
        ``"rod"``, ``"sheet"`` or ``"linker"``. Rods and sheets by default.
    metals : str or iterable of str, optional
        Symbols of elements. Each has to be in the block; others can be, too.
    n_connection_points : int, optional
        Connection points of one period.
    net : str, optional
        A net in which the block occurs in a crystal.
    linker : str, optional
        A bundled building block that joins it to others in a crystal.

    Returns
    -------
    list of PeriodicBlockEntry
        Those that occur in the most crystals first.

    Raises
    ------
    ValueError
        If a kind or an element does not exist.

    Examples
    --------
    >>> import pormake as pm
    >>> for entry in pm.find_periodic_blocks(kind="rod", metals="Al"):
    ...     print(entry.name, entry.formula, entry.nets, entry.doi)
    >>> rod = pm.find_periodic_blocks(metals="Al", linker="E14")[0].load()
    """
    if kind is not None and kind not in KINDS:
        raise ValueError(
            f"kind has to be one of {', '.join(KINDS)}, not {kind!r}"
        )
    metals = [metals] if isinstance(metals, str) else list(metals or ())
    for symbol in metals:
        if symbol not in atomic_numbers or symbol == "X":
            raise ValueError(f"there is no element {symbol!r}")
    found = [
        entry
        for entry in periodic_block_index().values()
        if (entry.kind == kind if kind else entry.kind != "linker")
        and set(metals) <= set(entry.composition)
        and n_connection_points in (None, entry.n_connection_points)
        and (net is None or net in entry.nets)
        and (linker is None or linker in entry.linkers)
    ]
    return sorted(found, key=lambda entry: -entry.n_crystals)
