"""Crystals as atoms with bonds that carry their image.

:func:`read_crystal` turns a CIF file, an :class:`ase.Atoms` object or a
:class:`~pormake.assembly.framework.Framework` into a :class:`Crystal`: one arrangement of
atoms that can exist, all bonds between them, and a record of everything in the
file that is not part of it.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import override

import ase
import numpy as np
from ase.data import chemical_symbols
from numpy.typing import NDArray

from ..assembly.framework import Framework, check_framework
from ..platform.ase_values import cell_of
from .bonding import Contact, find_bonds
from .cif_file import CifStructure, Site, SymmetryOperations, read_cif
from .common_symmetry import PositionSymmetry
from .disorder import choose_arrangement, count_impossible
from .errors import DecompositionError
from .graph import HOME, BondGraph, subtract
from .listed_bonds import choose_bonds
from .options import Bonds, check_options
from .positions import FULL

# Copies of an atom this close (angstrom) are one atom on a symmetry element.
_SAME_COPY = 0.1
# Copies of an atom that is present in all unit cells may be farther apart.
_SAME_FULL_COPY = 0.5


@dataclass(frozen=True)
class SetAside:
    """Entries of a file that are not among the atoms of the crystal.

    Attributes
    ----------
    label : str
        Name of the atom in the file.
    symbol : str
        Element symbol; empty if unknown.
    count : int
        Number of positions in the unit cell.
    reason : str
        Why they were left out.
    """

    label: str
    symbol: str
    count: int
    reason: str


@dataclass(eq=False)
class Crystal:
    """One arrangement of atoms and the bonds between them.

    Attributes
    ----------
    name : str
        Name of the structure.
    atoms : ase.Atoms
        All atoms of one unit cell.
    bonds : numpy.ndarray of int, shape (m, 2)
        Bonded pairs of atoms.
    bond_images : numpy.ndarray of int, shape (m, 3)
        Cell of the second atom relative to the first, for ``atoms`` as they
        are.
    bond_types : list of str or None
        Types of the bonds if the source gives them.
    labels : list of str
        Name of every atom in the source.
    occupancies : numpy.ndarray
        Occupancy of every atom in the source.
    set_aside : list of SetAside
        What the source contains besides these atoms.
    notes : list of str
        What was assumed on reading.
    warnings : list of str
        What is uncertain about the atoms and bonds.
    conflicts : list of (list of int, str)
        Atoms whose arrangement the source leaves open, and a sentence each.
    contacts : list of (int, int, tuple, float)
        Metal atoms and donors that are a little too far apart for a bond.
    """

    name: str
    atoms: ase.Atoms
    bonds: NDArray[np.int64]
    bond_images: NDArray[np.int64]
    bond_types: list[str] | None = None
    labels: list[str] = field(default_factory=list)
    occupancies: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(0)
    )
    set_aside: list[SetAside] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    conflicts: list[tuple[list[int], str]] = field(default_factory=list)
    contacts: list[Contact] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Fill in what the source does not give."""
        if not self.labels:
            self.labels = [
                f"{symbol}{k}" for k, symbol in enumerate(self.atoms.symbols)
            ]
        if not len(self.occupancies):
            self.occupancies = np.ones(len(self.atoms))

    @cached_property
    def graph(self) -> BondGraph:
        """BondGraph: The atoms and bonds without coordinates."""
        return BondGraph(len(self.atoms), self.bonds, self.bond_images)

    @cached_property
    def bond_vectors(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (m, 3): First to second atom of each bond."""
        i, j = self.bonds.T
        positions = self.atoms.positions
        vectors: NDArray[np.float64] = (
            positions[j] + self.bond_images @ cell_of(self.atoms) - positions[i]
        )
        return vectors

    @override
    def __repr__(self) -> str:
        """Return the name, the formula and the number of bonds."""
        return (
            f"Crystal: {self.name}, {self.atoms.symbols.get_chemical_formula()}"
            f", {len(self.bonds)} bonds"
        )


#: What a crystal can be read from.
type Source = str | Path | ase.Atoms | Framework | Crystal


def read_crystal(
    source: Source,
    *,
    block: str | int | None = None,
    bonds: Bonds = "auto",
    name: str | None = None,
) -> Crystal:
    """Read a crystal and find its bonds.

    Parameters
    ----------
    source : str, pathlib.Path, ase.Atoms, Framework or Crystal
        A CIF file or a structure. A crystal is returned as it is. If two
        parts of a structure are in one place, as in a disordered crystal, that
        with the first atoms stays, because no labels tell which atoms belong
        together. The order of the lines in a file does not matter.
    block : str or int, optional
        Data block of the CIF file, by default the first one with atoms.
    bonds : {"auto", "file", "distances"}, optional
        Where the bonds come from. By default all that the source lists are
        taken if it gives their types, as the files written by PORMAKE do. Those
        that the distances show in addition are bonds, too, because lists can
        have gaps, unless the atoms merely collide: one of them already has all
        its bonds, or a bond would make a ring of three.
        ``"file"`` takes the list as it is, and ``"distances"`` ignores it. A
        warning names the pairs for which list and distances disagree.
    name : str, optional
        Name of the structure, by default that of the file.

    Returns
    -------
    Crystal
        Atoms, bonds, and what else the source contains.

    Raises
    ------
    DecompositionError
        If the source does not describe a crystal, or gives no bonds although
        they were asked for.
    """
    check_options({"bonds": bonds})
    _check_source(source)
    match source:
        case Crystal():
            return source
        case Framework():
            return _right_handed(_from_framework(source, bonds, name))
        case ase.Atoms():
            return _right_handed(_from_atoms(source, bonds, name))
        case str() | Path():
            return _from_cif(Path(source), block, bonds, name)


def _check_source(source: object) -> None:
    """Refuse what no crystal can be read from."""
    if not isinstance(source, Source.__value__):
        raise TypeError(
            "a crystal is read from a CIF file, ase.Atoms or a Framework, not "
            f"from {type(source).__name__}"
        )


def _right_handed(crystal: Crystal) -> Crystal:
    """Turn around the cell vectors of a crystal if they are left-handed."""
    if np.linalg.det(crystal.atoms.cell.array) < 0:
        crystal.atoms.set_cell(-crystal.atoms.cell.array)
        crystal.bond_images = -crystal.bond_images
        crystal.contacts = [
            (i, j, subtract(HOME, image), distance)
            for i, j, image, distance in crystal.contacts
        ]
    return crystal


def _from_framework(
    framework: Framework, bonds: Bonds, name: str | None
) -> Crystal:
    """Return a framework built by PORMAKE as a crystal."""
    check_framework(framework)
    atoms = framework.atoms.copy()
    match bonds:
        case "auto" | "file":
            images = framework.bond_images
        case "distances":
            images = None
    if images is None:
        return _from_atoms(atoms, "distances", name or "framework")
    return Crystal(
        name or "framework",
        atoms,
        np.array(framework.bonds, dtype=int).reshape(-1, 2),
        images.copy(),
        list(framework.bond_types),
    )


def _from_atoms(atoms: ase.Atoms, bonds: Bonds, name: str | None) -> Crystal:
    """Return a periodic structure as a crystal."""
    match bonds:
        case "file":
            raise DecompositionError("ase.Atoms does not store bonds")
        case "auto" | "distances":
            pass
    if not len(atoms):
        raise DecompositionError("the structure has no atoms")
    if not atoms.pbc.all() or abs(atoms.cell.volume) < 1.0:
        raise DecompositionError(
            "the structure does not repeat in all three directions, so it is "
            "not a crystal"
        )
    if (atoms.numbers == 0).any():
        raise DecompositionError("the structure contains atoms with no element")
    labels = [f"{symbol}{k}" for k, symbol in enumerate(atoms.symbols)]
    arrangement = _arrange(
        atoms.numbers,
        atoms.get_scaled_positions(wrap=False),
        atoms.cell.array,
        np.ones(len(atoms)),
        [None] * len(atoms),
        labels,
    )
    atoms = atoms[arrangement.kept]
    labels = [labels[i] for i in arrangement.kept]
    found = find_bonds(atoms.numbers, atoms.positions, atoms.cell.array)
    return Crystal(
        name or atoms.info.get("name") or "crystal",
        atoms,
        found.ends,
        found.images,
        labels=labels,
        set_aside=arrangement.set_aside,
        warnings=arrangement.warnings + found.competition_warnings(labels),
        conflicts=arrangement.conflicts,
        contacts=found.contacts,
    )


@dataclass(frozen=True)
class _Arrangement:
    """Those of the listed atoms that exist at the same time.

    Attributes
    ----------
    kept : numpy.ndarray of int
        The atoms.
    set_aside : list of SetAside
        All others.
    warnings, conflicts : list
        See :class:`Crystal`.
    """

    kept: NDArray[np.int64]
    set_aside: list[SetAside]
    warnings: list[str]
    conflicts: list[tuple[list[int], str]]


def _arrange(
    numbers: NDArray[np.int64],
    fractional: NDArray[np.float64],
    cell: NDArray[np.float64],
    occupancies: NDArray[np.float64],
    groups: Sequence[tuple[str, int] | None],
    labels: Sequence[str],
    copies: Sequence[set[int]] | None = None,
    symmetry: PositionSymmetry | None = None,
) -> _Arrangement:
    """Choose one arrangement, see :func:`choose_arrangement`."""
    choice = choose_arrangement(
        numbers,
        fractional,
        cell,
        occupancies,
        groups,
        labels,
        copies,
        symmetry,
    )
    kept = np.flatnonzero(choice.kept)
    new_index = {int(i): k for k, i in enumerate(kept)}
    left_out = Counter(
        (labels[i], int(numbers[i]), reason)
        for i, reason in choice.reasons.items()
    )
    return _Arrangement(
        kept,
        [
            SetAside(label, chemical_symbols[number], count, reason)
            for (label, number, reason), count in left_out.items()
        ],
        choice.warnings,
        [
            ([new_index[i] for i in members], text)
            for members, text in choice.conflicts
        ],
    )


def _from_cif(
    path: Path, block: str | int | None, bonds: Bonds, name: str | None
) -> Crystal:
    """Return the content of a CIF file as a crystal."""
    content = read_cif(path, block)
    site, fractional, copies, warnings, operations = _expand(content)
    sites = content.sites
    symmetry = None
    if len(operations[0]) > 1:
        symmetry = PositionSymmetry(*operations, site, copies)
    arrangement = _arrange(
        np.array([sites[k].number for k in site]),
        fractional,
        content.cell,
        np.array([sites[k].occupancy for k in site]),
        [sites[k].group for k in site],
        [sites[k].label for k in site],
        copies,
        symmetry,
    )
    kept = arrangement.kept
    if not len(kept):
        raise DecompositionError(
            f"no atom of {path.name} can be kept, since all lie too close to "
            "copies of themselves. Check the unit cell and the symmetry"
        )
    # Add the three contributions in cell order. A matrix product may
    # fuse the additions with multiplications on some computers. Both
    # Shape.extent and the order of anchor atoms use these coordinates.
    positions = (fractional[kept, :, None] * content.cell).sum(axis=1)
    atoms = ase.Atoms(
        numbers=[sites[site[i]].number for i in kept],
        positions=positions,
        cell=content.cell,
        pbc=True,
    )
    labels = [sites[site[i]].label for i in kept]
    ends, images, types, contacts = choose_bonds(
        content, atoms, labels, bonds, warnings
    )
    crystal = Crystal(
        name or path.stem,
        atoms,
        ends,
        images,
        types,
        labels=labels,
        occupancies=np.array([sites[site[i]].occupancy for i in kept]),
        set_aside=[
            SetAside(label, "", 1, reason) for label, reason in content.skipped
        ]
        + arrangement.set_aside,
        notes=content.notes,
        warnings=warnings + arrangement.warnings,
        conflicts=arrangement.conflicts,
        contacts=contacts,
    )
    partial = sorted(
        {
            f"{label} ({occupancy:.2f})"
            for label, occupancy in zip(
                labels, crystal.occupancies.tolist(), strict=True
            )
            if occupancy < FULL
        }
    )
    if partial:
        more = f" and {len(partial) - 8} more" if len(partial) > 8 else ""
        crystal.notes.append(
            "These atoms are missing in some unit cells of the crystal and "
            "were treated as always present; their occupancies are in "
            "parentheses: " + ", ".join(partial[:8]) + more + "."
        )
    return crystal


# Symmetry.


def _expand(
    content: CifStructure,
) -> tuple[
    list[int],
    NDArray[np.float64],
    list[set[int]],
    list[str],
    SymmetryOperations,
]:
    """Apply the symmetry of a file to its atoms.

    Returns
    -------
    site : list of int
        For every position in the unit cell, the entry of the file.
    fractional : numpy.ndarray of shape (n, 3)
        Coordinates between 0 and 1.
    copies : list of set of int
        Numbers of the symmetry operations that lead to every position.
    warnings : list of str
        What is doubtful about the symmetry.
    operations : (rotations, translations)
        The operations that were applied.
    """
    results = [
        (*_apply(content.sites, content.cell, *operations), operations)
        for operations in content.operations
    ]
    if len(results) == 1:
        return results[0]
    # Several settings have the same name. Only one makes sense for the atoms.
    wrong = []
    for site, fractional, *_ in results:
        full = [
            k for k, i in enumerate(site) if content.sites[i].occupancy >= FULL
        ]
        numbers = np.array([content.sites[site[k]].number for k in full])
        wrong.append(
            count_impossible(
                numbers, fractional[full] @ content.cell, content.cell
            )
            if full
            else 0
        )
    good = [k for k, n in enumerate(wrong) if n == min(wrong)]
    site, fractional, copies, warnings, operations = results[good[0]]
    if len(good) > 1:
        warnings = [
            *warnings,
            "The file gives its symmetry only by name, and "
            f"{len(good)} settings of this space group suit the atoms. The "
            "first one was taken.",
        ]
    return site, fractional, copies, warnings, operations


def _apply(
    sites: Sequence[Site],
    cell: NDArray[np.float64],
    rotations: NDArray[np.int64],
    translations: NDArray[np.float64],
) -> tuple[list[int], NDArray[np.float64], list[set[int]], list[str]]:
    """Return the copies of all atoms under some operations."""
    owners, positions, sources, warnings = [], [], [], []
    for k, site in enumerate(sites):
        copies = rotations @ np.array(site.position) + translations
        copies, united, moved = _merge_copies(
            copies, cell, site.occupancy >= FULL
        )
        sources += united
        if moved > _SAME_COPY:
            warnings.append(
                f"{site.label} is {moved:.2f} Å away from its symmetry image. "
                "The two were merged into one atom on the symmetry element "
                "between them."
            )
        orders = {len(copies), len(rotations) // len(copies)}
        if site.multiplicity and site.multiplicity not in orders:
            text = (
                "The numbers of symmetry copies in the file do not agree with "
                "its symmetry operations."
            )
            if text not in warnings:
                warnings.append(text)
        owners += [k] * len(copies)
        positions.append(copies)
    return owners, np.concatenate(positions), sources, warnings


def _merge_copies(
    copies: NDArray[np.float64], cell: NDArray[np.float64], is_full: bool
) -> tuple[NDArray[np.float64], list[set[int]], float]:
    """Unite copies of one atom that symmetry puts at the same place.

    Returns
    -------
    copies : numpy.ndarray of shape (n, 3)
        Distinct positions, each the mean of what was united.
    united : list of set of int
        The copies that make up each of them.
    moved : float
        Largest distance (angstrom) between two united copies.
    """
    limit = _SAME_FULL_COPY if is_full else _SAME_COPY
    deltas = copies[:, np.newaxis] - copies
    deltas -= np.rint(deltas)
    distances = np.linalg.norm(deltas @ cell, axis=-1)
    left = np.ones(len(copies), dtype=bool)
    merged, united, moved = [], [], 0.0
    for k in range(len(copies)):
        if not left[k]:
            continue
        same = np.zeros(len(copies), dtype=bool)
        same[k] = True
        while True:
            grown = (distances[same] < limit).any(axis=0)
            if (grown == same).all():
                break
            same = grown
        left &= ~same
        merged.append(copies[k] - deltas[k, same].mean(axis=0))
        united.append(set(np.flatnonzero(same).tolist()))
        moved = max(moved, distances[np.ix_(same, same)].max())
    places = np.array(merged)
    places -= np.floor(places + 1e-9)
    return places, united, moved
