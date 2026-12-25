"""Crystals as atoms with bonds that carry their image.

:func:`read_crystal` turns a CIF file, an :class:`ase.Atoms` object or a
:class:`~pormake.assembly.framework.Framework` into a :class:`Crystal`: one arrangement of
atoms that can exist, all bonds between them, and a record of everything in the
file that is not part of it.
"""

from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import ase
import numpy as np
from ase.data import chemical_symbols

from ..assembly.framework import Framework
from .bonding import find_bonds
from .cif_file import read_cif
from .common_symmetry import PositionSymmetry
from .disorder import FULL, choose_arrangement, count_impossible
from .errors import DecompositionError
from .graph import BondGraph
from .listed_bonds import choose_bonds
from .options import check_options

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
        Its element, empty if it is unknown.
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
    bonds: np.ndarray
    bond_images: np.ndarray
    bond_types: list | None = None
    labels: list = field(default_factory=list)
    occupancies: np.ndarray | None = None
    set_aside: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    contacts: list = field(default_factory=list)

    def __post_init__(self):
        """Fill in what the source does not give."""
        if not self.labels:
            self.labels = [
                f"{symbol}{k}" for k, symbol in enumerate(self.atoms.symbols)
            ]
        if self.occupancies is None:
            self.occupancies = np.ones(len(self.atoms))

    @cached_property
    def graph(self):
        """BondGraph: The atoms and bonds without coordinates."""
        return BondGraph(len(self.atoms), self.bonds, self.bond_images)

    @cached_property
    def bond_vectors(self):
        """numpy.ndarray of shape (m, 3): First to second atom of each bond."""
        i, j = self.bonds.T
        positions = self.atoms.positions
        return (
            positions[j]
            + self.bond_images @ self.atoms.cell.array
            - positions[i]
        )

    def __repr__(self):
        """Return the name, the formula and the number of bonds."""
        return (
            f"Crystal: {self.name}, {self.atoms.symbols.get_chemical_formula()}"
            f", {len(self.bonds)} bonds"
        )


def read_crystal(source, *, block=None, bonds="auto", name=None):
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
    if isinstance(source, Crystal):
        return source
    if isinstance(source, Framework):
        return _right_handed(_from_framework(source, bonds, name))
    if isinstance(source, ase.Atoms):
        return _right_handed(_from_atoms(source, bonds, name))
    if isinstance(source, (str, Path)):
        return _from_cif(Path(source), block, bonds, name)
    raise TypeError(
        "a crystal is read from a CIF file, ase.Atoms or a Framework, not "
        f"from {type(source).__name__}"
    )


def _right_handed(crystal):
    """Turn around the cell vectors of a crystal if they are left-handed."""
    if np.linalg.det(crystal.atoms.cell.array) < 0:
        crystal.atoms.set_cell(-crystal.atoms.cell.array)
        crystal.bond_images = -crystal.bond_images
        crystal.contacts = [
            (i, j, tuple(-x for x in image), distance)
            for i, j, image, distance in crystal.contacts
        ]
    return crystal


def _from_framework(framework, bonds, name):
    """Return a framework built by PORMAKE as a crystal."""
    atoms = framework.atoms.copy()
    if bonds == "distances" or framework.bond_images is None:
        return _from_atoms(atoms, "distances", name or "framework")
    return Crystal(
        name or "framework",
        atoms,
        np.array(framework.bonds, dtype=int).reshape(-1, 2),
        framework.bond_images.copy(),
        list(framework.bond_types),
    )


def _from_atoms(atoms, bonds, name):
    """Return a periodic structure as a crystal."""
    if bonds == "file":
        raise DecompositionError("ase.Atoms have no bonds to be taken over")
    if not atoms.pbc.all() or abs(atoms.cell.volume) < 1.0:
        raise DecompositionError(
            "the structure does not repeat in all three directions, so it is "
            "no crystal"
        )
    if (atoms.numbers == 0).any():
        raise DecompositionError("the structure contains atoms of no element")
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
    found = find_bonds(atoms.numbers, atoms.positions, atoms.cell.array)
    return Crystal(
        name or atoms.info.get("name") or "crystal",
        atoms,
        found.ends,
        found.images,
        labels=[labels[i] for i in arrangement.kept],
        set_aside=arrangement.set_aside,
        warnings=arrangement.warnings,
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

    kept: np.ndarray
    set_aside: list
    warnings: list
    conflicts: list


def _arrange(
    numbers,
    fractional,
    cell,
    occupancies,
    groups,
    labels,
    copies=None,
    symmetry=None,
):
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


def _from_cif(path, block, bonds, name):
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
    atoms = ase.Atoms(
        numbers=[sites[site[i]].number for i in kept],
        scaled_positions=fractional[kept],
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
            "were counted as present, their occupancies are in brackets: "
            + ", ".join(partial[:8])
            + more
            + "."
        )
    return crystal


# Symmetry.


def _expand(content):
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


def _apply(sites, cell, rotations, translations):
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
                f"{site.label} is {moved:.2f} Å away from its own copy. They "
                "were taken as one atom on the symmetry element between them."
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


def _merge_copies(copies, cell, is_full):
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
    merged = np.array(merged)
    merged -= np.floor(merged + 1e-9)
    return merged, united, moved
