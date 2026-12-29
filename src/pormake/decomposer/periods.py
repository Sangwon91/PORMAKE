"""Find the true period of rods and sheets.

The unit cell of a file may hold several periods of a rod, because it is a
supercell or a centered one. The block of a rod is one period of it, so the cell has
to be made smaller before the rod is cut out.
"""

import dataclasses
from collections import Counter
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .crystal import Crystal
from .graph import Bond, Cell, lattice_basis
from .units import Part

# Atoms closer than this (angstrom) to the place of an equal one after a
# translation count as its copies. Files have about three decimals.
_SAME_PLACE = 0.05

# A translation in units of the cell vectors, and for every atom the position of its
# image there.
type _Translation = tuple[NDArray[np.float64], NDArray[np.int64]]


def with_shortest_periods(
    crystal: Crystal, parts: Sequence[Part]
) -> tuple[Crystal, int]:
    """Return frameworks with rods or sheets in their smallest cell.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    parts : list of Part
        Its frameworks, taken apart.

    Returns
    -------
    crystal : Crystal
        The atoms of the frameworks in a primitive cell, or the given crystal if
        there are no rods and sheets or its cell is primitive.
    n_cells : int
        How many of its cells are as large as one of the given crystal.
    """
    if not any(f.rank for part in parts for f in part.fragments):
        return crystal, 1
    atoms = np.array(sorted(i for part in parts for i in part.piece.cells))
    translations = _translations(crystal, atoms)
    n_cells = len(translations)
    if n_cells == 1:
        return crystal, 1
    # The vectors of the finer lattice, in units of the given one.
    whole = [
        tuple(np.rint(vector * n_cells).astype(int).tolist())
        for vector, _ in translations
    ]
    corners = (n_cells * np.eye(3, dtype=int)).tolist()
    basis = np.array(lattice_basis([*map(tuple, corners), *whole])) / n_cells
    if not np.isclose(np.linalg.det(basis) * n_cells, 1.0):
        return crystal, 1
    smaller = _in_cell(crystal, atoms, basis, translations)
    return (crystal, 1) if smaller is None else (smaller, n_cells)


def _translations(
    crystal: Crystal, atoms: NDArray[np.int64]
) -> list[_Translation]:
    """Return the translations within a cell that map all atoms onto others.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    atoms : numpy.ndarray of int
        The atoms that count.

    Returns
    -------
    list of (numpy.ndarray, numpy.ndarray)
        Each translation in units of the cell vectors, and for every atom of
        ``atoms`` the position of its image there. Translations that differ by a
        cell vector count once.
    """
    cell = crystal.atoms.cell.array
    scaled = crystal.atoms.positions[atoms] @ np.linalg.inv(cell)
    tree = cKDTree(_wrapped(scaled), boxsize=1.0)
    kinds = crystal.atoms.numbers[atoms]

    def images(
        some: NDArray[np.int64] | slice, vector: NDArray[np.float64]
    ) -> tuple[NDArray[np.int64] | None, NDArray[np.float64]]:
        """Return where some atoms go, and how far that is from an atom."""
        _, image = tree.query(_wrapped(scaled[some] + vector))
        gaps = scaled[some] + vector - scaled[image]
        gaps -= np.rint(gaps)
        fits = (kinds[image] == kinds[some]).all() and (
            np.linalg.norm(gaps @ cell, axis=1).max() < _SAME_PLACE
        )
        return image if fits else None, gaps

    found = [(np.zeros(3), np.arange(len(atoms)))]
    # One atom and its equals give all candidates.
    counts = Counter(kinds.tolist())
    rare = np.flatnonzero(kinds == min(counts, key=lambda n: (counts[n], n)))
    for other in rare[1:]:
        vector = scaled[other] - scaled[rare[0]]
        # A few atoms are enough to discard most of them.
        if images(slice(0, 8), vector)[0] is None:
            continue
        image, gaps = images(slice(None), vector)
        if image is not None and len(np.unique(image)) == len(image):
            found.append((vector - gaps.mean(axis=0), image))
    return found


def _wrapped(scaled: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return fractional coordinates from 0 to below 1."""
    scaled = scaled - np.floor(scaled)
    # A tiny negative number is rounded up to exactly 1.
    return np.where(scaled >= 1.0, 0.0, scaled)


def _in_cell(
    crystal: Crystal,
    atoms: NDArray[np.int64],
    basis: NDArray[np.float64],
    translations: Sequence[_Translation],
) -> Crystal | None:
    """Return some atoms of a crystal in a cell that holds each once.

    Returns
    -------
    Crystal or None
        ``None`` if atoms at the same place are bonded differently.
    """
    inverse = np.linalg.inv(basis)
    images = np.array([image for _, image in translations])
    first = images.min(axis=0)
    kept = np.unique(first)
    scaled = crystal.atoms.positions[atoms] @ np.linalg.inv(
        crystal.atoms.cell.array
    )
    # From the atom that is kept to each of its copies, in new cells.
    steps = np.rint((scaled - scaled[first]) @ inverse).astype(int)
    index = {int(i): k for k, i in enumerate(atoms)}
    number = {int(k): n for n, k in enumerate(kept)}

    def moved(i: int, j: int, image: Cell) -> Bond:
        """Return a pair of atoms in terms of those that are kept."""
        a, b = index[i], index[j]
        cell = np.rint(np.array(image) @ inverse).astype(int)
        cell = tuple((cell + steps[b] - steps[a]).tolist())
        a, b = number[int(first[a])], number[int(first[b])]
        back = (b, a, tuple(-n for n in cell))
        return min((a, b, cell), back)

    bonds: Counter[Bond] = Counter()
    types: dict[Bond, str] = {}
    conflicts = set()
    for k, (i, j) in enumerate(crystal.bonds.tolist()):
        if i in index and j in index:
            bond = moved(i, j, crystal.bond_images[k].tolist())
            bonds[bond] += 1
            if crystal.bond_types is not None:
                label = crystal.bond_types[k]
                if types.setdefault(bond, label) != label:
                    conflicts.add(bond)
    if set(bonds.values()) - {len(translations)}:
        return None
    contacts = {
        moved(i, j, image): distance
        for i, j, image, distance in crystal.contacts
        if i in index and j in index
    }
    notes = list(crystal.warnings)
    if conflicts:
        notes.append(
            f"The file gives different bond types for copies of the same "
            f"bond in {len(conflicts)} places. The smaller cell keeps the "
            "first type listed for each."
        )
    chosen = atoms[kept]
    smaller = crystal.atoms[chosen]
    smaller.set_cell(basis @ crystal.atoms.cell.array)
    return dataclasses.replace(
        crystal,
        atoms=smaller,
        warnings=notes,
        bonds=np.array([(a, b) for a, b, _ in bonds]).reshape(-1, 2),
        bond_images=np.array([cell for *_, cell in bonds]).reshape(-1, 3),
        bond_types=[types[bond] for bond in bonds] if types else None,
        labels=[crystal.labels[i] for i in chosen],
        occupancies=crystal.occupancies[chosen],
        contacts=[
            (a, b, cell, distance)
            for (a, b, cell), distance in contacts.items()
        ],
    )
