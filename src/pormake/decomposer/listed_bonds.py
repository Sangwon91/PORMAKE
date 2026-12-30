"""Bonds that a CIF file lists, compared with those from the distances.

Files with the types of their bonds usually list all of them, and these are better
than any rule: a joint that is stretched in a structure that was built is still a
bond. But a list can have gaps, and a single missing line gives other building units
and another net. So both sources are compared, and a warning names every pair of
atoms for which they disagree.
"""

from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence

import ase
import numpy as np
from ase.data import covalent_radii
from numpy.typing import NDArray

from .bonding import (
    BOND_SCALE,
    CONTACT_SCALE,
    Contact,
    OxygenChoice,
    find_bonds,
)
from .bonding import Bonds as InferredBonds
from .cif_file import CifStructure
from .elements import CARBON, HYDROGEN, is_metal
from .errors import DecompositionError
from .graph import Bond, Copy, add, subtract
from .options import Bonds
from .valence import find_missing_hydrogen

# Largest error (angstrom) of the bond lengths that a file gives.
_LENGTH_ERROR = 0.1


def choose_bonds(
    content: CifStructure,
    atoms: ase.Atoms,
    labels: Sequence[str],
    wanted: Bonds,
    warnings: list[str],
) -> tuple[
    NDArray[np.int64], NDArray[np.int64], list[str] | None, list[Contact]
]:
    """Find the bonds of a crystal from its file and the distances.

    Parameters
    ----------
    content : CifStructure
        What the file says.
    atoms : ase.Atoms
        The atoms of the crystal.
    labels : list of str
        Their names in the file.
    wanted : {"auto", "file", "distances"}
        See :func:`~pormake.decomposer.crystal.read_crystal`.
    warnings : list of str
        Gets a sentence for every disagreement.

    Returns
    -------
    ends : numpy.ndarray of int, shape (m, 2)
        The two atoms of each bond.
    images : numpy.ndarray of int, shape (m, 3)
        Cell of the second atom relative to the first.
    types : list of str or None
        Types of the bonds if they are from the file.
    contacts : list
        See :class:`~pormake.decomposer.bonding.Bonds`. A list that is used
        leaves none open.
    """
    found = find_bonds(atoms.numbers, atoms.positions, atoms.cell.array)
    by_distance = found.ends, found.images, None, found.contacts
    match wanted:
        case "distances":
            warnings.extend(found.competition_warnings(labels))
            return by_distance
        case "auto" | "file":
            listed, problem = _listed_bonds(content, atoms, labels)
    if problem:
        match wanted:
            case "file":
                raise DecompositionError(f"the file {problem}")
            case "auto":
                pass
        if content.bonds:
            warnings.append(
                f"The file {problem}. So its bonds were not used; they were "
                f"inferred from interatomic distances ({BOND_SCALE} times the "
                "covalent radii)."
            )
        warnings.extend(found.competition_warnings(labels))
        return by_distance

    lacking = _unlisted(found, listed)
    too_long = [
        bond
        for bond in listed
        if _length(atoms, bond)
        > CONTACT_SCALE * covalent_radii[atoms.numbers[list(bond[:2])]].sum()
    ]
    colliding: list[Bond] = []
    match wanted:
        case "file":
            added = []
            decision = ". Its list was used as it is."
        case "auto":
            lacking, colliding = _separate_collisions(atoms, listed, lacking)
            if found.competing:
                rejected = _unsupported(listed, lacking, found.competing)
                if rejected:
                    # A discarded oxygen cannot separate two metals. Repeat
                    # inference without it before filling gaps in the file.
                    found = find_bonds(
                        atoms.numbers,
                        atoms.positions,
                        atoms.cell.array,
                        excluded=rejected,
                    )
                    missing = _unlisted(found, listed)
                    lacking, colliding = _separate_collisions(
                        atoms, listed, missing
                    )
                kept = {
                    c.bond
                    for c in found.competing
                    if _one_way(*c.bond) in lacking
                }
                warnings.extend(found.competition_warnings(labels, added=kept))
            added = lacking
            decision = (
                ". The bond list seems to be incomplete, so they were treated "
                "as bonded."
            )
    refusal = (
        ", but already have all their bonds. They were not treated as bonded."
    )
    warnings.extend(
        "The file lists no bond between "
        f"{_name_pairs(atoms, labels, bonds)}, which are as close as "
        f"bonded atoms{outcome}"
        for bonds, outcome in ((lacking, decision), (colliding, refusal))
        if bonds
    )
    if too_long:
        warnings.append(
            "The file lists a bond between "
            f"{_name_pairs(atoms, labels, too_long)}, which are too far apart "
            "for a bond. They were still treated as bonded."
        )
    listed |= dict.fromkeys(added, "S")
    return (
        np.array([bond[:2] for bond in listed], dtype=int).reshape(-1, 2),
        np.array([bond[2] for bond in listed], dtype=int).reshape(-1, 3),
        list(listed.values()),
        [],
    )


def _unlisted(found: InferredBonds, listed: Collection[Bond]) -> list[Bond]:
    """Return inferred bonds absent from the file."""
    return [
        bond
        for i, j, image in zip(*found.ends.T, found.images, strict=True)
        if (bond := _one_way(i, j, image)) not in listed
    ]


def _separate_collisions(
    atoms: ase.Atoms, listed: Collection[Bond], missing: list[Bond]
) -> tuple[list[Bond], list[Bond]]:
    """Separate possible additions from contacts that already have partners."""
    if not missing:
        return [], []
    colliding = _find_collisions(atoms, listed, missing)
    return [bond for bond in missing if bond not in colliding], colliding


def _unsupported(
    listed: Collection[Bond], lacking: list[Bond], choices: list[OxygenChoice]
) -> set[Bond]:
    """Exclude an inferred oxygen when it or its evidence failed to survive."""
    merged = set(listed).union(lacking)
    rejected = set()
    for choice in choices:
        m, o, cell = choice.bond
        bond = _one_way(m, o, cell)
        if bond in listed:
            continue
        if (
            bond not in merged
            or any(_one_way(m, *key) in merged for key in choice.screened)
            or not any(
                _one_way(o, c, step) in merged
                and _one_way(m, c, add(cell, step)) not in merged
                for c, step in choice.anchors
            )
        ):
            rejected.add(choice.bond)
    return rejected


def _find_collisions(
    atoms: ase.Atoms, listed: Collection[Bond], lacking: Iterable[Bond]
) -> list[Bond]:
    """Return close pairs of atoms that are not bonded although they are close.

    Atoms of different blocks can be too close in a structure that was built. They
    differ from atoms whose bond is missing in the list: one of them already has all
    its bonds, or both have a neighbor in common, so that a bond would make a ring
    of three. Metal atoms can have any number of bonds.
    """
    around: list[set[Copy]] = [set() for _ in range(len(atoms))]
    for i, j, image in listed:
        around[i].add((j, image))
        around[j].add((i, subtract((0, 0, 0), image)))
    is_full = _find_full_atoms(atoms, listed)
    metal = [is_metal(n) for n in atoms.numbers.tolist()]
    return [
        (i, j, image)
        for i, j, image in lacking
        if is_full[i]
        or is_full[j]
        or (
            not (metal[i] or metal[j])
            and around[i] & {(k, add(image, step)) for k, step in around[j]}
        )
    ]


def _find_full_atoms(
    atoms: ase.Atoms, listed: Collection[Bond]
) -> NDArray[np.bool_]:
    """Return which hydrogen and carbon atoms need no more bonds."""
    ends = np.array([bond[:2] for bond in listed], dtype=int).reshape(-1, 2)
    vectors = np.array([_vector(atoms, bond) for bond in listed]).reshape(-1, 3)
    degrees = np.bincount(ends.ravel(), minlength=len(atoms))
    is_open = np.ones(len(atoms), dtype=bool)
    is_open[(atoms.numbers == HYDROGEN) & (degrees >= 1)] = False
    is_open[(atoms.numbers == CARBON) & (degrees >= 2)] = False
    for lack in find_missing_hydrogen(atoms.numbers, ends, vectors):
        is_open[lack.atom] = True
    return ~is_open


def _one_way(i: int, j: int, image: Iterable[int]) -> Bond:
    """Return a bond the same way whichever of its atoms comes first."""
    i, j = int(i), int(j)
    x, y, z = (int(step) for step in image)
    return min((i, j, (x, y, z)), (j, i, (-x, -y, -z)))


def _vector(atoms: ase.Atoms, bond: Bond) -> NDArray[np.float64]:
    """Return the vector from the first to the second atom of a bond."""
    i, j, image = bond
    step = np.array(image) @ atoms.cell.array
    vector: NDArray[np.float64] = atoms.positions[j] + step - atoms.positions[i]
    return vector


def _length(atoms: ase.Atoms, bond: Bond) -> float:
    """Return the length of a bond in angstrom."""
    return float(np.linalg.norm(_vector(atoms, bond)))


def _name_pairs(
    atoms: ase.Atoms, labels: Sequence[str], bonds: Iterable[Bond]
) -> str:
    """Name some pairs of atoms with their distances."""
    names = [
        f"{labels[bond[0]]} and {labels[bond[1]]} "
        f"({_length(atoms, bond):.2f} Å)"
        for bond in bonds
    ]
    more = f" and {len(names) - 4} more pairs" if len(names) > 4 else ""
    return ", ".join(names[:4]) + more


def _listed_bonds(
    content: CifStructure, atoms: ase.Atoms, labels: Iterable[str]
) -> tuple[dict[Bond, str], str | None]:
    """Return the bonds that a file lists, or why they cannot be used.

    Returns
    -------
    listed : dict
        The type of each bond ``(i, j, image)``.
    problem : str or None
        What is wrong with the list, as the rest of a sentence about the file.
    """
    if not content.bonds:
        return {}, "does not list the bonds of all atoms with their types"
    index = defaultdict(list)
    for k, label in enumerate(labels):
        index[label].append(k)
    listed = {}
    for a, b, image, length, kind in content.bonds:
        if len(index[a]) != 1 or len(index[b]) != 1:
            return {}, (
                f"lists a bond from {a} to {b}, but these labels do not name "
                "exactly one atom each"
            )
        bond = _one_way(index[a][0], index[b][0], image)
        if abs(_length(atoms, bond) - length) > _LENGTH_ERROR:
            return {}, (
                f"gives a length for {a}-{b} that is not their distance"
            )
        listed[bond] = kind
    return listed, None
