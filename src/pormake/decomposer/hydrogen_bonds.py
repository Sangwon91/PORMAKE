"""Hydrogen bonds that join the molecules of a crystal to a framework.

Only the geometry counts: how far donor and acceptor are apart, and how straight the
bond is. In the bond graph a hydrogen bond is a bond like others, from the hydrogen atom
to the acceptor. A hydrogen atom with two neighbors that are no metal atoms therefore
always means a hydrogen bond.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from ..assembly.contacts import touching_pairs
from .crystal import Crystal
from .elements import HYDROGEN, is_metal
from .graph import HOME, BondGraph, Cell, subtract

# Largest distance (angstrom) between the heavy atoms, and smallest angle (degrees) at
# the hydrogen atom, of strong and medium hydrogen bonds between N and O.
MAX_LENGTH = 3.1
MIN_ANGLE = 140.0

# Distances to hydrogen are too short in structures from X-rays, so that the hydrogen
# atom is taken at this distance (angstrom) from its donor.
_DONOR_HYDROGEN = 1.0

_NITROGEN, _OXYGEN = 7, 8


class HydrogenBond(NamedTuple):
    """A hydrogen bond between two molecules.

    Attributes
    ----------
    donor, hydrogen, acceptor : int
        Atoms of the crystal.
    image : (int, int, int)
        Cell of the acceptor relative to the hydrogen atom.
    length : float
        Distance between donor and acceptor (angstrom).
    """

    donor: int
    hydrogen: int
    acceptor: int
    image: Cell
    length: float


def is_hydrogen_bonded(
    graph: BondGraph, numbers: Sequence[int], i: int
) -> bool:
    """Return whether an atom is hydrogen between two atoms but metal atoms."""
    return (
        numbers[i] == HYDROGEN
        and sum(not is_metal(numbers[j]) for j, *_ in graph.neighbors[i]) > 1
    )


def find_hydrogen_bonds(crystal: Crystal) -> list[HydrogenBond]:
    """Return the hydrogen bonds between different molecules.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.

    Returns
    -------
    list of HydrogenBond
        One for each hydrogen atom, in the order of these.
    """
    graph, numbers = crystal.graph, crystal.atoms.numbers.tolist()
    cell, positions = crystal.atoms.cell.array, crystal.atoms.positions
    donors: dict[int, list[tuple[int, Cell]]] = {}
    for h, number in enumerate(numbers):
        if number == HYDROGEN and len(graph.neighbors[h]) == 1:
            ((d, image, _),) = graph.neighbors[h]
            if numbers[d] in (_NITROGEN, _OXYGEN):
                donors.setdefault(d, []).append((h, subtract(HOME, image)))
    polar = np.flatnonzero(np.isin(numbers, (_NITROGEN, _OXYGEN)))
    if not donors or len(polar) < 2:
        return []
    owner = {
        i: (k, inner)
        for k, piece in enumerate(graph.whole)
        for i, inner in piece.cells.items()
    }
    first, second, lengths, images = touching_pairs(
        positions[polar], cell, np.full(len(polar), MAX_LENGTH / 2)
    )
    best: dict[int, HydrogenBond] = {}
    for d, a, length, image in zip(
        polar[first].tolist(),
        polar[second].tolist(),
        lengths.tolist(),
        images.tolist(),
        strict=True,
    ):
        if d not in donors or not _accepts(graph, numbers, a):
            continue
        (k, inner), (other, there) = owner[d], owner[a]
        if k == other and subtract(there, image) == inner:
            # Both atoms belong to the same molecule.
            continue
        acceptor = positions[a] + np.array(image) @ cell - positions[d]
        for h, step in donors[d]:
            out = positions[h] + np.array(step) @ cell - positions[d]
            out *= _DONOR_HYDROGEN / np.linalg.norm(out)
            onward = acceptor - out
            cosine = -out @ onward / np.linalg.norm(onward) / _DONOR_HYDROGEN
            if np.degrees(np.arccos(np.clip(cosine, -1, 1))) < MIN_ANGLE:
                continue
            if h not in best or length < best[h].length:
                best[h] = HydrogenBond(d, h, a, subtract(image, step), length)
    return [best[h] for h in sorted(best)]


def _accepts(graph: BondGraph, numbers: Sequence[int], i: int) -> bool:
    """Return whether an atom has a pair of electrons to offer.

    Oxygen always has. Nitrogen has it with two neighbors, as in pyridine.
    """
    return numbers[i] == _OXYGEN or len(graph.neighbors[i]) < 3


def with_hydrogen_bonds(
    crystal: Crystal, found: Sequence[HydrogenBond]
) -> Crystal:
    """Return a crystal in which hydrogen bonds are bonds.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    found : list of HydrogenBond
        Result of :func:`find_hydrogen_bonds`.

    Returns
    -------
    Crystal
        A note tells how many there are.
    """
    lengths = [length for *_, length in found]
    types = crystal.bond_types
    return replace(
        crystal,
        bonds=np.vstack(
            [crystal.bonds, np.array([(h, a) for _, h, a, *_ in found])]
        ),
        bond_images=np.vstack(
            [crystal.bond_images, np.array([image for *_, image, _ in found])]
        ),
        bond_types=None if types is None else [*types, *["S"] * len(found)],
        notes=[
            *crystal.notes,
            f"{len(found)} hydrogen bonds were taken as connections, with "
            f"{min(lengths):.2f} to {max(lengths):.2f} Å between the atoms "
            "that they join.",
        ],
    )
