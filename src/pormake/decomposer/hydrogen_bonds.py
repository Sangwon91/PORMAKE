"""Hydrogen bonds that join the molecules of a crystal to a framework.

Only the geometry counts: how far donor and acceptor are apart, and how straight the
bond is. In the bond graph a hydrogen bond is a bond like others, from the hydrogen atom
to the acceptor. A hydrogen atom with two neighbors that are no metal atoms therefore
always means a hydrogen bond.
"""

from dataclasses import replace

import numpy as np

from ..assembly.contacts import touching_pairs
from .elements import HYDROGEN, is_metal
from .graph import HOME, subtract

# Largest distance (angstrom) between the heavy atoms, and smallest angle (degrees) at
# the hydrogen atom, of strong and medium hydrogen bonds between N and O.
MAX_LENGTH = 3.1
MIN_ANGLE = 140.0

# Distances to hydrogen are too short in structures from X-rays, so that the hydrogen
# atom is taken at this distance (angstrom) from its donor.
_DONOR_HYDROGEN = 1.0

_NITROGEN, _OXYGEN = 7, 8


def is_hydrogen_bonded(graph, numbers, i):
    """Return whether an atom is hydrogen between two atoms but metal atoms."""
    return (
        numbers[i] == HYDROGEN
        and sum(not is_metal(numbers[j]) for j, *_ in graph.neighbors[i]) > 1
    )


def find_hydrogen_bonds(crystal):
    """Return the hydrogen bonds between different molecules.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.

    Returns
    -------
    list of (int, int, int, tuple, float)
        Donor, hydrogen atom and acceptor, the image of the acceptor relative to
        the hydrogen atom, and the distance between donor and acceptor.
    """
    graph, numbers = crystal.graph, crystal.atoms.numbers.tolist()
    cell, positions = crystal.atoms.cell.array, crystal.atoms.positions
    donors = {}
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
    best = {}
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
            if h not in best or length < best[h][4]:
                best[h] = d, h, a, subtract(image, step), length
    return [best[h] for h in sorted(best)]


def _accepts(graph, numbers, i):
    """Return whether an atom has a pair of electrons to offer.

    Oxygen always has. Nitrogen has it with two neighbors, as in pyridine.
    """
    return numbers[i] == _OXYGEN or len(graph.neighbors[i]) < 3


def with_hydrogen_bonds(crystal, found):
    """Return a crystal in which hydrogen bonds are bonds.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    found : list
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
        bonds=np.vstack([crystal.bonds, [(h, a) for _, h, a, *_ in found]]),
        bond_images=np.vstack(
            [crystal.bond_images, [image for *_, image, _ in found]]
        ),
        bond_types=None if types is None else [*types, *["S"] * len(found)],
        notes=[
            *crystal.notes,
            f"{len(found)} hydrogen bonds were taken as connections, with "
            f"{min(lengths):.2f} to {max(lengths):.2f} Å between the atoms "
            "that they join.",
        ],
    )
