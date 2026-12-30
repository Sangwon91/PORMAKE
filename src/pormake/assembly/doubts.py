"""Say in words what speaks against a finished structure.

The builders write into ``info["doubts"]`` what they know of their blocks and bonds.
Overlapping atoms are looked for in the structure itself, because layers and nets get new
neighbors when they are stacked or put into each other.
"""

from typing import NamedTuple

import ase
import numpy as np
from numpy.typing import NDArray

from ..platform.ase_values import cell_of
from .cells import SAME_CONTACT
from .contacts import (
    CLASH_FRACTION,
    ClosePair,
    closest_contact,
    closest_pair,
    has_room,
    touching_pairs,
)
from .framework import Framework, bond_images_of, check_framework
from .owners import Owners, blocks_of, find_owners

# What the message about a cell in which no contacts are searched for says of it.
NO_ROOM = "is too small for its atoms"

# Elements whose atoms hold each other by hydrogen bonds, and the least distance
# (angstrom) between the hydrogen atom and the one that it is not bonded to.
_HYDROGEN_BONDED = frozenset({"N", "O", "F"})
_MIN_HYDROGEN_BOND = 1.5

# Even the bond in molecular hydrogen is this long (angstrom).
_H2_LENGTH = 0.74


class _Contacting(NamedTuple):
    """What :func:`~pormake.assembly.contacts.closest_contact` asks for."""

    atoms: ase.Atoms
    bonds: NDArray[np.int64]
    bond_images: NDArray[np.int64]
    blocks: NDArray[np.int64]
    lattices: dict[int, NDArray[np.float64]]


def find_doubts(framework: Framework) -> list[str]:
    """Describe the possible problems of a structure in words.

    Parameters
    ----------
    framework : Framework
        A framework produced by :class:`~pormake.assembly.builder.Builder` or
        :class:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder`, or a
        stacked or interpenetrated framework derived from one.

    Returns
    -------
    list of str
        One message for each problem: overlapping atoms (naming the closest
        pair); blocks whose shape does not suit their slots; inter-block bonds
        that are strained, strongly bent, too long or too short, or connect
        metal atoms to non-coordinating carbon atoms; and a unit cell not fully
        determined by the blocks. For blocks cut from crystals the list also
        names changes of partner element, which can be deliberate.
        The comparison counts the elements bonded to each atom. It cannot
        distinguish, for example, cis and trans positions of the same donors
        around a single metal atom.
        If the unit cell is too small for its atoms, the builder skips the
        contact search and warns that atoms may overlap. It still reports
        unusual lengths of bonds between blocks.
        If no overlap was found between blocks, check hydrogen atoms
        attached to heavier atoms even within a block. Report the closest
        pair if their separation is shorter than the bond in H2.
        An empty list means no problems were found.
        The builders log these same messages as warnings (for
        :meth:`PeriodicBuilder.build_all <pormake.rods_sheets.periodic_builder.PeriodicBuilder.build_all>`,
        those of the first framework).

    Raises
    ------
    ValueError
        If the framework does not come from a builder.
    """
    check_framework(framework)
    info = framework.info
    if "doubts" not in info or "min_contact" not in info:
        raise ValueError(
            "This framework does not come from a builder, so nothing is known "
            "about its blocks"
        )
    doubts = list(info["doubts"])
    # Builder names the block to blame for a cell without room.
    is_said = any(NO_ROOM in doubt for doubt in doubts)
    if info["min_contact"] < CLASH_FRACTION and not is_said:
        doubts.insert(0, describe_overlap(framework))
    elif not is_said and (warning := _hydrogen_overlap(framework)):
        doubts.insert(0, warning)
    return doubts


def _hydrogen_overlap(framework: Framework) -> str | None:
    """Name the closest pair of attached hydrogens closer than in H2, if any.

    The fit between blocks cannot see a clash inside a rigid linker. Check
    the finished positions separately so such a clash cannot steer the fit.
    """
    atoms = framework.atoms
    cell = cell_of(atoms)
    if not len(framework.bonds) or not has_room(len(atoms), cell):
        return None
    bonds = np.asarray(framework.bonds, dtype=int)
    hydrogen = atoms.numbers[bonds] == 1
    attached = np.unique(bonds[hydrogen & ~hydrogen[:, ::-1]])
    if len(attached) < 2:
        return None
    first, second, distances, _ = touching_pairs(
        atoms.positions[attached], cell, np.full(len(attached), _H2_LENGTH / 2)
    )
    if not distances.size:
        return None
    k = np.lexsort((second, first, distances.round(6)))[0]
    return (
        f"Hydrogen atoms {attached[first[k]]} and "
        f"{attached[second[k]]} overlap at {distances[k]:.2f} angstrom. "
        "Check their positions in the original structure."
    )


def describe_overlap(framework: Framework) -> str:
    """Say how close the closest atoms are, and which ones these are.

    If the cell has no room for the atoms, there are too many of these to name them.
    """
    if not has_room(len(framework.atoms), cell_of(framework.atoms)):
        return (
            f"The unit cell {NO_ROOM}: the building blocks lie on top of each "
            "other. They do not suit the net, and the structure is not usable."
        )
    text = (
        f"Atoms overlap: the closest are at {100 * framework.info['min_contact']:.0f}% "
        "of their van der Waals distance."
    )
    if _is_of_crystal(framework):
        text += " The crystal that it was made from has atoms as close as that."
    owners = find_owners(framework)
    pair = None if owners is None else _find_closest(framework, owners)
    if owners is None or pair is None:
        return text
    located = framework.info["located_bbs"]
    first, second = (
        f"{framework.atoms.symbols[i]} of {blocks_of(located[owners.slots[i]])[0].name}"
        for i in (pair.first, pair.second)
    )
    if pair.first == pair.second:
        second = "its own image in another cell"
    text += (
        f" These are {first} and {second}, {pair.distance:.2f} angstrom apart (atoms "
        f"{pair.first} and {pair.second})."
    )
    if _may_be_hydrogen_bond(framework, pair):
        text += " It may be a hydrogen bond, which can be this short."
    return text


def _is_of_crystal(framework: Framework) -> bool:
    """Tell whether the crystal had such close atoms before anything was exchanged."""
    contact = framework.info["min_contact"]
    return bool(
        framework.info.get("crystal_contact", 1.0) <= contact + SAME_CONTACT
    )


def measure_contact(framework: Framework) -> float:
    """Return the closest contact, as ``info["min_contact"]`` has it.

    Raises
    ------
    ValueError
        If nobody knows which blocks the atoms belong to.
    """
    owners = find_owners(framework)
    if owners is None:
        raise ValueError("it is not known which blocks the atoms belong to")
    return closest_contact(*_with_whole_blocks(framework, owners))


def _find_closest(framework: Framework, owners: Owners) -> ClosePair | None:
    """Find the two atoms that ``info["min_contact"]`` is about."""
    return closest_pair(*_with_whole_blocks(framework, owners))


def _with_whole_blocks(framework: Framework, owners: Owners) -> _Contacting:
    """Return what the search for contacts asks for, with no block cut by the cell."""
    atoms = framework.atoms.copy()
    cells = owners.joined(framework, np.zeros((len(atoms), 3), dtype=int))
    atoms.positions += cells @ atoms.cell.array
    first, second = np.reshape(framework.bonds, (-1, 2)).astype(int).T
    return _Contacting(
        atoms,
        framework.bonds,
        bond_images_of(framework) + cells[first] - cells[second],
        owners.parts,
        {
            part: rows @ atoms.cell.array
            for part, rows in owners.lattices.items()
        },
    )


def _may_be_hydrogen_bond(framework: Framework, pair: ClosePair) -> bool:
    """Tell whether one is a hydrogen atom on N, O or F and the other one of these."""
    symbols = framework.atoms.symbols
    if pair.distance < _MIN_HYDROGEN_BOND:
        return False
    bonds = np.reshape(framework.bonds, (-1, 2))
    for hydrogen, other in (
        (pair.first, pair.second),
        (pair.second, pair.first),
    ):
        if symbols[hydrogen] == "H" and symbols[other] in _HYDROGEN_BONDED:
            partners = bonds[(bonds == hydrogen).any(axis=1)].ravel()
            return any(symbols[i] in _HYDROGEN_BONDED for i in partners)
    return False
