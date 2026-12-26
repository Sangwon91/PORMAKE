"""Say in words what speaks against a finished structure.

The builders write into ``info["doubts"]`` what they know of their blocks and bonds.
Overlapping atoms are looked for in the structure itself, because layers and nets get new
neighbors when they are stacked or put into each other.
"""

import numpy as np

from .contacts import CLASH_FRACTION, ClosePair, closest_pair
from .framework import Framework, bond_images_of
from .owners import Owners, blocks_of, find_owners

# Elements whose atoms hold each other by hydrogen bonds, and the least distance
# (angstrom) between the hydrogen atom and the one that it is not bonded to.
_HYDROGEN_BONDED = frozenset({"N", "O", "F"})
_MIN_HYDROGEN_BOND = 1.5


def find_doubts(framework: Framework) -> list[str]:
    """Say in words what speaks against a structure.

    Parameters
    ----------
    framework : Framework
        A framework made by :class:`~pormake.assembly.builder.Builder` or
        :class:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder`, or layers or nets
        made of one.

    Returns
    -------
    list of str
        One text for each problem: overlapping atoms, with the two that are closest;
        blocks of the wrong shape; bonds between blocks that are strained, strongly bent,
        too long or too short, or that join metal atoms to carbon atoms which do not bind
        them; and a cell that the blocks do not determine. An empty list means that
        nothing was found. The builders log the same as warnings, of
        :meth:`PeriodicBuilder.build_all
        <pormake.rods_sheets.periodic_builder.PeriodicBuilder.build_all>` those of the
        first framework.

    Raises
    ------
    ValueError
        If the framework does not come from a builder.
    """
    info = framework.info
    if "doubts" not in info or "min_contact" not in info:
        raise ValueError(
            "This framework does not come from a builder, so nothing is known "
            "about its blocks"
        )
    doubts = list(info["doubts"])
    # It is 0 if the cell has no room for the atoms, and one of the doubts says so.
    if 0 < info["min_contact"] < CLASH_FRACTION:
        doubts.insert(0, _describe_overlap(framework))
    return doubts


def _describe_overlap(framework: Framework) -> str:
    """Say how close the closest atoms are, and which ones these are."""
    text = (
        f"Atoms overlap: the closest are at {100 * framework.info['min_contact']:.0f}% "
        "of their van der Waals distance."
    )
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
        text += " It can be a hydrogen bond, which needs no more room."
    return text


def _find_closest(framework: Framework, owners: Owners) -> ClosePair | None:
    """Find the two atoms that ``info["min_contact"]`` is about."""
    atoms = framework.atoms.copy()
    cells = owners.joined(framework, np.zeros((len(atoms), 3), dtype=int))
    atoms.positions += cells @ atoms.cell.array
    first, second = np.reshape(framework.bonds, (-1, 2)).astype(int).T
    return closest_pair(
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
