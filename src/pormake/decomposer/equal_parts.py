"""Find out whether two sets of positions are the same part of a crystal.

If a file lists both positions of a disordered part as if they were always there, it does
not matter which of the two is taken.
"""

from collections import defaultdict
from collections.abc import Collection, Hashable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .elements import HYDROGEN
from .positions import Positions

# Two parts are equal if their atoms are up to this many bonds away.
_ROUNDS = 8


def find_equal_atoms(
    positions: Positions, region: Sequence[int], chosen: Collection[int]
) -> dict[int, int] | None:
    """Return atoms that stand for all those that were left out.

    Parameters
    ----------
    positions : Positions
        All positions of the crystal.
    region : list of int
        Those among which was chosen.
    chosen : set of int
        Those of them that stay.

    Returns
    -------
    dict or None
        Maps every atom that was left out to one that was chosen. ``None`` if it
        matters which ones are taken. Hydrogen atoms do not count.
    """
    twins = _find_twins(positions, region, chosen)
    if twins is None:
        twins = _find_equal_part(positions, region, chosen)
    return twins


def _find_twins(
    positions: Positions, region: Sequence[int], chosen: Collection[int]
) -> dict[int, int] | None:
    """Return atoms that stand for all those that were left out.

    If a file lists both positions of a disordered atom as if they were
    there at the same time, it does not matter which one is taken, as long
    as those that stay have all the bonds of the others.

    Returns
    -------
    dict or None
        Maps every atom that was left out to one that was chosen. ``None``
        if there is not one for each, or if the file says that some of the
        atoms are missing in some unit cells. Hydrogen atoms do not count.
    """
    if any(map(positions.is_partial, region)):
        return None
    twins: dict[int, int] = {}
    for i in region:
        if i in chosen or positions.numbers[i] == HYDROGEN:
            continue
        closest = [
            (distance, j)
            for j, _, distance, _ in positions.near[i]
            if j in chosen and positions.numbers[j] == positions.numbers[i]
        ]
        if not closest:
            return None
        twins[i] = min(closest)[1]
    if len(set(twins.values())) < len(twins):
        return None
    for i, twin in twins.items():
        bonds = {twins.get(j, j) for j in positions.partners(i, twins)}
        if not bonds - {twin} <= set(positions.partners(twin, twins)):
            return None
    return twins


def _find_equal_part(
    positions: Positions, region: Sequence[int], chosen: Collection[int]
) -> dict[int, int] | None:
    """Return chosen atoms for those left out if both make up the same part.

    A ring that is turned over puts a sulfur atom where a carbon atom was.
    If a file lists both ways in full, the two parts consist of the same
    atoms with the same bonds, and hold the same atoms around them.

    Returns
    -------
    dict or None
        See :func:`_find_twins`.
    """
    if any(map(positions.is_partial, region)):
        return None
    heavy = [i for i in region if positions.numbers[i] != HYDROGEN]
    gone = {i for i in heavy if i not in chosen}
    elements = set(positions.numbers[list(gone)].tolist())
    part = {
        i for i in heavy if i in chosen and positions.numbers[i] in elements
    }
    names: dict[Hashable, int] = {}
    here, around = _sort_by_surroundings(positions, part, gone, names)
    left, around_left = _sort_by_surroundings(positions, gone, part, names)
    if (
        around != around_left
        or here.keys() != left.keys()
        or any(len(here[key]) != len(left[key]) for key in here)
    ):
        return None
    twins: dict[int, int] = {}
    for key, atoms in left.items():
        gaps = (
            positions.fractional[atoms, np.newaxis]
            - positions.fractional[here[key]]
        )
        gaps = (gaps - np.rint(gaps)) @ positions.cell
        _, order = linear_sum_assignment(np.linalg.norm(gaps, axis=-1))
        twins |= {i: here[key][k] for i, k in zip(atoms, order, strict=True)}
    return twins


def _sort_by_surroundings(
    positions: Positions,
    part: set[int],
    others: Collection[int],
    names: dict[Hashable, int],
) -> tuple[dict[int, list[int]], set[int]]:
    """Sort atoms by their elements and those up to a few bonds away.

    Parameters
    ----------
    part : set of int
        The atoms to sort.
    others : set of int
        Atoms that are there instead of them.
    names : dict
        Numbers the surroundings, and grows with new ones. Groups with the
        same `names` can be compared.

    Returns
    -------
    groups : dict
        Lists of atoms with the same surroundings.
    around : set of int
        The atoms that hold the part.
    """
    bonds = {
        i: [j for j in positions.partners(i, part) if j not in others]
        for i in part
    }
    around = {j for near in bonds.values() for j in near} - part
    # Atoms outside of the part have the element with a minus sign.
    colors = {
        i: names.setdefault(int(positions.numbers[i]), len(names))
        for i in bonds
    }
    for _ in range(_ROUNDS):
        colors = {
            i: names.setdefault(
                (
                    colors[i],
                    *sorted(
                        colors.get(j, -int(positions.numbers[j]))
                        for j in bonds[i]
                    ),
                ),
                len(names),
            )
            for i in bonds
        }
    groups = defaultdict(list)
    for i in sorted(bonds):
        groups[colors[i]].append(i)
    return groups, around
