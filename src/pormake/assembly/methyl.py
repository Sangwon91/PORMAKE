"""Turn methyl groups out of the way of other atoms.

A methyl group turns freely about its bond, so where its hydrogen atoms are in
the file of a building block means little. Two linkers that lie alike may have
theirs in different places, and where several methyl groups meet, as in the
windows of ZIF-8, hydrogen atoms would come as close as 1.4 angstrom.
"""

from collections.abc import Iterable, Mapping
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from .choice import first_lowest
from .contacts import clash_radii, touching_pairs
from .edge_ends import Blocks, filled
from .twist import CLASH_WEIGHT

# Angles (degrees) to try. The group looks the same after 120 degrees, and
# small turns come first, since the first of equally good ones is taken.
ANGLES = np.array(sorted(range(-55, 65, 5), key=abs))
MAX_SWEEPS = 5
# A group of one block is that of another one if its carbon atom is this close
# (angstrom). Caps keep the atoms of the linker where they are.
SAME_CARBON = 0.1


class Methyl(NamedTuple):
    """The atoms of a methyl group.

    Attributes
    ----------
    parent, atom : int
        The atom that the group hangs on, and its carbon atom.
    light : list of int
        Its three hydrogen atoms.
    """

    parent: int
    atom: int
    light: list[int]


class PlacedMethyl(NamedTuple):
    """A :class:`Methyl` of one of several blocks.

    Attributes
    ----------
    slot : int
        The place of the block in the list of all.
    parent, atom, light
        As for :class:`Methyl`, but counted through all blocks.
    """

    slot: int
    parent: int
    atom: int
    light: NDArray[np.int64]


class PlacedMethyls(NamedTuple):
    """The methyl groups and the atoms of placed blocks.

    Attributes
    ----------
    groups : list of PlacedMethyl
        At least one.
    starts : dict
        The number of the first atom of each block.
    positions : numpy.ndarray of shape (n, 3)
        Those of all atoms, connection points included.
    numbers : numpy.ndarray of int, shape (n,)
        Their atomic numbers.
    """

    groups: list[PlacedMethyl]
    starts: dict[int, int]
    positions: NDArray[np.float64]
    numbers: NDArray[np.int64]


def find_methyls(bb: BuildingBlock) -> list[Methyl]:
    """Return the methyl groups of a building block.

    Returns
    -------
    list of Methyl
        Other elements with three hydrogen atoms count too, but no hydrogen
        atom that has another bond.
    """
    numbers = bb.atoms.numbers
    bonded: list[list[int]] = [[] for _ in numbers]
    for i, j in np.asarray(bb.bonds, dtype=int).reshape(-1, 2).tolist():
        bonded[i].append(j)
        bonded[j].append(i)
    found = []
    for atom, others in enumerate(bonded):
        light = [i for i in others if numbers[i] == 1 and len(bonded[i]) == 1]
        if len(light) == 3 and len(others) == 4:
            (parent,) = set(others) - set(light)
            # The one next to a connection point may be bonded to anything.
            if numbers[parent] > 0:
                found.append(Methyl(parent, atom, light))
    return found


def follow_methyls(bb: BuildingBlock, other: BuildingBlock) -> None:
    """Turn the methyl groups of a placed block like those in the same places.

    Parameters
    ----------
    bb : BuildingBlock
        The block. It is modified.
    other : BuildingBlock
        A block that it takes the place of, or a part of it. Groups that this
        one does not have stay as they are.
    """
    methyls = find_methyls(bb)
    others = find_methyls(other) if methyls else []
    if not others:
        return
    there = other.atoms.positions
    centers = there[[atom for _, atom, _ in others]]
    for _, atom, light in methyls:
        distances = np.linalg.norm(centers - bb.atoms.positions[atom], axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] < SAME_CARBON:
            bb.atoms.positions[light] = there[others[nearest][2]]


def gather_methyls(bbs: Blocks) -> PlacedMethyls | None:
    """List the methyl groups and the atoms of placed blocks.

    Parameters
    ----------
    bbs : list of BuildingBlock or None

    Returns
    -------
    PlacedMethyls or None
        ``None`` if no block has a methyl group.
    """
    known: dict[tuple[bytes, bytes], list[Methyl]] = {}
    methyls: list[PlacedMethyl] = []
    starts: dict[int, int] = {}
    n_atoms = 0
    for slot, bb in enumerate(bbs):
        if bb is None:
            continue
        key = bb.atoms.numbers.tobytes(), np.asarray(bb.bonds).tobytes()
        if key not in known:
            known[key] = find_methyls(bb)
        starts[slot] = n_atoms
        methyls += [
            PlacedMethyl(
                slot, parent + n_atoms, atom + n_atoms, np.add(light, n_atoms)
            )
            for parent, atom, light in known[key]
        ]
        n_atoms += len(bb.atoms)
    if not methyls:
        return None
    present = [filled(bbs, slot) for slot in starts]
    positions = np.concatenate([bb.atoms.positions for bb in present])
    numbers = np.concatenate([bb.atoms.numbers for bb in present])
    return PlacedMethyls(methyls, starts, positions, numbers)


def moved_blocks(
    bbs: Blocks,
    slots: Iterable[int],
    starts: Mapping[int, int],
    positions: NDArray[np.float64],
) -> dict[int, BuildingBlock]:
    """Return copies of some blocks with other positions of their atoms.

    The other parameters are those that :func:`gather_methyls` takes and returns.
    """
    result = {}
    for slot in slots:
        result[slot] = filled(bbs, slot).copy()
        rows = slice(starts[slot], starts[slot] + len(result[slot].atoms))
        result[slot].atoms.set_positions(positions[rows])
    return result


def turn_methyls(
    bbs: Blocks, cell: NDArray[np.float64]
) -> dict[int, BuildingBlock]:
    """Turn the methyl groups that overlap with other atoms.

    Parameters
    ----------
    bbs : list of BuildingBlock or None
        Placed blocks. They are not modified.
    cell : numpy.ndarray of shape (3, 3)
        Unit cell of the structure.

    Returns
    -------
    dict
        Maps the places in the list whose blocks changed to new ones.
    """
    found = gather_methyls(bbs)
    if found is None:
        return {}
    methyls, starts, positions, numbers = found
    radii = np.where(numbers > 0, clash_radii(numbers), 0.0)
    around = _find_neighbors(positions, numbers, radii, cell, methyls)

    changed = set()
    for _ in range(MAX_SWEEPS):
        settled = True
        for (slot, parent, atom, light), (others, shifts) in zip(
            methyls, around, strict=True
        ):
            if not others.size:
                continue
            tried = _turned(positions, parent, atom, light)
            there = np.tile(positions[others] + shifts, (len(tried), 1, 1))
            for n, own in enumerate(light):
                # Its images turn with the group.
                same = others == own
                there[:, same] = tried[:, [n]] + shifts[same]
            distances = np.linalg.norm(
                tried[:, :, np.newaxis] - there[:, np.newaxis], axis=-1
            )
            limits = radii[light][:, np.newaxis] + radii[others]
            costs = CLASH_WEIGHT * np.sum(
                np.maximum(1 - distances / limits, 0.0) ** 2, axis=(1, 2)
            )
            best = first_lowest(costs)
            if best:
                positions[light] = tried[best]
                changed.add(slot)
                settled = False
        if settled:
            break

    return moved_blocks(bbs, changed, starts, positions)


def _turned(
    positions: NDArray[np.float64],
    parent: int,
    atom: int,
    light: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Return the hydrogen atoms of a group at all angles that are tried."""
    axis = positions[atom] - positions[parent]
    axis = axis / np.linalg.norm(axis)
    arms = positions[light] - positions[atom]
    along = np.outer(arms @ axis, axis)
    across = arms - along
    angles = np.radians(ANGLES)[:, np.newaxis, np.newaxis]
    turned: NDArray[np.float64] = (
        positions[atom]
        + along
        + np.cos(angles) * across
        + np.sin(angles) * np.cross(axis, across)
    )
    return turned


def _find_neighbors(
    positions: NDArray[np.float64],
    numbers: NDArray[np.int64],
    radii: NDArray[np.float64],
    cell: NDArray[np.float64],
    methyls: list[PlacedMethyl],
) -> list[tuple[NDArray[np.int64], NDArray[np.float64]]]:
    """Return the atoms that each group may touch, and their translations."""
    reach = np.where(numbers > 0, radii, 0.0)
    for _, _, atom, light in methyls:
        arms = np.linalg.norm(positions[light] - positions[atom], axis=1)
        reach[atom] = arms.max() + radii[light].max()
        # These move themselves, by the width of their circle at most.
        reach[light] = 2 * arms.max() + radii[light]
    real = np.flatnonzero(numbers > 0)
    first, second, _, images = touching_pairs(
        positions[real], cell, reach[real]
    )
    first, second = real[first], real[second]
    around = []
    for _, parent, atom, light in methyls:
        rows = np.flatnonzero(first == atom)
        own = np.isin(second[rows], [parent, *light])
        rows = rows[~own | images[rows].any(axis=1)]
        around.append((second[rows], images[rows] @ cell))
    return around
