"""Find the bundled building block that a unit of a crystal equals.

Two blocks are equal if their atoms and connection points are bonded in the same
way. The bonds of the bundled blocks are found from the distances by the same rule
as those of the crystal, so that both sides err in the same way.
"""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from ..database import Database
from ..periodic_block import (
    PeriodicBlock,
    load_periodic_block,
    periodic_block_names,
)
from ..utils import read_building_block_xyz
from .bonding import find_bonds
from .elements import HYDROGEN
from .matching import Shape, isomorphism, superpose

# Empty space (angstrom) around a block that does not repeat.
_MARGIN = 15.0


# Blocks whose deviations from a unit differ by less than this (angstrom) have the same
# form.
_SAME_FORM = 0.25


def shape_of_block(block):
    """Return a building block as a shape, with bonds from its distances.

    Parameters
    ----------
    block : BuildingBlock or PeriodicBlock
        The block. Each connection point is bonded to one atom.

    Returns
    -------
    Shape
        Its atoms in the same order.
    """
    atoms = block.atoms
    real = np.flatnonzero(atoms.numbers)
    lattice = (
        block.lattice if isinstance(block, PeriodicBlock) else np.zeros((0, 3))
    )
    cell = np.zeros((3, 3))
    cell[: len(lattice)] = lattice
    _, _, axes = np.linalg.svd(np.vstack([lattice, np.zeros((1, 3))]))
    for k in range(len(lattice), 3):
        reach = np.ptp(atoms.positions @ axes[k]) if len(atoms) else 0.0
        cell[k] = axes[k] * (reach + _MARGIN)
    found = find_bonds(atoms.numbers[real], atoms.positions[real], cell)
    bonds = [(int(real[i]), int(real[j])) for i, j in found.ends]
    if isinstance(block, PeriodicBlock):
        points = set(block.connection_point_indices.tolist())
        bonds += [
            (int(i), int(j)) if j in points else (int(j), int(i))
            for i, j in block.bonds
            if i in points or j in points
        ]
    else:
        bonds += zip(
            block.attached_atoms.tolist(),
            block.connection_point_indices.tolist(),
            strict=True,
        )
    return Shape(atoms.numbers.copy(), atoms.positions.copy(), bonds, lattice)


def _composition(numbers, lattice_rank=0):
    """Return a key that equal blocks share: their elements and rank."""
    return lattice_rank, tuple(sorted(Counter(map(int, numbers)).items()))


@lru_cache(maxsize=1)
def _bundled():
    """Return the names of all bundled blocks by composition."""
    names = defaultdict(list)
    database = Database(download=False)
    for name in database.bb_list:
        atoms = read_building_block_xyz(database.bb_dir / f"{name}.xyz")
        names[_composition(atoms.numbers)].append(name)
    for name in periodic_block_names():
        block = load_periodic_block(name)
        rank = block.periodicity if isinstance(block, PeriodicBlock) else 0
        names[_composition(block.atoms.numbers, rank)].append(name)
    return dict(names)


@lru_cache(maxsize=256)
def _load(name):
    """Return the shape of a bundled block."""
    return shape_of_block(_block(name))


@lru_cache(maxsize=256)
def _load_as_listed(name):
    """Return the shape of a bundled block with the bonds of its file.

    Frameworks built by PORMAKE have these bonds.
    """
    block, shape = _block(name), _load(name)
    return Shape(
        shape.numbers.copy(),
        shape.positions.copy(),
        [tuple(pair) for pair in block.bonds.tolist()],
        shape.lattice,
    )


def _block(name):
    """Return a bundled block."""
    if name in periodic_block_names():
        return load_periodic_block(name)
    return Database(download=False).get_bb(name)


def recognize(shape, colors, *, with_rods=False):
    """Return the names of the bundled blocks that equal a unit.

    Parameters
    ----------
    shape : Shape
        The unit.
    colors : Colors
        The names of surroundings that the unit was painted with.
    with_rods : bool, optional
        Whether the framework of the unit contains rods or sheets. Some linkers
        of these have twins in the main collection.

    Returns
    -------
    list of str
        The block with the most similar form first.
    """
    key = _composition(shape.numbers, len(shape.lattice))
    found = []
    for name in _bundled().get(key, ()):
        for load in (_load, _load_as_listed):
            other = colors.paint(load(name))
            if isomorphism(shape, other) is not None:
                break
        else:
            continue
        placements = [
            p.rmsd for p in superpose(shape, other, tolerance=3.0) if p
        ]
        rmsd = round(min(placements, default=np.inf), 1)
        found.append((rmsd, name in periodic_block_names(), name))
    # Among twins, the name from the main collection comes first. Between rods it has to
    # fit equally well, because the others are made for this place.
    tolerance = 0.0 if with_rods else _SAME_FORM
    limit = min(found, default=(np.inf,))[0] + tolerance
    found.sort(key=lambda x: (x[0] > limit, x[1], x[0], x[2]))
    return [name for *_, name in found]


def recognize_without_hydrogen(shape, colors):
    """Return bundled blocks that differ from a unit by hydrogen atoms only.

    Parameters
    ----------
    shape : Shape
        The unit.
    colors : Colors
        See :func:`recognize`.

    Returns
    -------
    list of (str, int)
        Names, and how many hydrogen atoms the bundled block has more.
    """
    bare = colors.paint(_without_hydrogen(shape))
    rank, elements = _composition(bare.numbers, len(shape.lattice))
    n_hydrogen = int(np.count_nonzero(shape.numbers == HYDROGEN))
    found = []
    for (other_rank, key), names in _bundled().items():
        counts = dict(key)
        more = counts.pop(HYDROGEN, 0) - n_hydrogen
        if other_rank != rank or tuple(sorted(counts.items())) != elements:
            continue
        for name in names if more else ():
            other = colors.paint(_without_hydrogen(_load(name)))
            if isomorphism(bare, other) is not None:
                found.append((name, more))
    return sorted(found, key=lambda entry: (abs(entry[1]), entry[0]))


def _without_hydrogen(shape):
    """Return a shape without its hydrogen atoms."""
    kept = np.flatnonzero(shape.numbers != HYDROGEN)
    index = {int(i): k for k, i in enumerate(kept)}
    return Shape(
        shape.numbers[kept],
        shape.positions[kept],
        [
            (index[i], index[j])
            for i, j in shape.bonds
            if i in index and j in index
        ],
        shape.lattice,
    )
