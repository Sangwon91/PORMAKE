"""Find the bundled building block that a unit of a crystal equals.

Two blocks are equal if their atoms and connection points are bonded in the same
way and have the same form, see :mod:`~pormake.decomposer.forms`. The bonds of the
bundled blocks are found from the distances by the same rule as those of the
crystal, so that both sides err in the same way.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..blocks.block_file import read_building_block_xyz
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..blocks.periodic_index import load_periodic_block, periodic_block_index
from ..database import Database
from .bonding import find_bonds
from .elements import HYDROGEN
from .forms import Form, compare_forms
from .matching import Colors, Shape, isomorphism, superpose

# Empty space (angstrom) around a block that does not repeat.
_MARGIN = 15.0


# Blocks whose deviations from a unit differ by less than this (angstrom) fit it
# equally well.
_SAME_FIT = 0.25
# If an atom except hydrogen is farther than this (angstrom) from its place in the block,
# parts of the unit are turned about single bonds.
_SAME_CONFORMATION = 0.5


# What equal blocks share: how many directions they repeat in, and the number of atoms
# of every element.
type _Composition = tuple[int, tuple[tuple[int, int], ...]]


@dataclass(frozen=True)
class Match:
    """A bundled block with the bonds of a unit.

    Attributes
    ----------
    name : str
        The block.
    form : {"same", "mirrored"} or None
        Whether the unit is this block, its mirror image or another isomer.
    is_turned : bool
        Whether parts of the unit are turned about single bonds.
    """

    name: str
    form: Form | None = "same"
    is_turned: bool = False


def shape_of_block(block: Block) -> Shape:
    """Return a building block as a shape, with bonds from its distances.

    Parameters
    ----------
    block : BuildingBlock or PeriodicBlock
        The block, with the bonds to its connection points.

    Returns
    -------
    Shape
        Its atoms in the same order.
    """
    atoms = block.atoms
    real = np.flatnonzero(atoms.numbers)
    match block:
        case PeriodicBlock():
            lattice = block.lattice
        case BuildingBlock():
            lattice = np.zeros((0, 3))
    cell = np.zeros((3, 3))
    cell[: len(lattice)] = lattice
    _, _, axes = np.linalg.svd(np.vstack([lattice, np.zeros((1, 3))]))
    for k in range(len(lattice), 3):
        reach = np.ptp(atoms.positions @ axes[k]) if len(atoms) else 0.0
        cell[k] = axes[k] * (reach + _MARGIN)
    found = find_bonds(atoms.numbers[real], atoms.positions[real], cell)
    bonds = [(int(real[i]), int(real[j])) for i, j in found.ends]
    bonds += _bonds_to_points(block)
    return Shape(atoms.numbers.copy(), atoms.positions.copy(), bonds, lattice)


def _bonds_to_points(block: Block) -> list[tuple[int, int]]:
    """Return the atom that holds each connection point, and the point."""
    match block:
        case PeriodicBlock():
            points = set(block.connection_point_indices.tolist())
            return [
                (int(i), int(j)) if j in points else (int(j), int(i))
                for i, j in block.bonds
                if i in points or j in points
            ]
        case BuildingBlock():
            return [
                (atom, point)
                for atoms, point in zip(
                    block.holders,
                    block.connection_point_indices.tolist(),
                    strict=True,
                )
                for atom in atoms
            ]


def _composition(
    numbers: Iterable[int | np.integer], lattice_rank: int = 0
) -> _Composition:
    """Return a key that equal blocks share: their elements and rank."""
    return _key(Counter(map(int, numbers)), lattice_rank)


def _key(counts: Mapping[int, int], lattice_rank: int) -> _Composition:
    """Return the same from the number of atoms of each element."""
    return lattice_rank, tuple(sorted(counts.items()))


@lru_cache(maxsize=1)
def _bundled() -> dict[_Composition, list[str]]:
    """Return the names of all bundled blocks by composition."""
    names: defaultdict[_Composition, list[str]] = defaultdict(list)
    database = Database(download=False)
    for name in database.bb_list:
        atoms = read_building_block_xyz(database.bb_dir / f"{name}.xyz")
        names[_composition(atoms.numbers)].append(name)
    for name, entry in periodic_block_index().items():
        names[_key(entry.atom_counts, len(entry.periods))].append(name)
    return dict(names)


@lru_cache(maxsize=256)
def _load(name: str) -> Shape:
    """Return the shape of a bundled block."""
    return shape_of_block(_block(name))


@lru_cache(maxsize=256)
def _load_as_listed(name: str) -> Shape:
    """Return the shape of a bundled block with the bonds of its file.

    Frameworks built by PORMAKE have these bonds.
    """
    block, shape = _block(name), _load(name)
    return Shape(
        shape.numbers.copy(),
        shape.positions.copy(),
        [(i, j) for i, j in block.bonds.tolist()],
        shape.lattice,
    )


def _block(name: str) -> Block:
    """Return a bundled block."""
    if name in periodic_block_index():
        return load_periodic_block(name)
    return Database(download=False).get_bb(name)


def recognize(
    shape: Shape, colors: Colors, *, with_rods: bool = False
) -> list[Match]:
    """Return the bundled blocks with the bonds of a unit.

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
    list of Match
        Those with the same form first, the one that fits best before the others.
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
        rmsd, match = _judge(name, shape, other)
        rank = ("same", "mirrored", None).index(match.form)
        found.append((rank, rmsd, name in periodic_block_index(), match))
    # Among twins, the name from the main collection comes first. Between rods it has to
    # fit equally well, because the others are made for this place.
    tolerance = 0.0 if with_rods else _SAME_FIT
    best = min((x[:2] for x in found), default=(0, np.inf))
    limit = best[1] + tolerance
    found.sort(key=lambda x: (x[0], x[1] > limit, x[2], x[1], x[3].name))
    return [match for *_, match in found]


def _judge(name: str, shape: Shape, other: Shape) -> tuple[float, Match]:
    """Compare a unit with a bundled block that has the same bonds.

    Returns
    -------
    rmsd : float
        Root mean square distance of the atoms, infinite if they are too far apart.
    match : Match
        The result.
    """
    placements = [p for p in superpose(shape, other, tolerance=3.0) if p]
    rmsd = round(min((p.rmsd for p in placements), default=np.inf), 1)
    form = compare_forms(shape, other)
    heavy = shape.numbers != HYDROGEN
    farthest = min(
        (p.distances[heavy].max(initial=0.0) for p in placements),
        default=np.inf,
    )
    return rmsd, Match(
        name, form, is_turned=bool(farthest > _SAME_CONFORMATION)
    )


def recognize_without_hydrogen(
    shape: Shape, colors: Colors
) -> list[tuple[str, int]]:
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
            if compare_forms(bare, other) is not None:
                found.append((name, more))
    return sorted(found, key=lambda entry: (abs(entry[1]), entry[0]))


def _without_hydrogen(shape: Shape) -> Shape:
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
