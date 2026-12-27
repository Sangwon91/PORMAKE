"""Follow the bonds of a rod or sheet from one of its periods to the next.

A rod or sheet is stored as one period. What its neighbors see reaches farther,
and a bond that leaves the period comes back in at the other end.
"""

import itertools

import ase
import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock

# Periods on each side of a rod or sheet in which the surroundings of its
# connection points are looked for. Two bonds do not lead farther.
_REACH = 2


def bond_steps(block: Block) -> NDArray[np.int64]:
    """Return the periods of a block that its bonds lead across.

    Returns
    -------
    numpy.ndarray of int, shape (n_bonds, d)
        With as many columns as the block has directions of repetition.
    """
    match block:
        case BuildingBlock():
            return np.zeros((len(block.bonds), 0), dtype=int)
        case PeriodicBlock():
            first, second = block.atoms.positions[block.bonds.T]
            beyond = block.bond_vectors - (second - first)
            steps: NDArray[np.float64] = beyond @ np.linalg.pinv(block.lattice)
            return np.rint(steps).astype(int)


def finite_around(block: Block) -> BuildingBlock:
    """Return a finite block with the connection points of one period.

    For a rod or sheet, it goes on for some periods, so that the atoms around each
    connection point are the right ones. Those of the period itself come first.
    """
    match block:
        case BuildingBlock():
            return block
        case PeriodicBlock():
            return _some_periods(block)


def _some_periods(block: PeriodicBlock) -> BuildingBlock:
    """Return a rod or sheet that ends after some periods."""
    steps, n = bond_steps(block), block.n_atoms
    # The period itself comes first, and the rest in any order.
    cells = sorted(
        itertools.product(range(-_REACH, _REACH + 1), repeat=steps.shape[1]),
        key=lambda cell: (any(cell), cell),
    )
    is_real = block.atoms.numbers != 0
    bonds = []
    for cell, (i, j), step in (
        (cell, pair, step)
        for cell in cells
        for pair, step in zip(block.bonds.tolist(), steps, strict=True)
    ):
        other = tuple((cell + step).tolist())
        # Only the connection points of the period itself are wanted.
        if other in cells and all(
            is_real[k] or not any(place) for k, place in ((i, cell), (j, other))
        ):
            bonds.append(
                (n * cells.index(cell) + i, n * cells.index(other) + j)
            )
    # Atoms that are cut off at the ends are left out.
    used = np.union1d(np.arange(n), bonds).astype(int)
    shifts = np.array(cells)[used // n] @ block.lattice
    atoms = block.atoms[used % n]
    atoms = ase.Atoms(atoms.numbers, atoms.positions + shifts)
    return BuildingBlock.from_atoms(
        atoms, block.name, np.searchsorted(used, bonds)
    )
