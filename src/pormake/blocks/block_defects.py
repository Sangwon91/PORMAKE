"""Tell why nothing can be built with a building block.

Users draw blocks and write their files by hand. What is wrong with one would
otherwise come to light in the middle of a build, as an error that says nothing
about the block, or as a search that takes all the memory.
"""

from collections.abc import Iterable

import numpy as np
from scipy.spatial import cKDTree

from .building_block import BuildingBlock

# Two atoms closer than this (angstrom) have no direction between them.
MIN_DISTANCE = 1e-3

# No atom of a block is farther away from all others than this (angstrom).
MAX_GAP = 20.0


def find_defect(block: BuildingBlock) -> str:
    """Return why nothing can be built with a block, or an empty string.

    A block is placed by the directions from the center of its connection
    points to each of them, and turned by those of its bonds. None of these
    lines may have the length zero. An atom far away from all others is a
    slip in one of its coordinates.
    """
    positions, bonds = block.atoms.positions, block.bonds.reshape(-1, 2)
    if not np.isfinite(positions).all():
        return "a coordinate is not a finite number."
    if block.n_connection_points > 1 and (block.lengths < MIN_DISTANCE).any():
        return "a connection point lies at the center of all connection points."
    real = np.flatnonzero(block.atoms.numbers)
    if len(real) > 1:
        gaps = cKDTree(positions[real]).query(positions[real], k=2)[0][:, 1]
        if gaps.max() > MAX_GAP:
            return (
                f"atom {real[gaps.argmax()]} is {gaps.max():.0f} angstrom away "
                "from all other atoms."
            )
    first, second = positions[bonds.T]
    short = np.linalg.norm(first - second, axis=1) < MIN_DISTANCE
    if not short.any():
        return ""
    # Connection points are atoms of the element 0.
    point, atom = sorted(
        bonds[short.argmax()].tolist(), key=lambda k: block.atoms.numbers[k]
    )
    if block.atoms.numbers[point] == 0:
        return (
            f"connection point {point} lies on atom {atom}. Move it to the "
            "middle of the bond to the next block."
        )
    return f"the bonded atoms {point} and {atom} are at the same position."


def refuse_defects(blocks: Iterable[BuildingBlock | None]) -> None:
    """Raise a ``ValueError`` if nothing can be built with one of the blocks."""
    # A block is usually on many slots.
    distinct = {id(block): block for block in blocks if block is not None}
    for block in distinct.values():
        if defect := find_defect(block):
            raise ValueError(f"{block.name} cannot be used: {defect}")
