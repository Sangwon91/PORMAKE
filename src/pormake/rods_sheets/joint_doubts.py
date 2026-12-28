"""Say in words what is odd about the bonds between rods, sheets and linkers."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ..assembly.bond_lengths import describe_odd_lengths
from ..assembly.donors import describe_carbon_on_metals
from ..blocks.metals import needs_donor
from .block_net import Junction

# A bend that relaxes without much strain; larger ones are reported.
LARGE_BEND = 10.0


def describe_doubts(
    junctions: Sequence[Junction], symbols: Sequence[str], bonds: ArrayLike
) -> list[str]:
    """Say what speaks against a framework, apart from atoms that overlap.

    Parameters
    ----------
    junctions : sequence of Junction
        The bonds between blocks.
    symbols : sequence of str
        The element of every atom of the framework.
    bonds : array_like of int, shape (n, 2)
        All its bonds.
    """
    doubts = []
    if (bend := max((j.bend for j in junctions), default=0.0)) > LARGE_BEND:
        doubts.append(
            "The linker does not suit the blocks: bonds between them are "
            f"bent by up to {bend:.0f} degrees."
        )
    return [
        *doubts,
        *describe_odd_lengths((*j.elements, j.length) for j in junctions),
        *_odd_donors(junctions, symbols, bonds),
    ]


def _odd_donors(
    junctions: Sequence[Junction], symbols: Sequence[str], bonds: ArrayLike
) -> list[str]:
    """Name metal atoms that got a linker without a donor atom."""
    pairs = {frozenset(junction.elements) for junction in junctions}
    if not any("C" in pair and any(map(needs_donor, pair)) for pair in pairs):
        return []
    rows = np.reshape(bonds, (-1, 2))
    doubt = describe_carbon_on_metals(symbols, rows, rows)
    return [doubt] if doubt else []
