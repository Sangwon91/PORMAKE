"""Say in words what is odd about the bonds between rods, sheets and linkers."""

from collections.abc import Sequence

import numpy as np
from ase.data import atomic_numbers
from numpy.typing import ArrayLike

from ..assembly.donors import describe_carbon_on_metals
from ..blocks.metals import needs_donor
from .block_net import Junction
from .joint_lengths import is_sound, usual_length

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
        *_odd_lengths(junctions),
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


def _odd_lengths(junctions: Sequence[Junction]) -> list[str]:
    """Name the elements whose bonds between blocks are too short or too long.

    There is one sentence for each two of them, about the worst bond.
    """
    worst: dict[tuple[str, ...], tuple[float, str]] = {}
    for junction in junctions:
        one, other = (atomic_numbers[symbol] for symbol in junction.elements)
        if is_sound(one, other, junction.length):
            continue
        pair = tuple(sorted(junction.elements))
        usual = usual_length(one, other)
        found = (
            abs(junction.length - usual),
            f"Bonds between blocks have an unusual length: {'-'.join(pair)} "
            f"measures {junction.length:.2f} angstrom, whereas about "
            f"{usual:.2f} angstrom is typical.",
        )
        worst[pair] = max(found, worst.get(pair, found))
    return [sentence for _, sentence in worst.values()]
