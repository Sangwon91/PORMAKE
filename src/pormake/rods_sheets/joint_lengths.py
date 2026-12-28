"""How long the bonds between blocks are.

A connection point lies on the way to an atom of another block. Between two finite
blocks it is at the radius of its atom, so the two distances add up to a bond. Rods and
sheets were cut from crystals, and there it is in the *middle* of the bond that was cut.
For carbon that is the same. For a metal atom it is not: half of a Zn-N bond of 2.08
angstrom and the radius of a nitrogen atom, 0.71, add up to 1.75.

What a rod or sheet knows is better than any radius, as it comes from the same metal atom
with the same neighbors. So a joint with it is as long as the bond that was cut, if that
was one to a similar atom. Only if not, radii are added up.
"""

from collections.abc import Iterable
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from numpy.typing import NDArray

from ..assembly.bond_partners import End, points_of
from ..blocks.building_block import BuildingBlock
from ..blocks.metals import is_metal
from ..blocks.partners import PARTNERS
from ..blocks.periodic_block import PeriodicBlock

# Two connection points as far from their atoms (angstrom) are the two halves of one
# bond. The bond has the sum of both, whatever is joined.
SAME_ARM = 0.05

# A change of partner costs as much as a gap of 1 angstrom. A change
# only in its neighbors costs as much as a gap of 0.2 angstrom.
CHANGED_ELEMENT = 1.0
CHANGED_NEIGHBORS = 0.04

# How long a bond is, relative to the sum of the covalent radii. For the bundled rods
# and sheets, bonds of metal atoms to nitrogen and oxygen measure 0.83 to 1.29 times
# this sum, as they depend on the charge and the number of neighbors. Those between
# carbon and phosphorus or sulfur are within 5 %.
METAL_RANGE = (0.8, 1.3)
OTHER_RANGE = (0.95, 1.05)

# The same for a bond that needs no warning: double bonds are shorter by 13 %, and
# bonds of phosphorus and sulfur to oxygen by 13 %, too.
SOUND_RANGE = (0.82, 1.18)

OXYGEN = atomic_numbers["O"]
# These metals form double bonds to oxygen, as in vanadyl, molybdate and uranyl. In the
# crystals of CoRE MOF 2019 such bonds are as short as 0.67 times the sum of the radii.
OXO_METALS = frozenset(
    atomic_numbers[symbol]
    for symbol in [
        "V",
        "Cr",
        "Mn",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Ta",
        "W",
        "Re",
        "Os",
        "U",
        "Np",
        "Pu",
    ]
)
SHORTEST_OXO = 0.66


class Arm(NamedTuple):
    """The bond from a block to one of its connection points.

    Attributes
    ----------
    number : int
        Atomic number of the atom of the block.
    length : float
        Distance to the connection point (angstrom).
    is_cut : bool
        Whether this is half of a bond of a crystal, as in rods and sheets.
    """

    number: int
    length: float
    is_cut: bool
    cut: End | None = None

    @property
    def end(self) -> End:
        """Return the atom and its former partner if known."""
        return self.cut or End(chemical_symbols[self.number])


def find_arms(block: BuildingBlock | PeriodicBlock) -> list[Arm]:
    """Return the arm of every connection point of a block."""
    match block:
        case BuildingBlock():
            is_cut, anchors = False, block.anchors
            vectors = block.connection_points - block.atoms.positions[anchors]
        case PeriodicBlock():
            is_cut, (anchors, vectors) = True, block.find_anchors()
    return arms_of(
        block.atoms.numbers[anchors],
        np.linalg.norm(vectors, axis=1),
        is_cut,
        block,
    )


def arms_of(
    numbers: NDArray[np.int64],
    lengths: NDArray[np.float64],
    is_cut: bool,
    block: BuildingBlock | PeriodicBlock,
) -> list[Arm]:
    """Return arms from the elements and lengths of one block."""
    arms = [
        Arm(number, length, is_cut)
        for number, length in zip(
            numbers.tolist(), lengths.tolist(), strict=True
        )
    ]
    if PARTNERS in block.atoms.arrays:
        for i, point in enumerate(points_of(block)):
            if point.ends:
                arms[i] = arms[i]._replace(cut=point.ends[0])
    return arms


@lru_cache(maxsize=100_000)
def extension(one: Arm, other: Arm) -> float:
    """Return by how much a bond is longer than two arms.

    Parameters
    ----------
    one, other : Arm
        The two sides of a joint.

    Returns
    -------
    float
        How far the two connection points are apart in a perfect joint (angstrom),
        negative if they have to pass each other. Exactly 0 where the arms are right.
    """
    arms = (one, other)
    if (
        not any(arm.is_cut for arm in arms)
        or abs(one.length - other.length) <= SAME_ARM
    ):
        return 0.0
    cut = [
        2 * arm.length
        for arm in arms
        if arm.is_cut and _is_like(one.number, other.number, 2 * arm.length)
    ]
    if len(cut) == 2 or (cut and one.number == other.number):
        # Two atoms of one element have equal shares, and both arms are as good.
        return 0.0
    if cut:
        length = cut[0]
    else:
        length = sum(
            float(covalent_radii[arm.number]) if arm.is_cut else arm.length
            for arm in arms
        )
    return length - one.length - other.length


@lru_cache(maxsize=100_000)
def strangeness(one: Arm, other: Arm) -> float:
    """Return how little two connection points were made for each other.

    The ring of MOF-74 has two ends for carboxylates and two for oxygen atoms. All of
    them are carbon atoms. Without a record of the cut, the length of an arm
    should be half the usual bond length to its partner. Bonds of metal atoms
    differ too much for that. A recorded partner counts even for a metal.

    Returns
    -------
    float
        Sum of squared deviations from usual lengths and penalties for
        changes of partner (square angstrom).
    """
    penalty = 0.0
    if one.cut or other.cut:
        for a, b in ((one, other), (other, one)):
            changed, different = a.end.difference(b.end)
            penalty += changed * CHANGED_ELEMENT + different * CHANGED_NEIGHBORS
    if is_metal(one.number) or is_metal(other.number):
        return penalty
    usual = usual_length(one.number, other.number)
    return (
        penalty
        + (2 * one.length - usual) ** 2
        + (2 * other.length - usual) ** 2
    )


def usual_length(one: int, other: int) -> float:
    """Return the sum of the covalent radii of two elements (angstrom)."""
    return float(covalent_radii[one] + covalent_radii[other])


def is_sound(one: int, other: int, length: float) -> bool:
    """Return whether two elements form bonds of about this length."""
    low, high = SOUND_RANGE
    if is_metal(one) or is_metal(other):
        low, high = METAL_RANGE
    if OXYGEN in (one, other) and not OXO_METALS.isdisjoint((one, other)):
        low = SHORTEST_OXO
    usual = usual_length(one, other)
    return low * usual <= length <= high * usual


def total_strangeness(pairs: Iterable[tuple[Arm, Arm]]) -> float:
    """Return the sum of :func:`strangeness` over some joints."""
    return sum(strangeness(*pair) for pair in pairs)


def _is_like(one: int, other: int, length: float) -> bool:
    """Return whether a bond that was cut may join two other elements."""
    low, high = METAL_RANGE if is_metal(one) or is_metal(other) else OTHER_RANGE
    usual = usual_length(one, other)
    return low * usual <= length <= high * usual
