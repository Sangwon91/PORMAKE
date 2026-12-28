"""Which bonds between blocks are too short or too long.

Both builders use the same limits. A bond outside them is no bond of a crystal,
even when everything else about the structure looks right.
"""

from collections.abc import Iterable

from ase.data import atomic_numbers, covalent_radii

from ..blocks.metals import is_metal

# How long a bond is, relative to the sum of the covalent radii. For the bundled rods
# and sheets, bonds of metal atoms to nitrogen and oxygen measure 0.83 to 1.29 times
# this sum, as they depend on the charge and the number of neighbors.
METAL_RANGE = (0.8, 1.3)

# The same for a bond without metal atoms: double bonds are shorter by 13 %, and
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


def describe_odd_lengths(
    joints: Iterable[tuple[str, str, float]],
) -> list[str]:
    """Name the elements whose bonds between blocks are too short or too long.

    There is one sentence for each two of them about the shortest bond, if it is
    too short, and one about the longest.

    Parameters
    ----------
    joints : iterable of tuple
        The two elements and the length (angstrom) of every bond.
    """
    worst: dict[tuple[tuple[str, ...], bool], tuple[float, str]] = {}
    for first, second, length in joints:
        one, other = atomic_numbers[first], atomic_numbers[second]
        if is_sound(one, other, length):
            continue
        pair = tuple(sorted((first, second)))
        usual = usual_length(one, other)
        kind = pair, length < usual
        found = (
            abs(length - usual),
            f"Bonds between blocks have an unusual length: {'-'.join(pair)} "
            f"measures {length:.2f} angstrom, whereas about "
            f"{usual:.2f} angstrom is typical.",
        )
        worst[kind] = max(found, worst.get(kind, found))
    return [sentence for _, sentence in worst.values()]
