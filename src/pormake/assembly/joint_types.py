"""Types of the bonds that join two building blocks.

Each block records a type for the bond to a connection point. A cut bond
carries the same type on both sides. When different blocks meet, a single
bond is the default if their labels disagree.
"""

from ..blocks.periodic_block import Block
from ..platform.input_checks import SINGLE


def types_at_points(block: Block) -> dict[tuple[int, int], str]:
    """Return the types of the bonds to connection points that are not single.

    Parameters
    ----------
    block : BuildingBlock or PeriodicBlock
        The block.

    Returns
    -------
    dict
        Maps the number of the connection point and the index of the atom to the type.
    """
    points = {
        i: k for k, i in enumerate(block.connection_point_indices.tolist())
    }
    types = {}
    for (i, j), kind in zip(
        block.bonds.tolist(), block.bond_types, strict=True
    ):
        if kind == SINGLE:
            continue
        if i in points:
            types[points[i], j] = kind
        elif j in points:
            types[points[j], i] = kind
    return types


def common_type(first: str | None, second: str | None) -> str:
    """Return the type of a joint from those of :func:`types_at_points` on its sides."""
    return first if first is not None and first == second else SINGLE
