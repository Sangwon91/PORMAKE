"""Turn linkers with one open end so that open ends meet each other.

An open end next to an atom that expects a partner leaves this atom without one. Where
two open ends meet, nothing is missing.
"""

from collections.abc import Container, Sequence

import numpy as np
from numpy.typing import NDArray

from .edge_ends import Blocks, EdgeEnds, Permutations, filled


def turn_to_open_ends(
    edges: Sequence[EdgeEnds],
    blocks: Blocks,
    permutations: Permutations,
    given: Container[int],
) -> list[NDArray[np.int64] | None]:
    """Turn linkers with one open end if more open ends then meet each other.

    Parameters
    ----------
    edges : list of EdgeEnds
        Ends of all edge slots.
    blocks : list of BuildingBlock or None
        Blocks by slot.
    permutations : list
        Connection-point permutations by slot.
    given : dict
        Permutations by slot that must be kept.

    Returns
    -------
    list
        Permutations by slot, the same objects but for the linkers turned.
    """
    turned = list(permutations)
    for slot in find_turned_away(edges, blocks, permutations):
        if slot not in given:
            turned[slot] = filled(permutations, slot)[::-1]
    return turned


def find_turned_away(
    edges: Sequence[EdgeEnds], blocks: Blocks, permutations: Permutations
) -> list[int]:
    """Return slots of linkers with one open end that is not at another one.

    More open ends would meet each other if these linkers were turned.
    """
    anchors = {id(bb): bb.anchors for bb in blocks if bb is not None}
    slots = []
    for edge in edges:
        linker = blocks[edge.slot]
        if linker is None:
            continue
        is_open = anchors[id(linker)][permutations[edge.slot]] < 0
        if is_open[0] == is_open[1]:
            continue
        opposite = [
            anchors[id(blocks[node])][point] < 0
            for node, point in edge.points(permutations)
        ]
        if np.sum(is_open != opposite) > np.sum(is_open[::-1] != opposite):
            slots.append(edge.slot)
    return slots
