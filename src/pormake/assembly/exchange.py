"""Put blocks into a finished structure in place of others, such as caps.

Nothing else moves, so the rest of the framework is the same as without the defect.
"""

from dataclasses import replace

import numpy as np

from .assembling import place_linkers
from .capping import cap_ends
from .draft import connect, groups_of
from .fits import superimpose
from .methyl import find_methyls, follow_methyls
from .open_ends import find_turned_away, turn_to_open_ends
from .twist import SAME_ENERGY, is_straight, lay_linkers


def exchange(task, draft, stand_ins):
    """Put blocks into a finished structure in place of others.

    Parameters
    ----------
    task : Task
        The net and the options. Permutations that were given to it are kept.
    draft : Draft
        The structure with the original blocks.
    stand_ins : dict
        Maps a slot to the block that is to be there in the end. It
        ``replaces`` the one that is there now.

    Returns
    -------
    Draft
        Nothing has moved in the slots without a new block. The new ones
        lie as the old ones did, unless another twist suits them better.
    """
    edges, given = task.edges, task.given
    blocks, located_bbs = list(draft.blocks), list(draft.located_bbs)
    for slot, bb in stand_ins.items():
        if slot in draft.mirrored:
            bb = bb.make_chiral_building_block()
        blocks[slot] = bb
    old_permutations = draft.permutations
    # A given permutation says how the linker lay. Which of its ends has a
    # neighbor, and so gets the cap, was not known without it.
    for slot in find_turned_away(edges, blocks, old_permutations):
        if slot in given and slot in stand_ins:
            blocks[slot] = _cap_other_end(blocks[slot])
    for slot in stand_ins:
        located_bbs[slot] = _put_in_place(blocks[slot], located_bbs[slot])

    permutations = turn_to_open_ends(edges, blocks, old_permutations, given)
    draft = replace(
        draft,
        blocks=blocks,
        permutations=permutations,
        mirrored=tuple(i for i in draft.mirrored if i not in stand_ins),
    )

    # A linker with all atoms on its axis says nothing about the twist.
    loose = {
        edge.slot
        for edge in edges
        if permutations[edge.slot] is not old_permutations[edge.slot]
        or (
            edge.slot in stand_ins
            and is_straight(stand_ins[edge.slot].replaces)
        )
    }
    result = _lay_again(task, draft, located_bbs, loose)
    # Molecules as caps may prefer another twist than the linker, or need
    # more room.
    free = loose | {
        edge.slot
        for edge in edges
        if edge.slot in stand_ins and not is_straight(blocks[edge.slot])
    }
    if task.options.optimize and free != loose:
        other = _lay_again(task, draft, located_bbs, free)
        if other.strain < result.strain - SAME_ENERGY:
            return other
    return result


def _lay_again(task, draft, located_bbs, slots):
    """Turn some linkers of a structure to match their neighbors.

    Parameters
    ----------
    task : Task
        Its edges, and the options that say whether the twist matters.
    draft : Draft
        Structure whose net, blocks and permutations are used.
    located_bbs : list
        Placed blocks by slot. They are not modified.
    slots : set of int
        Edge slots of the linkers.

    Returns
    -------
    Draft
        The structure of all blocks.
    """
    edges, align = task.edges, task.options.optimize
    turned = [edge for edge in edges if edge.slot in slots]
    located_bbs = list(located_bbs)
    groups = groups_of(draft.blocks, located_bbs) if align else None
    if align:
        linkers = lay_linkers(
            turned,
            draft.net.atoms.cell[:],
            located_bbs,
            draft.permutations,
            groups,
        )
    else:
        linkers = place_linkers(
            task.options.locator,
            draft.net,
            turned,
            located_bbs,
            draft.permutations,
        )
    for slot, linker in linkers.items():
        before = located_bbs[slot]
        if before.replaces is not None:
            linker.replaces = _moved_along(before.replaces, before, linker)
        located_bbs[slot] = linker
        if align:
            groups[slot] = groups[slot].moved(linker)
    return replace(
        draft,
        **connect(draft.net, edges, located_bbs, draft.permutations, groups),
    )


def _put_in_place(bb, there):
    """Return a copy of a block that lies where the one it replaces does.

    ``there`` is a placed copy of the other block.
    """
    original = bb.replaces
    placed = _moved_along(bb, original, there)
    placed.replaces = _moved_along(original, original, there)
    # The methyl groups that are left have turned in the whole structure.
    follow_methyls(placed, there)
    follow_methyls(placed.replaces, there)
    return placed


def _moved_along(bb, start, stop):
    """Return a block moved like another one, given before and after."""
    origin, target = start.centroid, stop.centroid
    solid = np.ones(len(start.atoms), dtype=bool)
    for _, _, light in find_methyls(start):
        solid[light] = False
    turn, _ = superimpose(
        stop.atoms.positions[solid] - target,
        start.atoms.positions[solid] - origin,
    )
    moved = bb.copy()
    moved.atoms.positions = (bb.atoms.positions - origin) @ turn + target
    return moved


def _cap_other_end(linker):
    """Return a linker with one cap that has it on its other end instead."""
    return cap_ends(linker.replaces, linker.cap, linker.open_ends)
