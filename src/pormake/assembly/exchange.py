"""Put blocks into a finished structure in place of others, such as caps.

Nothing else moves, so the rest of the framework is the same as without the defect.
"""

from collections.abc import Collection, Container, Mapping, Sequence
from dataclasses import replace

import numpy as np

from ..blocks.building_block import BuildingBlock
from ..platform.ase_values import cell_of
from .assembling import place_linkers
from .capping import is_gone, suit_caps
from .draft import Draft, connect, groups_of
from .edge_ends import Blocks, EdgeEnds, Permutations, filled, list_joints
from .fits import superimpose
from .laying_linkers import lay_linkers
from .methyl import find_methyls, follow_methyls
from .open_ends import find_turned_away, turn_to_open_ends
from .task import Task
from .twist import SAME_ENERGY, is_straight


def exchange(
    task: Task, draft: Draft, stand_ins: Mapping[int, BuildingBlock]
) -> Draft:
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
    # Which connection points of a node have a neighbor left was not known before.
    nodes = {node for edge in edges for node in edge.nodes}
    beside = _find_neighbors(edges, blocks, old_permutations, stand_ins)
    for slot in nodes.intersection(stand_ins):
        blocks[slot] = suit_caps(
            filled(blocks, slot), beside[slot], beside[slot]
        )
    # A given permutation says how the linker lay. Which of its ends has a
    # neighbor, and so gets the cap, was not known without it.
    for slot in find_turned_away(edges, blocks, old_permutations):
        if slot in given and slot in stand_ins:
            linker = filled(blocks, slot)
            blocks[slot] = suit_caps(linker, beside[slot], linker.open_ends)
    permutations = turn_to_open_ends(edges, blocks, old_permutations, given)
    # Now it is certain which atoms the caps are bonded to.
    beside = _find_neighbors(edges, blocks, permutations, stand_ins)
    for slot in stand_ins:
        blocks[slot] = suit_caps(filled(blocks, slot), beside[slot])
        located_bbs[slot] = _put_in_place(
            filled(blocks, slot), filled(located_bbs, slot)
        )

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
            and is_straight(_original_of(stand_ins[edge.slot]))
        )
    }
    result = _lay_again(task, draft, located_bbs, loose)
    # Molecules as caps may prefer another twist than the linker, or need
    # more room.
    free = loose | {
        edge.slot
        for edge in edges
        if edge.slot in stand_ins and not is_straight(filled(blocks, edge.slot))
    }
    if task.options.optimize and free != loose:
        other = _lay_again(task, draft, located_bbs, free)
        if other.strain < result.strain - SAME_ENERGY:
            return other
    return result


def _lay_again(
    task: Task, draft: Draft, located_bbs: Blocks, slots: Container[int]
) -> Draft:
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
    if groups is not None:
        linkers = lay_linkers(
            turned,
            cell_of(draft.net.atoms),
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
        before = filled(located_bbs, slot)
        if before.replaces is not None:
            linker.replaces = _moved_along(before.replaces, before, linker)
        located_bbs[slot] = linker
        if groups is not None:
            groups[slot] = filled(groups, slot).moved(linker)
    return replace(
        draft,
        **connect(draft.net, edges, located_bbs, draft.permutations, groups),
    )


def _put_in_place(bb: BuildingBlock, there: BuildingBlock) -> BuildingBlock:
    """Return a copy of a block that lies where the one it replaces does.

    ``there`` is a placed copy of the other block.
    """
    original = _original_of(bb)
    placed = _moved_along(bb, original, there)
    placed.replaces = _moved_along(original, original, there)
    # The methyl groups that are left have turned in the whole structure.
    follow_methyls(placed, there)
    follow_methyls(_original_of(placed), there)
    return placed


def _original_of(bb: BuildingBlock) -> BuildingBlock:
    """Return the block that a stand-in replaces."""
    assert bb.replaces is not None
    return bb.replaces


def _moved_along(
    bb: BuildingBlock, start: BuildingBlock, stop: BuildingBlock
) -> BuildingBlock:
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


def _find_neighbors(
    edges: Sequence[EdgeEnds],
    blocks: Blocks,
    permutations: Permutations,
    slots: Collection[int],
) -> dict[int, dict[int, str]]:
    """Return which connection points of some blocks have a neighbor left.

    Each comes with the element of the atom that is there, which is empty at an
    open end. Blocks that hold caps only are no neighbors.
    """
    present: dict[int, dict[int, str]] = {slot: {} for slot in slots}
    known: dict[int, list[str] | None] = {}

    def look(slot: int) -> list[str] | None:
        """Return the elements at the ends of a block, None if it is gone."""
        if slot not in known:
            block = filled(blocks, slot)
            symbols = [*block.atoms.symbols, ""]
            known[slot] = (
                None
                if is_gone(block)
                else [symbols[atom] for atom in block.anchors]
            )
        return known[slot]

    for joint in list_joints(edges, blocks, permutations):
        a, b = (joint.slot, joint.point), (joint.other, joint.other_point)
        for (slot, point), (other, end) in ((a, b), (b, a)):
            if slot in present and (symbols := look(other)) is not None:
                present[slot][int(point)] = symbols[end]
    return present
