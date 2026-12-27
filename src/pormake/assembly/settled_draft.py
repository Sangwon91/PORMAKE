"""Let the blocks of a structure settle, and refuse it if something gets worse.

:mod:`~pormake.assembly.settling` knows blocks and joints only. Here the net follows the
blocks, layers are packed again, and the result is compared with what was there before.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ..platform.ase_values import cell_of
from ..platform.log import logger
from . import settling
from .contacts import CLASH_FRACTION
from .draft import SAME_STRAIN, Draft, connect
from .edge_ends import (
    Blocks,
    EdgeEnds,
    Permutations,
    filled,
    list_joints,
    resize,
)
from .layers import finite_axes, pack
from .task import Task


def settle_draft(task: Task, draft: Draft) -> Draft:
    """Let the blocks of a structure settle together with its cell.

    Parameters
    ----------
    task : Task
        The net and the options. If these do not let the blocks settle, only
        the strain is measured.
    draft : Draft
        The structure.

    Returns
    -------
    Draft
        The given one, with its strain, if it cannot be improved, or if atoms
        would overlap more than they did. Blocks with open ends stay where
        they are, and their strain is not known.
    """
    edges = task.edges
    placed = {i: bb for i, bb in enumerate(draft.located_bbs) if bb is not None}
    slots = [*placed]
    different = {id(bb): bb for bb in draft.blocks if bb is not None}
    if any(bb.open_ends.size for bb in different.values()):
        cell = cell_of(draft.net.atoms)
        return replace(
            draft,
            settled=settling.Settled(
                [], cell, False, np.nan, np.nan, "", False
            ),
        )
    structure = (
        [*placed.values()],
        _list_joints(edges, draft.located_bbs, draft.permutations, slots),
        cell_of(draft.net.atoms),
    )
    if task.options.may_settle:
        # A net that can fold up freely got its volume from the scaler.
        keep_volume = draft.loose_cell == "volume"
        settled = settling.settle(
            *structure,
            keep_volume=keep_volume,
            keep_cell=task.options.scaler.fixed_cell,
        )
    else:
        settled = settling.unsettled(*structure)
    if not settled.changed:
        return replace(draft, settled=settled)

    located_bbs = list(draft.located_bbs)
    for slot, bb in zip(slots, settled.blocks, strict=True):
        located_bbs[slot] = bb
    centers = draft.net.atoms.positions.copy()
    nodes = draft.net.node_indices
    centers[nodes] = [filled(located_bbs, slot).centroid for slot in nodes]
    net = resize(
        draft.net, edges, centers @ np.linalg.inv(settled.cell), settled.cell
    )
    pack(net, located_bbs, task.options.gap, cell_of(task.topology.atoms))
    accepted = max(settled.strain_before, settled.strain)
    if finite_axes(net):
        # Layers and rods may touch now, or may not any more.
        blocks = [filled(located_bbs, slot) for slot in slots]
        packed = settling.unsettled(blocks, structure[1], cell_of(net.atoms))
        settled = replace(settled, strain=packed.strain)
    loose = "volume" if settled.folded else draft.loose_cell
    result = replace(
        draft,
        settled=settled,
        loose_cell=None if settled.fixed_by_joints else loose,
        **connect(net, edges, located_bbs, draft.permutations),
    )
    if result.contact < min(draft.contact, CLASH_FRACTION):
        logger.debug(
            "The blocks of %s do not settle, because atoms would overlap: the "
            "closest contact would be %.2f instead of %.2f of the van der "
            "Waals distance.",
            net.name,
            result.contact,
            draft.contact,
        )
        return replace(draft, settled=settling.unsettled(*structure))
    if settled.strain > accepted * (1 + SAME_STRAIN):
        logger.debug(
            "The blocks of %s do not settle, because neighboring layers or "
            "rods would collide.",
            net.name,
        )
        return replace(draft, settled=settling.unsettled(*structure))
    return result


def _list_joints(
    edges: Sequence[EdgeEnds],
    bbs: Blocks,
    permutations: Permutations,
    slots: Sequence[int],
) -> NDArray[np.int64]:
    """Return the bonds between blocks as :mod:`~pormake.assembly.settling` takes them.

    Parameters
    ----------
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Placed blocks by slot.
    permutations : list
        Connection-point permutations by slot.
    slots : list of int
        The slots with a block, in the order in which these are counted.
    """
    number = {slot: n for n, slot in enumerate(slots)}
    return np.array(
        [
            (number[slot], point, number[other], other_point, *image)
            for slot, point, other, other_point, image in list_joints(
                edges, bbs, permutations
            )
        ],
        dtype=int,
    )
