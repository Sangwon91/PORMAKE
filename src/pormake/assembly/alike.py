"""Turn linkers and methyl groups of a structure the way its symmetry asks for.

What is turned one by one follows no symmetry. A turn is kept only if the structure is
about as good with it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from ..platform.log import logger
from .choice import nearly
from .draft import Draft, connect, groups_of
from .edge_ends import Blocks, EdgeEnds, filled
from .equivalence import arrange_linkers, max_energy, typed_by_blocks
from .fits import superimpose
from .linker_states import Linkers
from .methyl import turn_methyls
from .methyl_choice import SAME_CONTACT
from .methyl_symmetry import turn_together
from .partner_orders import directed
from .task import Task
from .twist import connection_groups


def typed_net(
    topology: Topology, bbs: Blocks, given: Mapping[int, NDArray[np.int64]]
) -> Topology:
    """Return the net whose types tell which slots can be equivalent.

    What the source of the net says about this must not matter. But whoever
    gives the order of connection points describes one structure, such as a
    crystal that was taken apart, and the types of its net belong to it.
    """
    return topology if given else typed_by_blocks(topology, bbs)


def turn_alike(task: Task, draft: Draft) -> Draft:
    """Turn those linkers alike that symmetry makes equivalent."""
    topology, edges, given = task.topology, task.edges, task.given
    # A linker between nodes of different types has the direction that was asked
    # for, and one with an open end points at another one.
    fixed = (
        set(given)
        | directed(task, draft.permutations)
        | {
            edge.slot
            for edge in edges
            if np.ptp(topology.node_types[list(edge.nodes)])
            or (
                (bb := draft.blocks[edge.slot]) is not None
                and bb.open_ends.size
            )
        }
    )
    bbs = list(draft.located_bbs)
    for edge in edges:
        bbs[edge.slot] = draft.blocks[edge.slot]
    groups = groups_of(draft.blocks, bbs)
    linkers = Linkers(
        edges, cell_of(draft.net.atoms), bbs, draft.permutations, groups, fixed
    )
    arrangement = arrange_linkers(
        typed_net(topology, bbs, given),
        linkers,
        bbs,
        linkers.twists_of(draft.located_bbs),
    )
    draft = _turn_methyls(draft, edges)
    if arrangement is None:
        return draft
    located_bbs = list(draft.located_bbs)
    permutations = list(draft.permutations)
    for n, slot in enumerate(linkers.slots):
        order, twist = arrangement.orders[n], arrangement.twists[n]
        turned = filled(bbs, slot).copy()
        turned.atoms.set_positions(linkers.rods[order][n].positions(twist))
        located_bbs[slot] = turned
        groups[slot] = filled(groups, slot).moved(turned)
        if order:
            permutations[slot] = np.asarray(permutations[slot])[::-1]
    result = replace(
        draft,
        permutations=permutations,
        **connect(draft.net, edges, located_bbs, permutations, groups),
    )
    result = _turn_methyls(result, edges)
    logger.debug(
        "With %d kinds of linkers and %d operations the strain is %.4g instead "
        "of %.4g.",
        arrangement.n_kinds,
        arrangement.n_operations,
        result.strain,
        draft.strain,
    )
    limit = draft.strain
    if arrangement.n_kinds < arrangement.n_given:
        limit = max_energy(limit, linkers.n)
    return result if result.strain <= nearly(limit) else draft


def _turn_methyls(draft: Draft, edges: Sequence[EdgeEnds]) -> Draft:
    """Turn methyl groups that overlap with other atoms."""
    turned = turn_methyls(draft.located_bbs, cell_of(draft.net.atoms))
    if not turned:
        return draft
    located_bbs = list(draft.located_bbs)
    groups = groups_of(draft.blocks, located_bbs)
    for slot, bb in turned.items():
        located_bbs[slot], groups[slot] = bb, connection_groups(bb)
    result = replace(
        draft,
        **connect(draft.net, edges, located_bbs, draft.permutations, groups),
    )
    return result if result.strain <= nearly(draft.strain) else draft


def turn_methyls_together(
    draft: Draft, before: list[BuildingBlock | None], edges: Sequence[EdgeEnds]
) -> tuple[Draft, list[BuildingBlock | None]]:
    """Turn all methyl groups of a finished structure by its symmetry.

    Parameters
    ----------
    draft : Draft
        The structure.
    before : list of BuildingBlock or None
        Its blocks before they settled.
    edges : list of EdgeEnds
        Ends of all edge slots.

    Returns
    -------
    draft : Draft
        The structure with other hydrogen atoms.
    before : list of BuildingBlock or None
        The blocks from before with the same ones, so that every block still
        moves as a whole when it settles.
    """
    turned = turn_together(draft.located_bbs, cell_of(draft.net.atoms))
    if not turned:
        return draft, before
    given = before
    located_bbs, before = list(draft.located_bbs), list(before)
    for slot, bb in turned.items():
        before[slot] = (
            _laid_like(bb, filled(located_bbs, slot), filled(before, slot))
            if draft.outcome.changed
            else bb
        )
        located_bbs[slot] = bb
    result = replace(
        draft,
        **connect(draft.net, edges, located_bbs, draft.permutations),
    )
    closer = result.contact < draft.contact - SAME_CONTACT
    if closer and result.overlap > draft.overlap:
        # Where the groups were turned one by one, there was more room.
        return draft, given
    return result, before


def _laid_like(
    bb: BuildingBlock, here: BuildingBlock, there: BuildingBlock
) -> BuildingBlock:
    """Return a block where another copy of it lies.

    Parameters
    ----------
    bb : BuildingBlock
        The block. Its atoms may differ a little from those of the others.
    here, there : BuildingBlock
        Equal blocks in two places, the first one where ``bb`` is.
    """
    start, stop = here.atoms.positions, there.atoms.positions
    center, goal = start.mean(axis=0), stop.mean(axis=0)
    rotation, _ = superimpose(stop - goal, start - center)
    laid = bb.copy()
    moved = (bb.atoms.positions - center) @ rotation + goal
    # What did not change is where it was, to the last digit.
    same = (bb.atoms.positions == start).all(axis=1)
    laid.atoms.set_positions(np.where(same[:, None], stop, moved))
    return laid
