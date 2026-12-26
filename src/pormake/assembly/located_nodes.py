"""Let the locator orient the block of every node, whatever its neighbors are.

This is how a structure is built without optimization, and with a locator that has ideas
of its own.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..platform.local_structure import LocalStructure
from .edge_ends import filled
from .fits import good_fits
from .locator import Locator
from .task import Task


def locate_nodes(
    task: Task, gains: Mapping[int, float]
) -> tuple[
    list[BuildingBlock | None], list[NDArray[np.int64] | None], tuple[int, ...]
]:
    """Let the locator orient the block of every node.

    The best RMSD of a block on a node type is determined once, on the
    first slot. Slots where the quick search ends above it are searched
    again with ``accuracy`` slices, then with the mirror image of the
    block.

    Parameters
    ----------
    task : Task
        The net and its blocks.
    gains : dict
        Used in place of those of the task.

    Returns
    -------
    blocks : list
        Oriented copies of the node blocks by slot, not yet translated.
        Edge slots hold their linkers.
    permutations : list
        The given ones completed by those of the nodes.
    mirrored : tuple of int
        Slots with the mirror image of their block.
    """
    topology, bbs, given = task.topology, task.bbs, task.given
    locator, accuracy = task.options.locator, task.options.accuracy
    blocks, permutations = list(bbs), list(task.permutations)
    mirrored = []
    best_rmsds = {}
    for i in map(int, topology.node_indices):
        bb, gain = filled(bbs, i), gains[id(bbs[i])]
        target = topology.local_structure(i)
        if i in given:
            # Only orientation. Translations follow once the net is scaled.
            permutations[i] = given[i]
            only, *_ = good_fits(
                target.positions,
                bb.local_structure().positions,
                gain,
                given[i],
            )
            if only.mirrored:
                bb = bb.make_chiral_building_block()
                mirrored.append(i)
            blocks[i], _ = locator.locate_with_permutation(target, bb, given[i])
            continue

        key = (topology.get_node_type(i), id(bb))
        if key not in best_rmsds:
            best_rmsds[key] = _best_rmsd(locator, target, bb, gain, accuracy)
        limit = best_rmsds[key] * 1.01 + 1e-3
        fit = locator.locate(target, bb)
        if fit[-1] > limit:
            fit = locator.locate(target, bb, max_n_slices=accuracy)
        if fit[-1] > limit and gain < np.inf:
            other = locator.locate(
                target,
                bb.make_chiral_building_block(),
                max_n_slices=accuracy,
            )
            if other[-1] < fit[-1] - gain:
                fit = other
                mirrored.append(i)
        blocks[i], permutations[i], rmsd = fit
        # The search on the first slot may have missed the best fit.
        best_rmsds[key] = min(best_rmsds[key], rmsd)
    return blocks, permutations, tuple(mirrored)


def _best_rmsd(
    locator: Locator,
    target: LocalStructure,
    bb: BuildingBlock,
    gain: float,
    accuracy: int,
) -> float:
    """Return the RMSD that a block or its mirror image can reach."""
    rmsd = locator.calculate_rmsd(target, bb, max_n_slices=accuracy)
    if gain < np.inf:
        other = locator.calculate_rmsd(target, bb.make_chiral_building_block())
        if other < rmsd - gain:
            return other
    return rmsd
