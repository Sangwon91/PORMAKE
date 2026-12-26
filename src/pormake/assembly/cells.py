"""Arrange the blocks on the cell of the net, or on several of them if that is better.

In MOF-5 neighboring clusters are mirror images, which a cell with a single node cannot
hold. What a larger cell promises is estimated first and then compared as a whole.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from ..nets.topology import Topology
from ..platform.log import logger
from .alike import turn_alike
from .contacts import CLASH_FRACTION
from .draft import Draft
from .edge_ends import Image
from .fits import GOOD_FIT
from .layers import gather
from .mirroring import choose_hands
from .orientation import NodeOrientations
from .scaler import Scaler
from .settled_draft import settle_draft
from .task import Task, make_task

# A larger cell is worth trying when it promises to save at least this much
# strain per edge, and at least this fraction of all strain. It is worth its
# atoms when the finished structure saves as much.
MIN_GAIN_OF_SUPERCELL = 0.1
# Closest contacts that differ by no more than this are equally good.
SAME_CONTACT = 0.01


@dataclass(frozen=True)
class Structure:
    """What came out for the blocks on one choice of the cell.

    Attributes
    ----------
    task : Task
        The net and its blocks.
    before, draft : Draft
        The structure before and after it settled. Nothing is missing in it
        yet.
    better_supercell : tuple of int or None
        Repeats of the net that promise a better arrangement.
    cells : tuple of int
        How many cells of the net that was given the structure has.
    """

    task: Task
    before: Draft
    draft: Draft
    better_supercell: Image | None
    cells: Image = (1, 1, 1)

    @property
    def n_joints(self) -> int:
        """Number of bonds between blocks. Only open ends may leave none."""
        return max(len(self.draft.joint_lengths), 1)

    @property
    def strain(self) -> float:
        """What is wrong with an average bond between two blocks."""
        return self.draft.outcome.strain / self.n_joints

    def is_better_than(self, other: "Structure") -> bool:
        """Whether this structure is worth its larger number of atoms."""
        gain = MIN_GAIN_OF_SUPERCELL * max(1.0, other.strain)
        # Atoms that overlap a trifle more than before are no new overlap.
        least = min(CLASH_FRACTION, other.draft.contact - SAME_CONTACT)
        return (
            self.strain <= other.strain - gain and self.draft.contact >= least
        )


def place_blocks(
    task: Task, net: Topology, n_atoms: int, max_atoms: int
) -> Structure:
    """Return the best structure on one cell of the net or on several.

    Parameters
    ----------
    task : Task
        One cell of the net and its blocks.
    net : Topology
        The net as it was given, before :func:`~pormake.assembly.layers.gather`.
    n_atoms : int
        How many atoms one cell gets in the end.
    max_atoms : int
        No larger cell is tried that would have more.

    Returns
    -------
    Structure
        ``better_supercell`` is ``None`` if it was tried.
    """
    result = _place_on_one_cell(task)
    better = result.better_supercell
    # A scaler with ideas of its own may only know this net, and without
    # a strain, nobody can tell which structure is better.
    may_compare = type(task.options.scaler) is Scaler and np.isfinite(
        result.strain
    )
    if not better or not may_compare or math.prod(better) * n_atoms > max_atoms:
        return result
    n_cells = math.prod(better)
    larger = _place_on_one_cell(
        make_task(
            gather(net * better),
            task.bbs * n_cells,
            repeat(task.given, task.topology.n_slots, n_cells),
            task.gains,
            task.options,
        )
    )
    if not larger.is_better_than(result):
        return replace(result, better_supercell=None)
    logger.info(
        "%s is built on %dx%dx%d cells, because its blocks arrange "
        "better there: the strain falls from %.2f to %.2f. Pass "
        "max_enlarged_atoms=0 to keep one cell.",
        task.topology.name,
        *better,
        result.strain,
        larger.strain,
    )
    return replace(larger, cells=better, better_supercell=None)


def repeat[Value](
    by_slot: Mapping[int, Value], n_slots: int, n_cells: int
) -> dict[int, Value]:
    """Return a mapping from slots for a net that is repeated."""
    return {
        slot + n_slots * cell: value
        for cell in range(n_cells)
        for slot, value in by_slot.items()
    }


def _place_on_one_cell(task: Task) -> Structure:
    """Arrange the blocks on a net and let them settle.

    Nothing is logged that only concerns this one structure, as it may be
    dropped for another one.

    Returns
    -------
    Structure
    """
    draft, orientations = choose_hands(task)
    supercell = _suggest_supercell(draft, orientations)
    if task.options.optimize and draft.has_room:
        draft = turn_alike(task, draft)
    before = draft
    draft = settle_draft(task, draft)
    if draft.outcome.changed and draft.strain < MIN_GAIN_OF_SUPERCELL * len(
        task.edges
    ):
        supercell = None
    return Structure(task, before, draft, supercell)


def _suggest_supercell(
    draft: Draft, orientations: NodeOrientations | None
) -> Image | None:
    """Return repeats of the net that promise a better arrangement, or None."""
    # Blocks that do not suit their slots at all need no advice on how to
    # arrange them, and without strain there is nothing to gain.
    n_edges = len(draft.net.edge_indices)
    min_gain = MIN_GAIN_OF_SUPERCELL * max(n_edges, draft.strain)
    if (
        orientations is None
        or draft.rmsds.max() > GOOD_FIT
        or draft.strain < min_gain
    ):
        return None
    return orientations.find_better_supercell(draft.net, min_gain)
