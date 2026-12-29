"""Arrange the blocks on the cell of the net, or on several of them if that is better.

In MOF-5 neighboring clusters are mirror images, which a cell with a single node cannot
hold. What a larger cell promises is estimated first and then compared as a whole.

Bent linkers need neighbors that are turned in different ways, too. Whether that helps is
only known after the blocks have settled, so there is no estimate: if strain is left, the
larger cell is tried.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from ..blocks.building_block import BuildingBlock
from ..nets.repeats import repeat
from ..nets.topology import Topology
from ..platform.log import logger
from . import settling
from .alike import turn_alike
from .arranging import SMALL_STRAIN, list_arrangements
from .contacts import CLASH_FRACTION
from .draft import SAME_STRAIN, Draft
from .edge_ends import Image, list_joints
from .fits import GOOD_FIT
from .layers import gather
from .mirroring import Found, choose_hands, use_both_hands
from .orientation import NodeOrientations
from .partner_orders import alternate_images, changed_ends
from .rigid_blocks import MIN_BEND
from .scaler import Scaler
from .settled_draft import settle_draft
from .task import Task, make_task
from .twist import outward_directions

# A larger cell is worth trying when it promises to save at least this much
# strain per edge, and at least this fraction of all strain. It is worth its
# atoms when the finished structure saves as much.
MIN_GAIN = 0.1
# Closest contacts that differ by no more than this are equally good.
SAME_CONTACT = 0.01
# Mirror images of nodes are used if they remove an overlap, or raise the closest
# contact by this much.
MIN_CONTACT_GAIN = 0.05
# So many other arrangements of the nodes may settle if the first one stays strained.
MAX_OTHERS = 3

# Once an arrangement has settled, give the other starts a budget in
# slots. Always compare at least the closest competitor.
MAX_OTHER_SLOTS = 1000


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
    better_supercell: Image | None = None
    cells: Image = (1, 1, 1)

    @property
    def n_joints(self) -> int:
        """Number of places where blocks meet. Only open ends may leave none."""
        draft = self.draft
        n = len(draft.joint_lengths)
        if _has_several_bonds(draft):
            joints = list_joints(
                self.task.edges, draft.located_bbs, draft.permutations
            )
            n = len(joints) - len(draft.lonely)
        return max(n, 1)

    @property
    def strain(self) -> float:
        """What is wrong with an average bond between two blocks."""
        return self.draft.outcome.strain / self.n_joints

    def is_better_than(self, other: "Structure") -> bool:
        """Whether this structure is worth its larger number of atoms."""
        gain = MIN_GAIN * max(1.0, other.strain)
        return self.strain <= other.strain - gain and self._has_room_of(other)

    def keeps_more_bonds(self, other: "Structure", repeats: int) -> bool:
        """Compare bonds per cell when strain and overlaps are no worse."""
        return bool(
            self.task.points
            and self.strain <= other.strain + SAME_STRAIN
            and self._has_room_of(other)
            and changed_ends(self.task, self.draft.permutations)
            < repeats * changed_ends(other.task, other.draft.permutations)
        )

    def settled_better_than(self, other: "Structure") -> bool:
        """Whether the blocks fit better than in another arrangement of the nodes.

        Errors in their shapes explain a small difference. The other arrangement is the
        one that was chosen first, which is often more symmetric.
        """
        limit = np.sqrt(other.strain) - np.sqrt(settling.SAME_STRAIN)
        return bool(np.sqrt(self.strain) < limit and self._has_room_of(other))

    def removes_overlap_of(self, other: "Structure") -> bool:
        """Whether atoms that overlap in another structure do not, or clearly less."""
        contact = other.draft.contact
        return (
            contact < CLASH_FRACTION
            and self.draft.contact
            >= min(CLASH_FRACTION, contact + MIN_CONTACT_GAIN)
            and self.draft.strain < other.draft.strain
        )

    def _has_room_of(self, other: "Structure") -> bool:
        """Whether no atoms overlap that do not do so in another structure."""
        # Atoms that overlap a trifle more than before are no new overlap.
        least = min(CLASH_FRACTION, other.draft.contact - SAME_CONTACT)
        return self.draft.contact >= least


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
    if not larger.is_better_than(result) and not larger.keeps_more_bonds(
        result, n_cells
    ):
        return replace(result, better_supercell=None)
    logger.info(
        "%s is built on %dx%dx%d cells, because its blocks arrange "
        "better there: the strain changes from %.2f to %.2f. Pass "
        "max_enlarged_atoms=0 to keep one cell.",
        task.topology.name,
        *better,
        result.strain,
        larger.strain,
    )
    return replace(larger, cells=better, better_supercell=None)


def _place_on_one_cell(task: Task) -> Structure:
    """Arrange the blocks on a net and let them settle.

    Nothing is logged that only concerns this one structure, as it may be
    dropped for another one.

    Returns
    -------
    Structure
    """
    found = choose_hands(task)
    supercell = _suggest_supercell(found.draft, found.orientations)
    settled: dict[int, Structure] = {}

    def settle(draft: Draft) -> Structure:
        # Both searches draw from the same drafts in found.built. Allowing
        # mirror images changes the list, but not how a given draft settles.
        if id(draft) not in settled:
            settled[id(draft)] = _settle(task, draft)
        return settled[id(draft)]

    result = _try_others(settle(found.draft), found, settle)
    is_bent = task.options.may_settle and result.strain >= MIN_GAIN
    if is_bent or result.draft.contact < CLASH_FRACTION:
        result, promised = _try_both_hands(result, found, settle)
        supercell = supercell or promised
    draft = result.draft
    is_strained = draft.strain >= MIN_GAIN * len(task.edges)
    if draft.outcome.changed and not is_strained:
        supercell = None
    elif is_strained and supercell is None and task.options.may_settle:
        supercell = _tell_images_apart(task)
    supercell = supercell or alternate_images(task, draft.permutations)
    return replace(result, better_supercell=supercell)


def _settle(task: Task, draft: Draft) -> Structure:
    """Return a structure whose blocks have settled."""
    if task.options.optimize and draft.has_room:
        draft = turn_alike(task, draft)
    return Structure(task, draft, settle_draft(task, draft))


def _try_others(
    result: Structure, found: Found, settle: Callable[[Draft], Structure]
) -> Structure:
    """Let the nodes settle in other orientations if some strain is left.

    The orientations were compared before the blocks settled. Most of the strain that
    there is by then goes away, so the best choice may be another one.

    Returns
    -------
    Structure
        The given one if no other fits clearly better.
    """
    task = result.task
    if (
        found.orientations is None
        or not task.options.may_settle
        or not result.strain > SMALL_STRAIN * (1 + SAME_STRAIN)
    ):
        return result
    others = [
        draft
        for draft in list_arrangements(task, found.orientations, found.built)
        if draft.rmsds.max() <= GOOD_FIT
        and not math.isclose(
            draft.strain, found.draft.strain, rel_tol=SAME_STRAIN
        )
    ]
    count = MAX_OTHERS
    if result.draft.outcome.changed:
        count = min(count, max(1, MAX_OTHER_SLOTS // task.topology.n_slots))
    for i, draft in enumerate(others[:MAX_OTHERS]):
        if i >= count:
            break
        other = settle(draft)
        # Even a gain too small to replace the first draft can signal
        # a better arrangement further down the list.
        if other.strain < result.strain * (1 - SAME_STRAIN):
            count = MAX_OTHERS
        if other.settled_better_than(result):
            result = other
        if result.strain < SMALL_STRAIN:
            break
    return result


def _try_both_hands(
    result: Structure, found: Found, settle: Callable[[Draft], Structure]
) -> tuple[Structure, Image | None]:
    """Use mirror images of node blocks if they remove strain or an overlap.

    In a crystal, blocks that are chiral only by the turns of their rings often alternate
    with their mirror images.

    Returns
    -------
    Structure
        The given one if it is as good.
    tuple of int or None
        Repeats of the net that promise a better arrangement of both hands.
    """
    task = result.task
    both = use_both_hands(task, found)
    if both is None:
        return result, None
    # A second poor fit on a large net can take hundreds of steps to
    # settle. Skip it only if it starts with more strain and no better
    # contact, and no other arrangement fits the nodes well.
    if (
        task.topology.n_slots > MAX_OTHER_SLOTS
        and result.draft.outcome.changed
        and not task.points
        and found.draft.rmsds.max() > GOOD_FIT
        and both.draft.rmsds.max() > GOOD_FIT
        and both.draft.strain > found.draft.strain * (1 + SAME_STRAIN)
        and both.draft.contact <= found.draft.contact + SAME_CONTACT
        and both.orientations is not None
        and all(
            draft.rmsds.max() > GOOD_FIT
            for draft in list_arrangements(task, both.orientations, both.built)
        )
    ):
        return result, None
    other = _try_others(settle(both.draft), both, settle)
    is_better = task.options.may_settle and other.is_better_than(result)
    if is_better or other.removes_overlap_of(result):
        result = other
    return result, _suggest_supercell(both.draft, both.orientations)


def _has_several_bonds(draft: Draft) -> bool:
    """Return whether a connection point stands for more than one bond."""
    return any(bb and bb.has_several_bonds for bb in draft.located_bbs)


def _suggest_supercell(
    draft: Draft, orientations: NodeOrientations | None
) -> Image | None:
    """Return repeats of the net that promise a better arrangement, or None."""
    # Blocks that do not suit their slots at all need no advice on how to
    # arrange them, and without strain there is nothing to gain.
    n_edges = len(draft.net.edge_indices)
    strain = draft.strain
    if _has_several_bonds(draft):
        # Where such joints are twisted, atoms that should be partners overlap with
        # others. That says how bad this cell is, and not what another one has to gain.
        strain = 0.0
    min_gain = MIN_GAIN * max(n_edges, strain)
    if (
        orientations is None
        or draft.rmsds.max() > GOOD_FIT
        or draft.strain < min_gain
    ):
        return None
    return orientations.find_better_supercell(draft.net, min_gain)


def _tell_images_apart(task: Task) -> Image | None:
    """Return repeats of the net in which no bent linker joins a node to its image.

    The two arms of the node that such a linker takes are often opposite to each other,
    as those of an octahedron are, so its bonds cannot follow both. If the next node can
    be turned in another way, they can.
    """
    images = [
        edge.image
        for edge in task.edges
        if edge.nodes[0] == edge.nodes[1]
        and (linker := task.bbs[edge.slot]) is not None
        and _is_bent(linker)
    ]
    if not images:
        return None
    a, b, c = (2 if any(steps) else 1 for steps in zip(*images, strict=True))
    return a, b, c


def _is_bent(linker: BuildingBlock) -> bool:
    """Tell whether the two bonds of a linker point in different directions."""
    if linker.open_ends.size:
        return False
    first, second = outward_directions(linker, linker.attached_atoms.tolist())
    return bool(first @ second > -np.cos(np.radians(MIN_BEND)))
