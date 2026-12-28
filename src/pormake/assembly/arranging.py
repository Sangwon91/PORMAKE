"""Choose how the nodes are turned by building structures and comparing them.

Simple models of the net say which orientations are promising. Which one is the best
shows only in the whole structure, whose shape follows from the blocks.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from ..platform.log import logger
from .alike import typed_net
from .assembling import assemble
from .draft import SAME_STRAIN, Draft, find_best
from .edge_ends import filled, list_joints
from .fits import Fit, good_fits
from .laying_linkers import stand_up
from .open_ends import turn_to_open_ends
from .orientation import NodeChoice, NodeOrientations
from .partner_orders import SAME_FIT, choose_orders, labels, local_changes
from .several_bonds import IncompatibleJoint, first_assignment
from .task import Task

# A structure with less strain per edge than this needs no further attempts to
# improve it.
SMALL_STRAIN = 1.0

# How often the orientations of the nodes are chosen anew on the net that
# resulted from the last choice.
MAX_ROUNDS = 3

# If the nodes can be turned in no more ways than this, all of them may be built.
MAX_LISTED = 16


#: Structures by what tells them apart: for every node, whether its block is
#: mirrored, and the connection point for each of its neighbors.
type Built = dict[tuple[tuple[bool, tuple[int, ...]], ...], Draft]


def arrange_nodes(
    task: Task, gains: Mapping[int, float], built: Built, net: Topology
) -> tuple[Draft, NodeOrientations | None]:
    """Assemble the framework with the best orientations of its nodes.

    The orientations are chosen with simple models of the net, and then
    again for the shape that the blocks give it. Each
    choice is built and judged by the whole structure.

    Parameters
    ----------
    task : Task
        The net and its blocks.
    gains : dict
        Used in place of those of the task.
    built : dict
        Structures that are not built again. New ones are added.
    net : Topology
        The first choices are made for its shape.

    Returns
    -------
    draft : Draft
        The best structure.
    orientations : NodeOrientations
        Those that the nodes could have, or None for a forced bond count.
    """
    if task.options.keeps_given_hands:
        nodes = map(int, task.topology.node_indices)
        gains = {
            **gains,
            **{id(task.bbs[i]): math.inf for i in nodes if i in task.given},
        }
    task = replace(task, bbs=_stand_linkers_up(task))
    topology = typed_net(task.topology, task.bbs, task.given)
    changes = local_changes(task)
    fits = _list_fits(task, gains, changes=changes)
    if changes:
        fits, fixed, missing = choose_orders(task, topology, fits)
        if missing:
            # An unequal count can create extra bonds. Let the usual
            # geometry search compare the different counts first.
            fits, fixed = _list_fits(task, gains), {}
        orders = task.permutations.copy()
        for slot, order in fixed.items():
            orders[slot] = order
        task = replace(task, permutations=orders)
    orientations = NodeOrientations(
        topology, task.edges, task.bbs, task.permutations, fits
    )
    try:
        best = _Trials(task, built).search(orientations, net)
    except IncompatibleJoint:
        fits = _list_fits(task, gains, split=True)
        paired = _pair_bonds(task, fits)
        if paired is None:
            raise
        task, fits = paired
        forced = NodeOrientations(
            topology, task.edges, task.bbs, task.permutations, fits
        )
        best = _Trials(task, {}).search(forced, net)
        # A change of node orientation could also require reversing linkers.
        orientations = None
    if best.has_room and best.strain > best.joints.strain:
        # Closing the gaps may have pushed blocks into each other.
        unshifted = assemble(
            task,
            best.blocks,
            best.permutations,
            best.mirrored,
            align=True,
            shifted=best,
        )
        if unshifted.strain < best.strain * (1 - SAME_STRAIN):
            best = unshifted
    return best, orientations


def list_arrangements(
    task: Task, orientations: NodeOrientations, built: Built
) -> list[Draft]:
    """Return structures with other orientations, the least strained first.

    These are the ones that were built already, and all there can be if they are few.
    Many of them are equivalent by symmetry, so there is only one of each strain.

    Parameters
    ----------
    task : Task
        The net and its blocks.
    orientations : NodeOrientations
        Those that the nodes can have.
    built : dict
        See :func:`arrange_nodes`.
    """
    trials = _Trials(
        replace(
            task, bbs=_stand_linkers_up(task), permutations=orientations.orders
        ),
        built,
    )
    for choice in orientations.list_choices(MAX_LISTED):
        trials.build(choice)
    allowed = {
        slot
        for slot, fits in zip(
            orientations.slots, orientations.fits, strict=True
        )
        if any(fit.mirrored for fit in fits)
    }
    left = [
        draft
        for draft in built.values()
        if draft.has_room and allowed.issuperset(draft.mirrored)
    ]
    different: list[Draft] = []
    while left:
        limit = min(draft.strain for draft in left) * (1 + SAME_STRAIN)
        # Not the lowest one, because rounding errors would choose it.
        different.append(next(d for d in left if d.strain <= limit))
        left = [draft for draft in left if draft.strain > limit]
    return different


def _stand_linkers_up(task: Task) -> list[BuildingBlock | None]:
    """Return the blocks by slot with the linkers along one axis."""
    different = {
        id(bb): bb
        for edge in task.edges
        if (bb := task.bbs[edge.slot]) is not None
    }
    linkers = {key: stand_up(bb) for key, bb in different.items()}
    # The same block may be a node elsewhere.
    bbs = list(task.bbs)
    for edge in task.edges:
        bbs[edge.slot] = linkers.get(id(bbs[edge.slot]))
    return bbs


def _list_fits(
    task: Task,
    gains: Mapping[int, float],
    *,
    split: bool = False,
    changes: Mapping[int, NDArray[np.float64]] | None = None,
) -> dict[int, list[Fit]]:
    """Return the good fits of every node slot. Equal slots share a list."""
    topology, bbs, given = task.topology, task.bbs, task.given
    known = {}
    fits = {}
    for i in map(int, topology.node_indices):
        bb = filled(bbs, i)
        target = topology.local_structure(i).positions
        order = given.get(i)
        costs = changes.get(i) if changes else None
        key = (
            id(bb),
            None if costs is None else costs.tobytes(),
            target.round(5).tobytes(),
            None if order is None else tuple(order),
        )
        if key not in known:
            points = bb.local_structure().positions
            widths = None
            if costs is not None:
                widths = labels(task.points[i])
            elif bb.has_several_bonds:
                widths = (
                    _kinds_of_counts(bb)
                    if split
                    else np.array(list(map(len, bb.holders)))
                )
            known[key] = good_fits(
                target,
                points,
                gains[id(bb)],
                order,
                widths=widths,
                changes=costs,
            )
        fits[i] = known[key]
    return fits


type Multiplicities = tuple[int, ...]


def _multiplicities(block: BuildingBlock) -> list[Multiplicities]:
    """How many bonds each distinct atom supplies at each point."""
    return [
        tuple(sorted(Counter(h).values(), reverse=True)) for h in block.holders
    ]


def _kinds_of_counts(block: BuildingBlock) -> NDArray[np.int64]:
    """Number the different ways a point can supply its bonds."""
    counts = _multiplicities(block)
    numbers = {kind: i for i, kind in enumerate(dict.fromkeys(counts))}
    return np.array([numbers[kind] for kind in counts], np.int64)


def _counts(
    task: Task, slot: int, fits: list[Fit]
) -> dict[tuple[Multiplicities, ...], list[Fit]]:
    """Group fits that give every neighbor the same counts."""
    counts = _multiplicities(filled(task.bbs, slot))
    groups: dict[tuple[Multiplicities, ...], list[Fit]] = {}
    for fit in fits:
        groups.setdefault(tuple(counts[i] for i in fit.permutation), []).append(
            fit
        )
    return groups


def _compatible(a: Multiplicities, b: Multiplicities) -> bool:
    """Can the atoms be paired without using one pair twice?"""
    if sum(a) != sum(b):
        return min(sum(a), sum(b)) == 1 and max(*a, *b) == 1
    # The k busiest atoms on one side can take at most k bonds from
    # each atom on the other side (the Gale-Ryser criterion).
    return all(
        sum(a[:k]) <= sum(min(k, n) for n in b) for k in range(1, len(a) + 1)
    )


def _limits(
    task: Task,
    columns: Mapping[tuple[int, int], Mapping[Multiplicities, list[int]]],
) -> list[list[int]]:
    """Forbid pairs of patterns that leave an impossible joint."""
    natural = [
        None
        if bb is None
        else np.arange(bb.n_connection_points, dtype=np.int64)
        for bb in task.bbs
    ]
    return [
        left + right
        for a, p, b, q, _ in list_joints(task.edges, task.bbs, natural)
        for x, left in columns[a, p].items()
        for y, right in columns[b, q].items()
        if not _compatible(x, y)
    ]


def _pair_bonds(
    task: Task, nodes: dict[int, list[Fit]]
) -> tuple[Task, dict[int, list[Fit]]] | None:
    """Retry an impossible pairing with the bond counts as constraints.

    Look for one pattern per block that permits distinct pairs of atoms at
    every joint. A linker, too, can have two different ends. Prefer the
    patterns whose best fits have the least squared error on the net.
    """
    fits = nodes.copy()
    for edge in task.edges:
        i = edge.slot
        order = task.permutations[i]
        if order is not None:
            fits[i] = [Fit(order, False, 0.0)]
            if i not in task.given:
                fits[i].append(Fit(order[::-1], False, 0.0))
    columns = defaultdict(lambda: defaultdict(list))
    options = []
    sizes = []
    costs = []
    for slot, choices in fits.items():
        patterns = _counts(task, slot, choices)
        sizes.append(len(patterns))
        for pattern, group in patterns.items():
            for p, width in enumerate(pattern):
                columns[slot, p][width].append(len(options))
            options.append((slot, group))
            costs.append(min(f.rmsd for f in group) ** 2)
    selected = first_assignment(costs, sizes, _limits(task, columns), SAME_FIT)
    if not selected:
        return None
    orders = task.permutations.copy()
    restricted = {}
    for rank in selected:
        slot, group = options[rank]
        if slot in nodes:
            restricted[slot] = group
        else:
            orders[slot] = group[0].permutation
    return replace(task, permutations=orders), restricted


class _Trials:
    """Structures that are built to find the best choice for all nodes.

    Parameters
    ----------
    task : Task
        The net and its blocks.
    built : dict
        See :func:`arrange_nodes`.
    """

    def __init__(self, task: Task, built: Built) -> None:
        """Start without any structure of this search."""
        self.task, self.built = task, built
        self.drafts: dict[tuple[int, ...], Draft] = {}
        self.refusal: IncompatibleJoint | None = None
        self.mirror_images: dict[int, BuildingBlock] = {}
        self.enough = SMALL_STRAIN * len(task.edges)

    def search(self, orientations: NodeOrientations, net: Topology) -> Draft:
        """Return the best structure, starting with the shape of a net."""
        states = self._try_all(orientations.choices(net))
        for _ in range(MAX_ROUNDS - 1):
            best = self.drafts[states]
            if not best.has_room or best.strain < self.enough:
                break
            states = self._try_all(orientations.choices(best.net, states))
            if self.drafts[states] is best:
                break
        return self.drafts[states]

    def _try_all(self, groups: Iterable[list[NodeChoice]]) -> tuple[int, ...]:
        """Build choices for several shapes of the net, and return the best so far."""
        for choices in groups:
            self._try(choices)
            if (
                self.drafts
                and self.drafts[find_best(self.drafts)].strain < self.enough
            ):
                break
        if not self.drafts and self.refusal is not None:
            raise self.refusal
        return find_best(self.drafts)

    def _try(self, choices: list[NodeChoice]) -> None:
        """Build choices until it is clear that others will not help."""
        strains: list[float] = []
        for choice in choices:
            if choice.states in self.drafts:
                continue
            draft = self.build(choice)
            if draft is None:
                continue
            self.drafts[choice.states] = draft
            logger.debug(
                "Arrangement %d: strain %.4g, RMSD %.3f, misfit %.3f. It "
                "is %sproven that no other suits this net better.",
                len(self.drafts),
                draft.strain,
                draft.rmsds.max(),
                draft.relax_obj,
                "" if choice.is_optimal else "not ",
            )
            # Where one choice is as good as another, the next ones
            # hardly make a difference either.
            if draft.strain < self.enough or any(
                math.isclose(draft.strain, other, rel_tol=SAME_STRAIN)
                for other in strains
            ):
                return
            strains.append(draft.strain)

    def build(self, choice: NodeChoice) -> Draft | None:
        """Return the structure for a choice of fits."""
        key = tuple(
            (fit.mirrored, tuple(fit.permutation))
            for fit in choice.fits.values()
        )
        if key not in self.built:
            try:
                self.built[key] = self._assemble(choice)
            except IncompatibleJoint as error:
                # A different orientation can put like ends together.
                self.refusal = error
                return None
        return self.built[key]

    def _assemble(self, choice: NodeChoice) -> Draft:
        """Build the structure for a choice of fits."""
        task = self.task
        blocks, orders = list(task.bbs), list(task.permutations)
        for i, fit in choice.fits.items():
            orders[i] = fit.permutation
            if fit.mirrored:
                blocks[i] = self._mirror_image_of(filled(blocks, i))
        orders = turn_to_open_ends(task.edges, blocks, orders, task.given)
        mirrored = tuple(i for i, f in choice.fits.items() if f.mirrored)
        return assemble(task, blocks, orders, mirrored, align=True)

    def _mirror_image_of(self, bb: BuildingBlock) -> BuildingBlock:
        """Return the mirror image of a block, one object for all slots."""
        if id(bb) not in self.mirror_images:
            self.mirror_images[id(bb)] = bb.make_chiral_building_block()
        return self.mirror_images[id(bb)]
