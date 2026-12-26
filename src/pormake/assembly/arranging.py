"""Choose how the nodes are turned by building structures and comparing them.

Simple models of the net say which orientations are promising. Which one is the best
shows only in the whole structure, whose shape follows from the blocks.
"""

import math
from dataclasses import replace

from ..platform.log import logger
from .alike import typed_net
from .assembling import assemble
from .draft import SAME_STRAIN, find_best
from .fits import good_fits
from .open_ends import turn_to_open_ends
from .orientation import NodeOrientations
from .twist import stand_up

# A structure with less strain per edge than this needs no further attempts to
# improve it.
SMALL_STRAIN = 1.0

# How often the orientations of the nodes are chosen anew on the net that
# resulted from the last choice.
MAX_ROUNDS = 3


def arrange_nodes(task, gains, built, net):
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
        Those that the nodes could have.
    """
    if task.options.keeps_given_hands:
        nodes = map(int, task.topology.node_indices)
        gains = gains | {
            id(task.bbs[i]): math.inf for i in nodes if i in task.given
        }
    task = replace(task, bbs=_stand_linkers_up(task))
    orientations = NodeOrientations(
        typed_net(task.topology, task.bbs, task.given),
        task.edges,
        task.bbs,
        task.permutations,
        _list_fits(task.topology, task.bbs, task.given, gains),
    )
    best = _Trials(task, built).search(orientations, net)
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


def _stand_linkers_up(task):
    """Return the blocks by slot with the linkers along one axis."""
    linkers = {
        id(task.bbs[edge.slot]): stand_up(task.bbs[edge.slot])
        for edge in task.edges
        if task.bbs[edge.slot] is not None
    }
    # The same block may be a node elsewhere.
    bbs = list(task.bbs)
    for edge in task.edges:
        bbs[edge.slot] = linkers.get(id(bbs[edge.slot]))
    return bbs


def _list_fits(topology, bbs, given, gains):
    """Return the good fits of every node slot. Equal slots share a list."""
    known = {}
    fits = {}
    for i in map(int, topology.node_indices):
        bb = bbs[i]
        target = topology.local_structure(i).positions
        order = given.get(i)
        key = (
            id(bb),
            target.round(5).tobytes(),
            None if order is None else tuple(order),
        )
        if key not in known:
            points = bb.local_structure().positions
            known[key] = good_fits(target, points, gains[id(bb)], order)
        fits[i] = known[key]
    return fits


class _Trials:
    """Structures that are built to find the best choice for all nodes.

    Parameters
    ----------
    task : Task
        The net and its blocks.
    built : dict
        See :func:`arrange_nodes`.
    """

    def __init__(self, task, built):
        """Start without any structure of this search."""
        self.task, self.built = task, built
        self.drafts = {}
        self.mirror_images = {}
        self.enough = SMALL_STRAIN * len(task.edges)

    def search(self, orientations, net):
        """Return the best structure, starting with the shape of a net."""
        states, best = None, None
        for _ in range(MAX_ROUNDS):
            for choices in orientations.choices(net, states):
                self._try(choices)
                states = find_best(self.drafts)
                if self.drafts[states].strain < self.enough:
                    break
            last, best = best, self.drafts[states]
            if best is last or not best.has_room or best.strain < self.enough:
                break
            net = best.net
        return best

    def _try(self, choices):
        """Build choices until it is clear that others will not help."""
        strains = []
        for choice in choices:
            if choice.states in self.drafts:
                continue
            self.drafts[choice.states] = draft = self._build(choice)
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

    def _build(self, choice):
        """Return the structure for a choice of fits."""
        key = tuple(
            (fit.mirrored, tuple(fit.permutation))
            for fit in choice.fits.values()
        )
        if key not in self.built:
            self.built[key] = self._assemble(choice)
        return self.built[key]

    def _assemble(self, choice):
        """Build the structure for a choice of fits."""
        task = self.task
        blocks, orders = list(task.bbs), list(task.permutations)
        for i, fit in choice.fits.items():
            orders[i] = fit.permutation
            if fit.mirrored:
                blocks[i] = self._mirror_image_of(blocks[i])
        orders = turn_to_open_ends(task.edges, blocks, orders, task.given)
        mirrored = tuple(i for i, f in choice.fits.items() if f.mirrored)
        return assemble(task, blocks, orders, mirrored, align=True)

    def _mirror_image_of(self, bb):
        """Return the mirror image of a block, one object for all slots."""
        if id(bb) not in self.mirror_images:
            self.mirror_images[id(bb)] = bb.make_chiral_building_block()
        return self.mirror_images[id(bb)]
