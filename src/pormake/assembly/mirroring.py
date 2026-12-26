"""Decide whether some nodes get the mirror images of their blocks.

The net adapts to its blocks, so what mirror images gain is only known when the structure
has been built with and without them.
"""

import numpy as np

from .arranging import arrange_nodes
from .assembling import assemble
from .contacts import CLASH_FRACTION
from .fits import MIN_MIRROR_GAIN
from .located_nodes import locate_nodes
from .open_ends import turn_to_open_ends

# If atoms overlap, mirror images are used if they raise the closest contact by
# this much, or remove the overlap.
MIN_CONTACT_GAIN = 0.05


def choose_hands(task):
    """Assemble the best structure, with mirror images where they pay.

    Parameters
    ----------
    task : Task
        The net and its blocks.

    Returns
    -------
    draft : Draft
        The best structure.
    orientations : NodeOrientations or None
        Those that the nodes could have, ``None`` if the locator decided.
    """
    built = {}
    found = _find_draft(task, task.gains, built)
    if any(task.gains[id(task.bbs[i])] > 0 for i in found[0].mirrored):
        found = _prefer_own_hand(task, found, built)
    if task.options.optimize and found[0].contact < CLASH_FRACTION:
        found = _make_room(task, found, built)
    return found


def _find_draft(task, gains, built, net=None):
    """Return the best structure and what it was chosen from.

    Parameters
    ----------
    task : Task
        The net and its blocks.
    gains : dict
        What a mirror image has to save, in place of that of the task.
    built : dict
        See :func:`~pormake.assembly.arranging.arrange_nodes`.
    net : Topology, optional
        The shape for which the first choices are made, by default that of
        the net before scaling.
    """
    if task.options.optimize:
        return arrange_nodes(
            task, gains, built, task.topology if net is None else net
        )
    blocks, orders, mirrored = locate_nodes(task, gains)
    orders = turn_to_open_ends(task.edges, blocks, orders, task.given)
    return assemble(task, blocks, orders, mirrored, align=False), None


def _prefer_own_hand(task, found, built):
    """Return the structure without mirror images if it fits as well.

    Those that cost nothing stay allowed. ``found`` and the result are what
    :func:`_find_draft` returns.
    """
    # The net adapts to its blocks, so what a mirror image gains is only
    # known in the end.
    gains = {key: gain and np.inf for key, gain in task.gains.items()}
    own, draft = _find_draft(task, gains, built), found[0]
    if own[0].has_room >= draft.has_room and (
        own[0].rmsds.max() < draft.rmsds.max() + MIN_MIRROR_GAIN
    ):
        return own
    return found


def _make_room(task, found, built):
    """Return a structure with mirror images if atoms overlap less in it.

    ``found`` and the result are what :func:`_find_draft` returns.
    """
    # Both hands of a block without stereocenter exist, so using them
    # is better than atoms that overlap.
    free = {
        key: gain if np.isinf(gain) else 0.0 for key, gain in task.gains.items()
    }
    if free == task.gains:
        return found
    draft = found[0]
    other = _find_draft(task, free, built, draft.net)
    wanted = min(CLASH_FRACTION, draft.contact + MIN_CONTACT_GAIN)
    if other[0].contact >= wanted and other[0].strain < draft.strain:
        return other
    return found
