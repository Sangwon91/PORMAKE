"""Decide whether some nodes get the mirror images of their blocks.

The net adapts to its blocks, so what mirror images gain is only known when the structure
has been built with and without them.
"""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

from ..nets.topology import Topology
from .arranging import Built, arrange_nodes
from .assembling import assemble
from .contacts import CLASH_FRACTION
from .draft import Draft
from .fits import MIN_MIRROR_GAIN
from .located_nodes import locate_nodes
from .open_ends import turn_to_open_ends
from .orientation import NodeOrientations
from .task import Task

# If atoms overlap, mirror images are used if they raise the closest contact by
# this much, or remove the overlap.
MIN_CONTACT_GAIN = 0.05


class Found(NamedTuple):
    """The best structure, and what it was chosen from.

    Attributes
    ----------
    draft : Draft
        The structure.
    orientations : NodeOrientations or None
        Those that the nodes could have, ``None`` if the locator decided.
    built : dict
        See :func:`~pormake.assembly.arranging.arrange_nodes`.
    """

    draft: Draft
    orientations: NodeOrientations | None
    built: Built


def choose_hands(task: Task) -> Found:
    """Assemble the best structure, with mirror images where they pay.

    Parameters
    ----------
    task : Task
        The net and its blocks.

    Returns
    -------
    Found
    """
    built: Built = {}
    found = _find_draft(task, task.gains, built)
    if any(task.gains[id(task.bbs[i])] > 0 for i in found.draft.mirrored):
        found = _prefer_own_hand(task, found, built)
    if task.options.optimize and found.draft.contact < CLASH_FRACTION:
        found = _make_room(task, found, built)
    return found


def _find_draft(
    task: Task,
    gains: Mapping[int, float],
    built: Built,
    net: Topology | None = None,
) -> Found:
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
        return Found(
            *arrange_nodes(
                task, gains, built, task.topology if net is None else net
            ),
            built,
        )
    blocks, orders, mirrored = locate_nodes(task, gains)
    orders = turn_to_open_ends(task.edges, blocks, orders, task.given)
    draft = assemble(task, blocks, orders, mirrored, align=False)
    return Found(draft, None, built)


def _prefer_own_hand(task: Task, found: Found, built: Built) -> Found:
    """Return the structure without mirror images if it fits as well.

    Those that cost nothing stay allowed. ``found`` and the result are what
    :func:`_find_draft` returns.
    """
    # The net adapts to its blocks, so what a mirror image gains is only
    # known in the end.
    gains = {key: gain and np.inf for key, gain in task.gains.items()}
    own, draft = _find_draft(task, gains, built), found.draft
    if own.draft.has_room >= draft.has_room and (
        own.draft.rmsds.max() < draft.rmsds.max() + MIN_MIRROR_GAIN
    ):
        return own
    return found


def _make_room(task: Task, found: Found, built: Built) -> Found:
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
    draft = found.draft
    other = _find_draft(task, free, built, draft.net)
    wanted = min(CLASH_FRACTION, draft.contact + MIN_CONTACT_GAIN)
    if other.draft.contact >= wanted and other.draft.strain < draft.strain:
        return other
    return found
