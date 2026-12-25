"""The operations of a net, and the groups of them, from large to small.

:mod:`pormake.assembly.equivalence` and :mod:`pormake.assembly.regular_nodes` look for the
largest group that the building blocks can follow. Finding the groups takes
longer than using them, so they are kept for the nets that were used last.
"""

import heapq
import itertools
from collections import OrderedDict
from functools import cached_property
from threading import Lock

import numpy as np

from ..nets.operations import NetGroup, NetSlots, subgroups_of
from .joint_symmetry import _subset_elements

# How many groups are listed at most.
MAX_GROUPS = 60
# Nets with more operations times slots are left alone, to save memory.
MAX_IMAGES = 1_000_000
# How many nets are remembered, and for how many arrangements of nodes in each.
KEPT_NETS = 8
KEPT_LISTS = 16


class NetSymmetry:
    """The operations that map a net onto itself.

    Parameters
    ----------
    topology : Topology
        The net before scaling.

    Attributes
    ----------
    group : operations.NetGroup
        All of them.
    is_small : bool
        Whether there are few enough to work with.
    """

    def __init__(self, topology):
        """Find the operations."""
        net = NetSlots(topology)
        self.group = NetGroup(net.symmetry(), net)
        self.is_small = self.group.order * topology.n_slots <= MAX_IMAGES
        self._cell = topology.atoms.cell[:]
        self._lists, self._lock = OrderedDict(), Lock()

    @property
    def images(self):
        """numpy.ndarray of int, shape (g, n_slots): The image of each slot."""
        return self.group.slot_permutations

    @cached_property
    def turns(self):
        """numpy.ndarray of shape (g, 3, 3): They turn Cartesian rows."""
        rotations = np.swapaxes(self.group.operations.rotations, 1, 2)
        u, _, v = np.linalg.svd(
            np.linalg.inv(self._cell) @ rotations @ self._cell
        )
        return np.repeat(u @ v, self.group.n_t, axis=0)

    def groups(self, start, slots):
        """Yield groups of operations from the largest to smaller ones.

        Parameters
        ----------
        start : numpy.ndarray of int
            The operations of the first group.
        slots : numpy.ndarray of int
            Groups with fewer sets of equivalent slots among these come first.

        Yields
        ------
        numpy.ndarray of int
            The operations of a group.
        """
        key = np.asarray(start).tobytes(), np.asarray(slots).tobytes()
        with self._lock:
            # What is known already, and the search for the rest.
            entry = self._lists.setdefault(key, [[], None])
            self._lists.move_to_end(key)
            if len(self._lists) > KEPT_LISTS:
                self._lists.popitem(last=False)
        for n in itertools.count():
            with self._lock:
                known, rest = entry
                if n == len(known):
                    if rest is None:
                        rest = itertools.islice(
                            self._search(start, slots), n, None
                        )
                    # If this is interrupted, the search starts again.
                    entry[1] = None
                    group = next(rest, None)
                    entry[1] = rest
                    if group is None:
                        return
                    known.append(group)
            yield known[n]

    def _search(self, start, slots):
        """Find what :meth:`groups` yields."""
        images = self.images[:, slots]

        def entry(group, members):
            """Return what the queue is sorted by, and the group."""
            n_sets = len(np.unique(images[members].min(axis=0)))
            return n_sets, -len(members), next(count), group, members

        count = itertools.count()
        members = _subset_elements(self.group, start)
        largest = self.group.subgroup(np.asarray(start))
        queue = [entry(largest, members)]
        seen = {np.sort(members).tobytes()}
        for _ in range(MAX_GROUPS):
            if not queue:
                return
            *_, group, members = heapq.heappop(queue)
            yield np.sort(members)
            if group.order == 1:
                continue
            for _, elements, _ in subgroups_of(group):
                smaller = members[_subset_elements(group, elements)]
                key = np.sort(smaller).tobytes()
                if key not in seen:
                    seen.add(key)
                    child = group.subgroup(np.asarray(elements))
                    heapq.heappush(queue, entry(child, smaller))


_known = {}
_lock = Lock()


def symmetry_of(topology):
    """Return the :class:`NetSymmetry` of a net, which may be known already."""
    atoms = topology.atoms
    key = tuple(
        np.asarray(part).tobytes()
        for part in (
            atoms.cell[:],
            atoms.positions,
            topology.node_types,
            topology.edge_types,
            [
                [n.index, *n.distance_vector]
                for slot in topology.edge_indices
                for n in topology.neighbor_list[slot]
            ],
        )
    )
    with _lock:
        found = _known.pop(key, None)
    if found is None:
        found = NetSymmetry(topology)
    with _lock:
        _known[key] = found
        while len(_known) > KEPT_NETS:
            del _known[next(iter(_known))]
    return found
