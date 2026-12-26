"""The operations of a net, and the groups of them, from large to small.

:mod:`pormake.assembly.equivalence` and :mod:`pormake.assembly.regular_nodes` look for the
largest group that the building blocks can follow. Finding the groups takes
longer than using them, so they are kept for the nets that were used last.
"""

import heapq
import itertools
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from threading import Lock

import numpy as np
from numpy.typing import NDArray

from ..nets.operations import NetGroup, NetSlots, subgroups_of
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from .group_elements import subset_elements

# How many groups are listed at most.
MAX_GROUPS = 60
# Nets with more operations times slots are left alone, to save memory.
MAX_IMAGES = 1_000_000
# How many nets are remembered, and for how many arrangements of nodes in each.
KEPT_NETS = 8
KEPT_LISTS = 16


@dataclass(slots=True)
class _Listed:
    """How far a search for groups has come.

    Attributes
    ----------
    known : list of numpy.ndarray of int
        The groups that were found.
    rest : iterator or None
        Finds the next ones. ``None`` if it has to start again.
    """

    known: list[NDArray[np.int64]] = field(default_factory=list)
    rest: Iterator[NDArray[np.int64]] | None = None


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

    def __init__(self, topology: Topology) -> None:
        """Find the operations."""
        net = NetSlots(topology)
        self.group = NetGroup(net.symmetry(), net)
        self.is_small = self.group.order * topology.n_slots <= MAX_IMAGES
        self._cell = cell_of(topology.atoms)
        self._lists: OrderedDict[tuple[bytes, bytes], _Listed] = OrderedDict()
        self._lock = Lock()

    @property
    def images(self) -> NDArray[np.integer]:
        """numpy.ndarray of int, shape (g, n_slots): The image of each slot."""
        return self.group.slot_permutations

    @cached_property
    def turns(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (g, 3, 3): They turn Cartesian rows."""
        rotations = np.swapaxes(self.group.operations.rotations, 1, 2)
        u, _, v = np.linalg.svd(
            np.linalg.inv(self._cell) @ rotations @ self._cell
        )
        return np.repeat(u @ v, self.group.n_t, axis=0)

    def groups(
        self, start: NDArray[np.int64], slots: NDArray[np.int64]
    ) -> Iterator[NDArray[np.int64]]:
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
            listed = self._lists.setdefault(key, _Listed())
            self._lists.move_to_end(key)
            if len(self._lists) > KEPT_LISTS:
                self._lists.popitem(last=False)
        for n in itertools.count():
            with self._lock:
                known, rest = listed.known, listed.rest
                if n == len(known):
                    if rest is None:
                        rest = itertools.islice(
                            self._search(start, slots), n, None
                        )
                    # If this is interrupted, the search starts again.
                    listed.rest = None
                    group = next(rest, None)
                    listed.rest = rest
                    if group is None:
                        return
                    known.append(group)
            yield known[n]

    def _search(
        self, start: NDArray[np.int64], slots: NDArray[np.int64]
    ) -> Iterator[NDArray[np.int64]]:
        """Find what :meth:`groups` yields."""
        images = self.images[:, slots]

        def entry(
            group: NetGroup, members: NDArray[np.int64]
        ) -> tuple[int, int, int, NetGroup, NDArray[np.int64]]:
            """Return what the queue is sorted by, and the group."""
            n_sets = len(np.unique(images[members].min(axis=0)))
            return n_sets, -len(members), next(count), group, members

        count = itertools.count()
        members = subset_elements(self.group, start)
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
                smaller = members[subset_elements(group, elements)]
                key = np.sort(smaller).tobytes()
                if key not in seen:
                    seen.add(key)
                    child = group.subgroup(np.asarray(elements))
                    heapq.heappush(queue, entry(child, smaller))


_known: dict[tuple[bytes, ...], NetSymmetry] = {}
_lock = Lock()


def symmetry_of(topology: Topology) -> NetSymmetry:
    """Return the :class:`NetSymmetry` of a net, which may be known already."""
    atoms = topology.atoms
    key = tuple(
        np.asarray(part).tobytes()
        for part in (
            cell_of(atoms),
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
