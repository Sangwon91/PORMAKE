"""Place the nodes that a net makes equivalent alike, if that costs nothing.

Many combinations of orientations are often equally good for the joints. The
Zn4O core of a cluster, for example, is a tetrahedron that can point two ways,
and a linker with three carboxylates cannot tell them apart. Chosen one by
one, the cores then point in ways that follow no symmetry.

The operations of the net tell which orientations belong together. As in
:mod:`pormake.assembly.equivalence`, the groups of them are tried from the largest to
smaller ones. Under a group, the orientation of one node determines those of
all its images, so few combinations are left to compare.
"""

import itertools
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from .choice import SAME_COST, Problem, Rated, first_lowest, nearly
from .edge_ends import Blocks, filled
from .linker_states import SAME_ATOM, SAME_SHAPE
from .net_symmetry import symmetry_of

# If a group leaves more combinations than this, single sets of nodes are
# changed one after the other instead of trying all.
MAX_COMBINATIONS = 256
MAX_SWEEPS = 4
# How many combinations are given if several cost the same. Two is what it takes
# if all nodes of a kind can point either up or down.
MAX_EQUAL = 2
# Orientations that fit equally well up to this (angstrom) are the same.
SAME_FIT = 1e-3


#: The atoms of a block, their labels, and a search tree for both.
type _Labeled = tuple[NDArray[np.float64], NDArray[np.float64], cKDTree]

#: Nodes, and in each row one choice of orientations for them.
type _Set = tuple[NDArray[np.int64], NDArray[np.int64]]


class NodeSymmetry:
    """What the operations of a net do to the orientations of its nodes.

    Parameters
    ----------
    topology : Topology
        The net before scaling.
    slots : list of int
        The slots of the nodes.
    bbs : list of BuildingBlock or None
        Blocks by slot, the same object where they are equal.
    rotations : list of numpy.ndarray of shape (m, 3, 3)
        For every node, how its block is turned in each of the orientations it
        can have, as matrices for rows.
    """

    def __init__(
        self,
        topology: Topology,
        slots: list[int],
        bbs: Blocks,
        rotations: list[NDArray[np.float64]],
    ) -> None:
        """Look up the operations of the net."""
        self._net = symmetry_of(topology)
        self._slots = np.asarray(slots)
        self._bbs = [filled(bbs, slot) for slot in slots]
        self._rotations = rotations
        self._known: dict[int, NDArray[np.int64]] = {}
        self._atoms: dict[int, _Labeled] = {}
        self._sets: dict[int, list[_Set] | None] = {}
        #: Whether the net is small enough to look at its symmetry.
        self.is_small = self._net.is_small
        if self.is_small:
            numbers = np.full(topology.n_slots, -1)
            numbers[slots] = np.arange(len(slots))
            self.images = numbers[self._net.images[:, slots]]

    def count_operations(self, states: ArrayLike) -> int:
        """Return how many operations keep a choice of orientations."""
        states = np.asarray(states)
        keeps = np.full(len(self.images), True)
        for n in range(len(states)):
            reached = self._images_of(n)[:, states[n]]
            keeps &= reached == states[self.images[:, n]]
        return int(keeps.sum())

    def most_regular(
        self, problem: Problem, limit: float, n_operations: int
    ) -> list[Rated]:
        """Return the most regular choices of orientations up to some cost.

        Parameters
        ----------
        problem : Problem
            Tells what a choice costs.
        limit : float
            The highest cost.
        n_operations : int
            Only choices that more operations keep are of interest.

        Returns
        -------
        list of (tuple of int, float)
            Orientations of all nodes and their cost. There are several if they
            are equal in both respects, and none if no choice is good enough.
        """
        everything = np.arange(len(self.images))
        for k, members in enumerate(self._net.groups(everything, self._slots)):
            if len(members) <= n_operations:
                continue
            if k not in self._sets:
                self._sets[k] = self._find_sets(members)
            sets = self._sets[k]
            if sets is None:
                continue
            states, cost = _cheapest(problem, sets)
            if cost <= nearly(limit):
                return [(tuple(row), cost) for row in states.tolist()]
        return []

    def _find_sets(
        self, members: NDArray[np.int64]
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]] | None:
        """Return the orientations that a group allows for each set of nodes.

        Returns
        -------
        list of (numpy.ndarray, numpy.ndarray) or None
            The nodes of a set, and in each row one choice of orientations for
            them. None if there is no choice for some set.
        """
        images = self.images[members]
        found = []
        for n in np.unique(images.min(axis=0)):
            targets = images[:, n]
            order = np.argsort(targets, kind="stable")
            nodes, starts = np.unique(targets[order], return_index=True)
            reached = self._images_of(n)[members][order]
            lowest = np.minimum.reduceat(reached, starts)
            highest = np.maximum.reduceat(reached, starts)
            # Every operation that leads to a node must turn it the same way.
            possible = (lowest == highest).all(axis=0) & (lowest >= 0).all(0)
            own = lowest[np.flatnonzero(nodes == n)[0]]
            possible &= own == np.arange(len(own))
            if not possible.any():
                return None
            found.append((nodes, lowest[:, possible].T))
        return found

    def _images_of(self, n: int) -> NDArray[np.int64]:
        """Return what each operation makes of the orientations of a node.

        Returns
        -------
        numpy.ndarray of int, shape (n_operations, m)
            The orientation of the image, -1 if it can have none like that.
        """
        if n not in self._known:
            images, turns = self.images[:, n], np.arange(len(self.images))
            # Neither a translation nor an equal node makes a difference.
            keys: dict[tuple[int, int, int], int] = {}
            numbers = [
                keys.setdefault(
                    (id(self._rotations[image]), id(self._bbs[image]), g),
                    len(keys),
                )
                for image, g in zip(
                    images,
                    (turns // self._net.group.n_t).tolist(),
                    strict=True,
                )
            ]
            _, firsts = np.unique(numbers, return_index=True)
            here = self._rotations[n]
            result = np.full((len(firsts), len(here)), -1)
            same = [
                k
                for k, g in enumerate(firsts)
                if self._bbs[images[g]] is self._bbs[n]
            ]
            there = [self._rotations[images[firsts[k]]] for k in same]
            # Nodes that were given an orientation have only that one.
            sizes = np.array([len(rotations) for rotations in there])
            filled = np.tile(np.eye(3), (len(same), sizes.max(), 1, 1))
            for row, rotations in zip(filled, there, strict=True):
                row[: len(rotations)] = rotations
            # The turns that would have to leave the block as it is.
            own = np.einsum(
                "sij,gjk,gtlk->gstil",
                here,
                self._net.turns[firsts[same]],
                filled,
                optimize=True,
            )
            fits = self._deviations(self._bbs[n], own.reshape(-1, 3, 3))
            fits = fits.reshape(own.shape[:3])
            missing = np.arange(sizes.max()) >= sizes[:, np.newaxis]
            fits[np.broadcast_to(missing[:, np.newaxis], fits.shape)] = np.inf
            # The first of equal ones, whatever the rounding errors.
            lowest = fits.min(axis=2, keepdims=True)
            best = np.argmax(fits <= lowest + SAME_FIT, axis=2)
            result[same] = np.where(np.isfinite(lowest[:, :, 0]), best, -1)
            self._known[n] = result[numbers]
        return self._known[n]

    def _deviations(
        self, bb: BuildingBlock, turns: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return how far a block differs from its turned copies.

        It is infinite if they are not the same. Hydrogen atoms do not count.
        """
        if id(bb) not in self._atoms:
            numbers = bb.atoms.numbers
            chosen = numbers > min(1, numbers.max() - 1)
            positions = bb.atoms.positions[chosen] - bb.centroid
            # Atoms of different elements are never close.
            labels = 10.0 * numbers[chosen]
            tree = cKDTree(np.column_stack([positions, labels]))
            self._atoms[id(bb)] = positions, labels, tree
        positions, labels, tree = self._atoms[id(bb)]
        # Few different ones occur. The offset keeps regular numbers away from
        # where rounding could go either way.
        scaled = turns.reshape(-1, 9) * 50
        scaled += 0.2371
        keys = np.floor(scaled, out=scaled).astype(np.int8)
        del scaled
        keys = np.ascontiguousarray(keys).view("V9").ravel()
        _, firsts, numbers = np.unique(
            keys, return_index=True, return_inverse=True
        )
        result = np.full(len(firsts), np.inf)
        possible = np.arange(len(firsts))
        if len(firsts) > len(positions):
            # A single unmatched atom rules out a turn. Test the one
            # farthest from the center on all turns in one tree query.
            far = np.argmax(np.linalg.norm(positions, axis=1))
            probes = (positions[far] @ turns)[firsts]
            distances, _ = tree.query(
                np.column_stack([probes, np.full(len(firsts), labels[far])]),
                distance_upper_bound=SAME_ATOM,
            )
            possible = np.flatnonzero(np.isfinite(distances))
        for k in possible:
            first = firsts[k]
            distances, _ = tree.query(
                np.column_stack([positions @ turns[first], labels]),
                distance_upper_bound=SAME_ATOM,
            )
            off = np.sqrt(np.mean(distances**2))
            result[k] = off if off < SAME_SHAPE else np.inf
        return result[numbers]


def _cheapest(
    problem: Problem,
    sets: Sequence[tuple[NDArray[np.int64], NDArray[np.int64]]],
) -> tuple[NDArray[np.int64], float]:
    """Return the cheapest choices, with one row of every set, and their cost.

    Only the first ones are given if many cost the same.
    """
    n_nodes = sum(len(nodes) for nodes, _ in sets)

    def combine(rows: Sequence[Sequence[int]]) -> NDArray[np.int64]:
        """Return the orientations of all nodes for some rows of the sets."""
        states = np.zeros((len(rows), n_nodes), dtype=int)
        for (nodes, choices), row in zip(sets, np.transpose(rows), strict=True):
            states[:, nodes] = choices[row]
        return states

    sizes = [len(choices) for _, choices in sets]
    if np.prod(sizes, dtype=float) <= MAX_COMBINATIONS:
        states = combine(list(itertools.product(*map(range, sizes))))
        costs = problem.costs(states)
        lowest = float(costs.min())
        return states[costs <= nearly(lowest)][:MAX_EQUAL], lowest
    states = combine([[0] * len(sets)])
    lowest = np.inf
    for _ in range(MAX_SWEEPS):
        before = lowest
        for nodes, choices in sets:
            if len(choices) == 1:
                continue
            # Only one set changes. Keep the other nodes as they are.
            tried = np.repeat(states, len(choices), axis=0)
            tried[:, nodes] = choices
            costs = problem.costs(tried)
            best = first_lowest(costs)
            states[0, nodes] = choices[best]
            lowest = float(costs[best])
        if lowest >= before - SAME_COST:
            break
    return states, lowest
