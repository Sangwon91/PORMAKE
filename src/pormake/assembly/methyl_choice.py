"""Choose how methyl groups turn so that operations are kept.

Every methyl group has one of some states. Under a group of operations, the state
of one determines those of all its images, so there is one choice for each set of
equivalent ones. What the states cost is known before, see
:mod:`pormake.assembly.methyl_symmetry`.
"""

import heapq
import itertools
from collections.abc import Callable, Iterable
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..nets.operations import NetGroup, subgroups_of
from ..platform.time_limit import check_time
from .choice import SAME_COST, nearly
from .contacts import CLASH_FRACTION
from .group_elements import subset_elements

# Closest contacts that differ by no more than this are equally good.
SAME_CONTACT = 0.002

# How many groups of operations are tried at most.
MAX_GROUPS = 100

# If more sets of groups than this can turn, not every turn of the first is
# tried as the start of a search.
MAX_THOROUGH = 30
MAX_SWEEPS = 20


#: Takes states, hands and turns, and returns the states of the images.
type _Move = Callable[
    [NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]],
    NDArray[np.int64],
]


class MethylImages(NamedTuple):
    """What the operations of a group do to methyl groups.

    Attributes
    ----------
    groups : numpy.ndarray of int, shape (g, m)
        The methyl group that each one is mapped to.
    hands : numpy.ndarray of shape (g,)
        -1 for operations that turn a left hand into a right one, else 1.
    turns : numpy.ndarray of shape (g, m)
        A group at angle ``a`` is mapped to one at angle ``hand * a + turn``.
    """

    groups: NDArray[np.integer]
    hands: NDArray[np.float64]
    turns: NDArray[np.float64]

    def subset(self, members: NDArray[np.int64]) -> "MethylImages":
        """Return the images under some of the operations."""
        return MethylImages(
            self.groups[members], self.hands[members], self.turns[members]
        )


class Ratings(NamedTuple):
    """What the states of single groups and of pairs cost.

    The first axis of both tables has three entries: the energy, how much atoms
    overlap, and the closest contact with another block.

    Attributes
    ----------
    own : numpy.ndarray of shape (3, m, k)
        For each group with the atoms that do not turn.
    first, second : numpy.ndarray of int, shape (p,)
        Pairs of groups that may touch.
    pairs : numpy.ndarray of shape (3, p, k, k)
        For these.
    """

    own: NDArray[np.float64]
    first: NDArray[np.int64]
    second: NDArray[np.int64]
    pairs: NDArray[np.float64]

    def of(self, states: NDArray[np.int64]) -> tuple[float, float, float]:
        """Return the three numbers for one state of every group."""
        own = self.own[:, np.arange(len(states)), states]
        rows = np.arange(len(self.first))
        pairs = self.pairs[:, rows, states[self.first], states[self.second]]
        return (
            float(own[0].sum() + pairs[0].sum()),
            float(own[1].sum() + pairs[1].sum()),
            float(min(own[2].min(), pairs[2].min(initial=1.0))),
        )


class Choice(NamedTuple):
    """States of all groups that some operations keep, and what they cost."""

    states: NDArray[np.int64]
    energy: float
    overlap: float
    contact: float


def count_different(
    fixed: NDArray[np.int64], members: NDArray[np.int64]
) -> int:
    """Return how many different atoms some operations leave."""
    return round(float(np.mean(fixed[members])))


def leaders(
    images: MethylImages,
) -> tuple[NDArray[np.integer], NDArray[np.float64], NDArray[np.float64]]:
    """Return the first image of each methyl group and what leads back.

    Returns
    -------
    lead : numpy.ndarray of int, shape (m,)
        The equivalent group with the lowest number.
    hands, turns : numpy.ndarray of shape (m,)
        Those of an operation that maps this one to the group.
    """
    lead = images.groups.min(axis=0)
    everyone = np.arange(len(lead))
    # On a mirror plane a rotation and a reflection give the same three
    # sites but can put a different hydrogen first. The order of operations
    # depends on which of several equally short cell vectors came first.
    maps = images.groups[:, lead] == everyone
    hands = np.where(maps, images.hands[:, None], -np.inf)
    element = np.argmax(hands, axis=0)
    return lead, images.hands[element], images.turns[element, lead]


def best_choice(
    group: NetGroup,
    images: MethylImages,
    fixed: NDArray[np.int64],
    ratings: Ratings,
    move: _Move,
) -> tuple[NDArray[np.int64], Choice]:
    """Return the largest group of operations that methyl groups can follow.

    Parameters
    ----------
    group : pormake.nets.operations.NetGroup
        All operations.
    images : MethylImages
        What they do.
    fixed : numpy.ndarray of int, shape (g,)
        How many atoms stay where they are under each of them.
    ratings : Ratings
    move : callable
        See :func:`choose`.

    Returns
    -------
    members : numpy.ndarray of int
        The operations.
    choice : Choice
        The best states. Of several groups of that size, the one counts that
        leaves the fewest atoms different.
    """
    alone: Choice | None = None
    found: list[tuple[NDArray[np.int64], Choice]] = []
    size = 0
    count = itertools.count()
    queue = [(-group.order, next(count), group, np.arange(group.order))]
    seen: set[bytes] = set()
    for _ in range(MAX_GROUPS):
        if not queue or -queue[0][0] < size:
            break
        check_time()
        order, _, parent, members = heapq.heappop(queue)
        choice = choose(ratings, images.subset(members), move)
        if choice is not None:
            if choice.overlap > SAME_COST and alone is None:
                # The groups may need to turn one by one.
                alone = _choose_alone(ratings, images, move, choice.states)
            if (
                alone is None
                or choice.overlap <= SAME_COST
                or order == -1
                or (
                    choice.overlap <= nearly(alone.overlap)
                    and choice.contact
                    >= min(alone.contact, CLASH_FRACTION) - SAME_CONTACT
                )
            ):
                size = -order
                found.append((members, choice))
                continue
        for _, elements, _ in subgroups_of(parent):
            smaller = members[subset_elements(parent, elements)]
            key = np.sort(smaller).tobytes()
            if key not in seen:
                seen.add(key)
                child = parent.subgroup(np.asarray(elements))
                heapq.heappush(
                    queue, (-child.order, next(count), child, smaller)
                )
    if not found:
        choice = alone or _choose_alone(ratings, images, move)
        return np.zeros(1, dtype=int), choice
    different = [count_different(fixed, members) for members, _ in found]
    found = [
        one
        for one, n in zip(found, different, strict=True)
        if n == min(different)
    ]
    return found[_first_low(np.array([c.energy for _, c in found]))]


def choose(
    ratings: Ratings,
    images: MethylImages,
    move: _Move,
    start: NDArray[np.int64] | None = None,
) -> Choice | None:
    """Choose a state for every methyl group so that operations are kept.

    Parameters
    ----------
    ratings : Ratings
    images : MethylImages
        What the operations do.
    move : callable
        Takes states, hands and turns, and returns the states of the images.
    start : numpy.ndarray of int, shape (m,), optional
        States to begin with.

    Returns
    -------
    Choice or None
        None if some group cannot have the symmetry of its place.
    """
    m, k = ratings.own.shape[1:]
    lead, hands, turns = leaders(images)
    leads, orbit = np.unique(lead, return_inverse=True)
    all_states = np.arange(k)
    stays = images.groups[:, leads] == leads
    kept = move(
        all_states,
        images.hands[:, None, None],
        images.turns[:, leads][..., None],
    )
    allowed = ((kept == all_states) | ~stays[..., None]).all(axis=0)
    if not allowed.any(axis=1).all():
        return None
    # The state of each group for every state of the first one of its set.
    states = move(all_states, hands[:, None], turns[:, None])
    states = np.broadcast_to(states, (m, k))
    problem = _Sets(ratings, orbit, states, allowed)
    chosen = problem.solve(None if start is None else start[leads])
    states = states[np.arange(m), chosen[orbit]]
    return Choice(states, *ratings.of(states))


def _choose_alone(
    ratings: Ratings,
    images: MethylImages,
    move: _Move,
    start: NDArray[np.int64] | None = None,
) -> Choice:
    """Choose a state for every methyl group without any operation.

    The parameters are those of :func:`choose`.
    """
    identity = images.subset(np.zeros(1, dtype=int))
    choice = choose(ratings, identity, move, start)
    # Every group can have the symmetry of the identity.
    assert choice is not None
    return choice


def _first_low(costs: NDArray[np.float64]) -> int:
    """Return the first cost that is as low as any other."""
    return int(np.argmax(costs <= nearly(np.min(costs))))


class _Sets:
    """Choose one state for each set of equivalent methyl groups.

    Parameters
    ----------
    ratings : Ratings
    orbit : numpy.ndarray of int, shape (m,)
        The number of the set of each group.
    states : numpy.ndarray of int, shape (m, k)
        The state of each group for every state of its set.
    allowed : numpy.ndarray of bool, shape (n, k)
        Which states each set can have.
    """

    def __init__(
        self,
        ratings: Ratings,
        orbit: NDArray[np.int64],
        states: NDArray[np.int64],
        allowed: NDArray[np.bool_],
    ) -> None:
        """Add up what the states of the sets and of pairs of them cost."""
        n, k = allowed.shape
        self.allowed = allowed
        self.own = np.where(allowed, 0.0, np.inf)
        np.add.at(
            self.own, orbit, np.take_along_axis(ratings.own[0], states, axis=1)
        )
        i, j, energies = ratings.first, ratings.second, ratings.pairs[0]
        same = np.flatnonzero(orbit[i] == orbit[j])
        np.add.at(
            self.own,
            orbit[i[same]],
            energies[same[:, None], states[i[same]], states[j[same]]],
        )
        # Every pair counts for both sets.
        other = np.flatnonzero(orbit[i] != orbit[j])
        i, j, energies = i[other], j[other], energies[other]
        rows = np.arange(len(other))[:, None, None]
        tables = energies[rows, states[i][:, :, None], states[j][:, None]]
        codes = np.append(orbit[i] * n + orbit[j], orbit[j] * n + orbit[i])
        tables = np.concatenate([tables, np.swapaxes(tables, 1, 2)])
        codes, place = np.unique(codes, return_inverse=True)
        sums = np.zeros((len(codes), k, k))
        np.add.at(sums, place, tables)
        self.around: list[list[tuple[int, NDArray[np.float64]]]] = [
            [] for _ in range(n)
        ]
        for code, table in zip(codes.tolist(), sums, strict=True):
            self.around[code // n].append((code % n, table))

    def solve(
        self, start: NDArray[np.int64] | None = None
    ) -> NDArray[np.int64]:
        """Return the best states that are found, one for each set.

        The states are chosen one after the other, each to suit those before,
        and then improved one by one. This is repeated for every state of the
        first set.
        """
        order = self._order()
        states = np.flatnonzero(self.allowed[order[0]])
        if len(order) > MAX_THOROUGH:
            best = np.argsort(self.own[order[0], states], kind="stable")
            states = states[best[:2]]
        tried = [] if start is None else [self._improved(list(start))]
        for state in states.tolist():
            tried.append(self._improved(self._grown(order, state)))
        costs = np.array([self._cost(chosen) for chosen in tried])
        return np.array(tried[_first_low(costs)])

    def _order(self) -> list[int]:
        """Return all sets so that each is next to earlier ones if possible."""
        order: list[int] = []
        waiting: list[int] = []
        left = dict.fromkeys(range(len(self.own)))
        while left:
            one = waiting.pop(0) if waiting else next(iter(left))
            if one in left:
                del left[one]
                order.append(one)
                waiting += [other for other, _ in self.around[one]]
        return order

    def _grown(self, order: list[int], state: int) -> list[int]:
        """Return states that are chosen one after the other."""
        chosen = {order[0]: state}
        for one in order[1:]:
            beside = [
                (table, chosen[other])
                for other, table in self.around[one]
                if other in chosen
            ]
            chosen[one] = _first_low(self._costs(one, beside))
        return [chosen[one] for one in range(len(order))]

    def _improved(self, chosen: list[int]) -> list[int]:
        """Return states of which no single one can be improved."""
        for _ in range(MAX_SWEEPS):
            before = list(chosen)
            for one in range(len(chosen)):
                costs = self._costs(
                    one,
                    ((table, chosen[k]) for k, table in self.around[one]),
                )
                best = _first_low(costs)
                if nearly(costs[best]) < costs[chosen[one]]:
                    chosen[one] = best
            if chosen == before:
                break
        return chosen

    def _costs(
        self, one: int, beside: Iterable[tuple[NDArray[np.float64], int]]
    ) -> NDArray[np.float64]:
        """Return what each state of a set costs next to those of others.

        ``beside`` has the table of costs with each of the others and its state.
        """
        costs: NDArray[np.float64] = self.own[one].copy()
        for table, state in beside:
            costs += table[:, state]
        return costs

    def _cost(self, chosen: list[int]) -> float:
        """Return what the states of all sets cost together."""
        total = 0.0
        for one, state in enumerate(chosen):
            total += self.own[one, state] + 0.5 * sum(
                table[state, chosen[other]] for other, table in self.around[one]
            )
        return total
