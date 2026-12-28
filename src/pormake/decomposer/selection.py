"""Select things of which some exclude each other, as well as possible.

This is the combinatorial part of :mod:`~pormake.decomposer.disorder` and knows
nothing about atoms. It is an integer linear program, which HiGHS solves. Its work
is bounded by the size of the program and the number of branches, never by a time, so
that the answer does not depend on the speed of the computer.
"""

from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

# Conditions in the largest problem that is solved exactly.
_MAX_CONDITIONS = 20_000
# Rows times columns for a dense problem. The first branch alone can take
# minutes when each thing occurs in many pairs. Four pairs per thing means
# eight partners on average, enough for two sets of four neighbors.
_MAX_TABLE = 10_000_000
_PAIRS_PER_THING = 4
# The work for one problem: branches times conditions, and the most branches. Most
# problems need one branch.
_MAX_WORK = 500_000
_MAX_BRANCHES = 2000
# Of equally good selections the one with the first things is taken.
_FIRST = 1e-3
# Ignore floating point noise in copies of the same geometry.
_DIGITS = 8


@dataclass(eq=False)
class Problem:
    """Things to choose from, and what a selection costs.

    Attributes
    ----------
    value : numpy.ndarray of shape (n,)
        What each thing is worth by itself.
    counts : list of (list of int, float, float)
        Groups of things, how many of each should be there, and the cost of one
        more or less.
    pairs : dict
        Maps two things ``(i, j)`` to what it is worth to have both. This may
        be negative.
    clashes : list of tuple of int
        Things that cannot be there all together. A single thing cannot be
        there at all.
    limits : list of (int or None, list of int, int)
        If the first thing is there, or in any case without one, at most so many
        of the others.
    needs : list of (int, list of int)
        The first thing is only there with at least one of the others.
    order_cost : numpy.ndarray or None
        For merged groups, the preference cost of the first member of each.
    """

    value: NDArray[np.float64]
    counts: list[tuple[list[int], float, float]] = field(default_factory=list)
    pairs: dict[tuple[int, int], float] = field(default_factory=dict)
    clashes: list[tuple[int, ...]] = field(default_factory=list)
    limits: list[tuple[int | None, list[int], int]] = field(
        default_factory=list
    )
    needs: list[tuple[int, list[int]]] = field(default_factory=list)
    order_cost: NDArray[np.float64] | None = None

    def preference(self) -> NDArray[np.float64]:
        """Prefer earlier positions, also when symmetry joins them."""
        if self.order_cost is not None:
            return self.order_cost
        n = len(self.value)
        return _FIRST * np.arange(n) / n

    def key(self, order: NDArray[np.int64]) -> Hashable:
        """Return all the costs and conditions in the given order.

        The inverse permutation renumbers each occurrence, including repeats
        in counts and limits. Only the costs can have roundoff errors.
        """
        index = order.argsort().tolist()

        def indices(things: Iterable[int]) -> tuple[int, ...]:
            return tuple(sorted(index[i] for i in things))

        return (
            tuple(self.value[order].round(_DIGITS).tolist()),
            tuple(sorted((indices(js), n, c) for js, n, c in self.counts)),
            tuple(
                sorted(
                    (indices(pair), round(c, _DIGITS))
                    for pair, c in self.pairs.items()
                )
            ),
            tuple(sorted(indices(js) for js in self.clashes)),
            tuple(
                sorted(
                    (-1 if i is None else index[i], indices(js), n)
                    for i, js, n in self.limits
                )
            ),
            tuple(sorted((index[i], indices(js)) for i, js in self.needs)),
        )


def select(problem: Problem) -> tuple[NDArray[np.bool_], bool]:
    """Return the best selection.

    Parameters
    ----------
    problem : Problem
        What to choose from.

    Returns
    -------
    chosen : numpy.ndarray of bool, shape (n,)
        Whether each thing is there.
    is_best : bool
        Whether there is certainly no better selection. ``False`` if the search
        was given up.
    """
    n = len(problem.value)
    rows = _Rows(problem)
    dense = len(problem.pairs) > _PAIRS_PER_THING * n
    if len(rows) > _MAX_CONDITIONS or (
        dense and len(rows) * len(rows.costs) > _MAX_TABLE
    ):
        return _one_by_one(problem), False
    result = milp(
        rows.costs,
        integrality=rows.integrality,
        bounds=Bounds(0.0, rows.upper),
        constraints=rows.constraints(),
        options={
            "node_limit": min(_MAX_BRANCHES, _MAX_WORK // max(len(rows), 1)),
            "mip_rel_gap": 1e-4,
        },
    )
    if result.x is None:
        return _one_by_one(problem), False
    return result.x[:n] > 0.5, result.status == 0


def cost_of(problem: Problem, chosen: NDArray[np.bool_]) -> float:
    """Return what a selection costs, infinity if it is not allowed.

    Parameters
    ----------
    problem : Problem
        What was chosen from.
    chosen : numpy.ndarray of bool, shape (n,)
        Whether each thing is there.
    """
    if (
        any(chosen[list(things)].all() for things in problem.clashes)
        or any(
            (first is None or chosen[first]) and chosen[others].sum() > limit
            for first, others, limit in problem.limits
        )
        or any(
            chosen[first] and not chosen[others].any()
            for first, others in problem.needs
        )
    ):
        return np.inf
    cost = -problem.value[chosen].sum()
    for things, expected, each in problem.counts:
        cost += each * abs(chosen[things].sum() - expected)
    for (i, j), worth in problem.pairs.items():
        cost -= worth * (chosen[i] and chosen[j])
    return float(cost)


def merge(problem: Problem, groups: NDArray[np.int64]) -> Problem:
    """Return the problem in which the things of a group are there together.

    Parameters
    ----------
    problem : Problem
        What to choose from.
    groups : numpy.ndarray of int, shape (n,)
        Number of the group of each thing, from zero.

    Returns
    -------
    Problem
        Its things are the groups.
    """
    group = groups.tolist()
    value = np.bincount(groups, weights=problem.value)
    pairs: dict[tuple[int, int], float] = {}
    for (i, j), worth in problem.pairs.items():
        a, b = sorted((group[i], group[j]))
        if a == b:
            value[a] += worth
        else:
            pairs[a, b] = pairs.get((a, b), 0.0) + worth
    # Count each group once for the preference, at its first position.
    # Renumbering groups closes gaps that distinguish the zinc sites of
    # MOF-177-NH2. Adding all member numbers leaves a tie in PCN-223.
    order_cost = np.full_like(value, np.inf)
    np.minimum.at(order_cost, groups, problem.preference())
    # A thing that is listed several times counts as often.
    return Problem(
        value,
        [
            ([group[i] for i in things], expected, cost)
            for things, expected, cost in problem.counts
        ],
        pairs,
        list(
            dict.fromkeys(
                tuple(sorted({group[i] for i in things}))
                for things in problem.clashes
            )
        ),
        [
            (first, list(others), limit)
            for first, others, limit in dict.fromkeys(
                (
                    None if first is None else group[first],
                    tuple(sorted(group[i] for i in others)),
                    limit,
                )
                for first, others, limit in problem.limits
            )
        ],
        [
            (first, list(others))
            for first, others in dict.fromkeys(
                (group[first], tuple(sorted({group[i] for i in others})))
                for first, others in problem.needs
            )
        ],
        order_cost=order_cost,
    )


class _Rows:
    """The integer linear program of a problem.

    Its variables are the things, then the surplus and the lack of each group,
    and then every pair.
    """

    def __init__(self, problem: Problem) -> None:
        n, m, p = len(problem.value), len(problem.counts), len(problem.pairs)
        order = problem.preference()
        worth = np.array(list(problem.pairs.values()), dtype=float)
        cost = np.array([cost for *_, cost in problem.counts])
        self.costs = np.concatenate([order - problem.value, cost, cost, -worth])
        self.integrality = np.zeros(n + 2 * m + p, dtype=int)
        self.integrality[:n] = 1
        self.upper = np.concatenate([np.ones(n), np.full(2 * m, n), np.ones(p)])
        self._entries: list[tuple[int, int, float]] = []
        self._low: list[float] = []
        self._high: list[float] = []

        for g, (things, expected, _) in enumerate(problem.counts):
            row = [(i, 1.0) for i in things]
            row += [(n + g, -1.0), (n + m + g, 1.0)]
            self._add(row, expected, expected)
        for k, ((i, j), value) in enumerate(problem.pairs.items()):
            both = n + 2 * m + k
            if value > 0:
                self._add([(both, 1.0), (i, -1.0)], -np.inf, 0.0)
                self._add([(both, 1.0), (j, -1.0)], -np.inf, 0.0)
            else:
                row = [(i, 1.0), (j, 1.0), (both, -1.0)]
                self._add(row, -np.inf, 1.0)
        for clash in problem.clashes:
            row = [(i, 1.0) for i in clash]
            self._add(row, -np.inf, len(clash) - 1.0)
        for first, others, limit in problem.limits:
            row = [(j, 1.0) for j in others]
            if first is None:
                self._add(row, -np.inf, limit)
            else:
                # Without the first thing there is no limit.
                slack = len(others) - limit
                self._add([*row, (first, slack)], -np.inf, len(others))
        for i, others in problem.needs:
            row = [(j, 1.0) for j in others]
            self._add([*row, (i, -1.0)], 0.0, np.inf)

    def __len__(self) -> int:
        """Return the number of conditions."""
        return len(self._low)

    def _add(
        self, row: Iterable[tuple[int, float]], low: float, high: float
    ) -> None:
        """Add an inequality, given by pairs of a variable and its factor."""
        k = len(self._low)
        self._entries += [(k, variable, factor) for variable, factor in row]
        self._low.append(low)
        self._high.append(high)

    def constraints(self) -> LinearConstraint:
        """Return all inequalities."""
        rows, columns, factors = zip(*self._entries, strict=True)
        shape = (len(self._low), len(self.costs))
        table = coo_matrix((factors, (rows, columns)), shape).tocsr()
        return LinearConstraint(table, self._low, self._high)


class PartialSelection:
    """Check additions against just the conditions that they can break."""

    def __init__(self, problem: Problem) -> None:
        self.problem = problem
        self.clashes: defaultdict[int, list[set[int]]] = defaultdict(list)
        self.limits: defaultdict[
            int, list[tuple[int | None, list[int], int]]
        ] = defaultdict(list)
        for clash in problem.clashes:
            for i in clash:
                self.clashes[i].append(set(clash) - {i})
        for first, others, limit in problem.limits:
            for j in others if first is None else [first, *others]:
                self.limits[j].append((first, others, limit))

    def fits(self, i: int, chosen: set[int]) -> bool:
        """Check clashes and upper limits. A need can still be met later."""
        if any(clash <= chosen for clash in self.clashes[i]):
            return False
        return all(
            (first is not None and first != i and first not in chosen)
            or sum(j == i or j in chosen for j in others) <= limit
            for first, others, limit in self.limits[i]
        )

    def finish(self, chosen: set[int]) -> None:
        """Remove things whose needs are unmet, including chains of them."""
        dependents: defaultdict[int, list[int]] = defaultdict(list)
        missing: list[int] = []
        for k, (i, others) in enumerate(self.problem.needs):
            if i in chosen:
                if chosen.isdisjoint(others):
                    missing.append(i)
                for j in others:
                    dependents[j].append(k)
        while missing:
            j = missing.pop()
            if j in chosen:
                chosen.remove(j)
                for k in dependents[j]:
                    i, others = self.problem.needs[k]
                    if i in chosen and chosen.isdisjoint(others):
                        missing.append(i)


def _one_by_one(problem: Problem) -> NDArray[np.bool_]:
    """Take one thing after the other as long as nothing collides."""
    n = len(problem.value)
    selection = PartialSelection(problem)
    chosen: set[int] = set()
    most: list[list[tuple[list[int], float]]] = [[] for _ in range(n)]
    for things, expected, _ in problem.counts:
        for i in things:
            most[i].append((things, expected))
    # Take independent things that others need first. Otherwise an early
    # choice can exclude the only support of a whole group of later ones.
    supports = {j for _, others in problem.needs for j in others}
    supports.difference_update(i for i, _ in problem.needs)
    for i in sorted(range(n), key=lambda j: j not in supports):
        wanted = all(
            sum(j in chosen for j in things) <= expected - 0.5
            for things, expected in most[i]
        )
        if wanted and selection.fits(i, chosen):
            chosen.add(i)
    selection.finish(chosen)
    return np.array([i in chosen for i in range(n)], dtype=bool)
