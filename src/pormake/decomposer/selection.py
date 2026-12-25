"""Select things of which some exclude each other, as well as possible.

This is the combinatorial part of :mod:`~pormake.decomposer.disorder` and knows
nothing about atoms. It is an integer linear program, which HiGHS solves. Its work
is bounded by the size of the program and the number of branches, never by a time, so
that the answer does not depend on the speed of the computer.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

# Conditions in the largest problem that is solved exactly.
_MAX_CONDITIONS = 20_000
# The work for one problem: branches times conditions, and the most branches. Most
# problems need one branch.
_MAX_WORK = 500_000
_MAX_BRANCHES = 2000
# Of equally good selections the one with the first things is taken.
_FIRST = 1e-3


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
    """

    value: np.ndarray
    counts: list = field(default_factory=list)
    pairs: dict = field(default_factory=dict)
    clashes: list = field(default_factory=list)
    limits: list = field(default_factory=list)
    needs: list = field(default_factory=list)


def select(problem):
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
    if len(rows) > _MAX_CONDITIONS:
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


def cost_of(problem, chosen):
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


def merge(problem, groups):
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
    pairs = {}
    for (i, j), worth in problem.pairs.items():
        pair = tuple(sorted((group[i], group[j])))
        if pair[0] == pair[1]:
            value[pair[0]] += worth
        else:
            pairs[pair] = pairs.get(pair, 0.0) + worth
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
    )


class _Rows:
    """The integer linear program of a problem.

    Its variables are the things, then the surplus and the lack of each group,
    and then every pair.
    """

    def __init__(self, problem):
        n, m, p = map(len, (problem.value, problem.counts, problem.pairs))
        order = _FIRST * np.arange(n) / n
        worth = np.array(list(problem.pairs.values()), dtype=float)
        cost = np.array([cost for *_, cost in problem.counts])
        self.costs = np.concatenate([order - problem.value, cost, cost, -worth])
        self.integrality = np.zeros(n + 2 * m + p)
        self.integrality[:n] = 1
        self.upper = np.concatenate([np.ones(n), np.full(2 * m, n), np.ones(p)])
        self._entries, self._low, self._high = [], [], []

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
        for things in problem.clashes:
            row = [(i, 1.0) for i in things]
            self._add(row, -np.inf, len(things) - 1.0)
        for i, others, limit in problem.limits:
            row = [(j, 1.0) for j in others]
            if i is None:
                self._add(row, -np.inf, limit)
            else:
                # Without the first thing there is no limit.
                slack = len(others) - limit
                self._add([*row, (i, slack)], -np.inf, len(others))
        for i, others in problem.needs:
            row = [(j, 1.0) for j in others]
            self._add([*row, (i, -1.0)], 0.0, np.inf)

    def __len__(self):
        """Return the number of conditions."""
        return len(self._low)

    def _add(self, row, low, high):
        """Add an inequality, given by pairs of a variable and its factor."""
        k = len(self._low)
        self._entries += [(k, variable, factor) for variable, factor in row]
        self._low.append(low)
        self._high.append(high)

    def constraints(self):
        """Return all inequalities."""
        rows, columns, factors = zip(*self._entries, strict=True)
        shape = (len(self._low), len(self.costs))
        table = coo_matrix((factors, (rows, columns)), shape).tocsr()
        return LinearConstraint(table, self._low, self._high)


def _one_by_one(problem):
    """Take one thing after the other as long as nothing collides."""
    n = len(problem.value)
    chosen = np.zeros(n, dtype=bool)
    most = [[] for _ in range(n)]
    for things, expected, _ in problem.counts:
        for i in things:
            most[i].append((things, expected))
    clashes = [[] for _ in range(n)]
    for things in problem.clashes:
        for i in things:
            clashes[i].append([j for j in things if j != i])
    limits = [[] for _ in range(n)]
    for i, others, limit in problem.limits:
        for j in [*others] if i is None else [i, *others]:
            limits[j].append((i, others, limit))

    def fits(i):
        """Return whether a thing can be added."""
        if any(chosen[others].all() for others in clashes[i]):
            return False
        chosen[i] = True
        within = all(
            (first is not None and not chosen[first])
            or chosen[others].sum() <= limit
            for first, others, limit in limits[i]
        )
        chosen[i] = False
        return within

    for i in range(n):
        wanted = all(
            chosen[things].sum() <= expected - 0.5
            for things, expected in most[i]
        )
        chosen[i] = wanted and fits(i)
    return chosen
