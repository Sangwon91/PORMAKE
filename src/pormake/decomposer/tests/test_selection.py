"""The best selection of things that exclude each other."""

import itertools

import numpy as np
import pytest

from pormake.decomposer import selection
from pormake.decomposer.selection import Problem, cost_of, merge, select


def cost(problem, chosen):
    """Return what a selection costs, ``None`` if it is not allowed."""
    on = set(np.flatnonzero(chosen).tolist())
    if any(on.issuperset(things) for things in problem.clashes):
        return None
    for i, others, limit in problem.limits:
        if (i is None or i in on) and len(on.intersection(others)) > limit:
            return None
    if any(i in on and not on & set(others) for i, others in problem.needs):
        return None
    total = -sum(problem.value[i] for i in on)
    for things, expected, each in problem.counts:
        total += each * abs(len(on.intersection(things)) - expected)
    return total - sum(v for pair, v in problem.pairs.items() if on >= {*pair})


def random_problem(rng, n=8):
    """Return a small problem with all kinds of conditions."""

    def some(k):
        return rng.choice(n, size=k, replace=False).tolist()

    problem = Problem(rng.normal(size=n))
    half = n // 2
    for things in (range(half), range(half, n)):
        problem.counts.append((list(things), float(rng.uniform(0, half)), 3.0))
    problem.pairs = {tuple(sorted(some(2))): rng.normal() for _ in range(6)}
    problem.clashes = [tuple(some(2)) for _ in range(3)] + [tuple(some(3))]
    i, *others = some(4)
    problem.limits = [(i, others, 1), (None, some(4), 2)]
    i, *others = some(3)
    problem.needs = [(i, others)]
    return problem


@pytest.mark.parametrize("seed", range(12))
def test_no_selection_is_better(seed):
    problem = random_problem(np.random.default_rng(seed))

    chosen, is_best = select(problem)

    costs = [
        c
        for x in itertools.product((False, True), repeat=8)
        if (c := cost(problem, x)) is not None
    ]
    assert is_best
    # The preference for the first things is worth less than this.
    assert cost(problem, chosen) == pytest.approx(min(costs), abs=1e-2)


def test_the_first_of_equal_things_is_taken():
    problem = Problem(np.zeros(4), counts=[([0, 1, 2, 3], 2.0, 1.0)])
    problem.clashes = [(0, 1), (2, 3)]

    chosen, is_best = select(problem)

    assert chosen.tolist() == [True, False, True, False]
    assert is_best


def test_a_problem_that_is_too_large_gets_a_valid_answer(monkeypatch):
    monkeypatch.setattr(selection, "_MAX_CONDITIONS", 5)
    n = 12
    problem = Problem(np.zeros(n), counts=[(list(range(n)), 4.0, 1.0)])
    problem.clashes = [(i, i + 1) for i in range(n - 1)] + [(0,)]
    problem.limits = [(None, [1, 3, 5], 2), (7, [1, 9], 1)]

    chosen, is_best = select(problem)

    assert not is_best
    assert cost(problem, chosen) is not None
    assert chosen.sum() >= 3


def test_the_limit_of_a_search_is_its_work(monkeypatch):
    """The same answer on every computer, however long it takes there."""
    seen = {}

    def record(costs, **settings):
        seen.update(settings["options"])
        return solve(costs, **settings)

    solve = selection.milp
    monkeypatch.setattr(selection, "milp", record)
    select(random_problem(np.random.default_rng(0)))

    assert "time_limit" not in seen
    assert seen["node_limit"] > 0


@pytest.mark.parametrize("seed", range(6))
def test_costs_and_things_that_come_together(seed):
    rng = np.random.default_rng(seed)
    problem = random_problem(rng)
    groups = rng.permutation([0, 0, 1, 1, 1, 2, 3, 3])
    merged = merge(problem, groups)
    for some in itertools.product([False, True], repeat=4):
        chosen = np.array(some)[groups]
        wanted = cost(problem, chosen)
        wanted = np.inf if wanted is None else wanted

        assert cost_of(problem, chosen) == pytest.approx(wanted)
        assert cost_of(merged, np.array(some)) == pytest.approx(wanted)
