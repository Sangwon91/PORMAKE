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


@pytest.mark.parametrize("first", [None, 0, 4])
@pytest.mark.parametrize("limit", [0, 1, 2, 3])
def test_greedy_selection_fills_only_the_allowed_sites(
    monkeypatch, first, limit
):
    """An absent neighbor cannot impose its coordination limit."""
    monkeypatch.setattr(selection, "_MAX_CONDITIONS", 0)
    problem = Problem(
        np.array([10, 3, 2, 1, 1]),
        clashes=[(4,)],
        limits=[(first, [1, 2, 3], limit)],
    )
    chosen, best = select(problem)
    assert not best
    n = 3 if first == 4 else limit
    assert np.flatnonzero(chosen).tolist() == list(range(n + 1))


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


def test_a_search_that_is_given_up_leaves_no_unmet_needs(monkeypatch):
    # The last choice is impossible and the first two depend on it.
    monkeypatch.setattr(selection, "_MAX_CONDITIONS", 1)
    problem = Problem(np.ones(4), clashes=[(2,)], needs=[(0, [1]), (1, [2])])

    chosen, best = select(problem)

    assert not best
    assert chosen.tolist() == [False, False, False, True]


def test_a_large_problem_keeps_the_atom_its_neighbors_need(monkeypatch):
    # Position 0 would block the only carrier of both 1 and 2.
    monkeypatch.setattr(selection, "_MAX_CONDITIONS", 1)
    problem = Problem(np.ones(4), clashes=[(0, 3)], needs=[(1, [3]), (2, [3])])

    chosen, best = select(problem)

    assert not best
    assert chosen.tolist() == [False, True, True, True]


def test_even_one_branch_can_be_too_large(monkeypatch):
    monkeypatch.setattr(selection, "_MAX_TABLE", 10)
    problem = Problem(np.ones(10), clashes=[(0, 1), (2, 3), (3, 4)])
    # Many positions alone are no reason to give up on an easy problem.
    assert select(problem)[1]
    problem.pairs = dict.fromkeys(itertools.combinations(range(10), 2), 1.0)

    chosen, best = select(problem)

    assert not best
    assert cost(problem, chosen) is not None


def test_equal_selections_can_be_reused_in_another_order():
    first = Problem(
        np.array([1.0, 2.0, 3.0]),
        counts=[([0, 1], 1.0, 1.0)],
        pairs={(0, 2): 3.0},
        clashes=[(1, 2)],
        limits=[(1, [0, 0, 2], 2)],
        needs=[(0, [1, 2])],
    )
    # (A, B, C) is now (B, C, A).
    second = Problem(
        np.array([2.0, 3.0, 1.0]),
        counts=[([0, 2], 1.0, 1.0)],
        pairs={(1, 2): 3.0},
        clashes=[(0, 1)],
        limits=[(0, [1, 2, 2], 2)],
        needs=[(2, [0, 1])],
    )
    key = first.key(np.arange(3))
    order = np.array([2, 0, 1])

    assert second.key(order) == key
    second.limits = [(0, [1, 2], 2)]
    assert second.key(order) != key
