from itertools import product

import numpy as np
import pytest

from pormake.assembly.choice import (
    SAME_COST,
    Joint,
    Problem,
    first_lowest,
    nearly,
)


def test_first_of_equal_costs_is_taken():
    """Rounding errors must not decide."""
    assert first_lowest(np.array([2.0, 1.0 + 1e-6, 1.0, 1.0 - 1e-6])) == 1
    assert first_lowest(np.array([1.0 + 2 * SAME_COST, 1.0])) == 1


@pytest.mark.parametrize("root", [0.0, 0.5, 3.0, 20.0])
def test_costs_are_nearly_the_same_if_their_roots_are(root):
    """An error of the positions changes the root of a sum of squares."""
    assert (root + 4e-4) ** 2 < nearly(root**2) < (root + 0.04) ** 2
    assert nearly(-1.0) < 0


def make_joint(i, j, energies, image=(0, 0, 0), starts=None, stops=None):
    """Return a joint that does not strain the net unless told otherwise."""
    energies = np.asarray(energies, dtype=float)
    n, m = energies.shape
    return Joint(
        i,
        j,
        image,
        energies,
        np.zeros_like(energies),
        np.zeros((n, 3)) if starts is None else starts,
        np.zeros((m, 3)) if stops is None else stops,
    )


# Four nodes and enough edges to form rings within the cell and across it.
SIZES = [3, 2, 4, 3]
PAIRS = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 1), (2, 0), (3, 1)]
IMAGES = [(0, 0, 0)] * 4 + [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, 1)]


def frustrated_net(seed, shape_weight=1.0):
    """Return a problem where not all joints can be satisfied at once."""
    rng = np.random.default_rng(seed)
    joints = [
        make_joint(
            i,
            j,
            rng.uniform(0, 1, (SIZES[i], SIZES[j])),
            image,
            rng.normal(scale=0.4, size=(SIZES[i], 3)),
            rng.normal(scale=0.4, size=(SIZES[j], 3)),
        )
        for (i, j), image in zip(PAIRS, IMAGES, strict=True)
    ]
    return Problem(SIZES, joints, shape_weight)


def slow_cost(problem, states):
    """Return the cost of a choice from its definition.

    The strain is what a least-squares fit of the positions of all nodes and
    of the cell leaves of the vectors that the blocks want for the edges.
    """
    energy, rows, wanted = 0.0, [], []
    for joint in problem.joints:
        s, t = states[joint.first], states[joint.second]
        energy += joint.energies[s, t]
        row = np.zeros(len(problem.sizes) + 3)
        row[joint.second] += 1
        row[joint.first] -= 1
        row[-3:] = joint.image
        rows.append(row)
        wanted.append(joint.starts[s] - joint.stops[t])
    net, *_ = np.linalg.lstsq(np.array(rows), np.array(wanted))
    strain = np.sum((np.array(rows) @ net - wanted) ** 2)
    return energy + problem.shape_weight * strain


def test_cost_is_energy_plus_what_no_net_can_absorb():
    problem = frustrated_net(0, shape_weight=3.0)
    choices = list(product(*map(range, SIZES)))
    np.testing.assert_allclose(
        problem.costs(choices), [slow_cost(problem, c) for c in choices]
    )


@pytest.mark.parametrize("seed", range(5))
def test_residuals_follow_a_node_that_turns(seed):
    """The search never works them out again, so they must not drift."""
    problem = frustrated_net(seed)
    rng = np.random.default_rng(seed)
    states = [int(rng.integers(size)) for size in problem.sizes]
    (residuals,) = problem._residuals(problem._wanted([states]))
    for node, size in enumerate(problem.sizes):
        before, states[node] = states[node], (states[node] + 1) % size
        shares = problem.shares[node]
        residuals += problem._change(
            node, shares[states[node]] - shares[before]
        )
        (expected,) = problem._residuals(problem._wanted([states]))
        assert residuals == pytest.approx(expected, abs=1e-9)


def test_cost_of_a_repeated_arrangement_is_a_multiple():
    problem = frustrated_net(1)
    states = (2, 1, 3, 0)
    larger = problem.repeated((2, 1, 3))
    np.testing.assert_allclose(
        larger.costs([states * 6]), 6 * problem.costs([states])
    )


@pytest.mark.parametrize("shape_weight", [0.0, 1.0, 10.0])
def test_search_finds_the_optimum_of_small_nets(shape_weight):
    for seed in range(20):
        problem = frustrated_net(seed, shape_weight)
        choices = list(product(*map(range, SIZES)))
        lowest = min(slow_cost(problem, choice) for choice in choices)
        ((states, cost),), is_optimal = problem.solve()
        assert is_optimal
        assert cost == pytest.approx(lowest, abs=SAME_COST)
        assert slow_cost(problem, states) == pytest.approx(cost)


def test_several_choices_are_listed_by_cost():
    problem = frustrated_net(3)
    costs = np.sort(problem.costs(list(product(*map(range, SIZES)))))
    found, _ = problem.solve(n_best=4)
    assert len(found) == 4
    listed = [cost for _, cost in found]
    assert listed[0] == pytest.approx(costs[0], abs=SAME_COST)
    assert np.diff(listed).min() > SAME_COST
    # Nothing is left out but those that cost the same.
    between = costs[costs < listed[-1]]
    assert np.abs(between[:, np.newaxis] - listed).min(axis=1).max() < (
        2 * SAME_COST
    )


def test_search_does_not_lose_the_choice_it_starts_from(monkeypatch):
    monkeypatch.setattr("pormake.assembly.choice.MAX_LISTED_CHOICES", 0)
    monkeypatch.setattr("pormake.assembly.choice.MAX_FORCED_MOVES", 0)
    for seed in range(20):
        problem = frustrated_net(seed)
        choices = list(product(*map(range, SIZES)))
        costs = problem.costs(choices)
        best = choices[int(np.argmin(costs))]
        ((_, cost),), _ = problem.solve(start=best)
        assert cost == pytest.approx(costs.min(), abs=SAME_COST)


def test_search_mostly_finds_the_optimum_of_larger_nets(monkeypatch):
    """It is not proven then, and forced moves beat the quick search."""
    monkeypatch.setattr("pormake.assembly.choice.MAX_LISTED_CHOICES", 0)
    n_quick = n_forced = 0
    for seed in range(100):
        problem = frustrated_net(seed)
        lowest = problem.costs(list(product(*map(range, SIZES)))).min()
        ((_, cost),), is_optimal = problem.solve()
        assert not is_optimal
        n_forced += cost < lowest + 0.011
        n_quick += problem.solve_quickly()[1] < lowest + 0.011
    assert n_forced > 97 > n_quick


def test_forced_moves_let_the_neighbors_settle():
    """The larger the net, the more depends on holding the forced node."""
    n = 24
    gains = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        sizes = rng.integers(2, 9, n).tolist()
        joints = [
            make_joint(
                i,
                (i + step) % n,
                rng.uniform(0, 1, (sizes[i], sizes[(i + step) % n]))
                * rng.integers(0, 3),
            )
            for i in range(n)
            for step in (1, 3, n // 2)
        ]
        problem = Problem(sizes, joints, 0.0)
        gains.append(problem.solve_quickly()[1] - problem.solve()[0][0][1])
    # It is 0.43 if the node may turn back at once.
    assert np.mean(gains) > 0.55


@pytest.mark.parametrize("seed", range(10))
def test_search_satisfies_all_joints_when_that_is_possible(seed):
    """Hide a perfect choice in the ratings and look for it."""
    rng = np.random.default_rng(seed)
    n_states, n_nodes = 4, 12
    turns = [rng.permutation(n_states) for _ in range(n_nodes)]
    pairs = [(k, (k + 1) % n_nodes) for k in range(n_nodes)]
    pairs += [(k, (k + 5) % n_nodes) for k in range(n_nodes)]
    joints = []
    for i, j in pairs:
        fits = np.zeros((n_states, n_states), dtype=bool)
        fits[turns[i], turns[j]] = True
        joints.append(
            make_joint(
                i, j, np.where(fits, 0.0, rng.uniform(0.5, 2, fits.shape))
            )
        )

    problem = Problem([n_states] * n_nodes, joints, 1.0)
    ((_, cost),), is_optimal = problem.solve()
    assert cost == 0
    assert is_optimal


def test_search_keeps_the_first_orientations_without_a_real_gain():
    table = np.array([[0.4, 0.0], [0.0, 0.4]]) * SAME_COST
    problem = Problem([2, 2], [make_joint(0, 1, table)], 1.0)
    (((states, _),), _) = problem.solve()
    assert states == (0, 0)


def test_work_of_the_search_is_limited(monkeypatch):
    monkeypatch.setattr("pormake.assembly.choice.MAX_LISTED_CHOICES", 0)
    problem = frustrated_net(0)
    n_calls = 0
    improve = Problem._improve

    def count(*args, **kwargs):
        nonlocal n_calls
        n_calls += 1
        return improve(*args, **kwargs)

    monkeypatch.setattr(Problem, "_improve", count)
    monkeypatch.setattr("pormake.assembly.choice.MAX_FORCED_MOVES", 5)
    problem.solve()
    # One for every start, and two for every forced move.
    assert n_calls <= 1 + SIZES[0] + 2 * 5


@pytest.mark.parametrize("moving", [0, 1])
@pytest.mark.parametrize("first", [0, 1])
def test_every_unfixed_node_can_lower_the_energy(moving, first):
    """Only one end of the joint can gain by turning."""
    table = np.array([[1.0, 1.0], [0.0, 0.0]])
    joint = make_joint(0, 1, table if moving == 0 else table.T)
    problem = Problem([2, 2], [joint], 0.0)
    target = (1 - moving, moving)
    for fixed in (None, 0, 1):
        result = problem._improve((0, 0), fixed=fixed, first=first)
        assert result == ((0, 0) if fixed == moving else target)
