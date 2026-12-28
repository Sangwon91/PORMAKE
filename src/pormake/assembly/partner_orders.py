"""Choose the kinds of bonds at neighboring slots before fitting the atoms."""

from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from ..nets.topology import Topology
from .bond_partners import Point, differences
from .choice import Joint, Problem
from .edge_ends import EdgeEnds, Permutations, filled
from .fits import Fit, good_orders
from .orientation import NodeOrientations
from .task import Task

type Pattern = tuple[Point, ...]
type Groups = dict[Pattern, list[Fit]]

# A deviation of one on the unit sphere is a turn of 60 degrees.
MAX_PARTNER_RMSD = 1.0
# Bound the pair tables even when every point differs from every other.
MAX_PATTERNS = 128


def labels(points: Sequence[Point]) -> NDArray[np.int64]:
    """Number the kinds of point in order of first occurrence."""
    kinds = dict.fromkeys(points)
    indices = {p: k for k, p in enumerate(kinds)}
    return np.array([indices[p] for p in points], dtype=np.int64)


def _groups(
    fits: list[Fit], points: Sequence[Point], changes: NDArray[np.float64]
) -> Groups:
    """Keep the best fits of each pattern that suits the slot."""
    limit = max(MAX_PARTNER_RMSD, min(f.rmsd for f in fits))
    groups: Groups = {}
    fits = sorted(fits, key=lambda f: round(f.rmsd, 6))
    for fit in fits:
        if round(fit.rmsd, 6) <= round(limit, 6):
            pattern = tuple(points[i] for i in fit.permutation)
            groups.setdefault(pattern, []).append(fit)
    if len(groups) > MAX_PATTERNS:
        rows = np.arange(len(points))
        ranked = sorted(
            groups, key=lambda p: changes[rows, groups[p][0].permutation].sum()
        )
        keep = set(ranked[:MAX_PATTERNS])
        groups = {p: g for p, g in groups.items() if p in keep}
    return groups


@lru_cache(maxsize=4096)
def _score(a: Point, b: Point) -> tuple[int, int, int]:
    """Compare counts, elements and local surroundings, in that order."""
    n, m = len(a.ends), len(b.ends)
    if not n or not m:
        return abs(n - m), 0, 0
    # A single holder can take several distinct partners.
    if n != m and min(n, m) > 1:
        return abs(n - m), 0, 0
    if max(a.counts) > len(b.counts) or max(b.counts) > len(a.counts):
        return 1, 0, 0
    if n == 1:
        a = Point(a.ends * m, a.counts)
    if m == 1:
        b = Point(b.ends * n, b.counts)
    matrix = differences(a, b)
    total = int(matrix[linear_sum_assignment(matrix)].sum())
    wrong, different = divmod(total, 2 * max(n, m) + 1)
    return abs(n - m), wrong, different


def _tables(
    edge: EdgeEnds,
    groups: Mapping[int, Groups],
    task: Task,
    base: int,
) -> list[NDArray[np.float64]]:
    """Rate every pair of patterns for each permitted linker direction."""

    def cost(a: Point, b: Point) -> int:
        count, element, neighbors = _score(a, b)
        return (count * base + element) * base + neighbors

    left, right = (
        [pattern[k] for pattern in groups[node]]
        for node, k in zip(edge.nodes, edge.connections, strict=True)
    )
    order = task.permutations[edge.slot]
    if order is None:
        return [np.array([[cost(a, b) for b in right] for a in left], float)]
    points = task.points[edge.slot]
    orders = [order] if edge.slot in task.given else [order, order[::-1]]
    return [
        np.add.outer(
            [cost(a, points[p]) for a in left],
            [cost(b, points[q]) for b in right],
        ).astype(float)
        for p, q in orders
    ]


def _base(task: Task) -> int:
    """More than the number of ends, even if one takes several partners."""
    return 1 + 2 * sum(
        len(point.ends) for points in task.points.values() for point in points
    )


def local_changes(task: Task) -> dict[int, NDArray[np.float64]]:
    """Least change at each node point if its neighbor could turn freely."""
    if not task.points:
        return {}
    base = _base(task)
    result = {}
    for edge in task.edges:
        for side, i in enumerate(edge.nodes):
            points = task.points[i]
            if i not in result:
                result[i] = np.zeros((len(points), len(points)))
            j = edge.nodes[1 - side]
            other = task.points.get(edge.slot, task.points[j])
            k = edge.connections[side]
            for p, point in enumerate(points):
                count, wrong, different = min(_score(point, q) for q in other)
                result[i][k, p] = (count * base + wrong) * base + different
    return result


def _choose(
    task: Task, topology: Topology, groups: dict[int, Groups], problem: Problem
) -> tuple[int, ...]:
    """Prefer the usual geometric choices when they preserve as many bonds.

    Several nodes may have to turn together to keep all partners. After
    fixing one pattern at each node the geometry search cannot do that.
    """
    ordinary = {}
    index = {}
    for slot, patterns in groups.items():
        fits = []
        for n, group in enumerate(patterns.values()):
            for fit in group:
                fits.append(fit)
                index[slot, id(fit)] = n
        ordinary[slot] = good_orders(fits, None)
    orientations = NodeOrientations(
        topology, task.edges, task.bbs, task.permutations, ordinary
    )
    [(best, lowest)], _ = problem.solve()
    for choices in orientations.choices(topology):
        for choice in choices:
            states = tuple(index[i, id(choice.fits[i])] for i in groups)
            if problem.costs([states])[0] <= lowest:
                return states
    return best


def choose_orders(
    task: Task,
    topology: Topology,
    fits: dict[int, list[Fit]],
    changes: dict[int, NDArray[np.float64]],
) -> tuple[dict[int, list[Fit]], dict[int, NDArray[np.int64]]]:
    """Choose compatible node patterns and fix only decisive linker orders.

    All scores are integers. One change of element outweighs all changes
    of surroundings together. An unavoidable change adds the same to every
    choice, so it cannot tip the balance.
    """
    groups = {
        i: _groups(options, task.points[i], changes[i])
        for i, options in fits.items()
    }
    base = _base(task)
    sizes = list(map(len, groups.values()))
    tables = [_tables(edge, groups, task, base) for edge in task.edges]
    joints = []
    indices = {slot: k for k, slot in enumerate(groups)}
    for edge, options in zip(task.edges, tables, strict=True):
        a, b = edge.nodes
        i, j = indices[a], indices[b]
        costs = np.minimum.reduce(options)
        costs -= costs.min()
        joints.append(
            Joint(
                i,
                j,
                edge.image,
                costs,
                np.zeros_like(costs),
                np.zeros((sizes[i], 3)),
                np.zeros((sizes[j], 3)),
            )
        )
    states = (0,) * len(groups)
    if any(joint.energies.any() for joint in joints):
        states = _choose(task, topology, groups, Problem(sizes, joints, 0.0))
    fixed = {}
    costs = [np.zeros(size) for size in sizes]
    for edge, joint, options in zip(task.edges, joints, tables, strict=True):
        i, j = joint.first, joint.second
        pair = states[i], states[j]
        best = min(options, key=lambda table: table[pair])
        if len(options) == 2 and options[0][pair] != options[1][pair]:
            order = filled(task.permutations, edge.slot)
            fixed[edge.slot] = order if best is options[0] else order[::-1]
        # Keep the order chosen here. A later change of just the node must
        # cost the same regardless of how its neighbors are turned.
        if i == j:
            costs[i] += best.diagonal()
        else:
            costs[i] += _relative(best, states[i])
            costs[j] += _relative(best.T, states[j])
    chosen = {}
    for i, k, totals in zip(groups, states, costs, strict=True):
        kept = [
            fit
            for group, cost in zip(groups[i].values(), totals, strict=True)
            if cost == totals[k]
            for fit in group
        ]
        chosen[i] = good_orders(kept, None)
    return chosen, fixed


def _relative(table: NDArray[np.float64], state: int) -> NDArray[np.float64]:
    """Change of cost relative to a state, worst over all neighbor choices."""
    return (table - table[state]).max(axis=1)


def directed(task: Task, orders: Permutations) -> set[int]:
    """Return linkers that reversing for symmetry would give other bonds."""
    if not task.points:
        return set()
    fixed = set()
    for edge in task.edges:
        order = orders[edge.slot]
        if order is None:
            continue
        left, right = (task.points[i][p] for i, p in edge.points(orders))
        a, b = (task.points[edge.slot][p] for p in order)
        if any(
            x + y != u + v
            for x, y, u, v in zip(
                _score(left, a),
                _score(right, b),
                _score(left, b),
                _score(right, a),
                strict=True,
            )
        ):
            fixed.add(edge.slot)
    return fixed
