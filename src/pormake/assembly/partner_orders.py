"""Choose the kinds of bonds at neighboring slots before fitting the atoms."""

from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from ..nets.topology import Topology
from .bond_partners import Point, differences
from .choice import Joint, Problem
from .edge_ends import EdgeEnds, Image, Permutations, filled, list_joints
from .fits import GOOD_FIT, Fit, good_orders
from .orientation import NodeOrientations
from .task import Task

type Pattern = tuple[Point, ...]
type Groups = dict[Pattern, list[Fit]]

# Partners may decide between fits within this much of the best RMSD.
PARTNER_WINDOW = 0.10
# Least meaningful difference of two fits on the unit sphere.
SAME_FIT = 1e-6


def labels(points: Sequence[Point]) -> NDArray[np.int64]:
    """Number the kinds of point in order of first occurrence."""
    kinds = dict.fromkeys(points)
    indices = {p: k for k, p in enumerate(kinds)}
    return np.array([indices[p] for p in points], dtype=np.int64)


def _groups(fits: list[Fit], points: Sequence[Point]) -> Groups:
    """Rank patterns by fit, breaking near ties by hand and point order."""
    best = min(f.rmsd for f in fits)
    limit = max(best, min(GOOD_FIT, best + PARTNER_WINDOW))
    kept = sorted(
        (f for f in fits if f.rmsd <= limit + SAME_FIT), key=lambda f: f.rmsd
    )
    groups: Groups = {}
    for fit in _ranked(kept):
        pattern = tuple(points[i] for i in fit.permutation)
        groups.setdefault(pattern, []).append(fit)
    return groups


def _ranked(kept: list[Fit]) -> Iterator[Fit]:
    """Within each band of equal RMSDs take the first hand and point order."""
    start = 0
    while start < len(kept):
        stop = start + 1
        while (
            stop < len(kept) and kept[stop].rmsd <= kept[start].rmsd + SAME_FIT
        ):
            stop += 1
        yield from sorted(
            kept[start:stop], key=lambda f: (f.mirrored, tuple(f.permutation))
        )
        start = stop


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
            slot = edge.slot if edge.slot in task.points else j
            if slot in task.given:
                end = side if slot == edge.slot else edge.connections[1 - side]
                other = [other[task.given[slot][end]]]
            k = edge.connections[side]
            for p, point in enumerate(points):
                count, wrong, different = min(_score(point, q) for q in other)
                result[i][k, p] = (count * base + wrong) * base + different
    return result


def _ordinary(
    fits: list[Fit], known: dict[tuple[int, ...], list[Fit]]
) -> list[Fit]:
    """Equal slots must share a list so their images are found only once."""
    key = tuple(map(id, fits))
    if key not in known:
        kept = sorted(good_orders(fits, None), key=lambda f: f.rmsd)
        known[key] = sorted(_ranked(kept), key=lambda f: f.mirrored)
    return known[key]


def _choose(
    task: Task, topology: Topology, groups: dict[int, Groups], problem: Problem
) -> tuple[int, ...]:
    """Prefer the usual geometric choices when they preserve as many bonds.

    Several nodes may have to turn together to keep all partners. After
    fixing one pattern at each node the geometry search cannot do that.
    """
    known: dict[tuple[int, ...], list[Fit]] = {}
    ordinary = {}
    index = {}
    for slot, patterns in groups.items():
        fits = []
        for n, group in enumerate(patterns.values()):
            for fit in group:
                fits.append(fit)
                index[slot, id(fit)] = n
        ordinary[slot] = _ordinary(fits, known)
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


def _only_counts(tables: list[list[NDArray[np.float64]]], base: int) -> bool:
    """Do all pairings that match the bond counts cost the same per joint?"""
    for options in tables:
        costs = np.stack(options)
        matched = costs[costs < base**2]
        if matched.size and matched.min() != matched.max():
            return False
    return True


def choose_orders(
    task: Task,
    topology: Topology,
    fits: dict[int, list[Fit]],
) -> tuple[dict[int, list[Fit]], dict[int, NDArray[np.int64]]] | None:
    """Choose compatible node patterns and fix only decisive linker orders.

    All scores are integers. One change of element outweighs all changes
    of surroundings together. An unavoidable change adds the same to every
    choice, so it cannot tip the balance. Return None to leave different
    distributions of bond counts to the usual geometry search.
    """
    groups = {
        i: _groups(options, task.points[i]) for i, options in fits.items()
    }
    base = _base(task)
    sizes = list(map(len, groups.values()))
    tables = [_tables(edge, groups, task, base) for edge in task.edges]
    if any(
        len(p.ends) > 1 for i in groups for p in task.points[i]
    ) and _only_counts(tables, base):
        return None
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
        if best[pair] >= base**2:
            return None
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
    known: dict[tuple[int, ...], list[Fit]] = {}
    chosen = {}
    for i, k, totals in zip(groups, states, costs, strict=True):
        kept = [
            fit
            for group, cost in zip(groups[i].values(), totals, strict=True)
            if cost == totals[k]
            for fit in group
        ]
        chosen[i] = _ordinary(kept, known)
    return chosen, fixed


def _relative(table: NDArray[np.float64], state: int) -> NDArray[np.float64]:
    """Change of cost relative to a state, worst over all neighbor choices."""
    return (table - table[state]).max(axis=1)


def changed_ends(task: Task, orders: Permutations) -> int:
    """Count differences of element for comparisons between cells or hands."""
    if not task.points:
        return 0
    return sum(
        _score(task.points[i][p], task.points[j][q])[1]
        for i, p, j, q, _ in list_joints(task.edges, task.bbs, orders)
    )


def alternate_images(task: Task, orders: Permutations) -> Image | None:
    """Repeat where two images of one node both want the same linker end."""
    if not task.points:
        return None
    repeats = [1, 1, 1]
    for edge in task.edges:
        order = orders[edge.slot]
        if (
            order is None
            or edge.slot in task.given
            or edge.nodes[0] != edge.nodes[1]
        ):
            continue
        a, b = task.points[edge.slot]
        left, right = (task.points[i][p] for i, p in edge.points(orders))
        if (_score(left, a)[1] - _score(left, b)[1]) * (
            _score(right, a)[1] - _score(right, b)[1]
        ) > 0:
            for k, n in enumerate(edge.image):
                if n:
                    repeats[k] = 2
                    break
    return (repeats[0], repeats[1], repeats[2]) if 2 in repeats else None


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
