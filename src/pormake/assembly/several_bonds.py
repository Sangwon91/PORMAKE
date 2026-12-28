"""Joints at which two blocks are held together by several bonds.

A connection point usually stands for one bond. With
:attr:`~pormake.blocks.building_block.BuildingBlock.holders` it stands for all bonds to
one neighbor, as where a catecholate holds a metal atom with two oxygen atoms. Then it
lies at the mean of the cuts on these bonds.

If one side has one atom, that atom is bonded to all atoms of the other side. If both have
several, each entry has one partner. An atom can occur more than once, but a pair
cannot. Among pairings that keep the cut bonds, the closest one is taken.
"""

from collections import Counter
from collections.abc import Sequence
from itertools import product

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix

from ..blocks.building_block import BuildingBlock
from ..blocks.partners import PARTNERS
from ..blocks.periodic_block import Block, PeriodicBlock
from .bond_partners import differences, points_of

# Pairs whose squared distances differ by less than this (square angstrom) are equally
# good, and the first ones are taken.
_SAME = 1e-3


class IncompatibleJoint(ValueError):
    """A choice of orientations leaves bonds that cannot be paired."""


def can_be_joined(n_first: int, n_second: int) -> bool:
    """Return whether connections with so many atoms can meet."""
    return 1 in (n_first, n_second) or n_first == n_second


def pair_atoms(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    priority: NDArray[np.int64] | None = None,
) -> list[tuple[int, int]]:
    """Return which atoms of two connections are bonded to each other.

    Parameters
    ----------
    first, second : numpy.ndarray of shapes (n, 3) and (m, 3)
        Where the atoms of both sides lie.
    priority : numpy.ndarray of int, optional
        Changes in the cut bonds for each possible pair, before distances.

    Returns
    -------
    list of (int, int)
        All pairs if one side has one atom. Otherwise each atom has one partner, and the
        distances are as short as possible.

    Raises
    ------
    ValueError
        If both sides have several atoms, but not equally many.
    """
    n, m = len(first), len(second)
    if not can_be_joined(n, m):
        raise IncompatibleJoint(
            f"a connection point with {n} atoms cannot meet one with {m}: it "
            "is not clear which atoms are bonded to which"
        )
    if min(n, m) == 1:
        return [(i, j) for i in range(n) for j in range(m)]
    costs = _costs(first, second, priority)
    if priority is not None:
        return _first_pairs(costs)
    rows, columns = linear_sum_assignment(costs)
    return list(zip(rows.tolist(), columns.tolist(), strict=True))


def _costs(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    priority: NDArray[np.int64] | None,
) -> NDArray[np.float64]:
    """Compare the lengths and order only for equally suitable partners."""
    n, m = len(first), len(second)
    gaps = first[:, np.newaxis] - second
    costs = np.sum(gaps**2, axis=2)
    if priority is not None:
        return costs + priority * (n * costs.max() + 1)
    costs = np.round(costs / _SAME) * _SAME
    # Of equally good choices, the one that keeps the order.
    order = np.abs(np.subtract.outer(np.arange(n), np.arange(m)))
    return costs + _SAME**2 * order / n**2


def _first_pairs(costs: NDArray[np.float64]) -> list[tuple[int, int]]:
    """Take the first column that still permits an optimal completion."""
    remaining = list(range(len(costs)))
    limit = costs[linear_sum_assignment(costs)].sum() + _SAME
    result = []
    for i in range(len(costs)):
        for j in remaining:
            rest = costs[i + 1 :, [k for k in remaining if k != j]]
            if costs[i, j] + rest[linear_sum_assignment(rest)].sum() <= limit:
                limit -= costs[i, j]
                result.append((i, j))
                remaining.remove(j)
                break
    return result


def first_assignment(
    costs: list[float],
    sizes: list[int],
    constraints: list[list[int]],
    tolerance: float,
) -> list[int]:
    """Choose one column per group and at most one per constraint.

    With repeated atoms a pairing is an integer program. Different solvers
    may return different optima. Keep the first feasible column of each
    group that stays within tolerance of the original minimum.
    """
    n = len(costs)
    rows = np.repeat(np.arange(len(sizes)), sizes)
    equal = coo_matrix(
        (np.ones(n), (rows, np.arange(n))), shape=(len(sizes), n)
    )
    limited = None
    if constraints:
        rows = np.repeat(
            np.arange(len(constraints)), list(map(len, constraints))
        )
        cols = np.concatenate(constraints)
        limited = coo_matrix(
            (np.ones(len(cols)), (rows, cols)), shape=(len(constraints), n)
        )
    bounds = np.tile([0, 1], (n, 1))

    def solve():
        return linprog(
            costs,
            A_eq=equal,
            b_eq=np.ones(len(sizes)),
            A_ub=limited,
            b_ub=np.ones(len(constraints)) if constraints else None,
            bounds=bounds,
            integrality=1,
            options={"mip_rel_gap": 0.0},
        )

    result = solve()
    if not result.success or result.fun is None or result.x is None:
        return []
    selected = result.x
    limit = result.fun + tolerance
    start = 0
    chosen = []
    for size in sizes:
        for col in range(start, start + size):
            bounds[col, 0] = 1
            if selected[col] > 0.5:
                break
            trial = solve()
            if (
                trial.x is not None
                and trial.fun is not None
                and trial.fun <= limit
            ):
                selected = trial.x
                break
            bounds[col] = 0
        else:
            return []
        chosen.append(col)
        start += size
    return chosen


def atoms_behind(block: Block, point: int, anchor: int) -> list[int]:
    """Return the atoms that a connection point stands for.

    ``anchor`` is the one behind it, which is the only one of most blocks.
    """
    match block:
        case BuildingBlock() if block.has_several_bonds:
            return list(block.holders[point])
        case BuildingBlock() | PeriodicBlock():
            return [anchor]


def bonds_at_joints(
    blocks: Sequence[Block],
    anchors: Sequence[Sequence[int]],
    first: NDArray[np.int64],
    second: NDArray[np.int64],
) -> list[tuple[int, tuple[int, int], tuple[int, int]]]:
    """Return the bonds that joints between blocks may have.

    Where both sides have several atoms, any two of them may be bonded.

    Parameters
    ----------
    blocks : sequence of Block
    anchors : sequence of sequence of int
        The atom behind each connection point, by block.
    first, second : numpy.ndarray of int, shape (m, 2)
        The block and the connection point on both sides of each joint.

    Returns
    -------
    list of tuple
        The number of the joint, and for both of its sides the block and an atom of it.
    """
    found = []
    joints = zip(first.tolist(), second.tolist(), strict=True)
    for number, sides in enumerate(joints):
        (one, _), (other, _) = sides
        ends = [atoms_behind(blocks[b], p, anchors[b][p]) for b, p in sides]
        found += [
            (number, (one, i), (other, j))
            for i, j in dict.fromkeys(product(*ends))
        ]
    return found


def join(
    first: Block,
    p: int,
    second: Block,
    q: int,
    shift: NDArray[np.float64],
) -> list[tuple[int, int]]:
    """Pair holders of points p and q, with the second block shifted by a cell."""
    a = atoms_behind(first, p, int(first.anchors[p]))
    b = atoms_behind(second, q, int(second.anchors[q]))
    one, other = first.atoms.positions[a], second.atoms.positions[b] + shift
    priority = None
    if len(a) == len(b) > 1 and any(
        PARTNERS in block.atoms.arrays for block in (first, second)
    ):
        priority = differences(points_of(first)[p], points_of(second)[q])
    pairs = [(a[i], b[j]) for i, j in pair_atoms(one, other, priority)]
    if len(set(pairs)) == len(pairs):
        return pairs
    if priority is not None:
        pairs = _distinct_pairs(a, b, _costs(one, other, priority))
        if pairs:
            return pairs
    else:
        pairs = _closest_pairs(first, second, shift, a, b)
        if pairs:
            return pairs
    raise IncompatibleJoint(
        f"{first.name} and {second.name} would bond the same atoms twice. "
        "Use parts.build() for the original crystal or specify permutations "
        "that pair each atom with distinct partners."
    )


def _distinct_pairs(
    a: list[int], b: list[int], costs: NDArray[np.float64]
) -> list[tuple[int, int]]:
    """Use each cut once, but each pair of real atoms at most once."""
    n = len(a)
    possible = list(product(a, b))
    repeated = [pair for pair, count in Counter(possible).items() if count > 1]
    # The rows and columns are individual cuts. Entries for different
    # cuts of the same atom can ask for different partners.
    limits = [list(range(j, n * n, n)) for j in range(n)]
    limits.extend(
        [i for i, p in enumerate(possible) if p == pair] for pair in repeated
    )
    selected = first_assignment(costs.ravel().tolist(), [n] * n, limits, _SAME)
    return [possible[k] for k in selected]


def _closest_pairs(
    first: Block,
    second: Block,
    shift: NDArray[np.float64],
    a: list[int],
    b: list[int],
) -> list[tuple[int, int]]:
    """Pair by distance when only the counts at each atom are known."""
    # With integer counts the vertices of this transportation problem are integral.
    left, right = Counter(a), Counter(b)
    possible = list(product(left, right))
    costs = [
        np.sum(
            (first.atoms.positions[i] - second.atoms.positions[j] - shift) ** 2
        )
        for i, j in possible
    ]
    counts = [[i == k for i, _ in possible] for k in left]
    counts += [[j == k for _, j in possible] for k in right]
    result = linprog(
        costs,
        A_eq=counts,
        b_eq=[*left.values(), *right.values()],
        bounds=(0, 1),
    )
    if not result.success or result.x is None:
        return []
    return [
        pair
        for pair, used in zip(possible, result.x, strict=True)
        if round(used)
    ]
