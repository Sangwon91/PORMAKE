"""Complete arrangements from groups of matching bonds on rods.

A group is one finite block with all its bonds, or a direct bond between
rods. Its projections give the relative locations of the rods, including
their shifts modulo one period. Use every rod site once and require a group
for every slot, then check that these locations agree around every cycle.
"""

import itertools
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..assembly.moving_vectors import Arrangement as Placement
from ..assembly.rigid_blocks import RigidBlocks
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, rotation
from .block_net import MAX_GAP, BlockNet, find_moves, finish, relax
from .mixed_arrangement import Arrangement, Origin
from .periodic_joints import ranked
from .poses import as_rotation
from .rod_patterns import (
    DIRECTION,
    SAME_AXIS,
    SAME_DIRECTION,
    START_DIRECTION,
    Array,
    Sites,
    align,
    patterns,
)

if TYPE_CHECKING:
    from .along_rods import AlongBlocks

# Bound the pair matrices and the whole search, including failed matches.
MAX_SITES = 64
MAX_TRIALS = 10_000
# Disagreement with the projected net, in relative fit and radians.
MAX_ERROR = 0.1
MAX_ANGLE = 0.25


class _Exhausted(Exception):
    """No more groups can be tried within the work limit."""


class End(NamedTuple):
    """A rod seen from a finite node, a linker or another rod."""

    rod: int
    image: NDArray[np.int64]
    edge: int
    home: NDArray[np.int64]
    vector: Array


@dataclass(eq=False)
class Group:
    """All the rod sites taken by one copy, or by one direct bond."""

    slot: int
    turn: Array | None
    ends: list[End]
    points: list[int]
    offsets: Array
    angle: float
    error: float

    @property
    def used(self) -> frozenset[tuple[int, int]]:
        return frozenset(
            (e.rod, p) for e, p in zip(self.ends, self.points, strict=True)
        )


def _ends(task: "AlongBlocks") -> dict[int, list[End]] | None:
    """List the rod images that each group must reach."""
    groups: dict[int, list[End]] = {}
    numbers = {slot: k for k, slot in enumerate(task.endless)}
    zero = np.zeros(3, np.int64)
    for edge, (i, j, image, v) in task.net.edges.items():
        if i in numbers and j in numbers:
            groups[edge] = [
                End(numbers[i], zero, edge, zero, -v / 2),
                End(numbers[j], image, edge, zero, v / 2),
            ]
        elif task.bbs[edge] is not None:
            return None
        elif i in numbers:
            groups.setdefault(j, []).append(
                End(numbers[i], -image, edge, -image, -v)
            )
        elif j in numbers:
            groups.setdefault(i, []).append(
                End(numbers[j], image, edge, zero, v)
            )
        else:
            return None
    return groups


def _direct(slot: int, ends: list[End], rods: list[Sites]) -> Iterator[Group]:
    """Match facing bonds and deduce the vector from rod to rod."""
    a, b = ends
    left, right = rods[a.rod], rods[b.rod]
    first, second = np.where(
        np.linalg.norm(left.out[:, None] + right.out, axis=-1) < DIRECTION
    )
    for p, q in zip(first.tolist(), second.tolist(), strict=True):
        if a.rod == b.rod and p == q:
            continue
        v = left.points[p] - right.points[q]
        angle, _ = align(v[None], b.vector[None])
        yield Group(slot, None, ends, [p, q], np.array([v]), angle, 0.0)


def _choices(
    task: "AlongBlocks",
    slot: int,
    ends: list[End],
    rods: list[Sites],
    tolerance: float,
    count: Callable[[], None],
) -> Iterator[Group]:
    """Require every neighbor of this slot to receive at least one bond."""
    block = task.bbs[slot]
    if block is None:
        for group in _direct(slot, ends, rods):
            count()
            yield group
        return
    assert isinstance(block, BuildingBlock)
    if not len(ends) <= block.n_connection_points <= MAX_SITES:
        return
    numbers = [e.rod for e in ends]
    vectors = np.array([e.vector for e in ends])
    for pattern in patterns(
        block, rods, numbers, vectors, task.mirror, tolerance, count
    ):
        if pattern.error < MAX_ERROR:
            yield Group(
                slot,
                pattern.turn,
                [ends[i] for i in pattern.neighbors],
                pattern.points,
                pattern.offsets,
                pattern.angle,
                pattern.error,
            )


def _covers(
    choices: dict[int, list[Group]],
    rods: list[Sites],
    count: Callable[[], None],
) -> Iterator[list[Group]]:
    """Cover all points and all slots. Pick the most constrained one first."""
    by_point: dict[tuple[int, int], list[Group]] = {
        (k, p): [] for k, r in enumerate(rods) for p in range(len(r.out))
    }
    for options in choices.values():
        for group in options:
            for point in group.used:
                by_point[point].append(group)

    def visit(
        left: set[tuple[int, int]], missing: set[int], chosen: list[Group]
    ) -> Iterator[list[Group]]:
        if not left:
            if not missing:
                yield chosen
            return
        key = min(left, key=lambda p: (len(by_point[p]), p))
        for g in by_point[key]:
            count()
            if chosen and np.cos(g.angle - chosen[0].angle) < np.cos(MAX_ANGLE):
                continue
            if g.used <= left:
                yield from visit(
                    left - g.used, missing - {g.slot}, [*chosen, g]
                )

    yield from visit(set(by_point), set(choices), [])


def _geometry(
    rows: Array, targets: Array, length: float, refine: bool
) -> tuple[Array, NDArray[np.int64]] | None:
    """Solve for the centers and the two free cell vectors, modulo a period.

    A tree and two independent cycles determine all heights. Pick their
    images as zero. All other joints must then close to whole periods.
    """
    order = []
    for i in range(len(rows)):
        if np.linalg.matrix_rank(rows[[*order, i]]) > len(order):
            order.append(i)
        if len(order) == rows.shape[1]:
            break
    if len(order) < rows.shape[1]:
        return None
    solution = np.linalg.solve(rows[order], targets[order])
    # A whole period can be moved from any center or cell vector to the
    # image of each incident bond. Keep the cell and the shifts short.
    solution[:, 2] -= length * np.rint(solution[:, 2] / length)
    gaps = targets - rows @ solution
    steps = np.rint(gaps[:, 2] / length).astype(np.int64)
    targets[:, 2] -= steps * length
    if refine:
        # A small error on each bond accumulates around a cycle. Share it
        # over all the joints once the images are known.
        solution = np.linalg.lstsq(rows, targets, rcond=None)[0]
    if np.abs(targets - rows @ solution).max() > (
        MAX_GAP if refine else SAME_AXIS
    ):
        return None
    layer = solution[-2:, :2]
    if (
        np.linalg.det(layer) <= 0
        or np.linalg.svd(layer, compute_uv=False)[-1] < SAME_AXIS
    ):
        return None
    return solution, steps


def _joined(
    task: "AlongBlocks",
    turns: Sequence[Array],
    groups: list[Group],
    refine: bool,
) -> Arrangement | None:
    """Make the graph, preserving the image and edge slot of every bond."""
    n = len(turns)
    count = n + sum(g.turn is not None for g in groups)
    length = float(task.blocks[task.endless[0]].lattice[0, 2])
    joints = []
    edges = []
    targets = []
    matrices = list(turns)
    slots = list(task.endless)
    for g in groups:
        if g.turn is None:
            body = g.ends[0].rod
            own = [g.points[0]]
            start = 1
        else:
            body = len(slots)
            slots.append(g.slot)
            matrices.append(g.turn)
            own = list(range(len(g.ends)))
            start = 0
        for p, end, q in zip(
            own, g.ends[start:], g.points[start:], strict=True
        ):
            joints.append([body, p, end.rod, q, *end.image.tolist()])
            edges.append((end.edge, end.home))
        targets.extend(g.offsets)
    pairs = np.array(joints, np.int64)
    places = np.eye(count)[:, 1:]
    rows = np.column_stack(
        [places[pairs[:, 2]] - places[pairs[:, 0]], pairs[:, 4:6].astype(float)]
    )
    result = _geometry(rows, np.array(targets), length, refine)
    if result is None:
        return None
    solved, pairs[:, 6] = result
    shift = rotation(groups[0].angle)
    cell = np.vstack([solved[-2:], [0, 0, length]]) @ shift
    centers = np.vstack([np.zeros(3), solved[:-2]]) @ shift
    return _measure(
        task,
        slots,
        [m @ shift for m in matrices],
        pairs,
        edges,
        cell,
        centers,
        refine,
    )


def _measure(
    task: "AlongBlocks",
    slots: list[int],
    turns: list[Array],
    pairs: NDArray[np.int64],
    edges: list[tuple[int, NDArray[np.int64]]],
    cell: Array,
    centers: Array,
    refine: bool,
) -> Arrangement | None:
    """Check the rigid placement with the usual strain and joint limits."""
    blocks: list[Block] = []
    origins = []
    periods = []
    mirrored = []
    for k, (slot, matrix) in enumerate(zip(slots, turns, strict=True)):
        flip = bool(np.linalg.det(matrix) < 0)
        mirrored.append(flip)
        if slot in task.blocks:
            rod = task.blocks[slot]
            repeat = round(rod.lattice[0, 2] / task.given[slot].lattice[0, 2])
            origins.append(Origin(slot, rod, [repeat]))
            variant, turns[k] = as_rotation(
                rod, matrix, np.array([[round(matrix[2, 2])]], np.int64)
            )
            blocks.append(variant)
            periods.append(np.array([[0, 0, 1]], np.int64))
        else:
            block = task.bbs[slot]
            assert isinstance(block, BuildingBlock)
            origins.append(Origin(slot, block))
            blocks.append(block.make_chiral_building_block() if flip else block)
            if flip:
                turns[k] = -matrix
            periods.append(np.zeros((0, 3), np.int64))
    net = BlockNet(blocks, periods, pairs)
    moves = find_moves(net)
    if any(move.any() for move in moves):
        return None
    model = RigidBlocks(blocks, pairs, cell, periods)
    for k in np.flatnonzero(model.hinges).tolist():
        middle = blocks[k].connection_points.mean(axis=0)
        centers[k] += (model.placed.centers[k] - middle) @ turns[k]
    at = Placement(centers, np.array(turns), cell)
    if refine:
        at, strain = relax(model, at, [])
    else:
        strain = model.strain(at)
    solution = finish(net, moves, model, at, strain)
    for k, slot in enumerate(task.endless):
        solution.strains[k] += task.strains[slot]
    if not solution.is_joined:
        return None
    return Arrangement(task.net, solution, edges, origins, mirrored, {})


def _turns(task: "AlongBlocks") -> Iterator[tuple[Array, ...]]:
    """Try parallel frames, reversed axes and opposite hands."""
    ways = []
    for i, slot in enumerate(task.endless):
        mirror = task.may_mirror(task.given[slot])
        ways.append(
            [
                np.diag([x, y, z])
                for x, y, z in itertools.product((1.0, -1.0), repeat=3)
                if (i or x > 0) and (mirror or x * y * z > 0)
            ]
        )
    yield from itertools.product(*ways)


def _alternating(task: "AlongBlocks") -> Iterator[tuple[Array, ...]]:
    """Two independent reversals in a layer doubled along both axes.

    The fourth cell has both reversals. Try turning the whole layer's
    rods through half a turn, reversing their axes or doing both. To
    preserve handedness an axis reversal also reverses a transverse axis.
    """
    n = len(task.endless) // 4
    half = np.diag([-1.0, -1.0, 1.0])
    reverse = np.diag([1.0, 1.0, -1.0])
    if not all(task.may_mirror(rod) for rod in task.given.values()):
        reverse[0, 0] = -1
    for others in itertools.permutations([reverse, half, reverse @ half]):
        yield tuple(m for m in (np.eye(3), *others) for _ in range(n))


def match_rods(
    task: "AlongBlocks", *, refine: bool, alternating: bool
) -> list[Arrangement]:
    """Try to close all joints as groups in a single common period."""
    if (
        len(task.loose) != 1
        or sum(rod.n_connection_points for rod in task.blocks.values())
        > MAX_SITES
    ):
        return []
    ends = _ends(task)
    if not ends or min(map(len, ends.values())) < 2:
        return []
    budget = iter(range(MAX_TRIALS))

    def count() -> None:
        if next(budget, None) is None:
            raise _Exhausted

    try:
        frames = _alternating(task) if alternating else _turns(task)
        return _search(task, ends, frames, refine, count)
    except _Exhausted:
        return []


def _search(
    task: "AlongBlocks",
    ends: dict[int, list[End]],
    frames: Iterator[tuple[Array, ...]],
    refine: bool,
    count: Callable[[], None],
) -> list[Arrangement]:
    """Fit groups in order of accuracy, respecting any bundle sizes per period."""
    counts = task.net.topology.atoms.arrays.get("pormake_linkers")
    tolerance = START_DIRECTION if refine else DIRECTION
    for turns in frames:
        count()
        task.check()
        rods = [
            Sites.of(task.blocks[i], m)
            for i, m in zip(task.endless, turns, strict=True)
        ]
        choices = {}
        for slot, neighbors in ends.items():
            options = ranked(
                list(_choices(task, slot, neighbors, rods, tolerance, count)),
                (lambda g: g.error, SAME_DIRECTION),
            )
            if not options:
                break
            choices[slot] = options
        else:
            for groups in _covers(choices, rods, count):
                task.check()
                if counts is not None:
                    copies = Counter(group.slot for group in groups)
                    if any(copies[e] != counts[e] for e in task.net.edges):
                        continue
                result = _joined(task, turns, groups, refine)
                if result is not None:
                    return [result]
    return []
