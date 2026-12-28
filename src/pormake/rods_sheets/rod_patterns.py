"""Match the bonds of a whole finite block to sites on parallel rods.

Two nonparallel bonds fix the turn of a block, up to reflection. Try pairs
that subtend the same angle, then look for the other bonds in that frame.
Every match says where a rod axis has to be. This tells which bonds go to
the same neighbor, even if they point in quite different directions.
"""

import itertools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..assembly.chirality import find_stereocenters
from ..blocks.building_block import BuildingBlock
from ..blocks.metals import is_metal
from ..blocks.periodic_block import Block
from .block_net import outward
from .joint_lengths import find_arms
from .periodic_joints import rank

type Array = NDArray[np.float64]
type Indices = NDArray[np.int64]

# Tolerance on unit bond directions and on projected rod centers (angstrom).
DIRECTION = 0.002
# A start for relaxation when copies of the same block differ slightly.
START_DIRECTION = 0.08
SAME_AXIS = 0.05
# Dot products of unit directions and relative errors in the fitted net.
SAME_DIRECTION = 1e-6


class Sites(NamedTuple):
    """Points, outward bonds and the elements behind them, in one frame."""

    points: Array
    out: Array
    numbers: Indices

    @classmethod
    def of(cls, block: Block, matrix: Array) -> "Sites":
        """Put the origin at the mean of the points."""
        x = block.connection_points
        return cls(
            (x - x.mean(axis=0)) @ matrix,
            outward(block) @ matrix,
            np.array([arm.number for arm in find_arms(block)], np.int64),
        )


@dataclass(eq=False)
class Pattern:
    """One way to hold a block, in the order of its connection points."""

    turn: Array
    # Index of the neighbor on the net and point on its rod.
    neighbors: list[int]
    points: list[int]
    # From the center of the finite block to the origin of each rod.
    offsets: Array
    # Best in-plane rotation onto the net and relative residual.
    angle: float
    error: float


def align(own: Array, wanted: Array) -> tuple[float, float]:
    """Fit a rotation and a scale to two sets of vectors in the layer."""
    x, y = own[:, :2].T
    a, b = wanted[:, :2].T
    dot = x @ a + y @ b
    cross = x @ b - y @ a
    scale = np.linalg.norm(own[:, :2]) * np.linalg.norm(wanted[:, :2])
    if not scale:
        return 0.0, 1.0
    return float(np.arctan2(cross, dot)), float(
        1 - np.hypot(dot, cross) / scale
    )


def _frames(a: Array, b: Array) -> Array:
    """Orthonormal frames through two unit vectors."""
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.stack([a, np.cross(normal, a), normal], axis=-2)


def _turns(
    own: Array, wanted: Array, mirror: bool, tolerance: float
) -> Iterator[Array]:
    """Turn the least parallel pair onto every pair with that angle."""
    angles = own @ own.T
    size = np.abs(angles)
    first = np.argmax(size <= size.min() + SAME_DIRECTION)
    i, j = np.unravel_index(first, angles.shape)
    cosine = angles[i, j]
    if abs(cosine) >= 1 - DIRECTION:
        return
    frame = _frames(own[i], own[j])
    angles = wanted @ wanted.T
    differences = abs(angles - cosine)
    a, b = np.where((differences < tolerance) & (abs(angles) < 1 - DIRECTION))
    order = list(rank(differences[a, b], SAME_DIRECTION))
    pairs = _frames(wanted[a[order]], wanted[b[order]])
    for hand in (1, -1) if mirror else (1,):
        yield from (frame.T * [1, 1, hand]) @ pairs


def _matches(
    own: Array,
    wanted: Array,
    mirror: bool,
    tolerance: float,
    count: Callable[[], None],
) -> Iterator[tuple[Array, Indices]]:
    """Return orders in which all the other directions agree too."""
    seen = set()
    for turn in _turns(own, wanted, mirror, tolerance):
        count()
        costs = (own @ turn) @ wanted.T
        near = costs > 1 - tolerance**2 / 2
        if not near.any(axis=1).all():
            continue
        choices = [np.flatnonzero(row).tolist() for row in near]
        flip = np.linalg.det(turn) < 0
        for order in itertools.product(*choices):
            count()
            key = (flip, order)
            if key in seen or len(set(order)) != len(order):
                continue
            seen.add(key)
            yield turn, np.array(order, np.int64)


def _fixed_hand(block: BuildingBlock, numbers: Indices) -> bool:
    """Bonds to metals do not distinguish substituents of a stereocenter."""
    atoms = block.atoms.numbers.copy()
    for point, number in zip(
        block.connection_point_indices, numbers.tolist(), strict=True
    ):
        if is_metal(number):
            atoms[point] = number
    return bool(len(find_stereocenters(atoms, block.bonds)))


def _groups(offsets: Array, degree: int) -> Indices | None:
    """Group sites by the rod axis that they require."""
    xy = offsets[:, :2]
    distances = np.linalg.norm(xy[:, None] - xy, axis=-1)
    first = np.argmax(distances < SAME_AXIS, axis=1)
    axes, groups = np.unique(first, return_inverse=True)
    return groups if len(axes) == degree else None


def _orders(
    neighbors: list[int], owners: Indices, groups: Indices
) -> Iterator[tuple[int, ...]]:
    """Only images of the same rod need their order guessed."""
    required = set(neighbors)
    if set(owners.tolist()) != required:
        return
    if len(required) == len(neighbors):
        _, first = np.unique(groups, return_index=True)
        yield tuple(neighbors.index(i) for i in owners[first].tolist())
    else:
        yield from itertools.permutations(range(len(neighbors)))


def patterns(
    block: BuildingBlock,
    rods: Sequence[Sites],
    neighbors: list[int],
    vectors: Array,
    mirror: bool | None,
    tolerance: float,
    count: Callable[[], None],
) -> Iterator[Pattern]:
    """Find the possible partners of a block on a node or edge."""
    own = Sites.of(block, np.eye(3))
    wanted = -np.vstack([r.out for r in rods])
    points = np.vstack([r.points for r in rods])
    numbers = np.concatenate([r.numbers for r in rods])
    sizes = [len(r.out) for r in rods]
    owners = np.repeat(np.arange(len(rods)), sizes)
    labels = np.concatenate([np.arange(n) for n in sizes])
    for turn, order in _matches(
        own.out, wanted, mirror is not False, tolerance, count
    ):
        offsets = own.points @ turn - points[order]
        groups = _groups(offsets, len(neighbors))
        if groups is None:
            continue
        if (
            mirror is None
            and np.linalg.det(turn) < 0
            and _fixed_hand(block, numbers[order])
        ):
            continue
        for perm in _orders(neighbors, owners[order], groups):
            count()
            ends = np.array(perm, np.int64)[groups]
            if not np.array_equal(np.array(neighbors)[ends], owners[order]):
                continue
            angle, error = align(
                offsets - offsets.mean(0), vectors[ends] - vectors[ends].mean(0)
            )
            yield Pattern(
                turn,
                ends.tolist(),
                labels[order].tolist(),
                offsets,
                angle,
                error,
            )
