"""Find how a rod or sheet lies where the directions of its neighbors are known.

:func:`find_orientations` only turns it. That is all there is to say on the node of a
layer or chain, whose edges tell nothing about the places along the block.

:func:`find_poses` fits it into a place. A place for a rod is one period of a strand:
points along a line, each with a direction in which a neighbor is. The rod can be
turned over, mirrored, turned about its axis and shifted along it. For each of these
ways, its connection points are paired with the points of the place, and the best
pairing is taken. The same goes for sheets, whose lattice leaves only a few turns.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment

from ..blocks.periodic_block import (
    PeriodicBlock,
    nearest,
    rotation,
    sheet_symmetries,
)
from .block_net import PeriodicBuildError, onto_lattice, outward
from .periodic_joints import order_cost, ranked
from .sites import Sites, block_sites

# Rotations about the axis of a rod that are tried, in degrees.
ROD_ROTATION_STEP = 5

# Weights of the squared distances, along the block and across it, against that of
# directions, which are unit vectors (per square angstrom). How far the connection
# points are from the axis says little, because blocks differ in size.
ALONG = 1.0
ACROSS = 0.05

# How often connection points are paired with places and moved along the block.
_PAIRINGS = 5

# So many turns are looked at together. More of them would take more memory than time.
_AT_ONCE = 32

# Ways whose misfits differ by less than this fit equally well.
_SAME = 1e-3
_SAME_DIRECTION = 1e-6


@dataclass(frozen=True)
class Orientation:
    """An orientation of a block that serves every edge of its node.

    Attributes
    ----------
    matrix : numpy.ndarray of shape (3, 3)
        Rotation or reflection, applied to row vectors from the right.
    sites : Sites
        The connection points after applying it.
    ports : tuple of list of int
        For each edge end at the node, the connection points that serve it.
    """

    matrix: NDArray[np.float64]
    sites: Sites
    ports: tuple[list[int], ...]


@dataclass(frozen=True, eq=False)
class Pose:
    """A rod or sheet in its place.

    Attributes
    ----------
    block : PeriodicBlock
        The block or its mirror image, not turned otherwise. Its lattice vectors run
        along those of the place in the same order.
    points : list of int
        For every point of the place the connection point that belongs there.
    steps : numpy.ndarray of int, shape (n, d)
        How many periods away from its point this connection point is, when the
        block lies as ``turn`` and ``center`` say.
    turn : numpy.ndarray of shape (3, 3)
        Rotation of the block, for row vectors.
    center : numpy.ndarray of shape (3,)
        Where the mean of its connection points is.
    is_mirrored : bool
        Whether ``block`` is the mirror image.
    misfit : float
    """

    block: PeriodicBlock
    points: list[int]
    steps: NDArray[np.int64]
    turn: NDArray[np.float64]
    center: NDArray[np.float64]
    is_mirrored: bool
    misfit: float


def find_orientations(
    block: PeriodicBlock,
    directions: NDArray[np.float64],
    *,
    mirror: bool,
    slot: int,
    check: Callable[[], None] | None = None,
) -> list[Orientation]:
    """Return the distinct orientations of a block that serve its edges.

    Parameters
    ----------
    block : PeriodicBlock
        A rod along z, or a sheet in the xy plane.
    directions : numpy.ndarray of shape (n, 3)
        Those of the edge ends at the node.
    mirror : bool
        Whether the mirror image may be used.
    slot : int
        Node slot, for messages.
    check : callable, optional
        Called again and again during the search, which it can end by an error.

    Returns
    -------
    list of Orientation
        The one that fits best comes first.

    Raises
    ------
    PeriodicBuildError
        If the block cannot serve all edges.
    """
    is_rod = block.periodicity == 1
    sites = block_sites(block)
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)

    # Only the direction towards a neighbor counts, not the slope.
    flat = sites.directions.copy()
    flat[:, [2] if is_rod else [0, 1]] = 0.0
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    if norms.min(initial=1.0) < 1e-3:
        raise PeriodicBuildError(
            f"{block.name}: a connection point is directed along the "
            "block instead of towards a neighbor"
        )
    flat = flat / norms

    # Consecutive matrices that differ by a rotation of a rod.
    n_rotations = 360 // ROD_ROTATION_STEP if is_rod else 1
    matrices = _rod_symmetries() if is_rod else sheet_symmetries(block.lattice)
    found: dict[
        tuple[int, tuple[int, ...]],
        tuple[np.float64, NDArray[np.float64], NDArray[np.int64]],
    ] = {}
    for variant, matrix in enumerate(matrices):
        if np.linalg.det(matrix) < 0 and not mirror:
            continue
        cosines = flat @ matrix @ directions.T
        highest = cosines.max(axis=1, keepdims=True)
        ends = np.argmax(cosines >= highest - _SAME_DIRECTION, axis=1)
        if len(set(ends.tolist())) < len(directions):
            continue
        misfit = np.sum((flat @ matrix - directions[ends]) ** 2)
        key = (variant // n_rotations, tuple(ends.tolist()))
        if key not in found or misfit < found[key][0] - _SAME_DIRECTION:
            found[key] = (misfit, matrix, ends)

    poses: list[Orientation] = []
    images: list[PeriodicBlock] = []
    for _, matrix, ends in ranked(
        list(found.values()), (lambda item: float(item[0]), _SAME_DIRECTION)
    ):
        if check is not None:
            check()
        image = block.transformed(matrix)
        if any(image.coincides_with(other) for other in images):
            continue
        images.append(image)
        poses.append(
            Orientation(
                matrix,
                sites.moved(matrix),
                tuple(
                    np.flatnonzero(ends == end).tolist()
                    for end in range(len(directions))
                ),
            )
        )
    if not poses:
        raise PeriodicBuildError(
            f"{block.name} on node slot {slot} cannot point its "
            f"{len(sites.points)} connection points per period at "
            f"{len(directions)} neighbors"
        )
    return poses


def _rod_symmetries() -> Iterator[NDArray[np.float64]]:
    """Yield the rotations and reflections that keep the axis of a rod along z.

    As it is, turned over, mirrored, turned over and mirrored.
    """
    for signs in [(1, 1, 1), (1, -1, -1), (1, -1, 1), (1, 1, -1)]:
        for angle in range(0, 360, ROD_ROTATION_STEP):
            yield np.diag(signs) @ rotation(np.radians(angle))


def find_poses(
    block: PeriodicBlock,
    places: NDArray[np.float64],
    directions: NDArray[np.float64],
    lattice: ArrayLike,
    mirror: bool | None = None,
    weight: float = ALONG,
    check: Callable[[], None] = lambda: None,
) -> list[Pose]:
    """Find the ways to put a rod or sheet into a place, the best one first.

    Parameters
    ----------
    block : PeriodicBlock
        The rod or sheet.
    places, directions : numpy.ndarray of shape (n, 3)
        Where the connection points of one period belong, and unit vectors to
        the neighbors there.
    lattice : numpy.ndarray of shape (d, 3)
        The period of the place. It may differ from that of the block, whose
        connection points are then spread out or pushed together.
    mirror : bool, optional
        Whether the mirror image may be used. By default it may if the block has
        no stereocenter.
    weight : float, optional
        That of the squared distances along the block (per square angstrom)
        against those of the unit vectors.
    check : callable, optional
        Called again and again, to raise an error if the time is over.

    Returns
    -------
    list of Pose
        One for every different pairing.

    Raises
    ------
    PeriodicBuildError
        If the block has another number of connection points.
    """
    if block.n_connection_points != len(places):
        raise PeriodicBuildError(
            f"{block.name} has {block.n_connection_points} connection points "
            f"per period, but its slot has {len(places)}"
        )
    if mirror is None:
        mirror = not len(block.stereocenters)
    lattice = np.asarray(lattice, dtype=float)
    onto = onto_lattice(block.lattice, lattice)
    inverse = np.linalg.pinv(lattice)
    own = block.connection_points - block.connection_points.mean(axis=0)
    out = outward(block)
    ways = _Ways([], [], [], [])
    for matrix in _turns(block):
        check()
        is_mirrored = bool(np.linalg.det(matrix) < 0)
        if is_mirrored and not mirror:
            continue
        turn = matrix @ onto
        # Which of its own lattice vectors each one is turned onto.
        onto_own = block.lattice @ matrix @ np.linalg.pinv(block.lattice)
        whole = np.rint(onto_own).astype(int)
        # Fractions of the own period become fractions of that of the place.
        along = own @ np.linalg.pinv(block.lattice) @ whole
        points = own @ turn
        across = points - points @ inverse @ lattice
        ways.is_mirrored.append(is_mirrored)
        ways.turns.append(turn)
        ways.wholes.append(whole)
        ways.points.append(along @ lattice + across)
    # The turns that lead to these are kept with them.
    found: dict[
        tuple[bool, tuple[int, ...], bytes, tuple[int, ...]],
        tuple[_Pairing, NDArray[np.float64], NDArray[np.int64]],
    ] = {}
    pairings = _pair(
        places,
        directions,
        lattice,
        np.array(ways.points),
        out @ np.array(ways.turns),
        weight,
        check,
    )
    for i, pairing in pairings:
        is_mirrored, whole = ways.is_mirrored[i], ways.wholes[i]
        key = (
            is_mirrored,
            tuple(pairing.points),
            pairing.steps.tobytes(),
            tuple(whole.ravel().tolist()),
        )
        if key not in found or pairing.misfit < found[key][0].misfit - _SAME:
            found[key] = pairing, ways.turns[i], whole
    poses = []
    for (is_mirrored, *_), (pairing, onto_place, whole) in found.items():
        check()
        placed, turn = as_rotation(block, onto_place, whole)
        poses.append(
            Pose(
                placed,
                pairing.points,
                pairing.steps,
                turn,
                pairing.center,
                is_mirrored,
                pairing.misfit,
            )
        )
    return ranked(
        poses,
        (lambda pose: pose.misfit, _SAME),
        (lambda pose: pose.is_mirrored, 0),
    )


def _turns(block: PeriodicBlock) -> Iterator[NDArray[np.float64]]:
    """Yield the rotations and reflections of a block that keep its lattice."""
    if block.periodicity == 2:
        yield from sheet_symmetries(block.lattice)
        return
    upright = onto_lattice(block.lattice, np.array([[0.0, 0.0, 1.0]]))
    for matrix in _rod_symmetries():
        yield upright @ matrix @ upright.T


class _Ways(NamedTuple):
    """The ways to turn a block onto the lattice of its place.

    Attributes
    ----------
    is_mirrored : list of bool
    turns : list of numpy.ndarray of shape (3, 3)
    wholes : list of numpy.ndarray of int, shape (d, d)
        Which lattice vectors of the place those of the block are turned onto.
    points : list of numpy.ndarray of shape (n, 3)
        The connection points about their middle.
    """

    is_mirrored: list[bool]
    turns: list[NDArray[np.float64]]
    wholes: list[NDArray[np.int64]]
    points: list[NDArray[np.float64]]


class _Pairing(NamedTuple):
    """The connection points of a block that belong to the points of a place.

    Attributes
    ----------
    misfit : float
    points : list of int
        The connection point for every place.
    steps : numpy.ndarray of int, shape (n, d)
        How many periods away from its place it is.
    center : numpy.ndarray of shape (3,)
        The center of the block.
    """

    misfit: float
    points: list[int]
    steps: NDArray[np.int64]
    center: NDArray[np.float64]


def _pair(
    places: NDArray[np.float64],
    directions: NDArray[np.float64],
    lattice: NDArray[np.float64],
    points: NDArray[np.float64],
    out: NDArray[np.float64],
    weight: float,
    check: Callable[[], None],
) -> Iterator[tuple[int, _Pairing]]:
    """Pair connection points with places for every way to turn a block.

    The first connection point is shifted to one place after the other. The shift that is
    best for the pairs may suit others better, so this is repeated.

    Parameters
    ----------
    places, directions, lattice, weight, check
        See :func:`find_poses`.
    points, out : numpy.ndarray of shape (k, n, 3)
        The connection points of the block after each of ``k`` turns, and the directions
        of their bonds.

    Yields
    ------
    int
        Which of the turns it is.
    _Pairing
    """
    inverse = np.linalg.pinv(lattice)
    to_line = inverse @ lattice
    middle = places.mean(axis=0)
    n = len(places)
    preference = order_cost(n, 1e-9)
    turned = np.sum(
        (out[:, np.newaxis] - directions[:, np.newaxis]) ** 2, axis=-1
    )
    for first in range(0, len(points), _AT_ONCE):
        chunk = np.arange(first, min(first + _AT_ONCE, len(points)))
        which = np.repeat(chunk, n)
        shifts = (places - points[chunk, :1]) @ to_line
        shifts = shifts.reshape(-1, 3) + middle - middle @ to_line
        found: list[_Pairing | None] = [None] * len(which)
        rest = np.arange(len(which))
        for _ in range(_PAIRINGS):
            check()
            here = points[which[rest]] + shifts[rest, np.newaxis]
            gaps = here[:, np.newaxis] - places[:, np.newaxis]
            steps = nearest(gaps @ inverse)
            gaps -= steps @ lattice
            along = gaps @ to_line
            costs = (
                weight * np.sum(along**2, axis=-1)
                + ACROSS * np.sum((gaps - along) ** 2, axis=-1)
                + turned[which[rest]]
            )
            columns = np.array(
                [
                    linear_sum_assignment(each)[1]
                    for each in costs.round(9) + preference
                ]
            )
            chosen = np.arange(len(rest))[:, np.newaxis], np.arange(n), columns
            better = along[chosen].mean(axis=1)
            misfits = costs[chosen].sum(axis=1) - weight * n * np.sum(
                better**2, axis=1
            )
            shifts[rest] -= better
            moved = []
            for k, misfit, own, away in zip(
                rest.tolist(),
                misfits.tolist(),
                columns.tolist(),
                steps[chosen],
                strict=True,
            ):
                before = found[k]
                found[k] = _Pairing(misfit, own, away, shifts[k].copy())
                if (
                    before is None
                    or before.points != own
                    or not np.array_equal(before.steps, away)
                ):
                    moved.append(k)
            if not moved:
                break
            rest = np.array(moved)
        for k, pairing in zip(which.tolist(), found, strict=True):
            assert pairing is not None
            yield k, pairing


def as_rotation(
    block: PeriodicBlock, turn: NDArray[np.float64], whole: NDArray[np.int64]
) -> tuple[PeriodicBlock, NDArray[np.float64]]:
    """Return a block that only has to be rotated to lie as a matrix says.

    Parameters
    ----------
    block : PeriodicBlock
    turn : numpy.ndarray of shape (3, 3)
        A rotation or reflection, for row vectors.
    whole : numpy.ndarray of int, shape (d, d)
        The lattice vectors of the place onto which those of the block are turned.

    Returns
    -------
    block : PeriodicBlock
        The block or its mirror image. Its lattice vectors run along those of the
        place in the same order.
    turn : numpy.ndarray of shape (3, 3)
        Its rotation.
    """
    if np.linalg.det(turn) < 0:
        mirror = np.diag([1.0, 1.0, -1.0])
        block = block.transformed(mirror)
        turn = mirror @ turn
    basis = np.rint(np.linalg.inv(whole)).astype(int)
    return with_lattice(block, basis), turn


def with_lattice(
    block: PeriodicBlock, basis: NDArray[np.int64]
) -> PeriodicBlock:
    """Return a block that names its lattice vectors otherwise.

    Parameters
    ----------
    block : PeriodicBlock
    basis : numpy.ndarray of int, shape (d, d)
        The new lattice vectors in terms of the old ones.

    Returns
    -------
    PeriodicBlock
        The same atoms at the same places.
    """
    if (basis == np.eye(len(basis), dtype=int)).all():
        return block
    block = block.copy()
    cell = block.atoms.cell.array.copy()
    cell[block.atoms.pbc] = basis @ block.lattice
    block.atoms.set_cell(cell)
    return block
