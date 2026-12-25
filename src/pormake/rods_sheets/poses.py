"""Find how a rod or sheet lies where the directions of its neighbors are known.

A place for a rod is one period of a strand: points along a line, each with a
direction in which a neighbor is. The rod can be turned over, mirrored, turned about
its axis and shifted along it. For each of these ways, its connection points are
paired with the points of the place, and the best pairing is taken. The same goes for
sheets, whose lattice leaves only a few turns.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..blocks.periodic_block import (
    PeriodicBlock,
    nearest,
    rotation,
    sheet_symmetries,
)
from .block_net import PeriodicBuildError, onto_lattice, outward

# Rotations about the axis of a rod that are tried, in degrees.
_ROTATION_STEP = 5

# Weights of the squared distances, along the block and across it, against that of
# directions, which are unit vectors (per square angstrom). How far the connection
# points are from the axis says little, because blocks differ in size.
_ALONG = 1.0
_ACROSS = 0.05

# Ways whose misfits differ by less than this fit equally well.
_SAME = 1e-3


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
    points: list
    steps: np.ndarray
    turn: np.ndarray
    center: np.ndarray
    is_mirrored: bool
    misfit: float


def find_poses(block, places, directions, lattice, mirror=None):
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
            f"per period, and its place has {len(places)}"
        )
    if mirror is None:
        mirror = not len(block.stereocenters)
    lattice = np.asarray(lattice, dtype=float)
    onto = onto_lattice(block.lattice, lattice)
    inverse = np.linalg.pinv(lattice)
    own = block.connection_points - block.connection_points.mean(axis=0)
    out = outward(block)
    found = {}
    for matrix in _turns(block):
        is_mirrored = np.linalg.det(matrix) < 0
        if is_mirrored and not mirror:
            continue
        turn = matrix @ onto
        # Which of its own lattice vectors each one is turned onto.
        whole = block.lattice @ matrix @ np.linalg.pinv(block.lattice)
        whole = np.rint(whole).astype(int)
        # Fractions of the own period become fractions of that of the place.
        along = own @ np.linalg.pinv(block.lattice) @ whole
        points = own @ turn
        across = points - points @ inverse @ lattice
        points = along @ lattice + across
        for k in range(len(places)):
            pose = _paired(places, directions, lattice, points, out @ turn, k)
            key = (
                is_mirrored,
                tuple(pose[1]),
                pose[2].tobytes(),
                tuple(whole.ravel().tolist()),
            )
            if key not in found or pose[0] < found[key][0] - _SAME:
                found[key] = *pose, matrix, turn, whole
    poses = []
    for misfit, order, steps, center, matrix, turn, whole in found.values():
        is_mirrored = bool(np.linalg.det(matrix) < 0)
        poses.append(
            _oriented(
                block, order, steps, center, turn, whole, is_mirrored, misfit
            )
        )
    order = sorted(
        range(len(poses)),
        key=lambda k: (
            round(poses[k].misfit / _SAME),
            poses[k].is_mirrored,
            k,
        ),
    )
    return [poses[k] for k in order]


def _turns(block):
    """Yield the rotations and reflections of a block that keep its lattice."""
    if block.periodicity == 2:
        yield from sheet_symmetries(block.lattice)
        return
    axis_up = onto_lattice(block.lattice, np.array([[0.0, 0.0, 1.0]]))
    for signs in [(1, 1, 1), (1, -1, -1), (1, -1, 1), (1, 1, -1)]:
        for angle in range(0, 360, _ROTATION_STEP):
            turn = np.diag(signs) @ rotation(np.radians(angle))
            yield axis_up @ turn @ axis_up.T


def _paired(places, directions, lattice, points, out, k):
    """Pair connection points with places after a shift of the first one.

    Returns
    -------
    tuple of (float, list, numpy.ndarray, numpy.ndarray)
        The misfit, the connection point and its steps for every place, and the
        center of the block.
    """
    inverse = np.linalg.pinv(lattice)
    to_line = inverse @ lattice
    middle = places.mean(axis=0)
    shift = (places[k] - points[0]) @ to_line + middle - middle @ to_line
    gaps = (points + shift)[np.newaxis] - places[:, np.newaxis]
    steps = nearest(gaps @ inverse)
    gaps -= steps @ lattice
    along = gaps @ to_line
    costs = (
        _ALONG * np.sum(along**2, axis=-1)
        + _ACROSS * np.sum((gaps - along) ** 2, axis=-1)
        + np.sum((out[np.newaxis] - directions[:, np.newaxis]) ** 2, axis=-1)
    )
    rows, columns = linear_sum_assignment(costs.round(9))
    chosen = along[rows, columns].mean(axis=0)
    misfit = costs[rows, columns].sum() - _ALONG * len(rows) * (chosen @ chosen)
    return (
        float(misfit),
        columns.tolist(),
        steps[rows, columns],
        shift - chosen,
    )


def _oriented(block, order, steps, center, turn, whole, is_mirrored, misfit):
    """Return a pose whose block has the lattice of the place in its order."""
    if is_mirrored:
        mirror = np.diag([1.0, 1.0, -1.0])
        block = block.transformed(mirror)
        turn = mirror @ turn
    block = with_lattice(block, np.rint(np.linalg.inv(whole)).astype(int))
    return Pose(block, order, steps, turn, center, is_mirrored, misfit)


def with_lattice(block, basis):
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
