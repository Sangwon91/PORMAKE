"""Lay linkers onto connection points, for many places at once.

A search tries a linker between every pair of connection points of two blocks. That
is the same small calculation thousands of times, and nearly all of its time would go
into the calls of numpy. So everything here works on stacks: the first axis of every
array counts the places, and one place is a stack of one.

The *bend*, the *gap* and the *twist* of a joint are explained in
:mod:`~pormake.rods_sheets.periodic_joints`.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

# Angstrom. Bending a bond by 0.1 rad costs roughly as much energy as
# stretching it by 0.05 angstrom.
BEND_LENGTH = 0.5

# Unit vectors with a smaller cross product are parallel. The ends of a bent but
# symmetric linker lie exactly along the difference of its bonds.
PARALLEL = 1e-3

# Square angstrom. Decides between arrangements that fit equally well, but
# weighs no more than a gap of 0.1 angstrom.
TWIST_WEIGHT = 0.01

# Square angstrom. A linker may turn about its axis if the misfit changes by
# less than this in a full turn.
FREE_TURN = 1e-4

# How strongly a linker keeps the orientation it was found in where the
# connection points leave it free, relative to their pull (square angstrom).
# Much more than rounding errors and much less than any real difference.
MEMORY_WEIGHT = 1e-6

# Two linkers fit equally well if their misfits differ by less than this (square
# angstrom). It is far above rounding errors.
SAME_MISFIT = 1e-6


class Ends(NamedTuple):
    """Connection points in every place, those at the first block first.

    Attributes
    ----------
    points, directions, normals : numpy.ndarray of shape (m, k, 3)
        As in :class:`~pormake.rods_sheets.sites.Sites`, for ``k`` points in each of
        ``m`` places.
    """

    points: NDArray[np.float64]
    directions: NDArray[np.float64]
    normals: NDArray[np.float64]

    def moved(
        self, matrices: NDArray[np.float64], shifts: NDArray[np.float64]
    ) -> "Ends":
        """Return them after a rotation and then a shift in every place."""
        return Ends(
            self.points @ matrices + shifts[:, np.newaxis],
            self.directions @ matrices,
            self.normals @ matrices,
        )


def superpose(
    points: NDArray[np.float64],
    directions: NDArray[np.float64],
    target_points: NDArray[np.float64],
    target_directions: NDArray[np.float64],
    references: NDArray[np.float64],
    ends: int | None = None,
) -> NDArray[np.float64]:
    """Return the rotations that lay connection points onto others.

    Parameters
    ----------
    points, directions : numpy.ndarray of shape (m, k, 3)
        Connection points of ``m`` linkers.
    target_points, target_directions : numpy.ndarray of shape (m, k, 3)
        Connection points of the blocks they belong to. The directions of a
        joint are opposite to each other when it is perfect.
    references : numpy.ndarray of shape (m, 3, 3)
        Rotations that decide where points in one line leave a turn free.
        Rounding errors would do it otherwise.
    ends : int, optional
        Number of points at the first end. If given, the two ends are fitted
        without regard to the distance between them.

    Returns
    -------
    numpy.ndarray of shape (m, 3, 3)
        Rotations, applied to row vectors from the right.
    """
    parts = [slice(None)]
    if ends is not None:
        parts = [slice(None, ends), slice(ends, None)]
    # Linear part of the least squares problem (Kabsch algorithm).
    covariance = -(BEND_LENGTH**2) * (
        np.swapaxes(directions, 1, 2) @ target_directions
    )
    covariance += MEMORY_WEIGHT * references
    for part in parts:
        own = points[:, part] - points[:, part].mean(axis=1, keepdims=True)
        covariance += np.swapaxes(own, 1, 2) @ (
            target_points[:, part]
            - target_points[:, part].mean(axis=1, keepdims=True)
        )
    u, _, vt = np.linalg.svd(covariance)
    signs = np.ones((len(points), 3))
    signs[:, 2] = np.sign(np.linalg.det(u @ vt))
    return (u * signs[:, np.newaxis]) @ vt


def lay(
    own: Ends,
    targets: Ends,
    references: NDArray[np.float64],
    is_straight: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return how to lay a linker onto connection points.

    Parameters
    ----------
    own, targets : Ends
        The points of the linker, and those they belong to.
    references : numpy.ndarray of shape (m, 3, 3)
        How the linker lies approximately.
    is_straight : bool
        Whether it can turn about the line between its two ends. It then gets its best
        twist. Of the two that make planes coplanar it keeps the one that is closer to
        the reference.

    Returns
    -------
    matrices : numpy.ndarray of shape (m, 3, 3)
        Rotations, applied to row vectors from the right.
    shifts : numpy.ndarray of shape (m, 3)
        Translations applied afterwards.
    """
    matrices = superpose(
        own.points,
        own.directions,
        targets.points,
        targets.directions,
        references,
    )
    if is_straight:
        axes = _units(own.points[:, 1] - own.points[:, 0])
        frames = axis_frames(axes)
        new_frames = axis_frames(_turned(axes, matrices))
        angles, exist = best_angles(*_pulls(own, targets, frames, new_frames))
        options = (
            np.swapaxes(frames, 1, 2)[:, np.newaxis]
            @ turns(angles)
            @ new_frames[:, np.newaxis]
        )
        closeness = np.sum(options * references[:, np.newaxis], axis=(2, 3))
        second = exist[:, 1] & (closeness[:, 1] > closeness[:, 0] + SAME_MISFIT)
        best = options[np.arange(len(options)), second.astype(int)]
        matrices = np.where(exist[:, :1, np.newaxis], best, matrices)
    middles = own.points.mean(axis=1)
    return matrices, targets.points.mean(axis=1) - _turned(middles, matrices)


def lay_apart(
    own: Ends,
    targets: Ends,
    along: NDArray[np.float64],
    has_offset: bool,
    crosswise: bool = False,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Return how to lay a linker between blocks that may move apart.

    Only the directions of the bonds count then. If those at both ends lie
    in one line, all turns about it fit equally well, or two of them if
    there are planes to make coplanar. They lead to different
    displacements of the blocks, and which one is best shows only when the
    net is closed.

    Parameters
    ----------
    own, targets : Ends
        The points of the linker, which has the same directions in every place, and
        those they belong to.
    along : numpy.ndarray of shape (3,)
        Direction in which the blocks repeat. A linker that may turn freely
        is laid along it.
    has_offset : bool
        Whether its two ends are not in line with its bonds.
    crosswise : bool, optional
        Whether to turn a linker with an offset by a right angle from
        there, unless that bends its bonds.

    Returns
    -------
    places : numpy.ndarray of int, shape (n,)
        The place each of the rotations belongs to, in ascending order.
    matrices : numpy.ndarray of shape (n, 3, 3)
        Rotations, applied to row vectors from the right.
    """
    m, size = len(own.points), own.points.shape[1] // 2
    matrices = superpose(
        own.points,
        own.directions,
        targets.points,
        targets.directions,
        np.broadcast_to(np.eye(3), (m, 3, 3)),
        ends=size,
    )
    axes = own.directions[:, size] - own.directions[:, 0]
    if size > 1 or np.linalg.norm(axes[0]) < 1e-3:
        return np.arange(m), matrices
    axes = _units(axes)
    frames = axis_frames(
        axes, own.points[:, 1] - own.points[:, 0] if has_offset else None
    )
    new_frames = axis_frames(
        _turned(axes, matrices), np.broadcast_to(along, (m, 3))
    )
    bends, pulls = _pulls(own, targets, frames, new_frames)
    angles, exist = best_angles(bends, pulls)
    is_free = ~exist[:, 0]
    angles[is_free] = [0.0, np.pi]
    exist[is_free] = [True, has_offset]
    if crosswise and has_offset:
        angles[np.abs(bends) < 2 * TWIST_WEIGHT] += np.pi / 2
    places, _ = np.nonzero(exist)
    return places, (
        np.swapaxes(frames, 1, 2)[places]
        @ turns(angles[exist])
        @ new_frames[places]
    )


def turn_about_axis(
    axes: NDArray[np.float64], angle: float
) -> NDArray[np.float64]:
    """Return the matrices that turn row vectors about some axes.

    Parameters
    ----------
    axes : numpy.ndarray of shape (m, 3)
        Unit vectors.
    angle : float
        In radians.

    Returns
    -------
    numpy.ndarray of shape (m, 3, 3)
    """
    frames = axis_frames(axes)
    return np.swapaxes(frames, 1, 2) @ turns(np.array(angle)) @ frames


def misfits(own: Ends, targets: Ends) -> NDArray[np.float64]:
    """Return the squared gaps and bends of placed linkers (angstrom)."""
    gaps = np.sum((own.points - targets.points) ** 2, axis=(1, 2))
    bends = np.sum((own.directions + targets.directions) ** 2, axis=(1, 2))
    return gaps + BEND_LENGTH**2 * bends


def twist_mismatches(
    own: Ends, targets: Ends, faces_through: bool
) -> NDArray[np.float64]:
    """Return ``1 - cos(2 * angle)`` between the planes at each joint.

    Parameters
    ----------
    own, targets : Ends
        The points of a placed linker, and those they belong to.
    faces_through : bool
        Whether the planes of the two blocks face each other directly, as they do
        without a linker, or with a straight one that has no planes itself.

    Returns
    -------
    numpy.ndarray of shape (m, joints)
        A joint without a plane counts 0.
    """
    planes, facing = targets.normals, own.normals
    if faces_through:
        planes, facing = planes[:, :1], planes[:, 1:]
    m, n = planes.shape[:2]
    frames = axis_frames(own.directions[:, :n].reshape(-1, 3))
    one = _twists(planes.reshape(-1, 1, 3), frames)
    two = _twists(facing.reshape(-1, 1, 3), frames)
    mismatches = np.abs(one * two) - np.real(np.conj(one) * two)
    return mismatches.reshape(m, n)


def turns(angles: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the matrices that turn row vectors about x by some angles.

    Parameters
    ----------
    angles : numpy.ndarray of shape (...)
        In radians.

    Returns
    -------
    numpy.ndarray of shape (..., 3, 3)
    """
    matrices = np.zeros((*angles.shape, 3, 3))
    matrices[..., 0, 0] = 1.0
    matrices[..., 1, 1] = matrices[..., 2, 2] = np.cos(angles)
    matrices[..., 1, 2] = np.sin(angles)
    matrices[..., 2, 1] = -matrices[..., 1, 2]
    return matrices


def axis_frames(
    axes: NDArray[np.float64], ups: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Return right-handed frames, as rows, whose first vectors are given axes.

    Parameters
    ----------
    axes : numpy.ndarray of shape (m, 3)
        Unit vectors.
    ups : numpy.ndarray of shape (m, 3), optional
        The second vector of a frame is at right angles to these, unless they are
        parallel to the axis.

    Returns
    -------
    numpy.ndarray of shape (m, 3, 3)
    """
    # Rounding: nearly parallel axes must not flip between references.
    size = np.abs(axes)
    smallest = np.argmax(size <= size.min(axis=1, keepdims=True) + 1e-3, axis=1)
    others = np.eye(3)[smallest]
    if ups is not None:
        sizes = np.linalg.norm(_cross(axes, ups), axis=1)
        crosses = sizes >= PARALLEL * np.linalg.norm(ups, axis=1)
        crosses &= sizes > 0
        others = np.where(crosses[:, np.newaxis], ups, others)
    sides = _units(_cross(axes, others))
    return np.stack([axes, sides, _cross(axes, sides)], axis=1)


def best_angles(
    bends: NDArray[np.complex128], pulls: NDArray[np.complex128]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return the angles at which linkers lie best.

    These are the one or two minima of the misfit
    ``Re(bend * exp(-1j * angle) - pull * exp(-2j * angle))``.

    Parameters
    ----------
    bends, pulls : numpy.ndarray of complex, shape (m,)
        What turns every linker, see :func:`_pulls`.

    Returns
    -------
    angles : numpy.ndarray of shape (m, 2)
        From 0 to 360 degrees, in radians, the better one first.
    exist : numpy.ndarray of bool, shape (m, 2)
        Which of them there are. There is none if the angle hardly matters.
    """
    # A tiny leading coefficient would spoil all roots.
    pulls = np.where(np.abs(pulls) < 1e-8, 0.0, pulls)
    angles, exist = np.zeros((len(bends), 2)), np.zeros((len(bends), 2), bool)
    matters = 2 * (np.abs(bends) + np.abs(pulls)) >= FREE_TURN
    single = matters & (pulls == 0)
    angles[single, 0] = np.angle(-bends[single])
    exist[single, 0] = True
    double = np.flatnonzero(matters & (pulls != 0))
    if len(double):
        angles[double], exist[double] = _two_minima(
            bends[double], pulls[double]
        )
    # Rounding must not decide between 0 and 360 degrees.
    return angles.round(9) % (2 * np.pi), exist


def _two_minima(
    bends: NDArray[np.complex128], pulls: NDArray[np.complex128]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Return the minima where neither the bends nor the pulls are all.

    The parameters and the result are those of :func:`best_angles`.
    """
    # The derivative vanishes at the roots of a polynomial in exp(1j * angle). They
    # are the eigenvalues of its companion matrix.
    companions = np.zeros((len(bends), 4, 4), dtype=complex)
    companions[:, [1, 2, 3], [0, 1, 2]] = 1.0
    leading = 2 * np.conj(pulls)
    companions[:, 0, 0] = np.conj(bends) / leading
    companions[:, 0, 2] = -bends / leading
    companions[:, 0, 3] = 2 * pulls / leading
    roots = np.linalg.eigvals(companions)
    angles = np.angle(roots).round(9) % (2 * np.pi)
    first = np.real(bends[:, np.newaxis] * np.exp(-1j * angles))
    second = np.real(pulls[:, np.newaxis] * np.exp(-2j * angles))
    is_minimum = (np.abs(np.abs(roots) - 1.0) < 1e-6) & (4 * second > first)
    # Those that are equal by the misfit stay in the order of the angles.
    order = np.argsort(np.where(is_minimum, angles, np.inf), axis=1)[:, :2]
    angles = np.take_along_axis(angles, order, axis=1)
    misfit = np.take_along_axis(first - second, order, axis=1)
    exist = np.take_along_axis(is_minimum, order, axis=1)
    swap = exist[:, 1] & (misfit[:, 1] < misfit[:, 0] - SAME_MISFIT)
    angles[swap] = angles[swap, ::-1]
    return angles, exist


def _pulls(
    own: Ends,
    targets: Ends,
    frames: NDArray[np.float64],
    new_frames: NDArray[np.float64],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Return what turns linkers about their axes.

    Parameters
    ----------
    own, targets : Ends
        Two connection points in every place.
    frames, new_frames : numpy.ndarray of shape (m, 3, 3)
        The axis and two directions across it, before and after laying the
        linker onto the targets.

    Returns
    -------
    bends, pulls : numpy.ndarray of complex, shape (m,)
        After a turn by an angle, the misfit is a constant plus
        ``Re(bend * exp(-1j * angle) - pull * exp(-2j * angle))``. The first
        term comes from the bonds, the second one from the planes at the ends.
    """
    planes = np.conj(_twists(own.normals, frames)) * _twists(
        targets.normals, new_frames
    )
    pulls: NDArray[np.complex128] = np.sum(planes, axis=1)
    # Planes at right angles to each other pull in opposite directions. The
    # linker then follows the first end.
    pulls = np.where(np.abs(pulls) < 1e-6, planes[:, 0], pulls)
    # Bonds that are not quite in line with the axis move with the turn.
    bends = np.sum(
        np.conj(_across(own.directions, frames))
        * _across(targets.directions, new_frames),
        axis=1,
    )
    return 2 * BEND_LENGTH**2 * bends, TWIST_WEIGHT * pulls


def _twists(
    normals: NDArray[np.float64], frames: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """Return planes, given by their normals, as twists about an axis.

    A plane that contains the axis is described by the angle ``t`` of its
    normal about the axis. As a plane has no front or back, ``t`` and ``t`` +
    180 degrees are the same, which the number ``exp(2j * t)`` captures.

    Parameters
    ----------
    normals : numpy.ndarray of shape (m, k, 3)
        Unit normals, or zero for no plane.
    frames : numpy.ndarray of shape (m, 3, 3)
        The axis and two directions across it, as rows.

    Returns
    -------
    numpy.ndarray of complex, shape (m, k)
        The absolute value decreases from 1 to 0 as a plane tilts away from
        the axis and its twist loses its meaning.
    """
    return _across(normals, frames) ** 2


def _across(
    vectors: NDArray[np.float64], frames: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """Return the parts of vectors across an axis as complex numbers."""
    parts = vectors @ np.swapaxes(frames, 1, 2)
    across: NDArray[np.complex128] = parts[..., 1] + 1j * parts[..., 2]
    return across


def _turned(
    vectors: NDArray[np.float64], matrices: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return one vector in every place after the rotation there."""
    turned: NDArray[np.float64] = (vectors[:, np.newaxis] @ matrices)[:, 0]
    return turned


def _units(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return vectors divided by their lengths."""
    units: NDArray[np.float64] = vectors / np.linalg.norm(
        vectors, axis=-1, keepdims=True
    )
    return units


def _cross(
    one: NDArray[np.float64], other: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the cross products of vectors, faster than numpy for a few."""
    x, y, z = one.T
    a, b, c = other.T
    return np.stack([y * c - z * b, z * a - x * c, x * b - y * a], axis=-1)
