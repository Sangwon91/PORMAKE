"""Fit linkers between connection points of rods and sheets.

Everything here works on :class:`Sites`, the connection points of a block
reduced to three arrays, and answers local questions: how does a linker lie
best between given connection points, how well does it fit there, and in which
ways can the connection points of two blocks be paired up through linkers?

Two blocks are bonded through a pair of connection points. In a perfect joint
the bonds they belong to point in opposite directions, and the two points
coincide, or are as far apart as :mod:`~pormake.rods_sheets.joint_lengths` says
for their elements. The *gap* is the distance missing to that, the *bend* the
angle missing to opposite directions. Both count in one sum of squares, in
which a bend of one radian weighs as much as a gap of ``BEND_LENGTH``.

What is left open by gap and bend, the rotation of a straight linker about
its axis, is decided by its *twist*: planar groups that meet at a joint, such
as a carboxylate and an aromatic ring, prefer to be coplanar.
"""

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from ..assembly.twist import MAX_CHAIN_BEND, unit
from ..blocks.periodic_block import nearest
from .joint_lengths import Arm, extension, total_strangeness
from .sites import Sites

# Angstrom. Bending a bond by 0.1 rad costs roughly as much energy as
# stretching it by 0.05 angstrom.
BEND_LENGTH = 0.5

# Unit vectors with a smaller cross product are parallel. The ends of a bent but
# symmetric linker lie exactly along the difference of its bonds.
PARALLEL = 1e-3

# The two ends of a linker are equal if a turn lays one on the other this well (angstrom,
# or parts of a unit vector).
EQUAL_ENDS = 1e-3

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

# A linker with several points at one end only fits connection points whose
# mutual distances differ by less than this (angstrom).
PORT_TOLERANCE = 0.3

# Stands for a linker where two blocks are bonded directly: both of its ends
# are the middle of that bond.
NO_LINKER = Sites(
    points=np.zeros((2, 3)),
    directions=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]),
    normals=np.zeros((2, 3)),
    anchors=np.zeros(2, dtype=int),
    lengths=np.zeros(2),
    arms=(Arm(0, 0.0, False),) * 2,
)


@dataclass(frozen=True)
class Linker:
    """A linker, or none, as seen by the fit.

    Attributes
    ----------
    sites : Sites
        Connection points, an even number. ``NO_LINKER`` for none.
    """

    sites: Sites

    @property
    def size(self) -> int:
        """int: Number of connection points at each of the two ends."""
        return len(self.sites.points) // 2

    @cached_property
    def is_straight(self) -> bool:
        """bool: Whether it can turn about its axis without moving its ends.

        The bonds at both ends have to lie on the line between them. That they
        are antiparallel is not enough: the two bonds of 2,6-naphthalene are
        parallel, but next to each other.
        """
        if self.sites is NO_LINKER:
            return True
        if self.size != 1:
            return False
        axis = self.sites.points[1] - self.sites.points[0]
        along = self.sites.directions @ unit(axis)
        limit = np.cos(np.radians(MAX_CHAIN_BEND))
        return bool(along[0] < -limit and along[1] > limit)

    @cached_property
    def has_planes(self) -> bool:
        """bool: Whether it has a planar group at both ends."""
        return bool(np.abs(self.sites.normals).max(axis=1).all())

    @cached_property
    def known_ways(
        self,
    ) -> dict[tuple[tuple[int, ...], bytes], list[list[int]]]:
        """dict: Results of the search for places of its ends."""
        return {}

    @cached_property
    def splits(self) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        """list of tuple: All ways to divide the points into two ends.

        If a linker is the same after its two ends were exchanged, there is one.
        """
        if self.sites is NO_LINKER or self.has_equal_ends:
            return [((0,), (1,))]
        everything = range(2 * self.size)
        return [
            (first, tuple(k for k in everything if k not in first))
            for first in itertools.combinations(everything, self.size)
        ]

    @cached_property
    def has_equal_ends(self) -> bool:
        """bool: Whether a turn exchanges its two connection points."""
        if self.size != 1:
            return False
        own, other = self.sites, self.sites.ordered((1, 0))
        # The directions of a joint are opposite to each other, and here they are equal.
        [matrix] = superpose(
            own.points[np.newaxis],
            own.directions[np.newaxis],
            other.points[np.newaxis],
            -other.directions[np.newaxis],
            np.eye(3)[np.newaxis],
        )
        shift = other.points.mean(axis=0) - own.points.mean(axis=0) @ matrix
        turned = own.moved(matrix, shift)
        # A plane has no front or back.
        signs = np.sign(np.sum(turned.normals * other.normals, axis=1))
        return (
            np.allclose(own.lengths, other.lengths, atol=EQUAL_ENDS)
            and [arm.number for arm in own.arms]
            == [arm.number for arm in other.arms]
            and np.allclose(turned.points, other.points, atol=EQUAL_ENDS)
            and np.allclose(
                turned.directions, other.directions, atol=EQUAL_ENDS
            )
            and np.allclose(
                turned.normals * signs[:, np.newaxis],
                other.normals,
                atol=EQUAL_ENDS,
            )
        )

    @cached_property
    def has_offset(self) -> bool:
        """bool: Whether its two ends are not in line with its bonds.

        If such a linker turns about its bonds, one block moves around the
        other.
        """
        return self.size == 1 and not self.is_straight

    def reaching(self, order: Sequence[int], targets: Sites) -> Sites:
        """Return the connection points moved to where a joint needs them.

        Parameters
        ----------
        order : sequence of int
            Which connection point of the linker belongs to each target.
        targets : Sites
            Connection points of the blocks to join.

        Returns
        -------
        Sites
            In this order. The joints are perfect if these points coincide with
            the targets.
        """
        own = self.sites.ordered(order)
        steps = [extension(*pair) for pair in self._pairs(own, targets)]
        if self.sites is NO_LINKER:
            # Its two ends share the bond.
            steps = [steps[0] / 2] * 2
        if not any(steps):
            return own
        moves = np.array(steps)[:, np.newaxis] * own.directions
        return replace(own, points=own.points + moves)

    def strangeness(self, order: Sequence[int], targets: Sites) -> float:
        """Return how little its ends were made for some connection points.

        See :func:`~pormake.rods_sheets.joint_lengths.strangeness`.
        """
        return total_strangeness(
            self._pairs(self.sites.ordered(order), targets)
        )

    def _pairs(self, own: Sites, targets: Sites) -> list[tuple[Arm, Arm]]:
        """Return the two sides of every bond that it makes."""
        if self.sites is NO_LINKER:
            return [(targets.arms[0], targets.arms[1])]
        return list(zip(own.arms, targets.arms, strict=True))

    def orientations(
        self,
        order: Sequence[int],
        targets: Sites,
        along: NDArray[np.float64],
        crosswise: bool = False,
    ) -> list[NDArray[np.float64]]:
        """Return how to lay the linker between blocks that may move apart.

        Only the directions of the bonds count then. If those at both ends lie
        in one line, all turns about it fit equally well, or two of them if
        there are planes to make coplanar. They lead to different
        displacements of the blocks, and which one is best shows only when the
        net is closed.

        Parameters
        ----------
        order : sequence of int
            Which connection point of the linker belongs to each target.
        targets : Sites
            Connection points of the blocks to join.
        along : numpy.ndarray of shape (3,)
            Direction in which the blocks repeat. A linker that may turn freely
            is laid along it.
        crosswise : bool, optional
            Whether to turn a linker with an offset by a right angle from
            there, unless that bends its bonds.

        Returns
        -------
        list of numpy.ndarray of shape (3, 3)
            Rotations, applied to row vectors from the right.
        """
        own = self.reaching(order, targets)
        matrix = superpose(
            own.points[np.newaxis],
            own.directions[np.newaxis],
            targets.points[np.newaxis],
            targets.directions[np.newaxis],
            np.eye(3)[np.newaxis],
            ends=self.size,
        )[0]
        axis = own.directions[self.size] - own.directions[0]
        if self.size > 1 or np.linalg.norm(axis) < 1e-3:
            return [matrix]
        axis = unit(axis)
        frame = _axis_frame(
            axis, own.points[1] - own.points[0] if self.has_offset else None
        )
        new_frame = _axis_frame(axis @ matrix, along)
        bend, pull = _pulls(own, targets, frame, new_frame)
        angles = _best_angles(bend, pull) or [0.0, np.pi][: 1 + self.has_offset]
        if crosswise and self.has_offset and abs(bend) < 2 * TWIST_WEIGHT:
            angles = [angle + np.pi / 2 for angle in angles]
        return [frame.T @ _turn(angle) @ new_frame for angle in angles]

    def placed(
        self, link: "Link", targets: Sites
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return how to lay the linker onto connection points.

        Parameters
        ----------
        link : Link
            Which connection points belong together, and how the linker lies
            approximately.
        targets : Sites
            Connection points of the blocks to join.

        Returns
        -------
        matrix : numpy.ndarray of shape (3, 3)
            Rotation, applied to row vectors from the right.
        shift : numpy.ndarray of shape (3,)
            Translation applied afterwards.
        """
        own = self.reaching(link.order, targets)
        matrix = superpose(
            own.points[np.newaxis],
            own.directions[np.newaxis],
            targets.points[np.newaxis],
            targets.directions[np.newaxis],
            link.matrix[np.newaxis],
        )[0]
        if self.is_straight and self.sites is not NO_LINKER:
            matrix = self._aligned(own, targets, matrix, link.matrix)
        shift = targets.points.mean(axis=0) - own.points.mean(axis=0) @ matrix
        return matrix, shift

    def _aligned(
        self,
        own: Sites,
        targets: Sites,
        matrix: NDArray[np.float64],
        reference: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the rotation of a straight linker with its best twist.

        Of the two twists that make planes coplanar, it keeps the one that is
        closer to a reference.
        """
        axis = unit(own.points[1] - own.points[0])
        frame, new_frame = _axis_frame(axis), _axis_frame(axis @ matrix)
        options = [
            frame.T @ _turn(angle) @ new_frame
            for angle in _best_angles(*_pulls(own, targets, frame, new_frame))
        ]
        return ranked(
            options or [matrix],
            (lambda option: -np.sum(option * reference), SAME_MISFIT),
        )[0]

    def turned(
        self,
        order: Sequence[int],
        targets: Sites,
        matrix: NDArray[np.float64],
        shift: NDArray[np.float64],
        angle: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return a placement turned about the line between two ends.

        This moves the ends of the bonds of a linker with two connection
        points, but not the points.

        Parameters
        ----------
        order, targets, matrix, shift
            As for and from :meth:`placed`.
        angle : float
            Angle in radians, seen from the first end.

        Returns
        -------
        matrix : numpy.ndarray of shape (3, 3)
        shift : numpy.ndarray of shape (3,)
        """
        points = self.reaching(order, targets).points
        frame = _axis_frame(unit(points[1] - points[0]) @ matrix)
        new_matrix = matrix @ frame.T @ _turn(angle) @ frame
        center = points.mean(axis=0)
        return new_matrix, shift + center @ (matrix - new_matrix)


def _turn(angle: float) -> NDArray[np.float64]:
    """Return the matrix that turns row vectors about x by an angle."""
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cos, sin], [0.0, -sin, cos]])


def _pulls(
    own: Sites,
    targets: Sites,
    frame: NDArray[np.float64],
    new_frame: NDArray[np.float64],
) -> tuple[complex, complex]:
    """Return what turns a linker about its axis.

    Parameters
    ----------
    own, targets : Sites
        Two connection points each.
    frame, new_frame : numpy.ndarray of shape (3, 3)
        The axis and two directions across it, before and after laying the
        linker onto the targets.

    Returns
    -------
    bend, pull : complex
        After a turn by an angle, the misfit is a constant plus
        ``Re(bend * exp(-1j * angle) - pull * exp(-2j * angle))``. The first
        term comes from the bonds, the second one from the planes at the ends.
    """
    planes = np.conj(twist(own.normals, frame)) * twist(
        targets.normals, new_frame
    )
    pull = np.sum(planes)
    # Planes at right angles to each other pull in opposite directions. The
    # linker then follows the first end.
    if abs(pull) < 1e-6:
        pull = planes[0]
    # Bonds that are not quite in line with the axis move with the turn.
    bend = np.sum(
        np.conj(_across(own.directions, frame))
        * _across(targets.directions, new_frame)
    )
    return 2 * BEND_LENGTH**2 * bend, TWIST_WEIGHT * pull


def _best_angles(bend: complex, pull: complex) -> list[float]:
    """Return the angles from 0 to 360 degrees at which a linker lies best.

    These are the one or two minima of the misfit that :func:`_pulls` gives, in
    radians, the better one first. The list is empty if the angle hardly
    matters.
    """
    if 2 * (abs(bend) + abs(pull)) < FREE_TURN:
        return []
    if abs(pull) < 1e-8:
        # A tiny leading coefficient would spoil all roots.
        pull = 0.0

    def misfit(angle: float) -> tuple[float, float]:
        """Return the misfit and its second derivative."""
        z = np.exp(-1j * angle)
        first, second = np.real(bend * z), np.real(pull * z**2)
        return first - second, 4 * second - first

    # The derivative vanishes at the roots of a polynomial in exp(1j * angle).
    roots = np.roots([-2 * np.conj(pull), np.conj(bend), 0.0, -bend, 2 * pull])
    on_circle = np.abs(np.abs(roots) - 1.0) < 1e-6
    # Rounding must not decide between 0 and 360 degrees.
    angles = np.angle(roots[on_circle]).round(9) % (2 * np.pi)
    minima = [angle for angle in angles.tolist() if misfit(angle)[1] > 0]
    return ranked(sorted(minima), (lambda angle: misfit(angle)[0], SAME_MISFIT))


def _axis_frame(
    axis: NDArray[np.float64], up: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Return a right-handed frame, as rows, whose first vector is an axis.

    The second one is at right angles to ``up``, if given and not parallel to
    the axis.
    """
    x, y, z = axis.tolist()
    side = None if up is None else _across_both((x, y, z), up.tolist())
    if side is None:
        # Rounding: nearly parallel axes must not flip between references.
        sizes = [round(abs(x), 3), round(abs(y), 3), round(abs(z), 3)]
        k = sizes.index(min(sizes))
        side = _across_both((x, y, z), [float(i == k) for i in range(3)])
        assert side is not None
    a, b, c = side
    return np.array(
        [
            [x, y, z],
            [a, b, c],
            [y * c - z * b, z * a - x * c, x * b - y * a],
        ]
    )


def _across_both(
    axis: tuple[float, float, float], other: Sequence[float]
) -> tuple[float, float, float] | None:
    """Return the unit vector at right angles to two vectors, None if parallel.

    The axis is a unit vector. This is called so often that arrays would take most of the
    time of a search.
    """
    x, y, z = axis
    a, b, c = other
    p, q, r = y * c - z * b, z * a - x * c, x * b - y * a
    norm = math.sqrt(p * p + q * q + r * r)
    if norm < PARALLEL * math.sqrt(a * a + b * b + c * c):
        return None
    return p / norm, q / norm, r / norm


def _across(
    vectors: NDArray[np.float64], frame: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """Return the parts of vectors across an axis as complex numbers."""
    real: NDArray[np.float64] = vectors @ frame[1]
    imaginary: NDArray[np.float64] = vectors @ frame[2]
    return real + 1j * imaginary


def twist(
    normals: NDArray[np.float64], frame: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """Return planes, given by their normals, as twists about an axis.

    A plane that contains the axis is described by the angle ``t`` of its
    normal about the axis. As a plane has no front or back, ``t`` and ``t`` +
    180 degrees are the same, which the number ``exp(2j * t)`` captures.

    Parameters
    ----------
    normals : numpy.ndarray of shape (..., 3)
        Unit normals, or zero for no plane.
    frame : numpy.ndarray of shape (3, 3)
        The axis and two directions across it, as rows.

    Returns
    -------
    numpy.ndarray of complex, shape (...)
        The absolute value decreases from 1 to 0 as a plane tilts away from
        the axis and its twist loses its meaning.
    """
    return _across(normals, frame) ** 2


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


@dataclass(frozen=True)
class Link:
    """One linker between two blocks.

    Attributes
    ----------
    order : tuple of int
        Connection points of the linker, those at the first block first.
    first, second : tuple of int
        Connection points of the two blocks, in the same order.
    first_shifts, second_shifts : tuple of tuple of int
        Period of the block each of these belongs to.
    matrix : numpy.ndarray of shape (3, 3)
        Rotation of the linker when it was found. Later fits stay close to it
        where the connection points leave a choice.
    """

    order: tuple[int, ...]
    first: tuple[int, ...]
    second: tuple[int, ...]
    first_shifts: tuple[tuple[int, ...], ...]
    second_shifts: tuple[tuple[int, ...], ...]
    matrix: NDArray[np.float64] = field(compare=False)

    def moved(self, shift: NDArray[np.int64]) -> "Link":
        """Return the link to the second block ``shift`` periods further."""
        return replace(
            self,
            second_shifts=tuple(
                tuple((np.array(own) + shift).tolist())
                for own in self.second_shifts
            ),
        )


@dataclass(frozen=True)
class Joint:
    """All linkers on one edge of the net.

    Attributes
    ----------
    links : tuple of Link
        The linkers of one period.
    displacement : numpy.ndarray of shape (3,)
        Translation of the second block, relative to the first, that suits
        the linkers best while both keep their orientations.
    cost : float
        Remaining misfit in square angstrom.
    """

    links: tuple[Link, ...]
    displacement: NDArray[np.float64]
    cost: float


def find_joints(
    first: Sites,
    first_ports: list[int],
    second: Sites,
    second_ports: list[int],
    linker: Linker,
    lattice: NDArray[np.float64],
    crosswise: bool = False,
    check: Callable[[], None] | None = None,
) -> list[Joint]:
    """Find the ways to join two blocks along one edge of the net.

    Every connection point listed is used exactly once per period.

    Parameters
    ----------
    first, second : Sites
        Connection points of the two blocks in their orientations.
    first_ports, second_ports : list of int
        The connection points of each that belong to this edge.
    linker : Linker
        The linker between them.
    lattice : numpy.ndarray of shape (d, 3)
        Common lattice vectors of the blocks.
    crosswise : bool, optional
        See :meth:`Linker.orientations`.
    check : callable, optional
        Called again and again during the search, which it can end by an error.

    Returns
    -------
    list of Joint
        Different pairings of the connection points, best first. Empty if
        there is none.
    """
    # Every linker takes as many connection points of one block as of the other.
    if len(first_ports) != len(second_ports) or len(first_ports) % linker.size:
        return []
    check = check or (lambda: None)
    trials = _trials(
        first,
        first_ports,
        second,
        second_ports,
        linker,
        lattice,
        crosswise,
        check,
    )
    joints: list[Joint] = []
    for reference in trials:
        check()
        if first_ports[0] not in reference.link.first:
            continue
        joint = _complete(reference, trials, first_ports, second_ports, lattice)
        if joint is not None and not any(
            _is_equivalent(joint, other) for other in joints
        ):
            joints.append(joint)
    return ranked(joints, (lambda joint: joint.cost, SAME_MISFIT))


def ranked[Item](
    items: Sequence[Item],
    *criteria: tuple[Callable[[Item], float], float],
) -> list[Item]:
    """Sort items such that rounding errors do not decide.

    Parameters
    ----------
    items : list
        What to sort.
    *criteria : tuple of (callable, float)
        A function that returns a number for each item, small for the best,
        and the difference up to which two numbers are equal. Each criterion
        decides among those that are equal by the one before.

    Returns
    -------
    list
        The best comes first. Those that are equal by all criteria keep their
        order.
    """
    if not criteria or len(items) < 2:
        return list(items)
    (key, tolerance), *others = criteria
    values = np.array([key(item) for item in items])
    order = np.argsort(values, kind="stable")
    values = values[order]
    result, start = [], 0
    while start < len(order):
        stop = np.searchsorted(values, values[start] + tolerance, side="right")
        equal = [items[k] for k in np.sort(order[start:stop])]
        result += ranked(equal, *others)
        start = stop
    return result


def _is_equivalent(joint: Joint, other: Joint) -> bool:
    """Return whether two joints differ at most by the ends of the linkers."""
    pairs, other_pairs = (
        {(frozenset(link.first), frozenset(link.second)) for link in j.links}
        for j in (joint, other)
    )
    return (
        pairs == other_pairs
        and abs(joint.cost - other.cost) < SAME_MISFIT
        and np.abs(joint.displacement - other.displacement).max() < 1e-3
    )


@dataclass(frozen=True)
class _Trial:
    """A single linker between two blocks that are free to move apart."""

    link: Link
    displacement: NDArray[np.float64]
    cost: float


class _Ports:
    """Connection points of a block where one end of a linker may be placed.

    Parameters
    ----------
    sites : Sites
        Connection points of the block.
    ports : list of int
        Those that may be taken.
    lattice : numpy.ndarray of shape (d, 3)
        Lattice vectors of the block.
    """

    def __init__(
        self, sites: Sites, ports: list[int], lattice: NDArray[np.float64]
    ) -> None:
        nearby = itertools.product((0, -1, 1), repeat=len(lattice))
        # Every port in its own period, and in those next to it.
        self.places = [(port, shift) for shift in nearby for port in ports]
        self.n_home = len(ports)
        points = sites.points[[port for port, _ in self.places]] + (
            np.array([shift for _, shift in self.places]) @ lattice
        )
        self.distances = np.linalg.norm(points[:, np.newaxis] - points, axis=-1)
        # The same for a block in another orientation.
        self.key = self.distances.round(4).tobytes()

    def placements(
        self, linker: Linker, end: tuple[int, ...]
    ) -> Iterator[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]]:
        """Find ports that match one end of a linker.

        Parameters
        ----------
        linker : Linker
            The linker. It remembers the answer.
        end : tuple of int
            The connection points at this end.

        Yields
        ------
        ports : tuple of int
            One connection point of the block for each point of the linker.
        shifts : tuple of tuple of int
            Periods they belong to, zero for the first.
        """
        known, key = linker.known_ways, (end, self.key)
        if key not in known:
            known[key] = self._find_ways(linker.sites.points[list(end)])
        for way in known[key]:
            yield (
                tuple(self.places[c][0] for c in way),
                tuple(self.places[c][1] for c in way),
            )

    def _find_ways(self, points: NDArray[np.float64]) -> list[list[int]]:
        """Return the numbers of the places that match some points."""
        lengths = np.linalg.norm(points[:, np.newaxis] - points, axis=-1)
        ways = [[place] for place in range(self.n_home)]
        for k in range(1, len(points)):
            ways = [
                [*way, place]
                for way in ways
                for place in self._next(way, lengths[k, :k])
            ]
        n = self.n_home
        ways.sort(key=lambda way: ([c % n for c in way], [c // n for c in way]))
        return ways

    def _next(self, way: list[int], lengths: NDArray[np.float64]) -> list[int]:
        """Return the places at some distances from those that were chosen."""
        misfit = np.abs(self.distances[way] - lengths[:, np.newaxis])
        # Points that both fit to the first one may be off by twice as much.
        misfit[1:] /= 2
        used = {place % self.n_home for place in way}
        return [
            place
            for place in np.flatnonzero(
                misfit.max(axis=0) < PORT_TOLERANCE
            ).tolist()
            if place % self.n_home not in used
        ]


def _trials(
    first: Sites,
    first_ports: list[int],
    second: Sites,
    second_ports: list[int],
    linker: Linker,
    lattice: NDArray[np.float64],
    crosswise: bool,
    check: Callable[[], None],
) -> list[_Trial]:
    """Return all ways to put a single linker between two blocks."""
    q = linker.size
    trials = []
    starts = _Ports(first, first_ports, lattice)
    stops = _Ports(second, second_ports, lattice)
    for one, two in linker.splits:
        check()
        placements = list(starts.placements(linker, one))
        if not placements:
            continue
        pairs = itertools.product(
            placements, list(stops.placements(linker, two))
        )
        order = one + two
        for (ports, shifts), (other_ports, other_shifts) in pairs:
            # The orientation is not known yet.
            link = Link(
                order, ports, other_ports, shifts, other_shifts, np.eye(3)
            )
            fixed = joined(link, first, second, lattice)
            own = linker.reaching(order, fixed)
            for matrix in linker.orientations(
                order, fixed, lattice[0], crosswise
            ):
                link = replace(link, matrix=matrix)
                gaps = own.points @ matrix - fixed.points
                shift = gaps[q:].mean(axis=0) - gaps[:q].mean(axis=0)
                targets = joined(
                    link, first, second.moved(np.eye(3), shift), lattice
                )
                cost = joint_cost(linker, link, targets)
                trials.append(_Trial(link, shift, cost))
    return trials


def joined(
    link: Link, first: Sites, second: Sites, lattice: NDArray[np.float64]
) -> Sites:
    """Return the connection points of two blocks that a link connects."""
    one, two = first.ordered(link.first), second.ordered(link.second)
    return Sites(
        np.vstack(
            [
                one.points + np.array(link.first_shifts) @ lattice,
                two.points + np.array(link.second_shifts) @ lattice,
            ]
        ),
        np.vstack([one.directions, two.directions]),
        np.vstack([one.normals, two.normals]),
        np.concatenate([one.anchors, two.anchors]),
        np.concatenate([one.lengths, two.lengths]),
        one.arms + two.arms,
    )


def joint_cost(linker: Linker, link: Link, targets: Sites) -> float:
    """Return the misfit of a linker in square angstrom.

    It includes the twist, and how little the ends were made for each other.
    """
    matrix, shift = linker.placed(link, targets)
    own = linker.reaching(link.order, targets).moved(matrix, shift)
    cost: float = joint_misfit(own, targets) + TWIST_WEIGHT * np.sum(
        twist_mismatches(linker, own, targets)
    )
    return cost + linker.strangeness(link.order, targets)


def joint_misfit(own: Sites, targets: Sites) -> np.float64:
    """Return the squared gaps and bends of a placed linker (angstrom)."""
    return np.sum((own.points - targets.points) ** 2) + BEND_LENGTH**2 * np.sum(
        (own.directions + targets.directions) ** 2
    )


def twist_mismatches(
    linker: Linker, own: Sites, targets: Sites
) -> NDArray[np.float64]:
    """Return ``1 - cos(2 * angle)`` between the planes at each joint.

    Without a linker, or with one that has no planes itself, the planes of
    the two blocks face each other directly. Joints without a plane count 0.
    """
    facing, planes = own.normals, targets.normals
    if linker.is_straight and not linker.has_planes:
        facing, planes = planes[1:], planes[:1]
    mismatches = []
    for normal, other, axis in zip(
        planes, facing, own.directions, strict=False
    ):
        frame = _axis_frame(axis)
        one, two = twist(normal, frame), twist(other, frame)
        mismatches.append(abs(one * two) - np.real(np.conj(one) * two))
    return np.array(mismatches)


def _complete(
    reference: _Trial,
    trials: list[_Trial],
    first_ports: list[int],
    second_ports: list[int],
    lattice: NDArray[np.float64],
) -> Joint | None:
    """Extend one linker to a full set for the same displacement.

    Returns ``None`` if some connection points are left over.
    """
    offsets = np.array([t.displacement for t in trials])
    offsets = offsets - reference.displacement
    shifts = nearest(offsets @ np.linalg.pinv(lattice))
    offsets = offsets - shifts @ lattice
    costs = np.array([t.cost for t in trials]) + np.sum(offsets**2, axis=1)

    links, chosen = [], []
    free, other_free = set(first_ports), set(second_ports)
    for k in ranked(range(len(costs)), (costs.item, SAME_MISFIT)):
        link = trials[k].link
        if free.issuperset(link.first) and other_free.issuperset(link.second):
            free -= set(link.first)
            other_free -= set(link.second)
            # The displacement was found for the second block in its own
            # period. Seen from the common one, that is a different period.
            links.append(link.moved(shifts[k]))
            chosen.append(k)
    if free or other_free:
        return None
    mean = offsets[chosen].mean(axis=0)
    return Joint(
        links=tuple(links),
        displacement=reference.displacement + mean,
        cost=sum(trials[k].cost for k in chosen)
        + float(np.sum((offsets[chosen] - mean) ** 2)),
    )
