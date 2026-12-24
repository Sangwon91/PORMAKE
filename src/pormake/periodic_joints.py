"""Fit linkers between connection points of rods and sheets.

Everything here works on :class:`Sites`, the connection points of a block
reduced to three arrays, and answers local questions: how does a linker lie
best between given connection points, how well does it fit there, and in which
ways can the connection points of two blocks be paired up through linkers?

Two blocks are bonded through a pair of connection points. In a perfect joint
the two points coincide and the bonds they belong to point in opposite
directions. The *gap* is the distance between the points, the *bend* the
angle missing to opposite directions. Both count in one sum of squares, in
which a bend of one radian weighs as much as a gap of ``BEND_LENGTH``.

What is left open by gap and bend, the rotation of a straight linker about
its axis, is decided by its *twist*: planar groups that meet at a joint, such
as a carboxylate and an aromatic ring, prefer to be coplanar.
"""

import itertools
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .periodic_block import PeriodicBlock
from .twist import MAX_CHAIN_BEND, MAX_OUT_OF_PLANE_SPREAD, unit

# Angstrom. Bending a bond by 0.1 rad costs roughly as much energy as
# stretching it by 0.05 angstrom.
BEND_LENGTH = 0.5

# Square angstrom. Decides between arrangements that fit equally well, but
# weighs no more than a gap of 0.1 angstrom.
TWIST_WEIGHT = 0.01

# A linker with several points at one end only fits connection points whose
# mutual distances differ by less than this (angstrom).
PORT_TOLERANCE = 0.3


@dataclass(frozen=True)
class Sites:
    """The connection points of a block.

    Attributes
    ----------
    points : numpy.ndarray of shape (n, 3)
        Positions of the ``X`` atoms.
    directions : numpy.ndarray of shape (n, 3)
        Unit vectors out of the block, along the bond to each ``X`` atom.
    normals : numpy.ndarray of shape (n, 3)
        Unit normal of the planar group at each point, zero if there is none.
        The sign is arbitrary.
    anchors : numpy.ndarray of int, shape (n,)
        Index of the atom each ``X`` atom is bonded to.
    lengths : numpy.ndarray of shape (n,)
        Length of that bond.
    """

    points: np.ndarray
    directions: np.ndarray
    normals: np.ndarray
    anchors: np.ndarray
    lengths: np.ndarray

    @property
    def anchor_points(self):
        """numpy.ndarray of shape (n, 3): Positions of the anchors."""
        return self.points - self.lengths[:, np.newaxis] * self.directions

    def moved(self, matrix, shift=0.0):
        """Return the sites after a rotation or reflection and a shift."""
        return Sites(
            self.points @ matrix + shift,
            self.directions @ matrix,
            self.normals @ matrix,
            self.anchors,
            self.lengths,
        )

    def ordered(self, order):
        """Return some of the sites in the given order."""
        order = list(order)
        return Sites(
            self.points[order],
            self.directions[order],
            self.normals[order],
            self.anchors[order],
            self.lengths[order],
        )


# Stands for a linker where two blocks are bonded directly: both of its ends
# are the middle of that bond.
NO_LINKER = Sites(
    points=np.zeros((2, 3)),
    directions=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]),
    normals=np.zeros((2, 3)),
    anchors=np.zeros(2, dtype=int),
    lengths=np.zeros(2),
)


def block_sites(block):
    """Return the connection points of a finite or periodic block.

    Parameters
    ----------
    block : BuildingBlock or PeriodicBlock
        The block.

    Returns
    -------
    Sites
        In the order of ``block.connection_point_indices``.

    Raises
    ------
    ValueError
        If a connection point is not bonded to exactly one atom.
    """
    positions = block.atoms.positions
    if isinstance(block, PeriodicBlock):
        bonds, vectors = block.bonds, block.bond_vectors
    else:
        bonds, _ = distinct_bonds(block)
        vectors = positions[bonds[:, 1]] - positions[bonds[:, 0]]

    bonded = defaultdict(list)
    for (i, j), vector in zip(bonds.tolist(), vectors, strict=True):
        bonded[i].append((j, vector))
        bonded[j].append((i, -vector))

    directions, normals, anchors, lengths = [], [], [], []
    for point in block.connection_point_indices:
        if len(bonded[point]) != 1:
            raise ValueError(
                f"{block.name}: connection point {point} has "
                f"{len(bonded[point])} bonds, not 1"
            )
        anchor, inward = bonded[point][0]
        anchors.append(anchor)
        lengths.append(np.linalg.norm(inward))
        directions.append(-unit(inward))
        normals.append(_group_normal(bonded, point))
    return Sites(
        positions[block.connection_point_indices],
        np.array(directions).reshape(-1, 3),
        np.array(normals).reshape(-1, 3),
        np.array(anchors, dtype=int),
        np.array(lengths),
    )


def distinct_bonds(bb):
    """Return bonds and bond types of a finite block, each bond once.

    Some files of the database list a bond in both directions.
    """
    bonds = np.sort(np.asarray(bb.bonds), axis=1)
    bonds, first = np.unique(bonds, axis=0, return_index=True)
    return bonds, [bb.bond_types[k] for k in first]


def _group_normal(bonded, point):
    """Return the unit normal of the planar group next to a connection point.

    Straight chains such as an alkyne are followed to their end, since they
    are conjugated with what comes after. The counterpart in
    :mod:`~pormake.twist` goes by atoms instead of bonds, which cannot tell
    the periodic images of a neighbor apart.
    """
    visited = {point}
    atom, inward = bonded[point][0]
    while atom not in visited:
        visited.add(atom)
        others = list(bonded[atom])
        back = next(
            k for k, (_, v) in enumerate(others) if np.allclose(v, -inward)
        )
        others.pop(back)
        if not others:
            break
        bonds = np.array([unit(-inward), *(unit(v) for _, v in others)])
        if len(others) == 1 and bonds[0] @ bonds[1] < -np.cos(
            np.radians(MAX_CHAIN_BEND)
        ):
            atom, inward = others[0]
            continue
        spread, axes = np.linalg.eigh(bonds.T @ bonds)
        if spread[0] < MAX_OUT_OF_PLANE_SPREAD * spread[1]:
            return axes[:, 0]
        break
    return np.zeros(3)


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
    def size(self):
        """int: Number of connection points at each of the two ends."""
        return len(self.sites.points) // 2

    @cached_property
    def is_straight(self):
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
    def has_planes(self):
        """bool: Whether it has a planar group at both ends."""
        return bool(np.abs(self.sites.normals).max(axis=1).all())

    @cached_property
    def known_ways(self):
        """dict: Results of the search for places of its ends."""
        return {}

    @cached_property
    def splits(self):
        """list of tuple: All ways to divide the points into two ends."""
        if self.sites is NO_LINKER:
            return [((0,), (1,))]
        everything = range(2 * self.size)
        return [
            (first, tuple(k for k in everything if k not in first))
            for first in itertools.combinations(everything, self.size)
        ]

    def placed(self, order, targets):
        """Return how to lay the linker onto connection points.

        Parameters
        ----------
        order : sequence of int
            Which connection point of the linker belongs to each target.
        targets : Sites
            Connection points of the blocks to join.

        Returns
        -------
        matrix : numpy.ndarray of shape (3, 3)
            Rotation, applied to row vectors from the right.
        shift : numpy.ndarray of shape (3,)
            Translation applied afterwards.
        """
        own = self.sites.ordered(order)
        matrix = superpose(
            own.points[np.newaxis],
            own.directions[np.newaxis],
            targets.points[np.newaxis],
            targets.directions[np.newaxis],
        )[0]
        if self.is_straight:
            matrix = self._turned(own, targets, matrix)
        shift = targets.points.mean(axis=0) - own.points.mean(axis=0) @ matrix
        return matrix, shift

    def twists(self, own, targets, matrix):
        """Return the rotations that suit two blocks with free positions.

        The fit of the bonds leaves the rotation of a straight linker about its
        axis to rounding errors. If its bonds miss the axis by some degrees,
        that decides where the second block comes to lie. The planes at the ends
        suit two twists equally well, half a turn apart.

        Parameters
        ----------
        own : Sites
            Its connection points, in the order of ``targets``.
        targets : Sites
            Connection points of the blocks to join.
        matrix : numpy.ndarray of shape (3, 3)
            Rotation that suits the bonds.

        Returns
        -------
        list of numpy.ndarray of shape (3, 3)
            The rotations, ``matrix`` last.
        """
        if self.sites is NO_LINKER or not self.is_straight:
            return [matrix]
        axis = unit(own.directions[1] - own.directions[0])
        frame, new_frame = _axis_frame(axis), _axis_frame(axis @ matrix)
        angle = np.angle(_pull(own, targets, frame, new_frame)) / 2
        return [
            frame.T @ _turn(angle) @ new_frame,
            frame.T @ _turn(angle + np.pi) @ new_frame,
            matrix,
        ]

    def _turned(self, own, targets, matrix):
        """Return the rotation of a straight linker with its best twist."""
        # The fit leaves the rotation about the axis to rounding errors, so
        # the linker is mounted in a frame that depends on the axis only.
        axis = unit(
            own.directions[1] - own.directions[0]
            if self.sites is NO_LINKER
            else own.points[1] - own.points[0]
        )
        new_axis = axis @ matrix
        frame, new_frame = _axis_frame(axis), _axis_frame(new_axis)
        pull = _pull(own, targets, frame, new_frame)
        # Bonds that are not quite in line with the axis move with the turn.
        bend = np.sum(
            np.conj(_across(own.directions, frame))
            * _across(targets.directions, new_frame)
        )
        angle = _best_angle(2 * BEND_LENGTH**2 * bend, TWIST_WEIGHT * pull)
        return frame.T @ _turn(angle) @ new_frame

    def turned(self, order, matrix, shift, angle):
        """Return a placement turned about the line between two ends.

        This moves the ends of the bonds of a linker with two connection
        points, but not the points.

        Parameters
        ----------
        order, matrix, shift
            As for and from :meth:`placed`.
        angle : float
            Angle in radians, seen from the first end.

        Returns
        -------
        matrix : numpy.ndarray of shape (3, 3)
        shift : numpy.ndarray of shape (3,)
        """
        points = self.sites.points[list(order)]
        frame = _axis_frame(unit(points[1] - points[0]) @ matrix)
        new_matrix = matrix @ frame.T @ _turn(angle) @ frame
        center = points.mean(axis=0)
        return new_matrix, shift + center @ (matrix - new_matrix)


def _turn(angle):
    """Return the matrix that turns row vectors about x by an angle."""
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cos, sin], [0.0, -sin, cos]])


def _pull(own, targets, frame, new_frame):
    """Return how strongly, and to which twist, planes pull a linker."""
    pulls = np.conj(twist(own.normals, frame)) * twist(
        targets.normals, new_frame
    )
    # Planes at right angles to each other pull in opposite directions. The
    # linker then follows the first end.
    return pulls[0] if abs(pulls.sum()) < 1e-6 else pulls.sum()


def _best_angle(bend, pull):
    """Return the angle that fits both the bonds and the planes at the ends.

    It minimizes ``Re(bend * exp(-1j * angle) - pull * exp(-2j * angle))``. The
    second term is the same after half a turn, the first one is not.
    """
    if abs(pull) < 1e-8:
        pull = 0.0
    if abs(bend) < 1e-6:
        return np.angle(pull) / 2

    def cost(angle):
        z = np.exp(-1j * angle)
        return np.real(bend * z - pull * z**2)

    # The derivative vanishes at the roots of a polynomial in exp(1j * angle).
    roots = np.roots([-2 * np.conj(pull), np.conj(bend), 0.0, -bend, 2 * pull])
    return min(
        np.angle(roots[roots != 0]).tolist(),
        key=lambda angle: (cost(angle).round(6), round(abs(angle), 6), -angle),
    )


def _axis_frame(axis):
    """Return a right-handed frame, as rows, whose first vector is an axis."""
    # Rounding: nearly parallel axes must not flip between references.
    reference = np.eye(3)[np.argmin(np.abs(axis).round(3))]
    up = unit(np.cross(axis, reference))
    return np.array([axis, up, np.cross(axis, up)])


def _across(vectors, frame):
    """Return the parts of vectors across an axis as complex numbers."""
    return vectors @ frame[1] + 1j * (vectors @ frame[2])


def twist(normals, frame):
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


def superpose(points, directions, target_points, target_directions, ends=None):
    """Return the rotations that lay connection points onto others.

    Parameters
    ----------
    points, directions : numpy.ndarray of shape (m, k, 3)
        Connection points of ``m`` linkers.
    target_points, target_directions : numpy.ndarray of shape (m, k, 3)
        Connection points of the blocks they belong to. The directions of a
        joint are opposite to each other when it is perfect.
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
    """

    order: tuple[int, ...]
    first: tuple[int, ...]
    second: tuple[int, ...]
    first_shifts: tuple[tuple[int, ...], ...]
    second_shifts: tuple[tuple[int, ...], ...]

    def moved(self, shift):
        """Return the link to the second block ``shift`` periods further."""
        return Link(
            self.order,
            self.first,
            self.second,
            self.first_shifts,
            tuple(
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
    displacement: np.ndarray
    cost: float


def find_joints(
    first, first_ports, second, second_ports, linker, lattice, check=None
):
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
        first, first_ports, second, second_ports, linker, lattice, check
    )
    joints = []
    for reference in trials:
        check()
        if first_ports[0] not in reference.link.first:
            continue
        joint = _complete(reference, trials, first_ports, second_ports, lattice)
        if joint is not None and not any(
            _is_equivalent(joint, other) for other in joints
        ):
            joints.append(joint)
    return sorted(joints, key=lambda joint: round(joint.cost, 6))


def _is_equivalent(joint, other):
    """Return whether two joints differ at most by the ends of the linkers."""
    pairs, other_pairs = (
        {(frozenset(link.first), frozenset(link.second)) for link in j.links}
        for j in (joint, other)
    )
    return (
        pairs == other_pairs
        and abs(joint.cost - other.cost) < 1e-6
        and np.abs(joint.displacement - other.displacement).max() < 1e-3
    )


@dataclass(frozen=True)
class _Trial:
    """A single linker between two blocks that are free to move apart."""

    link: Link
    displacement: np.ndarray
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

    def __init__(self, sites, ports, lattice):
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

    def placements(self, linker, end):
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
            yield tuple(zip(*(self.places[c] for c in way), strict=True))

    def _find_ways(self, points):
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

    def _next(self, way, lengths):
        """Return the places at some distances from those that were chosen."""
        misfit = np.abs(self.distances[way] - lengths[:, np.newaxis])
        # Points that both fit to the first one may be off by twice as much.
        misfit[1:] /= 2
        used = {place % self.n_home for place in way}
        return [
            place
            for place in np.flatnonzero(misfit.max(axis=0) < PORT_TOLERANCE)
            if place % self.n_home not in used
        ]


def _trials(first, first_ports, second, second_ports, linker, lattice, check):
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
        placements = itertools.product(
            placements, list(stops.placements(linker, two))
        )
        order = one + two
        own = linker.sites.ordered(order)
        for (ports, shifts), (other_ports, other_shifts) in placements:
            link = Link(order, ports, other_ports, shifts, other_shifts)
            targets = joined(link, first, second, lattice)
            matrix = superpose(
                own.points[np.newaxis],
                own.directions[np.newaxis],
                targets.points[np.newaxis],
                targets.directions[np.newaxis],
                ends=q,
            )[0]
            tried = []
            for turn in linker.twists(own, targets, matrix):
                gaps = own.points @ turn - targets.points
                shift = gaps[q:].mean(axis=0) - gaps[:q].mean(axis=0)
                if any(np.abs(shift - other).max() < 1e-3 for other in tried):
                    continue
                tried.append(shift)
                points = targets.points.copy()
                points[q:] += shift
                cost = joint_cost(linker, link, replace(targets, points=points))
                trials.append(_Trial(link, shift, cost))
    return trials


def joined(link, first, second, lattice):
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
    )


def joint_cost(linker, link, targets):
    """Return the misfit of a linker in square angstrom, twist included."""
    matrix, shift = linker.placed(link.order, targets)
    own = linker.sites.ordered(link.order).moved(matrix, shift)
    return joint_misfit(own, targets) + TWIST_WEIGHT * np.sum(
        twist_mismatches(linker, own, targets)
    )


def joint_misfit(own, targets):
    """Return the squared gaps and bends of a placed linker (angstrom)."""
    return np.sum((own.points - targets.points) ** 2) + BEND_LENGTH**2 * np.sum(
        (own.directions + targets.directions) ** 2
    )


def twist_mismatches(linker, own, targets):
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


def _complete(reference, trials, first_ports, second_ports, lattice):
    """Extend one linker to a full set for the same displacement.

    Returns ``None`` if some connection points are left over.
    """
    offsets = np.array([t.displacement for t in trials])
    offsets = offsets - reference.displacement
    shifts = np.rint(offsets @ np.linalg.pinv(lattice)).astype(int)
    offsets = offsets - shifts @ lattice
    costs = np.array([t.cost for t in trials]) + np.sum(offsets**2, axis=1)

    links, chosen = [], []
    free, other_free = set(first_ports), set(second_ports)
    for k in np.argsort(costs.round(6), kind="stable"):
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
