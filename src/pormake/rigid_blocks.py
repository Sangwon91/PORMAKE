"""Move joined building blocks as rigid bodies until their joints fit.

The blocks keep their shape. Each of them can be shifted and turned, and the
cell can be strained, which carries all blocks along. What is made small is
the strain that :func:`pormake.twist.measure_joints` and
:func:`pormake.contacts.total_overlap` measure, with the same weights: the
squared gap and bend of every joint, the twist between planar groups, atoms
that come too close across a joint, and overlap anywhere else.

All of these are sums of squares, so the *residuals*, the numbers that are
squared, are followed together with their derivatives, and the
Levenberg-Marquardt method finds the minimum in a few steps. A step can be
restricted to certain :attr:`motions <RigidBlocks.relax>`, for example to
those that keep a symmetry.

A linker that is a single atom, like the oxygen of a zeolite, has no shape
except the angle at that atom, and this angle is soft: from quartz to sodalite
it goes from 144 to 160 degrees, while the tetrahedra hardly deform. Such an
atom is a *hinge*. Its bonds keep their length and direction at the neighbor,
and its own angle bends with a small weight. How the atom itself is turned
means nothing, so all that matters at a hinge follows from the bonds to its
neighbors.

Vectors are rows, so a rotation is applied as ``vector @ rotation``.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg

from .contacts import (
    _pairs_within_two_bonds,
    _touching_pairs,
    clash_radii,
    has_room,
)
from .time_limit import check_time
from .twist import (
    BEND_WEIGHT,
    CLASH_WEIGHT,
    CONTACT_WEIGHT,
    STRETCH_WEIGHT,
    VDW_RADII,
    connection_groups,
    is_straight,
    unit,
)

# A linker is bent if its connection points are farther than this (degrees)
# from pointing in opposite directions.
MIN_BEND = 15.0

# A linker is stepped if it is not bent, but its connections run side by side at
# more than this distance (angstrom), like those of an azobenzene. Straight
# linkers from crystals stay below half of it.
MIN_STEP = 0.5

# Weight of the squared change (radians) of the angle at a hinge. It has to be
# small against that of a bend: in silica as faujasite, LTA, quartz,
# cristobalite and sodalite (COD 7224240, 4003210, 9013321, 9001578, 1541168)
# the angles at Si stay between 108 and 112 degrees, while those at O go from
# 139 to 160. The value itself matters little. The cells of these crystals
# change by less than 1 % for weights between 0.4 and 3.
HINGE_WEIGHT = BEND_WEIGHT / 12

# Overlapping atoms are looked for up to this distance (angstrom) beyond their
# contact, so that the list stays valid for a few steps.
SKIN = 0.8

# Bounds of the search for a minimum: steps, attempts to shorten a step,
# enough to get from the least damping to the most, and the longest step of a
# block (angstrom or radians).
MAX_STEPS = 60
MAX_ATTEMPTS = 20
MAX_MOVE = 0.6

# The search ends when a step lowers the strain by less than this fraction.
CONVERGED = 1e-10

# Step (angstrom, radians) for the differences that tell a curvature.
CURVATURE_STEP = 1e-3

# Curvatures closer to 0 than this are rounding errors.
NO_CURVATURE = 1e-6

# Equations with more unknowns than this are solved as sparse ones.
MAX_DENSE = 400

# The six symmetric strains, as an orthonormal basis.
STRAINS = np.array(
    [
        [[1.0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 1.0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 1.0]],
        [[0, 0, 0], [0, 0, 0.5**0.5], [0, 0.5**0.5, 0]],
        [[0, 0, 0.5**0.5], [0, 0, 0], [0.5**0.5, 0, 0]],
        [[0, 0.5**0.5, 0], [0.5**0.5, 0, 0], [0, 0, 0]],
    ]
)


class Arrangement(NamedTuple):
    """Where all blocks are.

    Attributes
    ----------
    centers : numpy.ndarray of shape (n, 3)
        Positions of the blocks.
    rotations : numpy.ndarray of shape (n, 3, 3)
        How each block is turned from where it was at first.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    """

    centers: np.ndarray
    rotations: np.ndarray
    cell: np.ndarray


@dataclass(frozen=True, slots=True)
class _Ends:
    """One vector fixed to a block for every row of a list of interactions.

    Attributes
    ----------
    bodies : numpy.ndarray of int, shape (m,)
        The blocks.
    vectors : numpy.ndarray of shape (m, 3)
        The vectors in the frame of their block.
    """

    bodies: np.ndarray
    vectors: np.ndarray


@dataclass(frozen=True, slots=True)
class _Hinges:
    """The bonds of the atoms with a soft angle, two rows for each atom.

    Attributes
    ----------
    bodies, own_points : numpy.ndarray of int, shape (2 h,)
        The atoms and their connection points.
    arms : numpy.ndarray of shape (2 h,)
        Distances from the atoms to these points.
    cosines : numpy.ndarray of shape (h,)
        Cosine of the preferred angle at each atom.
    points, directions : _Ends
        The connection points on the other side, and the directions to them
        from the atoms they are attached to.
    images : numpy.ndarray of int, shape (2 h, 3)
        Lattice translations of the other side.
    """

    bodies: np.ndarray
    own_points: np.ndarray
    arms: np.ndarray
    cosines: np.ndarray
    points: _Ends
    directions: _Ends
    images: np.ndarray


@dataclass(frozen=True, slots=True)
class _AcrossHinges:
    """What two neighbors of the same hinge see of each other.

    Attributes
    ----------
    hinges : numpy.ndarray of int, shape (m,)
        Which hinge it is, in the order of :class:`_Hinges`.
    first, second : _Ends
        A vector at the neighbor behind each of its two connection points.
    """

    hinges: np.ndarray
    first: _Ends
    second: _Ends


class _Moving:
    """Vectors in space and how they change with the motions of the blocks.

    Most steps of a relaxation only need the strain, so the changes are not
    calculated before they are used.

    Parameters
    ----------
    value : numpy.ndarray of shape (m, 3)
        The vectors.
    find_changes : callable
        Returns the attribute ``changes``.

    Attributes
    ----------
    changes : list of (numpy.ndarray, numpy.ndarray)
        First motion, shape (m,), and derivative with respect to it and the
        following ones, shape (m, 3, k).
    """

    def __init__(self, value, find_changes):
        """Remember how to find the changes."""
        self.value = value
        self._find_changes = find_changes

    @cached_property
    def changes(self):
        """Derivatives with respect to the motions."""
        return self._find_changes()

    def __add__(self, other):
        """Return the sums of two lists of vectors."""
        return _Moving(
            self.value + other.value, lambda: self.changes + other.changes
        )

    def __neg__(self):
        """Return the opposite vectors."""
        return _Moving(-self.value, lambda: [(c, -d) for c, d in self.changes])

    def __sub__(self, other):
        """Return the differences of two lists of vectors."""
        return self + -other

    def __getitem__(self, rows):
        """Return some of the vectors."""
        return _Moving(
            self.value[rows],
            lambda: [(c[rows], d[rows]) for c, d in self.changes],
        )

    def through(self, matrices):
        """Return the changes of a function of the vectors.

        Parameters
        ----------
        matrices : numpy.ndarray of shape (m, r, 3)
            Its derivative with respect to each vector.
        """
        return [(c, matrices @ d) for c, d in self.changes]

    def cross(self, other):
        """Return the cross products with other vectors."""
        return _Moving(
            np.cross(self.value, other.value),
            lambda: (
                self.through(-_cross_matrix(other.value))
                + other.through(_cross_matrix(self.value))
            ),
        )

    def normalized(self):
        """Return the directions of the vectors."""
        lengths = np.linalg.norm(self.value, axis=1)
        value = self.value / lengths[:, None]

        def changes():
            across = np.eye(3) - value[:, :, None] * value[:, None, :]
            return self.through(across / lengths[:, None, None])

        return _Moving(value, changes)


class _Residuals:
    """Collects residuals and their derivatives."""

    def __init__(self, n_motions):
        """Start without any row."""
        self.n_motions = n_motions
        self.n_rows = 0
        self.values = []
        self.changes = []

    def add(self, values, changes):
        """Append residuals.

        Parameters
        ----------
        values : numpy.ndarray of shape (m, r)
            ``r`` residuals for each of ``m`` interactions.
        changes : callable
            Returns their derivatives as a list of the first motion, shape
            (m,), and derivatives for it and the following ones, shape
            (m, r, k).
        """
        rows = self.n_rows + np.arange(values.size).reshape(values.shape)
        self.changes.append((rows, changes))
        self.values.append(values.ravel())
        self.n_rows += values.size

    def vector(self):
        """Return all residuals."""
        return np.concatenate(self.values)

    def jacobian(self):
        """Return their derivatives as a sparse matrix."""
        parts = []
        for numbers, changes in self.changes:
            for first, derivative in changes():
                columns = first[:, None, None] + np.arange(derivative.shape[2])
                parts.append(
                    [
                        np.broadcast_to(part, derivative.shape).ravel()
                        for part in (numbers[:, :, None], columns, derivative)
                    ]
                )
        rows, columns, entries = (
            np.concatenate(part) for part in zip(*parts, strict=True)
        )
        return scipy.sparse.csr_matrix(
            (entries, (rows, columns)), shape=(self.n_rows, self.n_motions)
        )


class RigidBlocks:
    """Building blocks joined into a periodic structure.

    Parameters
    ----------
    blocks : list of BuildingBlock
        Placed blocks.
    joints : array_like of int, shape (m, 7)
        Per joint a block, the number of its connection point, the other
        block and its connection point, and the lattice translation of the
        other block.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.

    Attributes
    ----------
    placed : Arrangement
        The blocks where they were given.
    first, second : numpy.ndarray of int, shape (m, 2)
        Both sides of each joint: block and connection point.
    images : numpy.ndarray of int, shape (m, 3)
        Lattice translations of the second side.
    points, directions : list of numpy.ndarray of shape (k, 3)
        Per block its connection points, relative to its center, and the
        unit vectors to them from the atoms they are attached to.
    linkers, hinges, bent, stepped : numpy.ndarray of bool, shape (n,)
        Which blocks have two connection points, which of them are a single
        atom with a soft angle, which are bent, and which have parallel
        connections side by side.
    min_volume : float
        Cells smaller than this are strained. A cell that is too small by a
        few percent counts like atoms that overlap by the same fraction at
        every joint. There is no limit at first.
    clearance : float
        Atoms overlap if they are closer than the smallest distance that is
        tolerated times this factor, 1 at first and at most 1.1. With 0 they
        pass through each other.
    """

    def __init__(self, blocks, joints, cell):
        """Collect the interactions of all blocks."""
        self.blocks = blocks
        joints = np.asarray(joints, dtype=int).reshape(-1, 7)
        self.first, self.second = joints[:, :2], joints[:, 2:4]
        self.images = joints[:, 4:]
        self.n = len(blocks)
        self.n_motions = 6 * self.n + 6
        self.min_volume = 0.0
        self.clearance = 1.0

        # Blocks of a type are copies of each other, but turned.
        self.groups = [connection_groups(block) for block in blocks]
        self.directions = [
            unit(b.connection_points - b.atoms.positions[g.attached])
            for b, g in zip(blocks, self.groups, strict=True)
        ]
        self._find_linkers()
        centers = np.array(
            [
                self._real_positions(b)[0] if hinge else b.centroid
                for b, hinge in zip(blocks, self.hinges, strict=True)
            ]
        )
        self.points = [
            b.connection_points - c
            for b, c in zip(blocks, centers, strict=True)
        ]
        self.placed = Arrangement(
            centers,
            np.tile(np.eye(3), (self.n, 1, 1)),
            np.array(cell, dtype=float),
        )
        self._collect_atoms(centers)
        self._collect_twists()
        self._collect_hinge_twists()
        self.set_shapes(self.points, self.directions)
        self._pairs = None

    @staticmethod
    def _real_positions(block):
        """Return the positions of the atoms without connection points."""
        return block.atoms.positions[block.atoms.numbers != 0]

    def _find_linkers(self):
        """Tell straight, bent, stepped and one-atomic linkers apart."""
        self.linkers = np.array(
            [b.n_connection_points == 2 for b in self.blocks]
        )
        cosine = -np.cos(np.radians(MIN_BEND))
        self.bent = np.array(
            [
                linker and bool(d[0] @ d[1] > cosine)
                for linker, d in zip(self.linkers, self.directions, strict=True)
            ]
        )
        self.stepped = np.array(
            [
                linker and not bent and _step(b, d) > MIN_STEP
                for linker, bent, b, d in zip(
                    self.linkers,
                    self.bent,
                    self.blocks,
                    self.directions,
                    strict=True,
                )
            ]
        )
        single = np.array(
            [np.count_nonzero(b.atoms.numbers) == 1 for b in self.blocks]
        )
        self.hinges = self.bent & single
        # Between two of them no direction would be left to hold on to.
        chained = self.hinges[self.first[:, 0]] & self.hinges[self.second[:, 0]]
        self.hinges[self.first[chained, 0]] = False
        self.hinges[self.second[chained, 0]] = False
        self._straight = np.array(
            [
                linker and is_straight(b)
                for linker, b in zip(self.linkers, self.blocks, strict=True)
            ]
        )

    def set_shapes(self, points, directions):
        """Replace the connection points that the joints refer to.

        Blocks from crystals are not quite as symmetric as their type. A
        symmetric structure is found with symmetric shapes.

        Parameters
        ----------
        points, directions : list of numpy.ndarray of shape (k, 3)
            In the form of the attributes with these names.
        """

        def ends(sides, vectors):
            chosen = [vectors[b][p] for b, p in sides]
            return _Ends(sides[:, 0], np.reshape(chosen, (-1, 3)))

        hinged = self.hinges[self.first[:, 0]] | self.hinges[self.second[:, 0]]
        first, second = self.first[~hinged], self.second[~hinged]
        self._joints = (
            ends(first, points),
            ends(second, points),
            ends(first, directions),
            ends(second, directions),
            self.images[~hinged],
        )

        # The hinge comes first. Both of its joints are next to each other.
        turned = self.hinges[self.second[hinged, 0]][:, None]
        hinge = np.where(turned, self.second[hinged], self.first[hinged])
        other = np.where(turned, self.first[hinged], self.second[hinged])
        images = np.where(turned, -self.images[hinged], self.images[hinged])
        order = np.lexsort(hinge.T[::-1])
        hinge, other, images = hinge[order], other[order], images[order]
        arms = np.reshape([points[b][p] for b, p in hinge], (-1, 3))
        cosines = [directions[b][0] @ directions[b][1] for b in hinge[::2, 0]]
        self._hinges = _Hinges(
            hinge[:, 0],
            hinge[:, 1],
            np.linalg.norm(arms, axis=1),
            np.array(cosines),
            ends(other, points),
            ends(other, directions),
            images,
        )

    def _collect_atoms(self, centers):
        """Prepare the search for overlap between all atoms."""
        real = [np.flatnonzero(b.atoms.numbers) for b in self.blocks]
        sizes = [len(r) for r in real]
        numbers = np.concatenate(
            [b.atoms.numbers[r] for b, r in zip(self.blocks, real, strict=True)]
        )
        self.atoms = _Ends(
            np.repeat(np.arange(self.n), sizes),
            np.concatenate(
                [
                    self._real_positions(b) - c
                    for b, c in zip(self.blocks, centers, strict=True)
                ]
            ),
        )
        self.numbers = numbers
        self._radii = clash_radii(numbers)

        index = []
        for block, r, start in zip(
            self.blocks, real, np.cumsum([0, *sizes[:-1]]), strict=True
        ):
            index.append(np.full(block.n_atoms, -1))
            index[-1][r] = start + np.arange(len(r))
        bonds = [i[b.bonds] for b, i in zip(self.blocks, index, strict=True)]
        bonds = np.vstack(bonds)
        bonds = bonds[(bonds >= 0).all(axis=1)]
        between = [
            [index[b][self.groups[b].attached[p]] for b, p in (first, second)]
            for first, second in zip(self.first, self.second, strict=True)
        ]
        near = _pairs_within_two_bonds(
            np.vstack([bonds, np.reshape(between, (-1, 2))]).astype(int),
            np.vstack([np.zeros((len(bonds), 3), int), self.images]),
        )
        self._near = np.unique(
            self._pair_codes(near[:, 0], near[:, 1], near[:, 2:])
        )

    # --- Twist and contacts across a joint ---------------------------------

    def _collect_twists(self):
        """List the planar groups and atoms that face each other at joints."""
        planes, contacts = [], []
        for a, b, axis, span in self._facing():
            normals = [self.groups[k].normals[p] for k, p in (a, b)]
            if all(normal.any() for normal in normals):
                planes.append((a, b, axis, *normals))
            contacts += self._close_atoms(a, b, axis, span)

        # The axis of a joint is that of its linker. Without a linker it is
        # the mean of the directions of both sides.
        halves = [
            (axis, self._axis(axis) / 2, axis, self._axis(axis) / 2)
            if axis is not None
            else (
                a[0],
                self.directions[a[0]][a[1]] / 2,
                b[0],
                -self.directions[b[0]][b[1]] / 2,
            )
            for a, b, axis, _, _ in planes
        ]
        sides = [(a[0], n, b[0], m) for a, b, _, n, m in planes]
        self._planes = (
            _column(sides, 0),
            _column(sides, 2),
            _column(halves, 0),
            _column(halves, 2),
        )
        self._contacts = (
            _column(contacts, 0),
            _column(contacts, 2),
            _column(contacts, 4),
            np.array([row[6] for row in contacts]),
        )

    def _collect_hinge_twists(self):
        """List what faces each other around the atoms with a soft angle.

        The planes of both neighbors are compared across an atom that is
        nearly on the line between them. Otherwise each of them is compared
        with the plane of the two bonds of the atom.
        """
        others = self._other_ends()
        planes, contacts, beside = [], [], []
        for hinge, body in enumerate(np.flatnonzero(self.hinges).tolist()):
            a, b = others[body, 0], others[body, 1]
            normals = [
                (k, self.groups[k].normals[p], hinge)
                for k, p in (a, b)
                if self.groups[k].normals[p].any()
            ]
            if not self._straight[body]:
                beside += normals
                continue
            if len(normals) == 2:
                planes.append((*normals[0][:2], *normals[1]))
            contacts += [
                (*pair[:4], hinge, pair[6])
                for pair in self._close_atoms(a, b, None, np.zeros(3))
            ]

        def hinges(rows, column):
            return np.array([row[column] for row in rows], dtype=int)

        self._planes_across = _AcrossHinges(
            hinges(planes, 4), _column(planes, 0), _column(planes, 2)
        )
        self._contacts_across = _AcrossHinges(
            hinges(contacts, 4), _column(contacts, 0), _column(contacts, 2)
        )
        self._reach_across = np.array([row[5] for row in contacts])
        self._planes_beside = hinges(beside, 2), _column(beside, 0)

    def _other_ends(self):
        """Return what is joined to each connection point of a block."""
        ends = {}
        for a, b in zip(
            map(tuple, self.first.tolist()),
            map(tuple, self.second.tolist()),
            strict=True,
        ):
            ends[a], ends[b] = b, a
        return ends

    def _axis(self, linker):
        """Return the direction between the connection points of a linker."""
        first, second = self.points[linker]
        return unit(second - first)

    def _facing(self):
        """Yield connection points whose surroundings see each other.

        Those at a hinge are left out.

        Yields
        ------
        first, second : tuple of int
            Block and connection point.
        axis : int or None
            The linker whose axis is that of the joint.
        span : numpy.ndarray of shape (3,)
            From the first to the second point, in the frame of ``axis``.
        """
        passed = self._straight | self.hinges
        for a, b in zip(
            map(tuple, self.first.tolist()),
            map(tuple, self.second.tolist()),
            strict=True,
        ):
            if passed[a[0]] or passed[b[0]]:
                continue
            axis = next((k for k, _ in (a, b) if self.linkers[k]), None)
            yield a, b, axis, np.zeros(3)
        # A straight linker passes on the twist of the block behind it.
        others = self._other_ends()
        for k in np.flatnonzero(self._straight & ~self.hinges).tolist():
            a, b = others.get((k, 0)), others.get((k, 1))
            if a and b and not (self.hinges[a[0]] or self.hinges[b[0]]):
                yield a, b, k, self.points[k][1] - self.points[k][0]

    def _close_atoms(self, a, b, axis, span):
        """Return the pairs of atoms whose distance across a joint counts."""
        first, second = self.groups[a[0]], self.groups[b[0]]
        pairs = []
        for i in np.flatnonzero(first.bonds[a[1]]):
            for k in np.flatnonzero(second.bonds[b[1]]):
                numbers = first.numbers[a[1]][i], second.numbers[b[1]][k]
                if first.bonds[a[1]][i] + second.bonds[b[1]][k] <= 2:
                    continue
                if min(numbers) == 1 and 7 <= max(numbers) <= 9:
                    continue
                pairs.append(
                    (
                        a[0],
                        first.vectors[a[1]][i],
                        b[0],
                        second.vectors[b[1]][k],
                        a[0] if axis is None else axis,
                        span,
                        sum(VDW_RADII[z] for z in numbers),
                    )
                )
        return pairs

    # --- Residuals ----------------------------------------------------------

    def _turned(self, ends, arrangement):
        """Return vectors that turn with their blocks."""
        value = np.einsum(
            "mi,mij->mj", ends.vectors, arrangement.rotations[ends.bodies]
        )
        first = 3 * self.n + 3 * ends.bodies
        return _Moving(value, lambda: [(first, -_cross_matrix(value))])

    def _between(self, first, second, images, arrangement):
        """Return the vectors between the centers of two blocks."""
        centers, _, cell = arrangement
        value = centers[second] + images @ cell - centers[first]

        def changes():
            ones = np.broadcast_to(np.eye(3), (len(value), 3, 3))
            strained = np.einsum("mi,kij->mjk", value, STRAINS)
            return [
                (3 * second, ones),
                (3 * first, -ones),
                (np.full(len(value), 6 * self.n), strained),
            ]

        return _Moving(value, changes)

    def residuals(self, arrangement):
        """Return the numbers whose squares add up to the strain.

        Parameters
        ----------
        arrangement : Arrangement
            Where the blocks are.

        Returns
        -------
        residuals : numpy.ndarray of shape (r,)
        jacobian : scipy.sparse.csr_matrix of shape (r, 6 n + 6)
            Derivatives with respect to the shifts of all blocks, their
            rotation vectors and the six ``STRAINS``.
        """
        rows = self._rows(arrangement)
        return rows.vector(), rows.jacobian()

    def _rows(self, arrangement):
        """Collect the residuals of all interactions."""
        rows = _Residuals(self.n_motions)
        self._add_joints(rows, arrangement)
        if len(self._hinges.bodies):
            bonds = self._hinge_bonds(arrangement)
            self._add_hinges(rows, arrangement, bonds)
            self._add_hinge_twists(rows, arrangement, bonds)
        self._add_planes(rows, arrangement)
        self._add_contacts(rows, arrangement)
        if self._pairs is not None:
            self._add_overlaps(rows, arrangement)
        self._add_shortfall(rows, arrangement)
        return rows

    def _add_joints(self, rows, arrangement):
        """Add the gap and the bend of the joints between rigid blocks."""
        first, second, inward, outward, images = self._joints
        gap = (
            self._between(first.bodies, second.bodies, images, arrangement)
            + self._turned(second, arrangement)
            - self._turned(first, arrangement)
        )
        weight = STRETCH_WEIGHT**0.5
        ones = np.broadcast_to(weight * np.eye(3), (len(gap.value), 3, 3))
        rows.add(weight * gap.value, lambda: gap.through(ones))
        _add_bends(
            rows,
            self._turned(inward, arrangement)
            + self._turned(outward, arrangement),
        )

    def _hinge_bonds(self, arrangement):
        """Return the vectors from the hinges to their neighbors' points."""
        hinges = self._hinges
        return self._between(
            hinges.bodies, hinges.points.bodies, hinges.images, arrangement
        ) + self._turned(hinges.points, arrangement)

    def _add_hinges(self, rows, arrangement, bonds):
        """Add the bonds and the angles of atoms with a soft angle."""
        hinges = self._hinges
        lengths = np.linalg.norm(bonds.value, axis=1)
        weight = STRETCH_WEIGHT**0.5
        arms = bonds.normalized()
        rows.add(
            weight * (lengths - hinges.arms)[:, None],
            lambda: bonds.through(weight * arms.value[:, None]),
        )
        _add_bends(rows, arms + self._turned(hinges.directions, arrangement))

        # The deviation of the cosine, scaled to that of the angle.
        first, second = arms[::2], arms[1::2]
        scale = np.sqrt(HINGE_WEIGHT / (1 - hinges.cosines**2))
        cosine = np.einsum("mi,mi->m", first.value, second.value)
        rows.add(
            (scale * (cosine - hinges.cosines))[:, None],
            lambda: (
                first.through((scale[:, None] * second.value)[:, None])
                + second.through((scale[:, None] * first.value)[:, None])
            ),
        )

    def _add_hinge_twists(self, rows, arrangement, bonds):
        """Add twists and contacts around the atoms with a soft angle.

        The plane of the bonds of such an atom counts less the straighter
        they are, by the sine of their angle, since it fades away then.
        """
        spans = bonds[1::2] - bonds[::2]
        pairs = self._planes_across
        if len(pairs.hinges):
            _add_twist(
                rows,
                spans[pairs.hinges].normalized(),
                self._turned(pairs.first, arrangement),
                self._turned(pairs.second, arrangement),
            )
        pairs = self._contacts_across
        if len(pairs.hinges):
            apart = (
                spans[pairs.hinges]
                + self._turned(pairs.second, arrangement)
                - self._turned(pairs.first, arrangement)
            )
            _add_closeness(rows, apart, self._reach_across, CONTACT_WEIGHT**0.5)
        hinges, normals = self._planes_beside
        if len(hinges):
            arms = bonds.normalized()
            _add_twist(
                rows,
                spans[hinges].normalized(),
                self._turned(normals, arrangement),
                arms[::2].cross(arms[1::2])[hinges],
            )

    def _add_planes(self, rows, arrangement):
        """Add the loss of conjugation between twisted planar groups."""
        if not len(self._planes[0].bodies):
            return
        first, second, *halves = (
            self._turned(ends, arrangement) for ends in self._planes
        )
        _add_twist(rows, halves[0] + halves[1], first, second)

    def _add_contacts(self, rows, arrangement):
        """Add atoms that come too close to each other across a joint."""
        first, second, span, limits = self._contacts
        if not len(limits):
            return
        apart = (
            self._turned(second, arrangement)
            + self._turned(span, arrangement)
            - self._turned(first, arrangement)
        )
        _add_closeness(rows, apart, limits, CONTACT_WEIGHT**0.5)

    def _add_overlaps(self, rows, arrangement):
        """Add the overlap between atoms anywhere in the structure."""
        first, second, images = self._pairs[:3]
        a, b = (
            _Ends(self.atoms.bodies[k], self.atoms.vectors[k])
            for k in (first, second)
        )
        apart = (
            self._between(a.bodies, b.bodies, images, arrangement)
            + self._turned(b, arrangement)
            - self._turned(a, arrangement)
        )
        limits = self.clearance * (self._radii[first] + self._radii[second])
        _add_closeness(rows, apart, limits, CLASH_WEIGHT**0.5 / limits)

    def _add_shortfall(self, rows, arrangement):
        """Add the logarithm of how much the volume falls below its limit."""
        volume = abs(np.linalg.det(arrangement.cell))
        if volume >= self.min_volume:
            return
        weight = (CLASH_WEIGHT * len(self.first)) ** 0.5
        shortfall = np.log(self.min_volume / volume)
        slope = -weight * np.trace(STRAINS, axis1=1, axis2=2)
        rows.add(
            np.array([[weight * shortfall]]),
            lambda: [(np.array([6 * self.n]), slope[None, None])],
        )

    # --- Overlap ------------------------------------------------------------

    def positions(self, arrangement):
        """Return the positions of all atoms without connection points."""
        centers, rotations, _ = arrangement
        bodies = self.atoms.bodies
        return centers[bodies] + np.einsum(
            "mi,mij->mj", self.atoms.vectors, rotations[bodies]
        )

    def find_pairs(self, arrangement):
        """List the atoms that touch or nearly do.

        Returns
        -------
        bool
            Whether the cell has room for the atoms at all.
        """
        positions, cell = self.positions(arrangement), arrangement.cell
        self._pairs = None
        if not has_room(len(positions), cell):
            return False
        if not self.clearance:
            return True
        first, second, _, images = _touching_pairs(
            positions, cell, self._radii + SKIN / 2
        )
        # Every pair is listed in both directions. Keep one.
        order = images @ np.array([1 << 20, 1 << 10, 1])
        bodies = self.atoms.bodies
        keep = (first < second) | ((first == second) & (order > 0))
        keep &= (bodies[first] != bodies[second]) | images.any(axis=1)
        first, second, images = first[keep], second[keep], images[keep]
        apart = ~np.isin(self._pair_codes(first, second, images), self._near)
        self._pairs = (
            first[apart],
            second[apart],
            images[apart],
            positions,
            cell,
        )
        return True

    def closest(self, arrangement):
        """Return how close atoms of different blocks come to each other.

        Returns
        -------
        float
            The smallest distance as a fraction of what is tolerated. Atoms
            overlap if it is below 1. It is 0 without room for the atoms, and
            infinite if no atoms are near each other.
        """
        if not self.find_pairs(arrangement):
            return 0.0
        first, second, images, positions, cell = self._pairs
        apart = positions[second] + images @ cell - positions[first]
        limits = self._radii[first] + self._radii[second]
        return float(
            np.min(np.linalg.norm(apart, axis=1) / limits, initial=np.inf)
        )

    def _pair_codes(self, first, second, images):
        """Return an integer for each pair of atoms and lattice translation.

        Only translations by up to 511 cells differ, which is far more than
        any two neighbors are apart.
        """
        # The default integers of some platforms are too short.
        strides = np.array([1 << 20, 1 << 10, 1], dtype=np.int64)
        pairs = first.astype(np.int64) * len(self.numbers) + second
        return pairs * (1 << 30) + (images + 512) @ strides

    def _is_outdated(self, arrangement):
        """Return whether atoms moved too far for the list of pairs."""
        if self._pairs is None:
            return True
        *_, positions, cell = self._pairs
        moved = self.positions(arrangement) - positions
        strained = arrangement.cell - cell
        longest = np.linalg.norm(np.vstack([moved, strained]), axis=1).max()
        return longest > SKIN / 4

    # --- Relaxation ---------------------------------------------------------

    def strain(self, arrangement):
        """Return the strain of an arrangement, infinite without room."""
        if not self.find_pairs(arrangement):
            return np.inf
        return self._rows_and_strain(arrangement)[1]

    def _rows_and_strain(self, arrangement):
        """Return residuals and strain with the present list of pairs."""
        rows = self._rows(arrangement)
        residuals = rows.vector()
        return rows, float(residuals @ residuals)

    def moved(self, arrangement, step):
        """Return an arrangement after a step.

        Parameters
        ----------
        arrangement : Arrangement
            Where the blocks are.
        step : numpy.ndarray of shape (6 n + 6,)
            Amount of every motion, in the order of :meth:`residuals`.
        """
        centers, rotations, cell = arrangement
        shifts, turns = step[: 6 * self.n].reshape(2, self.n, 3)
        strain = np.eye(3) + np.einsum("k,kij->ij", step[-6:], STRAINS)
        return Arrangement(
            centers @ strain + shifts,
            rotations @ _rotations(turns),
            cell @ strain,
        )

    def relax(self, arrangement, motions=None, steps=MAX_STEPS):
        """Return the nearest arrangement of least strain.

        Parameters
        ----------
        arrangement : Arrangement
            Where to start.
        motions : scipy.sparse.csr_matrix of shape (6 n + 6, m), optional
            Orthonormal motions (columns) that are allowed. By default every
            block and the cell move freely.
        steps : int, optional
            Upper bound for the number of steps.

        Returns
        -------
        arrangement : Arrangement
        strain : float

        Raises
        ------
        TimeIsOver
            If a limit was set with :func:`pormake.time_limit.until`.
        """
        if motions is None:
            motions = scipy.sparse.identity(self.n_motions, format="csr")
        motions = scipy.sparse.csr_matrix(motions)

        damping = 1e-2
        self.find_pairs(arrangement)
        rows, strain = self._rows_and_strain(arrangement)
        for _ in range(steps):
            residuals = rows.vector()
            reduced = rows.jacobian() @ motions
            gradient = reduced.T @ residuals
            if np.abs(gradient).max() < 1e-9:
                break
            solve = _damped_solver(reduced.T @ reduced, gradient)
            for _ in range(MAX_ATTEMPTS):
                check_time()
                step = -(motions @ solve(damping))
                size = np.linalg.norm(step.reshape(-1, 3), axis=1).max()
                step *= min(1.0, MAX_MOVE / size)
                trial = self.moved(arrangement, step)
                rows, trial_strain = self._rows_and_strain(trial)
                if trial_strain < strain:
                    break
                damping *= 6
            else:
                break
            gain = strain - trial_strain
            arrangement = trial
            damping = max(damping / 5, 1e-9)
            strain = trial_strain
            if self._is_outdated(arrangement):
                self.find_pairs(arrangement)
                rows, strain = self._rows_and_strain(arrangement)
            if gain < CONVERGED * max(1.0, strain) and size < 1e-4:
                break
        return arrangement, self.strain(arrangement)

    def softest_motion(self, arrangement, motions):
        """Return the motion along which the strain curves upwards least.

        Parameters
        ----------
        arrangement : Arrangement
            Where no motion changes the strain at first.
        motions : scipy.sparse.csr_matrix of shape (6 n + 6, m)
            Orthonormal motions (columns) to combine.

        Returns
        -------
        motion : numpy.ndarray of shape (6 n + 6,)
            The step in which the block that moves farthest does so by 1
            angstrom or radian.
        curvature : float
            Second derivative of the strain, for a step of length 1, or 0 if
            it cannot be told from that. The arrangement is no minimum if it is
            negative.

        Raises
        ------
        TimeIsOver
            If a limit was set with :func:`pormake.time_limit.until`.
        """
        self.find_pairs(arrangement)

        def slope(step):
            check_time()
            moved = self.moved(arrangement, motions @ step)
            residuals, jacobian = self.residuals(moved)
            return 2 * (jacobian @ motions).T @ residuals

        steps = CURVATURE_STEP * np.eye(motions.shape[1])
        curvatures = np.array([slope(s) - slope(-s) for s in steps])
        curvatures /= 2 * CURVATURE_STEP
        values, vectors = np.linalg.eigh((curvatures + curvatures.T) / 2)
        motion = motions @ vectors[:, 0]
        farthest = np.linalg.norm(motion.reshape(-1, 3), axis=1).max()
        lowest = float(values[0])
        return motion / farthest, lowest if abs(lowest) > NO_CURVATURE else 0.0

    def lay_hinges(self, arrangement):
        """Turn the atoms with a soft angle towards their neighbors.

        The strain does not depend on it, only where their connection points
        come to lie.
        """
        hinges = self._hinges
        if not len(hinges.bodies):
            return arrangement
        bonds = unit(self._hinge_bonds(arrangement).value).reshape(-1, 2, 3)
        rotations = arrangement.rotations.copy()
        for body, pair in zip(hinges.bodies[::2], bonds, strict=True):
            own = self.directions[body]
            sense = own.sum(axis=0) @ rotations[body]
            rotations[body] = _frame(own, own.sum(axis=0)).T @ _frame(
                pair, sense
            )
        return arrangement._replace(rotations=rotations)

    def placed_blocks(self, arrangement):
        """Return copies of the blocks where an arrangement puts them."""
        placed = []
        for block, start, center, rotation in zip(
            self.blocks,
            self.placed.centers,
            arrangement.centers,
            arrangement.rotations,
            strict=True,
        ):
            copy = block.copy()
            copy.atoms.set_positions(
                (block.atoms.positions - start) @ rotation + center
            )
            placed.append(copy)
        return placed


def _step(linker, directions):
    """Return how far the two connections of a linker run side by side."""
    first, second = linker.connection_points
    along = unit(directions[1] - directions[0])
    span = second - first
    return np.linalg.norm(span - (span @ along) * along)


def _column(rows, start):
    """Return blocks and vectors fixed to them from two columns of a table."""
    return _Ends(
        np.array([row[start] for row in rows], dtype=int),
        np.array([row[start + 1] for row in rows]).reshape(-1, 3),
    )


def _add_twist(rows, axes, first, second):
    """Add the loss of conjugation between planar groups.

    It is ``1 - cos(2 * angle)``, twice the square of the sine.

    Parameters
    ----------
    rows : _Residuals
        Where to add it.
    axes : _Moving
        Directions of the bonds between the groups.
    first, second : _Moving
        Normals of the groups.
    """
    n, m, t = first.value, second.value, axes.value
    weight = 2**0.5
    across = np.cross(n, m)
    rows.add(
        weight * np.einsum("mi,mi->m", t, across)[:, None],
        lambda: (
            axes.through(weight * across[:, None])
            + first.through(weight * np.cross(m, t)[:, None])
            + second.through(weight * np.cross(t, n)[:, None])
        ),
    )


def _add_bends(rows, sums):
    """Add the squared angles by which joints are bent.

    Parameters
    ----------
    rows : _Residuals
        Where to add them.
    sums : _Moving
        Sums of the unit vectors on both sides, which are zero for a straight
        joint. The angle is twice the arcsine of half their length.
    """
    value = sums.value
    squares = np.einsum("mi,mi->m", value, value)
    lengths = np.sqrt(squares)
    small = lengths < 1e-4
    safe = np.where(small, 1.0, lengths)
    scale = np.where(
        small,
        1 + squares / 24,
        2 * np.arcsin(np.clip(lengths / 2, 0, 1)) / safe,
    )
    weight = BEND_WEIGHT**0.5

    def changes():
        cosines = np.sqrt(np.maximum(1 - squares / 4, 1e-12))
        slope = np.where(small, 1 / 12, (1 / cosines - scale) / safe**2)
        matrices = scale[:, None, None] * np.eye(3) + slope[:, None, None] * (
            value[:, :, None] * value[:, None, :]
        )
        return sums.through(weight * matrices)

    rows.add(weight * scale[:, None] * value, changes)


def _add_closeness(rows, apart, limits, weight):
    """Add by how much distances fall below their limits.

    Parameters
    ----------
    rows : _Residuals
        Where to add them.
    apart : _Moving
        Vectors between the atoms.
    limits : numpy.ndarray of shape (m,)
        Distances (angstrom) that are far enough.
    weight : float or numpy.ndarray of shape (m,)
        Factor of the difference.
    """
    distances = np.linalg.norm(apart.value, axis=1)
    close = np.flatnonzero(distances < limits)
    weight = np.broadcast_to(weight, limits.shape)[close]
    apart, distances = apart[close], distances[close]

    def changes():
        outward = apart.value / np.maximum(distances, 1e-9)[:, None]
        return apart.through((-weight[:, None] * outward)[:, None])

    rows.add((weight * (limits[close] - distances))[:, None], changes)


def _cross_matrix(vectors):
    """Return the matrices ``C`` with ``C @ u = cross(vector, u)``."""
    x, y, z = vectors.T
    o = np.zeros(len(vectors))
    rows = [[o, -z, y], [z, o, -x], [-y, x, o]]
    return np.moveaxis(np.array(rows), 2, 0)


def _rotations(turns):
    """Return the rotation matrices of rotation vectors, for row vectors."""
    angles = np.linalg.norm(turns, axis=1)[:, None, None]
    cross = -_cross_matrix(turns)
    return (
        np.eye(3)
        + np.sinc(angles / np.pi) * cross
        + 0.5 * np.sinc(angles / (2 * np.pi)) ** 2 * cross @ cross
    )


def _frame(pair, sense):
    """Return the axes of two directions as rows.

    Parameters
    ----------
    pair : numpy.ndarray of shape (2, 3)
        The directions. The first axis leads from one to the other.
    sense : numpy.ndarray of shape (3,)
        Replaces their sum, the second axis, if they are opposite.
    """
    along = unit(pair[1] - pair[0])
    up = pair.sum(axis=0)
    if np.linalg.norm(up) < 1e-6:
        up = sense - (sense @ along) * along
    up = unit(up)
    return np.array([along, up, np.cross(along, up)])


def _damped_solver(normal, gradient):
    """Return a function that solves the damped normal equations.

    Parameters
    ----------
    normal : scipy.sparse matrix of shape (m, m)
        Product of the Jacobian with itself.
    gradient : numpy.ndarray of shape (m,)
        Right-hand side.

    Returns
    -------
    callable
        Maps the damping to the solution.
    """
    size = len(gradient)
    if size <= MAX_DENSE:
        dense = normal.toarray()
        return lambda damping: scipy.linalg.solve(
            dense + damping * np.eye(size), gradient, assume_a="pos"
        )
    ones = scipy.sparse.identity(size, format="csc")
    return lambda damping: scipy.sparse.linalg.splu(
        (normal + damping * ones).tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    ).solve(gradient)
