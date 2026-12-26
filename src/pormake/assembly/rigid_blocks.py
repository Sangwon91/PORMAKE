"""Move joined building blocks as rigid bodies until their joints fit.

The blocks keep their shape. Each of them can be shifted and turned, and the
cell can be strained, which carries all blocks along. What is made small is
the strain that :func:`pormake.assembly.twist.measure_joints` and
:func:`pormake.assembly.contacts.total_overlap` measure, with the same weights: the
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

Rods and sheets take part, too. Each of them has to repeat along lattice vectors
of the cell, whichever way it runs, so its *periods*, turned with it, have to be
these vectors. This condition counts like a joint, but so much more that joints
cannot move it.

Vectors are rows, so a rotation is applied as ``vector @ rotation``.
"""

import itertools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import ase
import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import ArrayLike, NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import PeriodicBlock
from ..platform.time_limit import check_time
from .contacts import (
    clash_radii,
    has_room,
    pairs_within_two_bonds,
    touching_pairs,
)
from .edge_ends import Block, BlockPoint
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

# Weight of the squared mismatch (angstrom) between the period of a rod or sheet and
# the lattice vectors it runs along. A joint that is stretched by 0.1 angstrom
# changes a period by 0.001 angstrom, which is less than any crystal tells.
PERIOD_WEIGHT = 100 * STRETCH_WEIGHT

# Periods on each side of a rod or sheet in which the surroundings of its
# connection points are looked for. Two bonds do not lead farther.
_REACH = 2

# Overlapping atoms are looked for up to this distance (angstrom) beyond their
# contact, so that the list stays valid for a few steps.
SKIN = 0.8

# They are chosen from a list that reaches this far, which holds for many steps.
# It is not worth its time if distances change by more than this in one of them.
WIDE_SKIN = 3.0
SMALL_DRIFT = 0.8

# Bounds of the search for a minimum: steps, attempts to shorten a step,
# enough to get from the least damping to the most, and the longest step of a
# block (angstrom or radians).
MAX_STEPS = 60
MAX_ATTEMPTS = 20
MAX_MOVE = 0.6

# The search ends when a step lowers the strain by less than this fraction.
CONVERGED = 1e-10

# Where many arrangements are compared, a search also ends when two steps in a row
# lower the strain by less than the first fraction, and when it would take more
# than 20 times as many steps as the last 10 to become as good as another one.
NEARLY_CONVERGED = 1e-6
PACE_STEPS = 10
MAX_PACES = 20

# Step (angstrom, radians) for the differences that tell a curvature.
CURVATURE_STEP = 1e-3

# Curvatures closer to 0 than this are rounding errors.
NO_CURVATURE = 1e-6

# Equations with more unknowns than this are solved as sparse ones.
MAX_DENSE = 400

# Up to this many motions are kept as a full matrix. A symmetry leaves some ten.
MAX_FULL = 200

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

_STRAIN_ROWS = STRAINS.reshape(6, 9)

_UNIT = np.eye(3)

# What each of them adds to the parts of a vector, for vectors as rows.
_STRAINED = STRAINS.transpose(1, 2, 0).reshape(3, 18)

# The matrices of the cross products with the three axes.
_CROSSED = np.array(
    [
        [0, 0, 0, 0, 0, -1, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, -1, 0, 0],
        [0, -1, 0, 1, 0, 0, 0, 0, 0],
    ],
    dtype=float,
)

# The components that follow each one, and those before it.
_NEXT, _LAST = [1, 2, 0], [2, 0, 1]

_STEPS = np.arange(6)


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

    centers: NDArray[np.float64]
    rotations: NDArray[np.float64]
    cell: NDArray[np.float64]


class Path(NamedTuple):
    """The way from an arrangement to one of less strain.

    Attributes
    ----------
    arrangement : Arrangement
        Where it ends.
    strains : list of float
        The strain at first and after every step.
    is_done : bool
        Whether more steps would change nothing worth it.
    """

    arrangement: Arrangement
    strains: list[float]
    is_done: bool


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

    bodies: NDArray[np.int64]
    vectors: NDArray[np.float64]


#: A block and a vector in its frame.
type _Fixed = tuple[int, NDArray[np.float64]]


@dataclass(frozen=True, slots=True)
class _Joints:
    """The joints between blocks that are no hinges.

    Attributes
    ----------
    first, second : _Ends
        The connection points on both sides.
    inward, outward : _Ends
        The directions to these from the atoms they are attached to.
    images : numpy.ndarray of int, shape (m, 3)
        Lattice translations of the second side.
    """

    first: _Ends
    second: _Ends
    inward: _Ends
    outward: _Ends
    images: NDArray[np.int64]


class _CloseAtoms(NamedTuple):
    """Two atoms whose distance across a joint counts.

    Attributes
    ----------
    first, second : tuple of int and numpy.ndarray
        The vectors to them from the connection points of their blocks.
    span : tuple of int and numpy.ndarray
        The vector between these points, and the block that it turns with.
    limit : float
        The distance (angstrom) that is far enough.
    """

    first: _Fixed
    second: _Fixed
    span: _Fixed
    limit: float


@dataclass(frozen=True, slots=True)
class _Contacts:
    """All :class:`_CloseAtoms` across joints, one array for each attribute."""

    first: _Ends
    second: _Ends
    span: _Ends
    limits: NDArray[np.float64]


#: Gives the vectors of one of the parts of a :class:`_Table` in space, or only
#: those with some numbers.
type Turned = Callable[..., _Moving]


class _Table:
    """Vectors fixed to blocks, turned all at once.

    Parameters
    ----------
    parts : list of _Ends
        The vectors of each kind of interaction.
    offset : int
        The motion that turns the first block.
    """

    def __init__(self, parts: list[_Ends], offset: int) -> None:
        """Put all vectors below each other."""
        self.bodies = np.concatenate([p.bodies for p in parts])
        self.vectors = np.concatenate([p.vectors for p in parts])
        self.motions = offset + 3 * self.bodies
        ends = np.cumsum([0, *(len(p.bodies) for p in parts)]).tolist()
        self._rows = {
            id(part): slice(*rows)
            for part, rows in zip(parts, itertools.pairwise(ends), strict=True)
        }

    def turned(self, arrangement: Arrangement) -> Turned:
        """Return a function that gives the vectors of a part in space."""
        rotations = arrangement.rotations[self.bodies]
        values = np.einsum("mi,mij->mj", self.vectors, rotations)

        def of(part: _Ends, chosen: NDArray[np.int64] | None = None) -> _Moving:
            rows = self._rows[id(part)]
            value, motions = values[rows], self.motions[rows]
            if chosen is not None:
                value, motions = value[chosen], motions[chosen]
            return _spinning(value, motions)

        return of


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

    bodies: NDArray[np.int64]
    own_points: NDArray[np.int64]
    arms: NDArray[np.float64]
    cosines: NDArray[np.float64]
    points: _Ends
    directions: _Ends
    images: NDArray[np.int64]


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

    hinges: NDArray[np.int64]
    first: _Ends
    second: _Ends


class _Pairs(NamedTuple):
    """Atoms that touch or may do so soon.

    Attributes
    ----------
    first, second : numpy.ndarray of int, shape (m,)
        The atoms of each pair, which is listed once.
    images : numpy.ndarray of int, shape (m, 3)
        Lattice translations of the second one.
    sums : numpy.ndarray of shape (m,)
        The smallest distances that are tolerated.
    positions : numpy.ndarray of shape (n_atoms, 3)
        Where all atoms were when the list was made.
    cell : numpy.ndarray of shape (3, 3)
        The cell then.
    skin : float
        How much farther (angstrom) than their contact the atoms were at most.
    """

    first: NDArray[np.int64]
    second: NDArray[np.int64]
    images: NDArray[np.int64]
    sums: NDArray[np.float64]
    positions: NDArray[np.float64]
    cell: NDArray[np.float64]
    skin: float


#: The first of some motions, shape (m,), and the derivatives of ``m`` vectors
#: with respect to it and the following ones, shape (m, r, k). A number stands
#: for this multiple of the unit matrix.
type Change = tuple[NDArray[np.int64], NDArray[np.float64] | float]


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
    changes : list of (numpy.ndarray, numpy.ndarray or float)
        First motion, shape (m,), and derivative with respect to it and the
        following ones, shape (m, 3, k). A number stands for this multiple of
        the unit matrix.
    """

    def __init__(
        self,
        value: NDArray[np.float64],
        find_changes: Callable[[], list[Change]],
    ) -> None:
        """Remember how to find the changes."""
        self.value = value
        self._find_changes = find_changes

    @cached_property
    def changes(self) -> list[Change]:
        """Derivatives with respect to the motions."""
        return self._find_changes()

    def __add__(self, other: "_Moving") -> "_Moving":
        """Return the sums of two lists of vectors."""
        return _Moving(
            self.value + other.value, lambda: self.changes + other.changes
        )

    def __neg__(self) -> "_Moving":
        """Return the opposite vectors."""
        return _Moving(-self.value, lambda: self.scaled(-1.0))

    def __sub__(self, other: "_Moving") -> "_Moving":
        """Return the differences of two lists of vectors."""
        return _Moving(
            self.value - other.value,
            lambda: self.changes + other.scaled(-1.0),
        )

    def __getitem__(self, rows: slice | NDArray[np.int64]) -> "_Moving":
        """Return some of the vectors."""
        return _Moving(
            self.value[rows],
            lambda: [
                (c[rows], d if isinstance(d, float) else d[rows])
                for c, d in self.changes
            ],
        )

    def scaled(self, factor: float) -> list[Change]:
        """Return the changes of a multiple of the vectors."""
        return [(c, factor * d) for c, d in self.changes]

    def through(self, matrices: NDArray[np.float64]) -> list[Change]:
        """Return the changes of a function of the vectors.

        Parameters
        ----------
        matrices : numpy.ndarray of shape (m, r, 3)
            Its derivative with respect to each vector.
        """
        return [
            (c, matrices * d if isinstance(d, float) else matrices @ d)
            for c, d in self.changes
        ]

    def cross(self, other: "_Moving") -> "_Moving":
        """Return the cross products with other vectors."""
        return _Moving(
            _cross(self.value, other.value),
            lambda: (
                self.through(-_cross_matrix(other.value))
                + other.through(_cross_matrix(self.value))
            ),
        )

    def normalized(self) -> "_Moving":
        """Return the directions of the vectors."""
        lengths = _lengths(self.value)
        value = self.value / lengths[:, None]

        def changes() -> list[Change]:
            across = _UNIT - value[:, :, None] * value[:, None, :]
            return self.through(across / lengths[:, None, None])

        return _Moving(value, changes)


class _Residuals:
    """Collects residuals and their derivatives."""

    def __init__(self, n_motions: int) -> None:
        """Start without any row."""
        self.n_motions = n_motions
        self.values: list[NDArray[np.float64]] = []
        self.changes: list[Callable[[], list[Change]]] = []

    def add(
        self, values: NDArray[np.float64], changes: Callable[[], list[Change]]
    ) -> None:
        """Append residuals.

        Parameters
        ----------
        values : numpy.ndarray of shape (m, r)
            ``r`` residuals for each of ``m`` interactions.
        changes : callable
            Returns their derivatives as a list of the first motion, shape
            (m,), and derivatives for it and the following ones, shape
            (m, r, k). A number stands for this multiple of the unit matrix.
        """
        if values.size:
            self.values.append(values)
            self.changes.append(changes)

    def strain(self) -> float:
        """Return the sum of the squares of all residuals."""
        return float(sum(np.vdot(v, v) for v in self.values))

    def vector(self) -> NDArray[np.float64]:
        """Return all residuals."""
        return np.concatenate([np.zeros(0), *(v.ravel() for v in self.values)])

    def jacobian(self) -> scipy.sparse.csr_matrix:
        """Return their derivatives as a sparse matrix.

        A motion can appear twice in a row, and both entries count.
        """
        entries, columns = [np.zeros(0)], [np.zeros(0, np.int32)]
        sizes = [np.zeros(1, np.int32)]
        for values, changes in zip(self.values, self.changes, strict=True):
            (m, r), parts, motions = values.shape, [], []
            for first, derivative in changes():
                if isinstance(derivative, float):
                    derivative = np.tile(derivative * _UNIT, (m, 1, 1))
                parts.append(derivative)
                motions.append(first[:, None] + _STEPS[: derivative.shape[2]])
            blocks = np.concatenate(parts, axis=2)
            entries.append(blocks.ravel())
            row = np.concatenate(motions, axis=1)
            columns.append(np.repeat(row, r, axis=0).ravel())
            sizes.append(np.full(m * r, blocks.shape[2], np.int32))
        starts = np.cumsum(np.concatenate(sizes), dtype=np.int32)
        return scipy.sparse.csr_matrix(
            (
                np.concatenate(entries),
                np.concatenate(columns).astype(np.int32),
                starts,
            ),
            shape=(len(starts) - 1, self.n_motions),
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
    periods : list of array_like of int, shape (d, 3), optional
        For every block the lattice translations along which it repeats: none for
        a ``BuildingBlock``, one or two for a ``PeriodicBlock``, in the order of its
        lattice vectors. Its connection points have to lie next to the atoms
        that hold them.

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

    def __init__(
        self,
        blocks: Sequence[Block],
        joints: ArrayLike,
        cell: ArrayLike,
        periods: Sequence[ArrayLike] | None = None,
    ) -> None:
        """Collect the interactions of all blocks."""
        self.blocks = blocks
        self.periods = [
            np.asarray(rows, dtype=int).reshape(-1, 3)
            for rows in (periods or [()] * len(blocks))
        ]
        table = np.asarray(joints, dtype=int).reshape(-1, 7)
        self.first, self.second = table[:, :2], table[:, 2:4]
        self.images = table[:, 4:]
        self.n = len(blocks)
        self.n_motions = 6 * self.n + 6
        self.min_volume = 0.0
        self.clearance = 1.0

        # Blocks of a type are copies of each other, but turned.
        self.groups = [connection_groups(_surroundings(b)) for b in blocks]
        self.directions = [
            unit(b.connection_points - b.atoms.positions[g.attached])
            for b, g in zip(blocks, self.groups, strict=True)
        ]
        self._first_points = np.cumsum([0, *map(len, self.directions)])[:-1]
        self._find_linkers()
        centers = np.array(
            [
                self._real_positions(b)[0]
                if hinge
                else b.connection_points.mean(axis=0)
                for b, hinge in zip(blocks, self.hinges, strict=True)
            ]
        )
        self.points = [
            b.connection_points - c
            for b, c in zip(blocks, centers, strict=True)
        ]
        self.placed = Arrangement(
            centers,
            np.tile(_UNIT, (self.n, 1, 1)),
            np.array(cell, dtype=float),
        )
        self._collect_atoms(centers)
        self._collect_periods()
        self._collect_twists()
        self._collect_hinge_twists()
        self.set_shapes(self.points, self.directions)
        self._pairs: _Pairs | None = None
        self._wide_pairs: _Pairs | None = None
        # The arrangement whose positions were asked for last, and these.
        self._latest: tuple[Arrangement, NDArray[np.float64]] | None = None

    @staticmethod
    def _real_positions(
        block: Block,
    ) -> NDArray[np.float64]:
        """Return the positions of the atoms without connection points."""
        real: NDArray[np.float64] = block.atoms.positions[
            block.atoms.numbers != 0
        ]
        return real

    def _find_linkers(self) -> None:
        """Tell straight, bent, stepped and one-atomic linkers apart."""
        self.linkers = np.array(
            [
                b.n_connection_points == 2 and not len(rows)
                for b, rows in zip(self.blocks, self.periods, strict=True)
            ]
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
                linker and isinstance(b, BuildingBlock) and is_straight(b)
                for linker, b in zip(self.linkers, self.blocks, strict=True)
            ]
        )

    def set_shapes(
        self,
        points: list[NDArray[np.float64]],
        directions: list[NDArray[np.float64]],
    ) -> None:
        """Replace the connection points that the joints refer to.

        Blocks from crystals are not quite as symmetric as their type. A
        symmetric structure is found with symmetric shapes.

        Parameters
        ----------
        points, directions : list of numpy.ndarray of shape (k, 3)
            In the form of the attributes with these names.
        """

        starts = self._first_points
        all_points = np.concatenate(points)
        all_directions = np.concatenate(directions)

        def ends(
            sides: NDArray[np.int64], vectors: NDArray[np.float64]
        ) -> _Ends:
            return _Ends(
                sides[:, 0], vectors[starts[sides[:, 0]] + sides[:, 1]]
            )

        hinged = self.hinges[self.first[:, 0]] | self.hinges[self.second[:, 0]]
        first, second = self.first[~hinged], self.second[~hinged]
        self._joints = joints = _Joints(
            ends(first, all_points),
            ends(second, all_points),
            ends(first, all_directions),
            ends(second, all_directions),
            self.images[~hinged],
        )

        # The hinge comes first. Both of its joints are next to each other.
        turned = self.hinges[self.second[hinged, 0]][:, None]
        hinge = np.where(turned, self.second[hinged], self.first[hinged])
        other = np.where(turned, self.first[hinged], self.second[hinged])
        images = np.where(turned, -self.images[hinged], self.images[hinged])
        order = np.lexsort(hinge.T[::-1])
        hinge, other, images = hinge[order], other[order], images[order]
        start = starts[hinge[::2, 0]]
        self._hinges = _Hinges(
            hinge[:, 0],
            hinge[:, 1],
            _lengths(ends(hinge, all_points).vectors),
            np.einsum(
                "mi,mi->m", all_directions[start], all_directions[start + 1]
            ),
            ends(other, all_points),
            ends(other, all_directions),
            images,
        )
        self._turning = _Table(
            [
                joints.first,
                joints.second,
                joints.inward,
                joints.outward,
                self._hinges.points,
                self._hinges.directions,
                *self._planes,
                self._contacts.first,
                self._contacts.second,
                self._contacts.span,
                self._planes_across.first,
                self._planes_across.second,
                self._contacts_across.first,
                self._contacts_across.second,
                self._planes_beside[1],
                self._repeats[0],
            ],
            3 * self.n,
        )

    def _collect_atoms(self, centers: NDArray[np.float64]) -> None:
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
        bonds = np.vstack(
            [i[b.bonds] for b, i in zip(self.blocks, index, strict=True)]
        )
        ahead = np.vstack(
            [
                bond_steps(b) @ rows
                for b, rows in zip(self.blocks, self.periods, strict=True)
            ]
        )
        kept = (bonds >= 0).all(axis=1)
        bonds, ahead = bonds[kept], ahead[kept]
        between = [
            [index[b][self.groups[b].attached[p]] for b, p in (first, second)]
            for first, second in zip(self.first, self.second, strict=True)
        ]
        near = pairs_within_two_bonds(
            np.vstack([bonds, np.reshape(between, (-1, 2))]).astype(int),
            np.vstack([ahead, self.images]),
        )
        codes = self._pair_codes(near[:, 0], near[:, 1], near[:, 2:])
        # The last one is larger than any other, so there always is a next one.
        self._near = np.append(np.unique(codes), np.iinfo(np.int64).max)

    def _collect_periods(self) -> None:
        """List the lattice vectors that rods and sheets run along."""
        bodies = np.repeat(np.arange(self.n), [len(p) for p in self.periods])
        vectors = [
            b.lattice for b in self.blocks if isinstance(b, PeriodicBlock)
        ]
        self._repeats = (
            _Ends(bodies, np.vstack([np.zeros((0, 3)), *vectors])),
            np.vstack(self.periods),
        )

    def _inside(
        self, bodies: NDArray[np.int64], images: NDArray[np.int64]
    ) -> NDArray[np.bool_]:
        """Return whether lattice translations map blocks onto themselves.

        Parameters
        ----------
        bodies : numpy.ndarray of int, shape (m,)
        images : numpy.ndarray of int, shape (m, 3)
        """
        inside = np.zeros(len(bodies), dtype=bool)
        for body in np.unique(self._repeats[0].bodies).tolist():
            rows = np.flatnonzero(bodies == body)
            steps = images[rows] @ np.linalg.pinv(self.periods[body])
            left = np.rint(steps) @ self.periods[body] - images[rows]
            inside[rows] = (np.abs(left) < 1e-6).all(axis=1)
        return inside

    # --- Twist and contacts across a joint ---------------------------------

    def _collect_twists(self) -> None:
        """List the planar groups and atoms that face each other at joints."""
        planes: list[tuple[_Fixed, ...]] = []
        contacts: list[_CloseAtoms] = []
        for a, b, axis, span in self._facing():
            normals = [(k, self.groups[k].normals[p]) for k, p in (a, b)]
            if all(normal.any() for _, normal in normals):
                planes.append((*normals, *self._halves_of_axis(a, b, axis)))
            contacts += self._close_atoms(a, b, axis, span)
        #: The normals on both sides, and the two halves of the axis.
        self._planes = [_fixed([row[k] for row in planes]) for k in range(4)]
        self._contacts = _Contacts(
            _fixed([pair.first for pair in contacts]),
            _fixed([pair.second for pair in contacts]),
            _fixed([pair.span for pair in contacts]),
            np.array([pair.limit for pair in contacts]),
        )

    def _halves_of_axis(
        self, a: BlockPoint, b: BlockPoint, axis: int | None
    ) -> tuple[_Fixed, _Fixed]:
        """Return two vectors whose sum is the axis of a joint.

        It is that of its linker. Without a linker it is the mean of the
        directions of both sides.
        """
        if axis is not None:
            return (axis, self._axis(axis) / 2), (axis, self._axis(axis) / 2)
        return (
            (a[0], self.directions[a[0]][a[1]] / 2),
            (b[0], -self.directions[b[0]][b[1]] / 2),
        )

    def _collect_hinge_twists(self) -> None:
        """List what faces each other around the atoms with a soft angle.

        The planes of both neighbors are compared across an atom that is
        nearly on the line between them. Otherwise each of them is compared
        with the plane of the two bonds of the atom.
        """
        others = self._other_ends()
        planes: list[tuple[int, _Fixed, _Fixed]] = []
        contacts: list[tuple[int, _CloseAtoms]] = []
        beside: list[tuple[int, _Fixed]] = []
        for hinge, body in enumerate(np.flatnonzero(self.hinges).tolist()):
            a, b = others[body, 0], others[body, 1]
            normals = [
                (k, self.groups[k].normals[p])
                for k, p in (a, b)
                if self.groups[k].normals[p].any()
            ]
            if not self._straight[body]:
                beside += [(hinge, normal) for normal in normals]
                continue
            if len(normals) == 2:
                planes.append((hinge, normals[0], normals[1]))
            contacts += [
                (hinge, pair)
                for pair in self._close_atoms(a, b, None, np.zeros(3))
            ]

        self._planes_across = _AcrossHinges(
            np.array([hinge for hinge, _, _ in planes], dtype=int),
            _fixed([first for _, first, _ in planes]),
            _fixed([second for _, _, second in planes]),
        )
        self._contacts_across = _AcrossHinges(
            np.array([hinge for hinge, _ in contacts], dtype=int),
            _fixed([pair.first for _, pair in contacts]),
            _fixed([pair.second for _, pair in contacts]),
        )
        self._reach_across = np.array([pair.limit for _, pair in contacts])
        self._planes_beside = (
            np.array([hinge for hinge, _ in beside], dtype=int),
            _fixed([normal for _, normal in beside]),
        )

    def _other_ends(self) -> dict[BlockPoint, BlockPoint]:
        """Return what is joined to each connection point of a block."""
        ends = {}
        for a, b in zip(
            map(tuple, self.first.tolist()),
            map(tuple, self.second.tolist()),
            strict=True,
        ):
            ends[a], ends[b] = b, a
        return ends

    def _axis(self, linker: int) -> NDArray[np.float64]:
        """Return the direction between the connection points of a linker."""
        first, second = self.points[linker]
        return unit(second - first)

    def _facing(
        self,
    ) -> Iterator[
        tuple[BlockPoint, BlockPoint, int | None, NDArray[np.float64]]
    ]:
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
            left, right = others.get((k, 0)), others.get((k, 1))
            if left is None or right is None:
                continue
            if not (self.hinges[left[0]] or self.hinges[right[0]]):
                yield left, right, k, self.points[k][1] - self.points[k][0]

    def _close_atoms(
        self,
        a: BlockPoint,
        b: BlockPoint,
        axis: int | None,
        span: NDArray[np.float64],
    ) -> list[_CloseAtoms]:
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
                    _CloseAtoms(
                        (a[0], first.vectors[a[1]][i]),
                        (b[0], second.vectors[b[1]][k]),
                        (a[0] if axis is None else axis, span),
                        sum(VDW_RADII[z] for z in numbers),
                    )
                )
        return pairs

    # --- Residuals ----------------------------------------------------------

    def _between(
        self,
        first: NDArray[np.int64],
        second: NDArray[np.int64],
        images: NDArray[np.int64],
        arrangement: Arrangement,
    ) -> _Moving:
        """Return the vectors between the centers of two blocks."""
        centers, _, cell = arrangement
        value = centers[second] + images @ cell - centers[first]
        return _Moving(
            value,
            lambda: [
                (3 * second, 1.0),
                (3 * first, -1.0),
                (
                    np.full(len(value), 6 * self.n),
                    (value @ _STRAINED).reshape(-1, 3, 6),
                ),
            ],
        )

    def residuals(
        self, arrangement: Arrangement
    ) -> tuple[NDArray[np.float64], scipy.sparse.csr_matrix]:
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

    def _rows(self, arrangement: Arrangement) -> _Residuals:
        """Collect the residuals of all interactions."""
        rows = _Residuals(self.n_motions)
        turned = self._turning.turned(arrangement)
        self._add_joints(rows, arrangement, turned)
        self._add_periods(rows, arrangement, turned)
        if len(self._hinges.bodies):
            bonds = self._hinge_bonds(arrangement, turned)
            self._add_hinges(rows, bonds, turned)
            self._add_hinge_twists(rows, bonds, turned)
        self._add_planes(rows, turned)
        self._add_contacts(rows, turned)
        if self._pairs is not None:
            self._add_overlaps(rows, arrangement)
        self._add_shortfall(rows, arrangement)
        return rows

    def _add_joints(
        self, rows: _Residuals, arrangement: Arrangement, turned: Turned
    ) -> None:
        """Add the gap and the bend of the joints between rigid blocks."""
        joints = self._joints
        if not len(joints.images):
            return
        gap = (
            self._between(
                joints.first.bodies,
                joints.second.bodies,
                joints.images,
                arrangement,
            )
            + turned(joints.second)
            - turned(joints.first)
        )
        weight = STRETCH_WEIGHT**0.5
        rows.add(weight * gap.value, lambda: gap.scaled(weight))
        _add_bends(rows, turned(joints.inward) + turned(joints.outward))

    def _add_periods(
        self, rows: _Residuals, arrangement: Arrangement, turned: Turned
    ) -> None:
        """Add how far rods and sheets miss the lattice they run along."""
        vectors, images = self._repeats
        if not len(images):
            return
        along = images @ arrangement.cell
        lattice = _Moving(
            along,
            lambda: [
                (
                    np.full(len(along), 6 * self.n),
                    (along @ _STRAINED).reshape(-1, 3, 6),
                )
            ],
        )
        misfit = turned(vectors) - lattice
        weight = PERIOD_WEIGHT**0.5
        rows.add(weight * misfit.value, lambda: misfit.scaled(weight))

    def _hinge_bonds(self, arrangement: Arrangement, turned: Turned) -> _Moving:
        """Return the vectors from the hinges to their neighbors' points."""
        hinges = self._hinges
        return self._between(
            hinges.bodies, hinges.points.bodies, hinges.images, arrangement
        ) + turned(hinges.points)

    def _add_hinges(
        self, rows: _Residuals, bonds: _Moving, turned: Turned
    ) -> None:
        """Add the bonds and the angles of atoms with a soft angle."""
        hinges = self._hinges
        weight = STRETCH_WEIGHT**0.5
        arms = bonds.normalized()
        rows.add(
            weight * (_lengths(bonds.value) - hinges.arms)[:, None],
            lambda: bonds.through(weight * arms.value[:, None]),
        )
        _add_bends(rows, arms + turned(hinges.directions))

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

    def _add_hinge_twists(
        self, rows: _Residuals, bonds: _Moving, turned: Turned
    ) -> None:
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
                turned(pairs.first),
                turned(pairs.second),
            )
        pairs = self._contacts_across
        if len(pairs.hinges):
            apart = (
                spans[pairs.hinges] + turned(pairs.second) - turned(pairs.first)
            )
            _add_closeness(
                rows,
                apart.value,
                self._reach_across,
                CONTACT_WEIGHT**0.5,
                lambda close: apart[close],
            )
        hinges, normals = self._planes_beside
        if len(hinges):
            arms = bonds.normalized()
            _add_twist(
                rows,
                spans[hinges].normalized(),
                turned(normals),
                arms[::2].cross(arms[1::2])[hinges],
            )

    def _add_planes(self, rows: _Residuals, turned: Turned) -> None:
        """Add the loss of conjugation between twisted planar groups."""
        if len(self._planes[0].bodies):
            first, second, *halves = map(turned, self._planes)
            _add_twist(rows, halves[0] + halves[1], first, second)

    def _add_contacts(self, rows: _Residuals, turned: Turned) -> None:
        """Add atoms that come too close to each other across a joint."""
        contacts, limits = self._contacts, self._contacts.limits
        if not len(limits):
            return
        ends = contacts.first, contacts.second, contacts.span
        first, second, span = (turned(end).value for end in ends)

        def moving(close: NDArray[np.int64]) -> _Moving:
            first, second, span = (turned(end, close) for end in ends)
            return second + span - first

        _add_closeness(
            rows, second + span - first, limits, CONTACT_WEIGHT**0.5, moving
        )

    def _add_overlaps(self, rows: _Residuals, arrangement: Arrangement) -> None:
        """Add the overlap between atoms anywhere in the structure."""
        assert self._pairs is not None
        first, second, images, sums = self._pairs[:4]
        positions = self.positions(arrangement)
        bodies = self.atoms.bodies

        def moving(close: NDArray[np.int64]) -> _Moving:
            a, b = first[close], second[close]
            between = self._between(
                bodies[a], bodies[b], images[close], arrangement
            )
            arms = [
                _spinning(
                    positions[k] - arrangement.centers[bodies[k]],
                    3 * (self.n + bodies[k]),
                )
                for k in (a, b)
            ]
            return between + arms[1] - arms[0]

        apart = positions[second] - positions[first] + images @ arrangement.cell
        limits = self.clearance * sums
        _add_closeness(rows, apart, limits, CLASH_WEIGHT**0.5 / limits, moving)

    def _add_shortfall(
        self, rows: _Residuals, arrangement: Arrangement
    ) -> None:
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

    def positions(self, arrangement: Arrangement) -> NDArray[np.float64]:
        """Return the positions of all atoms without connection points."""
        # The same ones are often asked for again.
        if self._latest is not None and self._latest[0] is arrangement:
            return self._latest[1]
        centers, rotations, _ = arrangement
        bodies = self.atoms.bodies
        positions: NDArray[np.float64] = centers[bodies] + np.einsum(
            "mi,mij->mj", self.atoms.vectors, rotations[bodies]
        )
        self._latest = arrangement, positions
        return positions

    def find_pairs(self, arrangement: Arrangement) -> bool:
        """List the atoms that touch or nearly do.

        Returns
        -------
        bool
            Whether the cell has room for the atoms at all.
        """
        positions, cell = self.positions(arrangement), arrangement.cell
        latest, self._pairs = self._pairs, None
        if not has_room(len(positions), cell):
            return False
        if not self.clearance:
            return True
        # A list that reaches far is worth its time once atoms move little.
        drift = np.inf if latest is None else self._drift(latest, arrangement)
        first, second, images, sums = self._near_pairs(
            arrangement, WIDE_SKIN if drift < SMALL_DRIFT else SKIN
        )
        apart = positions[second] - positions[first] + images @ cell
        close = np.flatnonzero(
            np.einsum("mi,mi->m", apart, apart) < (sums + SKIN) ** 2
        )
        pairs = first[close], second[close], images[close], sums[close]
        self._pairs = _Pairs(*pairs, positions, cell, SKIN)
        return True

    def _near_pairs(
        self, arrangement: Arrangement, skin: float
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.int64],
        NDArray[np.float64],
    ]:
        """List the atoms that may touch before they have moved far.

        Searching the whole cell takes much longer than looking through a list
        that reaches far, which stays valid for many steps.

        Parameters
        ----------
        arrangement : Arrangement
            Where the blocks are.
        skin : float
            How much farther (angstrom) than their contact atoms may be if a
            new list is needed.

        Returns
        -------
        first, second : numpy.ndarray of int, shape (m,)
        images : numpy.ndarray of int, shape (m, 3)
        sums : numpy.ndarray of shape (m,)
            The smallest distances that are tolerated.
        """
        wide = self._wide_pairs
        if wide and self._drift(wide, arrangement) < wide.skin - SKIN:
            return wide[:4]
        positions, cell = self.positions(arrangement), arrangement.cell
        first, second, _, images = touching_pairs(
            positions, cell, self._radii + skin / 2, once=True
        )
        bodies = self.atoms.bodies
        keep = (bodies[first] != bodies[second]) | images.any(axis=1)
        codes = self._pair_codes(first, second, images)
        # Looking them up in a sorted list is faster than numpy.isin.
        places = np.searchsorted(self._near, codes)
        keep &= self._near[places] != codes
        if len(self._repeats[1]):
            # A rod does not overlap with itself further on.
            same = np.flatnonzero(keep & (bodies[first] == bodies[second]))
            keep[same] = ~self._inside(bodies[first[same]], images[same])
        first, second, images = first[keep], second[keep], images[keep]
        sums = self._radii[first] + self._radii[second]
        pairs = _Pairs(first, second, images, sums, positions, cell, skin)
        if skin > SKIN:
            self._wide_pairs = pairs
        return pairs[:4]

    def closest(self, arrangement: Arrangement) -> float:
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
        assert self._pairs is not None
        first, second, images, sums, positions, cell, _ = self._pairs
        apart = positions[second] + images @ cell - positions[first]
        return float(np.min(_lengths(apart) / sums, initial=np.inf))

    def _pair_codes(
        self,
        first: NDArray[np.int64],
        second: NDArray[np.int64],
        images: NDArray[np.int64],
    ) -> NDArray[np.int64]:
        """Return an integer for each pair of atoms and lattice translation.

        Only translations by up to 511 cells differ, which is far more than
        any two neighbors are apart.
        """
        # The default integers of some platforms are too short.
        strides = np.array([1 << 20, 1 << 10, 1], dtype=np.int64)
        pairs = first.astype(np.int64) * len(self.numbers) + second
        codes: NDArray[np.int64] = pairs * (1 << 30) + (images + 512) @ strides
        return codes

    def _drift(self, pairs: _Pairs, arrangement: Arrangement) -> float:
        """Return by how much distances can have changed since a list was made.

        Parameters
        ----------
        pairs : _Pairs
            The list. Only distances that it reaches to are looked at.
        arrangement : Arrangement
            Where the blocks are now.
        """
        # What all atoms do together with the cell changes a distance by no
        # larger fraction than the strain.
        strain = np.linalg.solve(pairs.cell, arrangement.cell)
        moved = self.positions(arrangement) - pairs.positions @ strain
        moved -= moved.mean(axis=0)
        stretch = np.linalg.norm(strain - _UNIT)
        reach = 2 * self._radii.max() + pairs.skin
        return float(2 * _lengths(moved).max() + stretch * reach)

    def _is_outdated(self, arrangement: Arrangement) -> bool:
        """Return whether atoms may touch that are not in the list of pairs."""
        if not self.clearance:
            return False
        if self._pairs is None:
            return True
        beyond = (self.clearance - 1) * 2 * self._radii.max()
        return bool(self._drift(self._pairs, arrangement) > SKIN - beyond)

    # --- Relaxation ---------------------------------------------------------

    def strain(self, arrangement: Arrangement) -> float:
        """Return the strain of an arrangement, infinite without room."""
        if not self.find_pairs(arrangement):
            return np.inf
        return self._rows(arrangement).strain()

    def moved(
        self, arrangement: Arrangement, step: NDArray[np.float64]
    ) -> Arrangement:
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
        strain = _UNIT + (step[-6:] @ _STRAIN_ROWS).reshape(3, 3)
        return Arrangement(
            centers @ strain + shifts,
            rotations @ _rotations(turns),
            cell @ strain,
        )

    def relax(
        self,
        arrangement: Arrangement,
        motions: scipy.sparse.csr_matrix | None = None,
        steps: int = MAX_STEPS,
    ) -> tuple[Arrangement, float]:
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
            If a limit was set with :func:`pormake.platform.time_limit.until`.
        """
        path = self.descend(arrangement, motions, steps)
        return path.arrangement, path.strains[-1]

    def descend(
        self,
        arrangement: Arrangement,
        motions: scipy.sparse.csr_matrix | None,
        steps: int,
        goal: float | None = None,
    ) -> Path:
        """Lower the strain of an arrangement, exactly or as far as worth it.

        Parameters
        ----------
        arrangement, motions, steps
            As for :meth:`relax`.
        goal : float, optional
            Strain that another arrangement has already. If it is given, the
            search ends where little changes any more, or where it will not
            come down to this strain.

        Returns
        -------
        Path
        """
        motions = self._prepared(motions)
        damping = 1e-2
        self.find_pairs(arrangement)
        rows = self._rows(arrangement)
        strains = [rows.strain()]
        for _ in range(steps):
            strain = strains[-1]
            reduced = rows.jacobian() @ motions
            gradient = reduced.T @ rows.vector()
            if np.abs(gradient).max() < 1e-9:
                return Path(arrangement, strains, True)
            solve = _damped_solver(reduced.T @ reduced, gradient)
            least = CONVERGED * max(1.0, strain)
            for _ in range(MAX_ATTEMPTS):
                check_time()
                amounts = solve(damping)
                # By how much the strain would fall if it were a parabola. At a
                # minimum no shorter step is worth trying.
                if amounts @ (gradient + damping * amounts) < least:
                    return Path(arrangement, strains, True)
                step = -(motions @ amounts)
                size = _lengths(step.reshape(-1, 3)).max()
                step *= min(1.0, MAX_MOVE / size)
                trial = self.moved(arrangement, step)
                rows = self._rows(trial)
                strain = rows.strain()
                if strain < strains[-1]:
                    break
                damping *= 6
            else:
                return Path(arrangement, strains, True)
            gain = strains[-1] - strain
            arrangement = trial
            damping = max(damping / 5, 1e-9)
            if self._is_outdated(arrangement):
                self.find_pairs(arrangement)
                rows = self._rows(arrangement)
                strain = rows.strain()
            strains.append(strain)
            if gain < least and size < 1e-4:
                return Path(arrangement, strains, True)
            if goal is not None and _is_enough(strains, goal):
                return Path(arrangement, strains, True)
        return Path(arrangement, strains, False)

    def _prepared(
        self, motions: scipy.sparse.csr_matrix | None
    ) -> NDArray[np.float64] | scipy.sparse.csr_matrix:
        """Return motions as a full matrix if they are few, else as sparse."""
        if motions is None:
            return scipy.sparse.identity(self.n_motions, format="csr")
        if motions.shape[1] <= MAX_FULL:
            return motions.toarray()
        return scipy.sparse.csr_matrix(motions)

    def softest_motion(
        self, arrangement: Arrangement, motions: scipy.sparse.csr_matrix
    ) -> tuple[NDArray[np.float64], float]:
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
            If a limit was set with :func:`pormake.platform.time_limit.until`.
        """
        self.find_pairs(arrangement)
        motions = self._prepared(motions)

        def slope(motion: NDArray[np.float64]) -> NDArray[np.float64]:
            check_time()
            residuals, jacobian = self.residuals(
                self.moved(arrangement, motion)
            )
            slopes: NDArray[np.float64] = 2 * (
                motions.T @ (jacobian.T @ residuals)
            )
            return slopes

        if scipy.sparse.issparse(motions):
            steps = (CURVATURE_STEP * motions).T.toarray()
        else:
            steps = CURVATURE_STEP * motions.T
        curvatures = np.array([slope(s) - slope(-s) for s in steps])
        curvatures /= 2 * CURVATURE_STEP
        values, vectors = np.linalg.eigh((curvatures + curvatures.T) / 2)
        motion = motions @ vectors[:, 0]
        farthest = np.linalg.norm(motion.reshape(-1, 3), axis=1).max()
        lowest = float(values[0])
        return motion / farthest, lowest if abs(lowest) > NO_CURVATURE else 0.0

    def lay_hinges(self, arrangement: Arrangement) -> Arrangement:
        """Turn the atoms with a soft angle towards their neighbors.

        The strain does not depend on it, only where their connection points
        come to lie.
        """
        hinges = self._hinges
        if not len(hinges.bodies):
            return arrangement
        turned = self._turning.turned(arrangement)
        bonds = unit(self._hinge_bonds(arrangement, turned).value)
        rotations = arrangement.rotations.copy()
        for body, pair in zip(
            hinges.bodies[::2], bonds.reshape(-1, 2, 3), strict=True
        ):
            own = self.directions[body]
            sense = own.sum(axis=0) @ rotations[body]
            rotations[body] = _frame(own, own.sum(axis=0)).T @ _frame(
                pair, sense
            )
        return arrangement._replace(rotations=rotations)

    def placed_blocks(self, arrangement: Arrangement) -> list[Block]:
        """Return copies of the blocks where an arrangement puts them."""
        placed: list[Block] = []
        for block, start, center, rotation in zip(
            self.blocks,
            self.placed.centers,
            arrangement.centers,
            arrangement.rotations,
            strict=True,
        ):
            if isinstance(block, PeriodicBlock):
                shift = center - start @ rotation
                placed.append(block.transformed(rotation, shift))
                continue
            copy = block.copy()
            copy.atoms.set_positions(
                (block.atoms.positions - start) @ rotation + center
            )
            placed.append(copy)
        return placed


def bond_steps(block: Block) -> NDArray[np.int64]:
    """Return the periods of a block that its bonds lead across.

    Returns
    -------
    numpy.ndarray of int, shape (n_bonds, d)
        With as many columns as the block has directions of repetition.
    """
    if not isinstance(block, PeriodicBlock):
        return np.zeros((len(block.bonds), 0), dtype=int)
    first, second = block.atoms.positions[block.bonds.T]
    beyond = block.bond_vectors - (second - first)
    steps: NDArray[np.float64] = beyond @ np.linalg.pinv(block.lattice)
    return np.rint(steps).astype(int)


def _surroundings(block: Block) -> BuildingBlock:
    """Return a finite block with the connection points of one period.

    For a rod or sheet, it goes on for some periods, so that the atoms around each
    connection point are the right ones. Those of the period itself come first.
    """
    if not isinstance(block, PeriodicBlock):
        return block
    steps, n = bond_steps(block), block.n_atoms
    # The period itself comes first, and the rest in any order.
    cells = sorted(
        itertools.product(range(-_REACH, _REACH + 1), repeat=steps.shape[1]),
        key=lambda cell: (any(cell), cell),
    )
    is_real = block.atoms.numbers != 0
    bonds = []
    for cell, (i, j), step in (
        (cell, pair, step)
        for cell in cells
        for pair, step in zip(block.bonds.tolist(), steps, strict=True)
    ):
        other = tuple((cell + step).tolist())
        # Only the connection points of the period itself are wanted.
        if other in cells and all(
            is_real[k] or not any(place) for k, place in ((i, cell), (j, other))
        ):
            bonds.append(
                (n * cells.index(cell) + i, n * cells.index(other) + j)
            )
    # Atoms that are cut off at the ends are left out.
    used = np.union1d(np.arange(n), bonds).astype(int)
    shifts = np.array(cells)[used // n] @ block.lattice
    atoms = block.atoms[used % n]
    atoms = ase.Atoms(atoms.numbers, atoms.positions + shifts)
    return BuildingBlock.from_atoms(
        atoms, block.name, np.searchsorted(used, bonds)
    )


def _is_enough(strains: list[float], goal: float) -> bool:
    """Return whether a search that is one of many should end.

    Parameters
    ----------
    strains : list of float
        The strain at first and after every step.
    goal : float
        What another arrangement has.
    """
    strain = strains[-1]
    if len(strains) > 2 and strains[-3] - strain < NEARLY_CONVERGED * strain:
        return True
    # The first step often gains more than all others.
    if len(strains) < PACE_STEPS + 2:
        return False
    gain = strains[-1 - PACE_STEPS] - strain
    return strain - goal > MAX_PACES * gain


def _step(linker: Block, directions: NDArray[np.float64]) -> float:
    """Return how far the two connections of a linker run side by side."""
    first, second = linker.connection_points
    along = unit(directions[1] - directions[0])
    span = second - first
    return float(np.linalg.norm(span - (span @ along) * along))


def _fixed(rows: Sequence[_Fixed]) -> _Ends:
    """Return vectors that are fixed to blocks as arrays."""
    return _Ends(
        np.array([body for body, _ in rows], dtype=int),
        np.array([vector for _, vector in rows]).reshape(-1, 3),
    )


def _add_twist(
    rows: _Residuals, axes: _Moving, first: _Moving, second: _Moving
) -> None:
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
    across = weight * _cross(n, m)
    rows.add(
        np.einsum("mi,mi->m", t, across)[:, None],
        lambda: (
            axes.through(across[:, None])
            + first.through(weight * _cross(m, t)[:, None])
            + second.through(weight * _cross(t, n)[:, None])
        ),
    )


def _add_bends(rows: _Residuals, sums: _Moving) -> None:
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
        2 * np.arcsin(np.minimum(lengths / 2, 1.0)) / safe,
    )
    weight = BEND_WEIGHT**0.5

    def changes() -> list[Change]:
        cosines = np.sqrt(np.maximum(1 - squares / 4, 1e-12))
        slope = np.where(small, 1 / 12, (1 / cosines - scale) / safe**2)
        matrices = scale[:, None, None] * _UNIT + slope[:, None, None] * (
            value[:, :, None] * value[:, None, :]
        )
        return sums.through(weight * matrices)

    rows.add(weight * scale[:, None] * value, changes)


def _add_closeness(
    rows: _Residuals,
    apart: NDArray[np.float64],
    limits: NDArray[np.float64],
    weight: float | NDArray[np.float64],
    moving: Callable[[NDArray[np.int64]], _Moving],
) -> None:
    """Add by how much distances fall below their limits.

    Parameters
    ----------
    rows : _Residuals
        Where to add them.
    apart : numpy.ndarray of shape (m, 3)
        Vectors between the atoms.
    limits : numpy.ndarray of shape (m,)
        Distances (angstrom) that are far enough.
    weight : float or numpy.ndarray of shape (m,)
        Factor of the difference.
    moving : callable
        Returns some of the vectors, given by their numbers, as
        :class:`_Moving`. Only few are ever close enough.
    """
    squares = np.einsum("mi,mi->m", apart, apart)
    close = np.flatnonzero(squares < limits**2)
    if not len(close):
        return
    if not isinstance(weight, float):
        weight = weight[close]
    distances = np.sqrt(squares[close])

    def changes() -> list[Change]:
        inward = -weight / np.maximum(distances, 1e-9)
        return moving(close).through((inward[:, None] * apart[close])[:, None])

    rows.add((weight * (limits[close] - distances))[:, None], changes)


def _spinning(
    value: NDArray[np.float64], motions: NDArray[np.int64]
) -> _Moving:
    """Return vectors that turn with blocks.

    Parameters
    ----------
    value : numpy.ndarray of shape (m, 3)
        The vectors.
    motions : numpy.ndarray of int, shape (m,)
        The first of the motions that turn the block of each.
    """
    return _Moving(value, lambda: [(motions, -_cross_matrix(value))])


def _lengths(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the lengths of vectors."""
    lengths: NDArray[np.float64] = np.sqrt(
        np.einsum("mi,mi->m", vectors, vectors)
    )
    return lengths


def _cross(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return cross products, much faster than NumPy for short lists."""
    a, b = first[:, _NEXT], second[:, _NEXT]
    c, d = first[:, _LAST], second[:, _LAST]
    return a * d - c * b


def _cross_matrix(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the matrices ``C`` with ``C @ u = cross(vector, u)``."""
    entries: NDArray[np.float64] = vectors @ _CROSSED
    return entries.reshape(-1, 3, 3)


def _rotations(turns: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the rotation matrices of rotation vectors, for row vectors."""
    angles = _lengths(turns)[:, None, None]
    cross = -_cross_matrix(turns)
    return (
        _UNIT
        + np.sinc(angles / np.pi) * cross
        + 0.5 * np.sinc(angles / (2 * np.pi)) ** 2 * (cross @ cross)
    )


def _frame(
    pair: NDArray[np.float64], sense: NDArray[np.float64]
) -> NDArray[np.float64]:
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


def _damped_solver(
    normal: NDArray[np.float64] | scipy.sparse.csr_matrix,
    gradient: NDArray[np.float64],
) -> Callable[[float], NDArray[np.float64]]:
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
        dense = normal if isinstance(normal, np.ndarray) else normal.toarray()

        def solve(damping: float) -> NDArray[np.float64]:
            damped = dense.copy()
            damped.flat[:: size + 1] += damping
            # The checks of scipy.linalg.solve take longer than the solution.
            solution: NDArray[np.float64]
            _, solution, failed = scipy.linalg.lapack.dposv(damped, gradient)
            if failed:
                solution = scipy.linalg.lstsq(damped, gradient)[0]
            return solution

        return solve
    ones = scipy.sparse.identity(size, format="csc")
    return lambda damping: scipy.sparse.linalg.splu(
        (normal + damping * ones).tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    ).solve(gradient)
