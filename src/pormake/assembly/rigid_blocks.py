"""Move joined building blocks as rigid bodies until their joints fit.

The blocks keep their shape. Each of them can be shifted and turned, and the
cell can be strained, which carries all blocks along. What is made small is
the strain that :func:`pormake.assembly.twist.measure_joints` and
:func:`pormake.assembly.contacts.total_overlap` measure, with the same weights: the
squared gap and bend of every joint, the twist between planar groups, atoms
that come too close across a joint, and overlap anywhere else.

All of these are sums of squares. This module lists what is squared, the
*residuals*. How they change with the blocks follows from the vectors they are
made of (:mod:`pormake.assembly.moving_vectors`), and
:mod:`pormake.assembly.relaxation` finds the minimum.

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

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple, override

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from .atom_pairs import AtomPairs
from .block_periods import bond_steps, finite_around
from .contacts import pairs_within_two_bonds
from .edge_ends import BlockPoint
from .moving_vectors import (
    UNIT,
    Arrangement,
    Ends,
    Fixed,
    Moving,
    Residuals,
    Table,
    Turned,
    add_bends,
    add_closeness,
    add_twist,
    fixed_vectors,
    lengths_of,
    moved_block,
    rotation_matrices,
    spinning,
)
from .relaxation import Relaxable
from .several_bonds import bonds_at_joints
from .twist import (
    BEND_WEIGHT,
    CLASH_WEIGHT,
    CONTACT_WEIGHT,
    STRETCH_WEIGHT,
    VDW_RADII,
    connection_groups,
    cross,
    is_straight,
    outward_directions,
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

# What each of them adds to the parts of a vector, for vectors as rows.
STRAINED = STRAINS.transpose(1, 2, 0).reshape(3, 18)


@dataclass(frozen=True, slots=True)
class _Joints:
    """The joints between blocks that are no hinges.

    Attributes
    ----------
    first, second : Ends
        The connection points on both sides.
    inward, outward : Ends
        The directions to these from the atoms they are attached to.
    images : numpy.ndarray of int, shape (m, 3)
        Lattice translations of the second side.
    """

    first: Ends
    second: Ends
    inward: Ends
    outward: Ends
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

    first: Fixed
    second: Fixed
    span: Fixed
    limit: float


@dataclass(frozen=True, slots=True)
class _Contacts:
    """All :class:`_CloseAtoms` across joints, one array for each attribute."""

    first: Ends
    second: Ends
    span: Ends
    limits: NDArray[np.float64]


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
    points, directions : Ends
        The connection points on the other side, and the directions to them
        from the atoms they are attached to.
    images : numpy.ndarray of int, shape (2 h, 3)
        Lattice translations of the other side.
    """

    bodies: NDArray[np.int64]
    own_points: NDArray[np.int64]
    arms: NDArray[np.float64]
    cosines: NDArray[np.float64]
    points: Ends
    directions: Ends
    images: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class _AcrossHinges:
    """What two neighbors of the same hinge see of each other.

    Attributes
    ----------
    hinges : numpy.ndarray of int, shape (m,)
        Which hinge it is, in the order of :class:`_Hinges`.
    first, second : Ends
        A vector at the neighbor behind each of its two connection points.
    """

    hinges: NDArray[np.int64]
    first: Ends
    second: Ends


class RigidBlocks(Relaxable):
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
        self.groups = [connection_groups(finite_around(b)) for b in blocks]
        self.directions = [
            outward_directions(b, g.attached)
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
            np.tile(UNIT, (self.n, 1, 1)),
            np.array(cell, dtype=float),
        )
        self._collect_atoms(centers)
        self._collect_periods()
        self._collect_twists()
        self._collect_hinge_twists()
        self.set_shapes(self.points, self.directions)

    @staticmethod
    def _real_positions(block: Block) -> NDArray[np.float64]:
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
        # Single atoms can turn freely. On these nearly singular systems
        # the order of elimination can change which way a hinge folds.
        self._can_reorder = not self.hinges.any()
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
        ) -> Ends:
            return Ends(sides[:, 0], vectors[starts[sides[:, 0]] + sides[:, 1]])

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
            lengths_of(ends(hinge, all_points).vectors),
            np.einsum(
                "mi,mi->m", all_directions[start], all_directions[start + 1]
            ),
            ends(other, all_points),
            ends(other, all_directions),
            images,
        )
        self._turning = Table(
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
        self.atoms = Ends(
            np.repeat(np.arange(self.n), sizes),
            np.concatenate(
                [
                    self._real_positions(b) - c
                    for b, c in zip(self.blocks, centers, strict=True)
                ]
            ),
        )
        self.numbers = numbers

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
        anchors = [group.attached for group in self.groups]
        found = bonds_at_joints(self.blocks, anchors, self.first, self.second)
        between = [[index[b][k] for b, k in ends] for _, *ends in found]
        near = pairs_within_two_bonds(
            np.vstack([bonds, np.reshape(between, (-1, 2))]).astype(int),
            np.vstack([ahead, self.images[[joint for joint, *_ in found]]]),
        )
        self._pairs = AtomPairs(self.atoms, numbers, near, self.periods)

    def _collect_periods(self) -> None:
        """List the lattice vectors that rods and sheets run along."""
        bodies = np.repeat(np.arange(self.n), [len(p) for p in self.periods])
        vectors = [
            b.lattice for b in self.blocks if isinstance(b, PeriodicBlock)
        ]
        self._repeats = (
            Ends(bodies, np.vstack([np.zeros((0, 3)), *vectors])),
            np.vstack(self.periods),
        )

    # --- Twist and contacts across a joint ---------------------------------

    def _collect_twists(self) -> None:
        """List the planar groups and atoms that face each other at joints."""
        planes: list[tuple[Fixed, ...]] = []
        contacts: list[_CloseAtoms] = []
        for a, b, axis, span in self._facing():
            normals = [(k, self.groups[k].normals[p]) for k, p in (a, b)]
            if all(normal.any() for _, normal in normals):
                planes.append((*normals, *self._halves_of_axis(a, b, axis)))
            contacts += self._close_atoms(a, b, axis, span)
        #: The normals on both sides, and the two halves of the axis.
        self._planes = [
            fixed_vectors([row[k] for row in planes]) for k in range(4)
        ]
        self._contacts = _Contacts(
            fixed_vectors([pair.first for pair in contacts]),
            fixed_vectors([pair.second for pair in contacts]),
            fixed_vectors([pair.span for pair in contacts]),
            np.array([pair.limit for pair in contacts]),
        )

    def _halves_of_axis(
        self, a: BlockPoint, b: BlockPoint, axis: int | None
    ) -> tuple[Fixed, Fixed]:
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
        planes: list[tuple[int, Fixed, Fixed]] = []
        contacts: list[tuple[int, _CloseAtoms]] = []
        beside: list[tuple[int, Fixed]] = []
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
            fixed_vectors([first for _, first, _ in planes]),
            fixed_vectors([second for _, _, second in planes]),
        )
        self._contacts_across = _AcrossHinges(
            np.array([hinge for hinge, _ in contacts], dtype=int),
            fixed_vectors([pair.first for _, pair in contacts]),
            fixed_vectors([pair.second for _, pair in contacts]),
        )
        self._reach_across = np.array([pair.limit for _, pair in contacts])
        self._planes_beside = (
            np.array([hinge for hinge, _ in beside], dtype=int),
            fixed_vectors([normal for _, normal in beside]),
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
                        float(sum(VDW_RADII[z] for z in numbers)),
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
    ) -> Moving:
        """Return the vectors between the centers of two blocks."""
        centers, _, cell = arrangement
        value = centers[second] + images @ cell - centers[first]
        return Moving(
            value,
            lambda: [
                (3 * second, 1.0),
                (3 * first, -1.0),
                (
                    np.full(len(value), 6 * self.n),
                    (value @ STRAINED).reshape(-1, 3, 6),
                ),
            ],
        )

    @override
    def _rows(self, arrangement: Arrangement) -> Residuals:
        """Collect the residuals of all interactions."""
        rows = Residuals(self.n_motions)
        turned = self._turning.turned(arrangement)
        self._add_joints(rows, arrangement, turned)
        self._add_periods(rows, arrangement, turned)
        if len(self._hinges.bodies):
            bonds = self._hinge_bonds(arrangement, turned)
            self._add_hinges(rows, bonds, turned)
            self._add_hinge_twists(rows, bonds, turned)
        self._add_planes(rows, turned)
        self._add_contacts(rows, turned)
        self._add_overlaps(rows, arrangement)
        self._add_shortfall(rows, arrangement)
        return rows

    def _add_joints(
        self, rows: Residuals, arrangement: Arrangement, turned: Turned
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
        add_bends(rows, turned(joints.inward) + turned(joints.outward))

    def _add_periods(
        self, rows: Residuals, arrangement: Arrangement, turned: Turned
    ) -> None:
        """Add how far rods and sheets miss the lattice they run along."""
        vectors, images = self._repeats
        if not len(images):
            return
        along = images @ arrangement.cell
        lattice = Moving(
            along,
            lambda: [
                (
                    np.full(len(along), 6 * self.n),
                    (along @ STRAINED).reshape(-1, 3, 6),
                )
            ],
        )
        misfit = turned(vectors) - lattice
        weight = PERIOD_WEIGHT**0.5
        rows.add(weight * misfit.value, lambda: misfit.scaled(weight))

    def _hinge_bonds(self, arrangement: Arrangement, turned: Turned) -> Moving:
        """Return the vectors from the hinges to their neighbors' points."""
        hinges = self._hinges
        return self._between(
            hinges.bodies, hinges.points.bodies, hinges.images, arrangement
        ) + turned(hinges.points)

    def _add_hinges(
        self, rows: Residuals, bonds: Moving, turned: Turned
    ) -> None:
        """Add the bonds and the angles of atoms with a soft angle."""
        hinges = self._hinges
        weight = STRETCH_WEIGHT**0.5
        arms = bonds.normalized()
        rows.add(
            weight * (lengths_of(bonds.value) - hinges.arms)[:, None],
            lambda: bonds.through(weight * arms.value[:, None]),
        )
        add_bends(rows, arms + turned(hinges.directions))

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
        self, rows: Residuals, bonds: Moving, turned: Turned
    ) -> None:
        """Add twists and contacts around the atoms with a soft angle.

        The plane of the bonds of such an atom counts less the straighter
        they are, by the sine of their angle, since it fades away then.
        """
        spans = bonds[1::2] - bonds[::2]
        pairs = self._planes_across
        if len(pairs.hinges):
            add_twist(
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
            add_closeness(
                rows,
                apart.value,
                self._reach_across,
                CONTACT_WEIGHT**0.5,
                lambda close: apart[close],
            )
        hinges, normals = self._planes_beside
        if len(hinges):
            arms = bonds.normalized()
            add_twist(
                rows,
                spans[hinges].normalized(),
                turned(normals),
                arms[::2].cross(arms[1::2])[hinges],
            )

    def _add_planes(self, rows: Residuals, turned: Turned) -> None:
        """Add the loss of conjugation between twisted planar groups."""
        if len(self._planes[0].bodies):
            first, second, *halves = map(turned, self._planes)
            add_twist(rows, halves[0] + halves[1], first, second)

    def _add_contacts(self, rows: Residuals, turned: Turned) -> None:
        """Add atoms that come too close to each other across a joint."""
        contacts, limits = self._contacts, self._contacts.limits
        if not len(limits):
            return
        ends = contacts.first, contacts.second, contacts.span
        first, second, span = (turned(end).value for end in ends)

        def moving(close: NDArray[np.int64]) -> Moving:
            first, second, span = (turned(end, close) for end in ends)
            return second + span - first

        add_closeness(
            rows, second + span - first, limits, CONTACT_WEIGHT**0.5, moving
        )

    def _add_overlaps(self, rows: Residuals, arrangement: Arrangement) -> None:
        """Add the overlap between atoms that are listed as close."""
        if self._pairs.listed is None:
            return
        first, second, images, sums = self._pairs.listed[:4]
        positions = self.positions(arrangement)
        bodies = self.atoms.bodies

        def moving(close: NDArray[np.int64]) -> Moving:
            a, b = first[close], second[close]
            between = self._between(
                bodies[a], bodies[b], images[close], arrangement
            )
            arms = [
                spinning(
                    positions[k] - arrangement.centers[bodies[k]],
                    3 * (self.n + bodies[k]),
                )
                for k in (a, b)
            ]
            return between + arms[1] - arms[0]

        apart = positions[second] - positions[first] + images @ arrangement.cell
        limits = self.clearance * sums
        add_closeness(rows, apart, limits, CLASH_WEIGHT**0.5 / limits, moving)

    def _add_shortfall(self, rows: Residuals, arrangement: Arrangement) -> None:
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

    def overlap(self, arrangement: Arrangement) -> float:
        """Return the part of the strain that is due to overlapping atoms.

        Parameters
        ----------
        arrangement : Arrangement
            Where :meth:`descend` ended last.
        """
        rows = Residuals(self.n_motions)
        self._add_overlaps(rows, arrangement)
        return rows.strain()

    def positions(self, arrangement: Arrangement) -> NDArray[np.float64]:
        """Return the positions of all atoms without connection points."""
        return self._pairs.positions(arrangement)

    @override
    def find_pairs(self, arrangement: Arrangement) -> bool:
        """List the atoms that touch or nearly do.

        Returns
        -------
        bool
            Whether the cell has room for the atoms at all.
        """
        return self._pairs.find(arrangement, self.clearance)

    @override
    def _is_outdated(self, arrangement: Arrangement) -> bool:
        """Return whether atoms may touch that are not in the list of pairs."""
        return self._pairs.is_outdated(arrangement, self.clearance)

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
        return self._pairs.closest()

    # --- Moving -------------------------------------------------------------

    @override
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
        strain = UNIT + (step[-6:] @ _STRAIN_ROWS).reshape(3, 3)
        return Arrangement(
            centers @ strain + shifts,
            rotations @ rotation_matrices(turns),
            cell @ strain,
        )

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
            side = own.sum(axis=0)
            placed = _frame(pair, side @ rotations[body])
            rotations[body] = _frame(own, side).T @ placed
        return arrangement._replace(rotations=rotations)

    def placed_blocks(self, arrangement: Arrangement) -> list[Block]:
        """Return copies of the blocks where an arrangement puts them."""
        return [
            moved_block(*each)
            for each in zip(
                self.blocks,
                self.placed.centers,
                arrangement.centers,
                arrangement.rotations,
                strict=True,
            )
        ]


def _step(linker: Block, directions: NDArray[np.float64]) -> float:
    """Return how far the two connections of a linker run side by side."""
    first, second = linker.connection_points
    along = unit(directions[1] - directions[0])
    span = second - first
    return float(np.linalg.norm(span - (span @ along) * along))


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
    return np.array([along, up, cross(along, up)])
