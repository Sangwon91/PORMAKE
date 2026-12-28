"""Rate how blocks are turned about the joints between them.

A linker has two connection points. They fix its axis; the rotation about
that axis, its *twist*, does not move them at all, so no fit of connection
points can decide it. What decides it are the joints between the blocks, and
these effects compete there:

- The atoms next to a connection point usually lie in a plane (a carboxylate,
  the edge of an aromatic ring). Two such groups joined by a single bond
  prefer to be coplanar, because that keeps them conjugated.
- The atoms on either side of the bond keep their distance. In biphenyl the
  hydrogens next to the bond touch if the rings are coplanar.
- The bond continues straight from one block into the other. This matters for
  bent linkers such as imidazolate, whose bonds leave at an angle to the axis.

:func:`joint_energy` adds up the first two. A carboxylate on a benzene ring comes out
coplanar with it, two benzene rings at an angle of about 40 degrees, and a
ring between two chlorine atoms at a right angle to its neighbor, as in real
molecules.

Positions across the axis of a joint are written as complex numbers, so
turning a group by ``phi`` multiplies them by ``exp(1j * phi)``. A plane
containing the axis is described by the angle ``t`` of its normal. It has no
front or back, so ``t`` and ``t`` + 180 degrees are the same plane, and the
number ``exp(2j * t)`` captures exactly that. It is 0 for a group without a
plane.

This module says what one joint is worth. :mod:`pormake.assembly.laying_linkers`
turns all linkers of a structure by it.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from types import EllipsisType

import numpy as np
from ase.data import vdw_radii
from numpy.typing import ArrayLike, NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from .choice import SAME_COST
from .contacts import DEFAULT_RADIUS
from .edge_ends import BlockPoint, Blocks, EdgeEnds, Permutations, filled

# A group counts as planar when its bonds spread out of their best plane by
# less than this fraction of their spread within it. Among the bundled blocks
# this separates sp2 atoms from sp3 atoms and metal centers.
MAX_OUT_OF_PLANE_SPREAD = 0.25

# Bonds bent by less than this (degrees) continue a straight chain.
MAX_CHAIN_BEND = 15.0

# A linker is straight when no atom is farther than this (angstrom) from its
# axis. It then has no twist of its own and passes on that of the next node.
STRAIGHT_LINKER_RADIUS = 0.5

# Weight of the squared overlap (angstrom) of van der Waals spheres across a
# joint against the loss of conjugation, which is 1 - cos(2 * angle). With
# this value, biphenyl is twisted by 42 degrees (44 are measured in the gas) and
# benzoic acid is planar.
CONTACT_WEIGHT = 2.0

# Energies of joints are compared at these angles (degrees).
TWIST_STEP = 3

# Minima whose energies differ by less than this are equally good. Two planes at
# right angles have an energy of 2.
SAME_ENERGY = 0.3

# Of these minima, the one with the straightest bonds is taken if it is better by
# this. Turning a linker around costs as much if its bonds leave the axis by 1
# degree at both ends.
SAME_BEND = 0.05
TWISTS = np.radians(np.arange(0, 360, TWIST_STEP))

# The components of a vector that follow each one, and those before it.
_NEXT, _LAST = [1, 2, 0], [2, 0, 1]

# Weights of the squared gap (angstrom) and bend (radians) of the bond between
# two blocks. Force fields have about these ratios to the barrier of a
# conjugated bond, which is 2 in the units used here.
STRETCH_WEIGHT = 100.0
BEND_WEIGHT = 15.0

# Weight of the overlap between atoms of the whole structure against the
# energy of the joints. It is so large that overlaps are always avoided first.
CLASH_WEIGHT = 1000.0

VDW_RADII = np.nan_to_num(vdw_radii, nan=DEFAULT_RADIUS)

# No axis of a regular net is perpendicular or parallel to this direction.
REFERENCE = np.array([1.0, np.sqrt(2.0), np.pi])

# Both sides of a linker are alike if its atoms are balanced within this
# (angstrom).
SAME_SIDE = 1e-3

# Below this distance from the middle of the atoms a point tells no direction.
_NO_DIRECTION = 0.1


@dataclass(frozen=True, slots=True)
class Tips:
    """What the neighbor across a joint sees of a block.

    All arrays may have leading axes, for example for several orientations of
    the block. Indexing applies to these. The last axis of all but ``planes``
    runs over the atoms close to the joint.

    Attributes
    ----------
    planes : numpy.ndarray of complex, shape (...)
        Twist of the planar group at the connection point. The absolute value
        is 1 if the plane contains the axis and decreases to 0 as it tilts
        away, because its twist then loses its meaning.
    depths : numpy.ndarray of shape (..., n)
        How far the atoms lie behind the connection point.
    offsets : numpy.ndarray of complex, shape (..., n)
        Their positions across the axis.
    bonds : numpy.ndarray of int, shape (..., n)
        Number of bonds, 1 or 2, to the atom at the joint. 0 fills up the
        array where a group has fewer atoms than others.
    numbers : numpy.ndarray of int, shape (..., n)
        Their atomic numbers.
    """

    planes: NDArray[np.complex128]
    depths: NDArray[np.float64]
    offsets: NDArray[np.complex128]
    bonds: NDArray[np.int64]
    numbers: NDArray[np.int64]

    def __getitem__(
        self,
        index: int | slice | tuple[slice | EllipsisType | None, ...] | None,
    ) -> "Tips":
        """Return some of the orientations, or add an axis to them."""
        return Tips(
            self.planes[index],
            self.depths[index],
            self.offsets[index],
            self.bonds[index],
            self.numbers[index],
        )

    def turned(self, twists: ArrayLike) -> "Tips":
        """Return the tips turned about the axis by each of several angles."""
        turns = np.exp(1j * np.asarray(twists))
        return Tips(
            self.planes[..., np.newaxis] * turns**2,
            self.depths[..., np.newaxis, :],
            self.offsets[..., np.newaxis, :] * turns[:, np.newaxis],
            self.bonds[..., np.newaxis, :],
            self.numbers[..., np.newaxis, :],
        )


@dataclass(frozen=True, slots=True)
class Groups:
    """The atoms around every connection point, in the frame of the block.

    Attributes
    ----------
    normals : numpy.ndarray of shape (n_points, 3)
        Result of :func:`connection_normals`.
    vectors : numpy.ndarray of shape (n_points, n, 3)
        From a connection point to the atoms at most two bonds from the one
        it is attached to.
    bonds, numbers : numpy.ndarray of int, shape (n_points, n)
        See :class:`Tips`.
    attached : list of int
        The atom each connection point is attached to, -1 at an open end.
    bonded : list of list of int
        The atoms every atom of the block is bonded to.
    corners : tuple of int
        Three atoms that tell how the block is oriented.
    frame : numpy.ndarray of shape (3, 3)
        Axes defined by them, as rows.
    is_straight : bool
        Whether the block is a linker with all atoms on its axis.
    joins_nodes : bool
        Whether it is also bonded from end to end, so that the groups on both
        sides are conjugated with each other. Two caps are not.
    """

    normals: NDArray[np.float64]
    vectors: NDArray[np.float64]
    bonds: NDArray[np.int64]
    numbers: NDArray[np.int64]
    attached: list[int]
    bonded: list[list[int]]
    corners: tuple[int, int, int]
    frame: NDArray[np.float64]
    is_straight: bool
    joins_nodes: bool

    def moved(self, bb: BuildingBlock) -> "Groups":
        """Return the groups of a copy of the block that was turned or shifted.

        This is much faster than :func:`connection_groups`.
        """
        frame = _frame_of(bb.atoms.positions, self.corners)
        rotation = self.frame.T @ frame
        return replace(
            self,
            normals=self.normals @ rotation,
            vectors=self.vectors @ rotation,
            frame=frame,
        )

    def tips(
        self,
        points: int | NDArray[np.int64],
        frame: NDArray[np.float64],
        side: int,
        rotations: NDArray[np.float64] | None = None,
    ) -> Tips:
        """Return what a neighbor sees of some connection points.

        Parameters
        ----------
        points : int or numpy.ndarray of int, shape (...)
            Which connection points.
        frame : numpy.ndarray of shape (3, 3)
            Result of :func:`axis_frame` for the axis of the joint, which is
            the same for the blocks on both sides.
        side : int
            1 if the neighbor lies in the direction of the axis, else -1.
        rotations : numpy.ndarray of shape (..., 3, 3), optional
            How the block is oriented for each of the points, applied as
            ``vectors @ rotation``. By default it stays as it is.

        Returns
        -------
        Tips
        """
        normals = self.normals[points][..., np.newaxis, :]
        vectors = self.vectors[points]
        if rotations is not None:
            normals, vectors = normals @ rotations, vectors @ rotations
        along, right, up = frame
        return Tips(
            ((normals @ right + 1j * (normals @ up)) ** 2)[..., 0],
            -side * (vectors @ along),
            vectors @ right + 1j * (vectors @ up),
            self.bonds[points],
            self.numbers[points],
        )


def connection_groups(bb: BuildingBlock) -> Groups:
    """Return the :class:`Groups` of a building block."""
    bonded = _bonded(bb)
    points = bb.connection_point_indices.tolist()
    hidden = set(points)

    attached = bb.anchors.tolist()
    # The atoms that hold a neighbor together are not next to each other through it.
    beside = bb.holders if bb.has_several_bonds else [()] * len(attached)
    members = []
    for atom, others in zip(attached, beside, strict=True):
        first = (
            bonded[atom]
            if not others
            else [k for i in others for k in bonded[i]]
        )
        near = {} if atom < 0 else dict.fromkeys(first, 1)
        for k in first:
            for m in bonded[k]:
                near.setdefault(m, 2)
        members.append(
            [
                (k, n)
                for k, n in near.items()
                if k != atom and k not in hidden and k not in others
            ]
        )

    size = max(map(len, members))
    filled = np.array(
        [group + [(-1, 0)] * (size - len(group)) for group in members],
        dtype=int,  # Not implied when a block consists of a single atom.
    ).reshape(len(members), size, 2)
    atoms, bonds = filled[..., 0], filled[..., 1]
    corners = _find_corners(bb.atoms.positions)
    straight = bb.is_edge and is_straight(bb)
    return Groups(
        _normals(bb, bonded, points, attached),
        bb.atoms.positions[atoms] - bb.connection_points[:, np.newaxis],
        bonds,
        bb.atoms.numbers[atoms],
        attached,
        bonded,
        corners,
        _frame_of(bb.atoms.positions, corners),
        straight,
        straight and _is_bonded_through(attached, bonded),
    )


def _is_bonded_through(attached: list[int], bonded: list[list[int]]) -> bool:
    """Return whether bonds lead from one end of a linker to the other."""
    first, second = attached
    if first < 0 or second < 0:
        return False
    reached = [first]
    # The list grows while it is walked through.
    for atom in reached:
        reached += [k for k in bonded[atom] if k not in reached]
    return second in reached


def _find_corners(positions: NDArray[np.float64]) -> tuple[int, int, int]:
    """Return three atoms that span a large triangle, if there are any."""
    first = 0
    arms = positions - positions[first]
    second = _first_of_largest(np.sum(arms**2, axis=1))
    heights = cross_rows(arms, arms[second])
    return first, second, _first_of_largest(np.sum(heights**2, axis=1))


def _first_of_largest(values: NDArray[np.float64]) -> int:
    """Return the first of the values that are almost as large as any.

    Rounding decides which of several equal ones is the largest.
    """
    return int(np.argmax(values >= 0.999 * values.max()))


def _frame_of(
    positions: NDArray[np.float64], corners: tuple[int, int, int]
) -> NDArray[np.float64]:
    """Return a frame, as rows, that turns with the atoms of a block.

    If all atoms lie on a line, the frame only follows the line.
    """
    first, second, third = positions[list(corners)]
    across = cross(second - first, third - first)
    if across @ across < 1e-12:
        return axis_frame(second - first)
    axis, up = unit(second - first), unit(across)
    return np.array([axis, cross(up, axis), up])


def groups_by_slot(bbs: Blocks) -> list[Groups | None]:
    """Return the groups of all blocks. Slots often share a block."""
    blocks = {id(bb): bb for bb in bbs if bb is not None}
    groups = {key: connection_groups(bb) for key, bb in blocks.items()}
    return [None if bb is None else groups[id(bb)] for bb in bbs]


def connection_normals(bb: BuildingBlock) -> NDArray[np.float64]:
    """Return the normal of the planar group at each connection point.

    The group consists of the atom a connection point is attached to and the
    neighbors of that atom. Straight chains such as an alkyne are followed
    to their end first, since they are conjugated with what comes after.

    If the connection point stands for several bonds, the plane is that of their atoms
    and the point. Where two such points meet, equal planes bring the partners together.

    Parameters
    ----------
    bb : BuildingBlock
        Building block to analyze.

    Returns
    -------
    numpy.ndarray of shape (n_connection_points, 3)
        Unit normals in the frame of the block, in the order of
        ``bb.connection_point_indices``. The sign is arbitrary. The row is
        zero where the group is not planar, like a CH2 group or a metal, and
        at open ends.
    """
    return _normals(
        bb,
        _bonded(bb),
        bb.connection_point_indices.tolist(),
        bb.anchors.tolist(),
    )


def _normals(
    bb: BuildingBlock,
    bonded: list[list[int]],
    points: list[int],
    attached: list[int],
) -> NDArray[np.float64]:
    """Return the normals next to connection points and the atoms behind them."""
    positions = bb.atoms.positions
    normals = np.array(
        [
            np.zeros(3)
            if atom < 0
            else _group_normal(positions, bonded, point, atom)
            for point, atom in zip(points, attached, strict=True)
        ]
    )
    if bb.has_several_bonds:
        for k, atoms in enumerate(bb.holders):
            if len(atoms) > 1:
                normals[k] = _normal_beside(
                    positions[atoms], positions[points[k]]
                )
    return normals


def _normal_beside(
    holders: NDArray[np.float64], point: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the unit normal of the plane of a point and the atoms that hold it.

    It is zero if they are in no plane, or on a line.
    """
    middle = holders.mean(axis=0)
    axis = point - middle
    length = np.linalg.norm(axis)
    if length < SAME_SIDE:
        return np.zeros(3)
    axis /= length
    across = holders - middle
    across -= np.outer(across @ axis, axis)
    spread, directions = np.linalg.eigh(across.T @ across)
    # The first one is that of the axis, along which nothing is left.
    if spread[2] < SAME_SIDE or spread[1] > MAX_OUT_OF_PLANE_SPREAD * spread[2]:
        return np.zeros(3)
    return _to_one_side(cross(axis, directions[:, 2]))


def _to_one_side(normal: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a unit normal or its opposite, whatever the rounding errors."""
    # At least one component is above 0.57. None is likely to be just 0.55.
    return normal * np.sign(normal[np.argmax(np.abs(normal) > 0.55)])


def _bonded(bb: BuildingBlock) -> list[list[int]]:
    """Return, for every atom of a block, the atoms it is bonded to.

    Bonds without a length, which have no direction, are left out.
    """
    bonded: list[list[int]] = [[] for _ in range(bb.n_atoms)]
    bonds, places = bb.bonds.reshape(-1, 2), bb.atoms.positions
    lengths = np.linalg.norm(places[bonds[:, 1]] - places[bonds[:, 0]], axis=1)
    for i, j in bonds[lengths > SAME_SIDE]:
        bonded[i].append(int(j))
        bonded[j].append(int(i))
    return bonded


def _group_normal(
    positions: NDArray[np.float64],
    bonded: list[list[int]],
    point: int,
    atom: int,
) -> NDArray[np.float64]:
    """Return the unit normal of the group next to a connection point.

    ``atom`` is the one that ``point`` is attached to. An ion in the middle of a ring
    can be at the same place, and then there is no group next to the point.
    """
    if np.linalg.norm(positions[point] - positions[atom]) < SAME_SIDE:
        return np.zeros(3)
    previous = point
    others = [k for k in bonded[atom] if k != previous]
    while others:
        bonds = positions[[previous, *others]] - positions[atom]
        bonds /= np.linalg.norm(bonds, axis=1, keepdims=True)
        if len(others) == 1 and bonds[0] @ bonds[1] < -np.cos(
            np.radians(MAX_CHAIN_BEND)
        ):
            previous, atom = atom, others[0]
            others = [k for k in bonded[atom] if k != previous]
            continue

        spread, directions = np.linalg.eigh(bonds.T @ bonds)
        if spread[0] > MAX_OUT_OF_PLANE_SPREAD * spread[1]:
            break
        return _to_one_side(directions[:, 0])
    return np.zeros(3)


def joint_energy(
    first: Tips, second: Tips, gap: float = 0.0
) -> NDArray[np.float64]:
    """Return how uncomfortable the twist of a joint is.

    Parameters
    ----------
    first, second : Tips
        Both sides of the joint, seen along the same axis. Their leading axes
        are broadcast against each other.
    gap : float, optional
        Length of a straight linker between the two connection points.

    Returns
    -------
    numpy.ndarray
        ``1 - cos(2 * angle)`` for two planes at an angle, plus
        ``CONTACT_WEIGHT`` times the squared overlap (angstrom) of van der
        Waals spheres. Atoms up to three bonds apart are left out, and so are
        hydrogen atoms next to N, O or F, which attract each other.
    """
    products = np.conj(first.planes) * second.planes
    energy = np.abs(products) - np.real(products)

    # Pairs of atoms take up the last two axes.
    limits = _contact_limits(first, second)
    depths = first.depths[..., np.newaxis] + second.depths[..., np.newaxis, :]
    across = first.offsets[..., np.newaxis] - second.offsets[..., np.newaxis, :]
    distances = np.sqrt((depths + gap) ** 2 + across.real**2 + across.imag**2)
    contacts = np.maximum(limits - distances, 0.0) ** 2
    costs: NDArray[np.float64] = energy + CONTACT_WEIGHT * np.sum(
        contacts, axis=(-2, -1)
    )
    return costs


def _contact_limits(first: Tips, second: Tips) -> NDArray[np.float64]:
    """Return how close atoms on both sides may be, 0 if any distance is fine.

    Pairs of atoms take up the last two axes. See :func:`joint_energy`.
    """
    radii, bonds, numbers = (
        (a[..., np.newaxis], b[..., np.newaxis, :])
        for a, b in (
            (VDW_RADII[first.numbers], VDW_RADII[second.numbers]),
            (first.bonds, second.bonds),
            (first.numbers, second.numbers),
        )
    )
    attract = [
        (numbers[a] == 1) & (numbers[b] >= 7) & (numbers[b] <= 9)
        for a, b in ((0, 1), (1, 0))
    ]
    counted = (
        (bonds[0] > 0)
        & (bonds[1] > 0)
        & (bonds[0] + bonds[1] > 2)
        & ~(attract[0] | attract[1])
    )
    return np.where(counted, radii[0] + radii[1], 0.0)


def turning_energy(
    first: Tips, second: Tips, gap: float = 0.0
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Return a function from twists to the energy of a joint.

    It gives the same as :func:`joint_energy` with ``second.turned(twists)``, but
    looks only at the atoms that touch at some twist.

    Parameters
    ----------
    first, second : Tips
        Both sides of one joint, seen along the same axis.
    gap : float, optional
        As for :func:`joint_energy`.
    """
    plane = np.conj(first.planes) * second.planes
    limits = _contact_limits(first, second)
    depths = (first.depths[:, np.newaxis] + second.depths + gap) ** 2
    here, there = np.abs(first.offsets)[:, np.newaxis], np.abs(second.offsets)
    close = depths + (here - there) ** 2 < limits**2
    limits = limits[close]
    # The squared distances are ``base - 2 * (across * turn).real``.
    base = (depths + here**2 + there**2)[close]
    across = (np.conj(first.offsets)[:, np.newaxis] * second.offsets)[close]

    def energy(twists: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the energy at each twist."""
        turns = np.exp(1j * twists)
        squares = base - 2 * (across * turns[:, np.newaxis]).real
        contacts = np.maximum(limits - np.sqrt(np.maximum(squares, 0.0)), 0.0)
        costs: NDArray[np.float64] = (
            np.abs(plane)
            - (plane * turns**2).real
            + CONTACT_WEIGHT * np.sum(contacts**2, axis=-1)
        )
        return costs

    return energy


def preferred_twist(
    energy: NDArray[np.float64], bends: NDArray[np.float64] | float = 0.0
) -> float:
    """Return the first angle at which an energy is about as low as possible.

    Turning to one side is often as good as turning to the other. Slight
    distortions of a net must not decide between them, or else linkers that
    are equivalent in the net would differ.

    Parameters
    ----------
    energy : numpy.ndarray of shape (len(TWISTS),)
        Its values at ``TWISTS``.
    bends : numpy.ndarray of shape (len(TWISTS),), optional
        The part due to bent bonds. Unlike the rest it is never the same on both
        sides of a bent linker, so small differences count.
    """
    # Rounding the energies would do the same, but where a digit just changes the
    # result would jump.
    beside = np.minimum(np.roll(energy, 1), np.roll(energy, -1))
    is_minimum = energy <= beside + SAME_COST
    is_good = is_minimum & (energy <= energy.min() + SAME_ENERGY)
    bends = np.where(is_good, bends, np.inf)
    best = int(np.argmax(bends <= bends.min() + SAME_BEND))
    before, here, after = energy[[best - 1, best, (best + 1) % len(energy)]]
    # The bottom of a parabola through the three points. It can lie beyond the
    # next point, which is as good. Where the energy is flat, mostly errors are
    # left of the curvature, and the point stays where it is.
    curvature = max(before - 2 * here + after, 0.0)
    shift = (before - after) * curvature / (2 * (curvature**2 + SAME_COST**2))
    angle: float = TWISTS[best] + np.clip(shift, -1.0, 1.0) * TWISTS[1]
    return angle


def coplanar_twist(first: Tips, second: Tips) -> float | None:
    """Return the smallest turn of the second plane into the first one.

    Of two planes at right angles, both turns are the smallest. Then it is the
    positive one, whatever the rounding errors.
    """
    turn = np.conj(second.planes) * first.planes
    return None if np.abs(turn) < 1e-6 else half_angle(complex(turn))


def half_angle(number: complex) -> float:
    """Return half the angle of a complex number.

    Of the two halves of a straight angle, it is the positive one, whatever the
    rounding errors.
    """
    angle = float(np.angle(number))
    return (angle + 2 * np.pi if angle < SAME_SIDE - np.pi else angle) / 2


def is_straight(bb: BuildingBlock) -> bool:
    """Return whether all atoms of a linker lie on its axis."""
    first, second = bb.connection_points
    offsets = cross_rows(bb.atoms.positions - first, unit(second - first))
    farthest = np.linalg.norm(offsets, axis=1).max()
    return bool(farthest < STRAIGHT_LINKER_RADIUS)


@dataclass(frozen=True, slots=True)
class JointReport:
    """How well the blocks of a framework meet.

    Attributes
    ----------
    residuals : numpy.ndarray of shape (n_slots, 2)
        For both ends of every edge slot, the angle between the planes of the
        two blocks minus the angle these groups prefer, as an absolute value
        in degrees. Without a linker, or with a straight one, both ends hold
        the value for the two nodes. NaN for node slots and where a plane is
        missing.
    strain : float
        Sum over all joints of the energy above that of the preferred twist,
        and of the squares of gaps and bends, with their weights.
    """

    residuals: NDArray[np.float64]
    strain: float


def measure_joints(
    topology: Topology,
    edges: Sequence[EdgeEnds],
    bbs: Blocks,
    permutations: Permutations,
    groups: Sequence[Groups | None] | None = None,
) -> JointReport:
    """Measure how far all joints are from what the blocks prefer.

    Parameters
    ----------
    topology : Topology
        The scaled net the blocks were placed on.
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Placed building blocks by slot.
    permutations : list
        Connection-point permutations by slot.
    groups : list of Groups or None, optional
        The groups of ``bbs`` if they are known.

    Returns
    -------
    JointReport
    """
    cell = cell_of(topology.atoms)
    if groups is None:
        groups = groups_by_slot(bbs)
    residuals = np.full((topology.n_slots, 2), np.nan)
    strain = 0.0

    def twist(first: Tips, second: Tips, gap: float = 0.0) -> float:
        """Return the residual of a joint and add its energy to the strain."""
        nonlocal strain
        residual, energy = _compare_with_preferred(first, second, gap)
        strain += energy
        return residual

    def shape(
        first: BlockPoint,
        second: BlockPoint,
        shift: NDArray[np.float64] | float,
    ) -> None:
        """Add the gap and the bend between two connection points."""
        nonlocal strain
        (here, out), (there, back) = (
            hook(filled(bbs, slot), filled(groups, slot), point)
            for slot, point in (first, second)
        )
        strain += STRETCH_WEIGHT * np.sum((there + shift - here) ** 2)
        # Blocks that only touch have a distance but no angle.
        if out is not None and back is not None:
            strain += float(BEND_WEIGHT * bend(out @ back) ** 2)

    for edge in edges:
        starts, stops = edge.points(permutations)
        shift = np.array(edge.image) @ cell
        linker = bbs[edge.slot]
        if linker is None:
            axis = topology.neighbor_list[edge.slot][1].distance_vector
            shape(starts, stops, shift)
        else:
            order = np.asarray(permutations[edge.slot])
            ends = [(edge.slot, point) for point in order]
            first, second = linker.connection_points[order]
            axis = second - first
            shape(starts, ends[0], 0.0)
            shape(ends[1], stops, shift)

        frame = axis_frame(axis)
        near, far = (
            filled(groups, slot).tips(point, frame, side)
            for (slot, point), side in ((starts, 1), (stops, -1))
        )
        own = groups[edge.slot]
        if own is None:
            residuals[edge.slot] = twist(near, far)
        elif own.joins_nodes:
            residuals[edge.slot] = twist(near, far, np.linalg.norm(axis))
        else:
            points = np.asarray(permutations[edge.slot])
            residuals[edge.slot] = [
                twist(node, own.tips(point, frame, side))
                for node, point, side in zip(
                    (near, far), points, (-1, 1), strict=True
                )
            ]
    return JointReport(residuals, strain)


def _compare_with_preferred(
    first: Tips, second: Tips, gap: float
) -> tuple[float, float]:
    """Return how far a joint is from its preferred twist.

    Returns
    -------
    residual : float
        Difference (degrees) between the angle of the two planes and the
        preferred one. NaN if a plane is missing.
    energy : float
        What the joint would gain by turning to the preferred twist.
    """
    start = coplanar_twist(first, second)
    twists = np.append((start or 0.0) + TWISTS, 0.0)
    energies = turning_energy(first, second, gap)(twists)
    scan, now = energies[:-1], energies[-1]
    # The scan may just miss the lowest energy, and nothing is better than that.
    energy = max(float(now - scan.min()), 0.0)
    if start is None:
        return np.nan, energy
    # Planes are the same after half a turn, and after a reflection.
    angles = np.degrees([start, preferred_twist(scan)]) % 180
    angles = np.minimum(angles, 180 - angles)
    return abs(angles[0] - angles[1]), energy


def bend(cosine: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the angle between two halves of a bond and a straight line."""
    return np.arccos(np.clip(-cosine, -1.0, 1.0))


def hook(
    bb: BuildingBlock, groups: Groups, point: int
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Return a connection point and the direction of the bond through it.

    There is no direction at an open end.
    """
    here = bb.connection_points[point]
    if groups.attached[point] < 0:
        return here, None
    if bb.has_several_bonds:
        return here, unit(_arm(bb, point, groups.attached[point]))
    return here, unit(here - bb.atoms.positions[groups.attached[point]])


def _arm(block: BuildingBlock, point: int, anchor: int) -> NDArray[np.float64]:
    """Return the vector from the mean of the holders to the point."""
    here = block.connection_points[point]
    atoms = block.holders[point]
    if len(atoms) > 1:
        arm = here - block.atoms.positions[atoms].mean(axis=0)
        if np.linalg.norm(arm) > _NO_DIRECTION:
            return arm
    return here - block.atoms.positions[anchor]


def outward_directions(
    block: Block, anchors: Sequence[int]
) -> NDArray[np.float64]:
    """Return unit vectors towards the connection points, shape (n, 3).

    Each starts at the middle of the atoms behind the point. At a rod or sheet
    the anchor belongs to one period. Open ends have no direction. Where there is
    none for another reason, see :func:`have_directions`, any vector is returned.
    """
    match block:
        case BuildingBlock() if block.has_several_bonds:
            arms = np.array([_arm(block, k, a) for k, a in enumerate(anchors)])
        case BuildingBlock() | PeriodicBlock():
            arms = (
                block.connection_points
                - block.atoms.positions[np.asarray(anchors, dtype=int)]
            )
    arms[np.linalg.norm(arms, axis=1) < SAME_SIDE] = REFERENCE
    return unit(arms)


def have_directions(block: Block) -> NDArray[np.bool_]:
    """Tell which connection points say where a neighbor is.

    A point in the middle of the atoms behind it does not. That is so at both sides
    of a joint between a ring and an ion in the middle of it.
    """
    match block:
        case BuildingBlock():
            places = block.atoms.positions
            middles = [places[atoms].mean(axis=0) for atoms in block.holders]
            arms = block.connection_points - np.reshape(middles, (-1, 3))
            return np.asarray(np.linalg.norm(arms, axis=1) > _NO_DIRECTION)
        case PeriodicBlock():
            return np.ones(block.n_connection_points, dtype=bool)


def axis_frame(axis: ArrayLike) -> NDArray[np.float64]:
    """Return a right-handed frame, as rows, whose first vector is an axis.

    The other two follow from a fixed direction in space, so parallel axes
    get the same frame whatever the numerical noise in them.
    """
    axis = unit(axis)
    up = cross(axis, REFERENCE)
    if up @ up < 1e-6:
        up = cross(axis, REFERENCE[::-1])
    up = unit(up)
    return np.array([axis, cross(up, axis), up])


def unit(vectors: ArrayLike) -> NDArray[np.float64]:
    """Return vectors scaled to length one."""
    vectors = np.asarray(vectors, dtype=float)
    # Several times faster than numpy.linalg.norm for a single vector.
    squares = np.add.reduce(vectors * vectors, axis=-1, keepdims=True)
    scaled: NDArray[np.float64] = vectors / np.sqrt(squares)
    return scaled


def cross_rows(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return cross products, much faster than NumPy for short lists."""
    a, b = first[..., _NEXT], second[..., _NEXT]
    c, d = first[..., _LAST], second[..., _LAST]
    return a * d - c * b


def cross(
    a: NDArray[np.float64], b: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the cross product of two vectors.

    Many times faster than :func:`numpy.cross` for a single pair.
    """
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )
