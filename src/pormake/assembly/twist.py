"""Turn linkers about their axis so that they fit their neighbors.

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
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from types import EllipsisType

import numpy as np
from ase.data import vdw_radii
from ase.neighborlist import primitive_neighbor_list
from numpy.typing import ArrayLike, NDArray

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from .choice import SAME_COST, nearly
from .contacts import DEFAULT_RADIUS, clash_radii, has_room
from .edge_ends import (
    BlockPoint,
    Blocks,
    EdgeEnds,
    Image,
    Permutations,
    filled,
)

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

# Weights of the squared gap (angstrom) and bend (radians) of the bond between
# two blocks. Force fields have about these ratios to the barrier of a
# conjugated bond, which is 2 in the units used here.
STRETCH_WEIGHT = 100.0
BEND_WEIGHT = 15.0

# Weight of the overlap between atoms of the whole structure against the
# energy of the joints. It is so large that overlaps are always avoided first.
CLASH_WEIGHT = 1000.0
# If only the bonds of a bent linker have to bend to avoid the last bit of overlap,
# they may cost this much more. It is what one bond costs that is bent by 25
# degrees. Without a limit, a linker would turn to its wrong side for it.
MAX_BEND_FOR_ROOM = 3.0
# The rest of the energy, overlaps included, has to be as low as anywhere for that.
# From there to this much more, the allowance goes down to nothing. A sharp limit
# would let the smallest error decide.
MAX_REST = 0.05
# Step (degrees) of the scan for the best twist.
CLASH_SCAN_STEP = 5
MAX_CLASH_SWEEPS = 5
# The best twist of the scan is refined this often, each time with steps that are
# smaller by this factor, down to 0.001 degrees. If it were left on a grid, an
# error in the last digit could move it by a whole step, and the next linkers
# with it.
N_REFINEMENTS = 6
REFINEMENT = 4
# A linker that was turned by less than this (radians) changes nothing for others.
SAME_TWIST = np.radians(0.01)
# An overlap that costs less is none. It is what two atoms cost that are too close
# by about 0.001 angstrom.
NO_CLASH = 1e-4
# Weight (per square radian) that keeps a linker where it is if all twists nearby
# are the same. With it, a step of the scan has to gain about SAME_COST.
STAY_WEIGHT = 0.1

VDW_RADII = np.nan_to_num(vdw_radii, nan=DEFAULT_RADIUS)

# No axis of a regular net is perpendicular or parallel to this direction.
REFERENCE = np.array([1.0, np.sqrt(2.0), np.pi])

# Both sides of a linker are alike if its atoms are balanced within this
# (angstrom).
SAME_SIDE = 1e-3


#: Returns the overlap of a linker with others at each of some twists.
type Clash = Callable[[ArrayLike], NDArray[np.float64]]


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
    hidden = set(bb.connection_point_indices.tolist())

    attached = bb.anchors.tolist()
    members = []
    for atom in attached:
        near = {} if atom < 0 else dict.fromkeys(bonded[atom], 1)
        for k in bonded[atom]:
            for m in bonded[k]:
                near.setdefault(m, 2)
        members.append(
            [(k, n) for k, n in near.items() if k != atom and k not in hidden]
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
        connection_normals(bb),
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
    second = int(np.argmax(np.sum(arms**2, axis=1)))
    heights = np.cross(arms, arms[second])
    return first, second, int(np.argmax(np.sum(heights**2, axis=1)))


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
    bonded = _bonded(bb)
    return np.array(
        [
            np.zeros(3)
            if atom < 0
            else _group_normal(bb.atoms.positions, bonded, point, atom)
            for point, atom in zip(
                bb.connection_point_indices, bb.anchors, strict=True
            )
        ]
    )


def _bonded(bb: BuildingBlock) -> list[list[int]]:
    """Return, for every atom of a block, the atoms it is bonded to."""
    bonded: list[list[int]] = [[] for _ in range(bb.n_atoms)]
    for i, j in bb.bonds:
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

    ``atom`` is the one that ``point`` is attached to.
    """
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
        return directions[:, 0]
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
    depths, radii, bonds, numbers = (
        (a[..., np.newaxis], b[..., np.newaxis, :])
        for a, b in (
            (first.depths, second.depths),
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
    limits = np.where(counted, radii[0] + radii[1], 0.0)
    across = first.offsets[..., np.newaxis] - second.offsets[..., np.newaxis, :]
    distances = np.sqrt(
        (depths[0] + depths[1] + gap) ** 2 + across.real**2 + across.imag**2
    )
    contacts = np.maximum(limits - distances, 0.0) ** 2
    costs: NDArray[np.float64] = energy + CONTACT_WEIGHT * np.sum(
        contacts, axis=(-2, -1)
    )
    return costs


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


def _coplanar_twist(first: Tips, second: Tips) -> float | None:
    """Return the smallest turn of the second plane into the first one.

    Of two planes at right angles, both turns are the smallest. Then it is the
    positive one, whatever the rounding errors.
    """
    turn = np.conj(second.planes) * first.planes
    if np.abs(turn) < 1e-6:
        return None
    angle = float(np.angle(turn))
    return (angle + 2 * np.pi if angle < SAME_SIDE - np.pi else angle) / 2


def is_straight(bb: BuildingBlock) -> bool:
    """Return whether all atoms of a linker lie on its axis."""
    first, second = bb.connection_points
    offsets = np.cross(bb.atoms.positions - first, unit(second - first))
    straight: bool = (
        np.linalg.norm(offsets, axis=1).max() < STRAIGHT_LINKER_RADIUS
    )
    return straight


def stand_up(linker: BuildingBlock) -> BuildingBlock:
    """Return a copy of a linker in a position that its atoms define.

    Its axis runs along x and the plane in which most of it lies has a fixed
    angle about the axis. So it does not matter how the linker lay in its file
    when it is turned in steps.
    """
    along, across = _split(linker)
    weights = linker.atoms.numbers / max(linker.atoms.numbers.sum(), 1)
    spread, side = weights @ across**2, _heavier_side(linker)
    turn = 0.0
    if abs(spread) > SAME_SIDE:
        turn = -np.angle(spread) / 2
        if (side * np.exp(1j * turn)).real < 0:
            turn += np.pi
    elif abs(side) > SAME_SIDE:
        turn = -np.angle(side)
    across = across * np.exp(1j * turn)

    linker = linker.copy()
    linker.atoms.positions = np.column_stack(
        [along, across.real, across.imag]
    ) @ axis_frame([1, 0, 0])
    return linker


def _split(
    linker: BuildingBlock,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Return how far atoms are along the axis of a linker, and across it.

    The second number is complex, for the last two vectors of its frame.
    """
    first, second = linker.connection_points
    body = linker.atoms.positions - linker.centroid
    along, right, up = (body @ axis_frame(second - first).T).T
    return along, right + 1j * up


def _heavier_side(linker: BuildingBlock) -> complex:
    """Return in which direction most of a linker lies next to its axis.

    The complex number is zero if both sides are alike.
    """
    along, across = _split(linker)
    numbers = linker.atoms.numbers
    # Atoms count more towards the second end, or else a linker with the same
    # group on either side would have none.
    weights = numbers * (1 + along / max(np.ptp(along), 1e-6))
    side: complex = weights @ across / max(numbers.sum(), 1)
    return side


@dataclass(frozen=True, slots=True)
class _Rod:
    """A linker mounted on its axis, free to turn about it.

    Attributes
    ----------
    slot : int
        Edge slot of the linker.
    is_straight : bool
        Whether all its atoms lie on the axis, so that turning it does nothing.
    center : numpy.ndarray of shape (3,)
        Midpoint of the edge.
    frame : numpy.ndarray of shape (3, 3)
        Axis of the edge and two directions across it, as rows.
    body : numpy.ndarray of shape (n, 3)
        Atoms of the untwisted linker relative to ``center``, in ``frame``.
    joints : tuple
        For both ends the :class:`Tips` of the node and of the untwisted
        linker.
    bonds : list of tuple of numpy.ndarray
        For both ends the directions, in ``frame``, in which the bond leaves
        the node and the untwisted linker. Ends that only touch have none.
    adjacent : list of tuple
        A linker atom, a node slot, the lattice translation of the node and
        one of its atoms, for all pairs of atoms at most two bonds apart.
        Their distance says nothing.
    side : complex
        Where most of the untwisted linker lies next to its axis, along the
        last two vectors of ``frame``.
    """

    slot: int
    is_straight: bool
    center: NDArray[np.float64]
    frame: NDArray[np.float64]
    body: NDArray[np.float64]
    joints: tuple[tuple[Tips, Tips], ...]
    bonds: list[tuple[NDArray[np.float64], NDArray[np.float64]]]
    adjacent: list[tuple[int, int, Image, int]]
    side: complex

    def positions(self, twist: float) -> NDArray[np.float64]:
        """Return the atoms after turning the linker by an angle (radians)."""
        cos, sin = np.cos(twist), np.sin(twist)
        turn = np.array([[1, 0, 0], [0, cos, sin], [0, -sin, cos]])
        atoms: NDArray[np.float64] = self.center + self.body @ turn @ self.frame
        return atoms

    def energy(self, twists: ArrayLike) -> NDArray[np.float64]:
        """Return the energy of both joints for an array of angles."""
        return self.bend_energy(twists) + sum(
            joint_energy(node, linker.turned(twists))
            for node, linker in self.joints
        )

    def bend_energy(self, twists: ArrayLike) -> NDArray[np.float64]:
        """Return the part of the energy that is due to bent bonds.

        The bonds of a bent linker leave it at an angle to the axis, and only
        one twist continues those of the nodes.
        """
        turns = np.exp(1j * np.asarray(twists))
        energy = np.zeros(len(turns))
        for node, linker in self.bonds:
            across = (linker[1] + 1j * linker[2]) * turns
            cosines = np.column_stack([across.real, across.imag]) @ node[1:]
            bends = _bend(cosines + linker[0] * node[0])
            energy += BEND_WEIGHT * bends**2
        return energy

    def best_twist(self) -> float:
        """Return the twist of lowest energy.

        Twists to both sides are often equally good. If the bonds are bent
        less on one side, it is taken, and otherwise the one that
        turns away from the plane of the first node in the same sense for
        all parallel linkers. They also turn the same side to ``REFERENCE``,
        however they lie in their files.
        """
        starts = [_coplanar_twist(*joint) for joint in self.joints]
        start = next((twist for twist in starts if twist is not None), None)
        if start is None:
            start = -np.angle(self.side) if abs(self.side) > SAME_SIDE else 0
        elif (self.side * np.exp(1j * start)).real < -SAME_SIDE:
            # A plane is the same after half a turn, but the linker need not
            # be.
            start += np.pi
        sense = 1 if self.frame[0] @ REFERENCE > 0 else -1
        twists = start + sense * TWISTS
        return start + sense * preferred_twist(
            self.energy(twists), self.bend_energy(twists)
        )


def lay_linkers(
    edges: Sequence[EdgeEnds],
    cell: NDArray[np.float64],
    bbs: Blocks,
    permutations: Permutations,
    groups: Sequence[Groups | None] | None = None,
) -> dict[int, BuildingBlock]:
    """Lay linkers between placed nodes and turn them to fit in.

    Every linker gets the twist that suits the groups it is bonded to best,
    see :func:`joint_energy`. Only if atoms then overlap elsewhere is it
    turned further, as little as is needed to avoid that.

    Parameters
    ----------
    edges : list of EdgeEnds
        Ends of all edge slots.
    cell : numpy.ndarray of shape (3, 3)
        Unit cell of the framework.
    bbs : list of BuildingBlock or None
        Placed blocks in the node slots, linkers in the edge slots.
    permutations : list
        Connection-point permutations by slot.
    groups : list of Groups or None, optional
        The groups of ``bbs`` if they are known.

    Returns
    -------
    dict
        Maps every edge slot with a linker to its placed copy.
    """
    if groups is None:
        groups = groups_by_slot(bbs)
    rods = [
        _mount(edge, cell, bbs, groups, permutations)
        for edge in edges
        if bbs[edge.slot] is not None
    ]
    twists = _avoid_clashes(rods, cell, bbs)

    laid = {}
    for rod, twist in zip(rods, twists, strict=True):
        laid[rod.slot] = filled(bbs, rod.slot).copy()
        laid[rod.slot].atoms.set_positions(rod.positions(twist))
    return laid


def _mount(
    edge: EdgeEnds,
    cell: NDArray[np.float64],
    bbs: Blocks,
    groups: Sequence[Groups | None],
    permutations: Permutations,
) -> _Rod:
    """Return the linker of an edge, ready to be turned about its axis."""
    linker, own = filled(bbs, edge.slot), filled(groups, edge.slot)
    order = np.asarray(permutations[edge.slot])
    first, second = linker.connection_points[order]
    ends = edge.points(permutations)
    start, stop = (
        filled(bbs, node).connection_points[point] for node, point in ends
    )
    stop = stop + np.array(edge.image) @ cell

    joints, bonds, adjacent = [], [], []
    frame, own_frame = axis_frame(stop - start), axis_frame(second - first)
    for (node, point), image, own_point, side in zip(
        ends, ((0, 0, 0), edge.image), order, (1, -1), strict=True
    ):
        there = filled(groups, node)
        joints.append(
            (
                there.tips(point, frame, side),
                own.tips(own_point, own_frame, -side),
            )
        )
        atom = there.attached[point]
        own_atom = own.attached[own_point]
        if atom < 0 or own_atom < 0:
            continue
        _, out = _hook(filled(bbs, node), there, point)
        _, back = _hook(linker, own, own_point)
        if out is not None and back is not None:
            bonds.append((frame @ out, own_frame @ back))
        near = (atom, *there.bonded[atom])
        adjacent += [(own_atom, node, image, k) for k in near]
        adjacent += [(k, node, image, atom) for k in own.bonded[own_atom]]

    return _Rod(
        slot=edge.slot,
        is_straight=own.is_straight,
        center=(start + stop) / 2,
        frame=frame,
        body=(linker.atoms.positions - linker.centroid) @ own_frame.T,
        joints=tuple(joints),
        bonds=bonds,
        adjacent=adjacent,
        side=_heavier_side(linker),
    )


@dataclass(frozen=True, slots=True)
class _Crowd:
    """The real atoms of all placed blocks that have any, one after the other.

    Attributes
    ----------
    rows : dict
        Maps the slot of a block to the slice of the arrays with its atoms.
    atoms : dict
        Maps the slot to the indices that these atoms have in the block.
    radii : numpy.ndarray of shape (n,)
        See :func:`~pormake.assembly.contacts.clash_radii`.
    positions : numpy.ndarray of shape (n, 3)
        Where the atoms currently are.
    """

    rows: dict[int, slice]
    atoms: dict[int, NDArray[np.int64]]
    radii: NDArray[np.float64]
    positions: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _Surroundings:
    """The atoms that a linker might touch in the course of a turn.

    Attributes
    ----------
    slots : set of int
        The blocks they belong to.
    rows : numpy.ndarray of int, shape (n,)
        Their places in the :class:`_Crowd`.
    shifts : numpy.ndarray of shape (n, 3)
        Lattice translations (angstrom) of the copies that are close.
    bonded : numpy.ndarray of int, shape (2, m)
        Pairs of atoms that are at most two bonds apart: places among the
        real atoms of the linker and in ``rows``.
    """

    slots: set[int]
    rows: NDArray[np.int64]
    shifts: NDArray[np.float64]
    bonded: NDArray[np.int64]


def _avoid_clashes(
    rods: Sequence[_Rod], cell: NDArray[np.float64], bbs: Blocks
) -> list[float]:
    """Return a twist for every linker that keeps its atoms clear of others.

    Linkers start with the best twist for their joints. Those that overlap
    with a node or another linker are turned one by one, until nothing
    improves any more. Twists without any overlap are preferred as long as
    only bonds have to bend for them, and not too much. In a cell without room
    all linkers stay as they are, since everything overlaps there.
    """
    twists = [0.0 if rod.is_straight else rod.best_twist() for rod in rods]
    turnable = [n for n, rod in enumerate(rods) if not rod.is_straight]
    crowd = _gather(rods, twists, bbs)
    if not turnable or not has_room(len(crowd.radii), cell):
        return twists
    surroundings = _find_surroundings(rods, crowd, cell)
    turnable = [n for n in turnable if surroundings[n] is not None]

    scan = np.radians(np.arange(0, 360, CLASH_SCAN_STEP))
    starts = list(twists)
    known = {}

    # A linker only needs another look after one beside it was turned.
    can_turn = {rods[n].slot for n in turnable}
    unsettled = set(can_turn)
    for _ in range(MAX_CLASH_SWEEPS):
        for n in turnable:
            rod = rods[n]
            if rod.slot not in unsettled:
                continue
            unsettled.remove(rod.slot)
            around = filled(surroundings, n)
            clash = _clash_function(rod, crowd, around)
            now = float(CLASH_WEIGHT * clash(twists[n]))
            if now <= NO_CLASH:
                continue
            if n not in known:
                tried = starts[n] + scan
                known[n] = rod.energy(tried), rod.bend_energy(tried)
            before = twists[n]
            twists[n] = _turn_away(
                rod, clash, before, now, starts[n] + scan, *known[n]
            )
            crowd.positions[crowd.rows[rod.slot]] = rod.positions(twists[n])[
                crowd.atoms[rod.slot]
            ]
            if abs(twists[n] - before) > SAME_TWIST:
                unsettled |= can_turn & around.slots
        if not unsettled:
            break
    return twists


def _turn_away(
    rod: _Rod,
    clash: Clash,
    twist: float,
    now: float,
    tried: NDArray[np.float64],
    energies: NDArray[np.float64],
    bends: NDArray[np.float64],
) -> float:
    """Find the twist at which a linker has the most room.

    Parameters
    ----------
    rod : _Rod
        The linker.
    clash : callable
        Result of :func:`_clash_function`.
    twist, now : float
        Its present twist, and what the overlap there costs.
    tried, energies, bends : numpy.ndarray of shape (n,)
        Twists in equal steps over a full turn, the energy of the joints there,
        and the part of it that is due to bent bonds.

    Returns
    -------
    float
        The best twist. It is the bottom of the valley in which the linker is now,
        unless another one is clearly better.
    """
    clashes = CLASH_WEIGHT * clash(tried)
    others = energies - bends + clashes
    least = others.min()
    # Where atoms overlap at every twist, bending bonds does not help.
    left = np.min(clashes + others - least) / MAX_REST
    allowance = MAX_BEND_FOR_ROOM * max(1.0 - left, 0.0)

    def rate(
        energies: NDArray[np.float64],
        bends: NDArray[np.float64],
        clashes: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the costs of some twists."""
        rest = (energies - bends + clashes - least) / MAX_REST
        costs: NDArray[np.float64] = (
            energies + clashes + allowance * np.clip(rest, 0.0, 1.0)
        )
        return costs

    def rate_at(twists: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the costs of an array of twists."""
        return rate(
            rod.energy(twists),
            rod.bend_energy(twists),
            CLASH_WEIGHT * clash(twists),
        )

    costs = rate(energies, bends, clashes)
    lowest = costs.min()
    # The less atoms overlap, the less reason there is to go elsewhere.
    pressure = min((now - NO_CLASH) / MAX_REST, 1.0)
    gain = pressure * (rate_at(np.array([twist]))[0] - lowest)
    found = twist
    if lowest + gain > nearly(lowest):
        ring = np.concatenate([costs[-1:], costs, costs[:1]])
        found = tried[_first_valley(ring, SAME_COST)]

    # The bottom of a valley moves by as little as the atoms do, but the best
    # twist of a scan jumps from one to the next.
    size = np.radians(CLASH_SCAN_STEP)
    ends = np.full(1, np.inf)
    for _ in range(N_REFINEMENTS):
        size /= REFINEMENT
        steps = size * np.arange(-REFINEMENT, REFINEMENT + 1)
        # Where there is no valley, the twist stays as it is.
        costs = rate_at(found + steps) + STAY_WEIGHT * steps**2
        found += steps[_first_valley(np.concatenate([ends, costs, ends]))]
    return found


def _first_valley(costs: NDArray[np.float64], same: float = 0.0) -> int:
    """Return the index of the first valley that is as deep as any other.

    If a linker can turn to either side of an atom, both valleys are the same but
    for rounding errors, which must not decide.

    Parameters
    ----------
    costs : numpy.ndarray of shape (n + 2,)
        The costs, with one neighbor at either end that cannot be chosen and is
        not counted.
    same : float, optional
        A cost may be higher than the next one by this much. Where everything is
        the same, the first one counts.
    """
    inner = costs[1:-1]
    is_valley = inner <= np.minimum(costs[:-2], costs[2:]) + same
    return int(np.argmax(is_valley & (inner <= nearly(inner.min()))))


def _gather(
    rods: Sequence[_Rod], twists: Sequence[float], bbs: Blocks
) -> _Crowd:
    """Return the real atoms of all blocks with linkers at given twists."""
    placed = {
        rod.slot: rod.positions(twist)
        for rod, twist in zip(rods, twists, strict=True)
    }
    rows, atoms, radii, positions = {}, {}, [], []
    n_atoms = 0
    for slot, bb in enumerate(bbs):
        if bb is not None:
            real = np.flatnonzero(~(bb.atoms.symbols == "X"))
            if not real.size:
                continue
            rows[slot] = slice(n_atoms, n_atoms + len(real))
            n_atoms += len(real)
            atoms[slot] = real
            radii.append(clash_radii(bb.atoms.numbers[real]))
            positions.append(placed.get(slot, bb.atoms.positions)[real])
    return _Crowd(rows, atoms, np.concatenate(radii), np.concatenate(positions))


def _find_surroundings(
    rods: Sequence[_Rod],
    crowd: _Crowd,
    cell: NDArray[np.float64],
    with_own_images: bool = False,
) -> list[_Surroundings | None]:
    """Return the :class:`_Surroundings` of every rod, or None without any.

    The periodic images of the rod itself turn along with it. They are only
    listed if the caller can deal with that.
    """
    centers = {
        slot: np.mean(crowd.positions[rows], axis=0)
        for slot, rows in crowd.rows.items()
    }
    # Turning does not move the center of a linker.
    centers |= {rod.slot: rod.center for rod in rods if rod.slot in centers}
    slots = list(centers)
    reaches = [
        np.max(
            np.linalg.norm(crowd.positions[rows] - centers[slot], axis=1)
            + crowd.radii[rows]
        )
        for slot, rows in crowd.rows.items()
    ]
    first, second, shifts = primitive_neighbor_list(
        "ijS", (True,) * 3, cell, np.array(list(centers.values())), reaches
    )
    found: dict[int, list[tuple[int, Image]]] = {slot: [] for slot in slots}
    for i, j, shift in zip(first, second, shifts.tolist(), strict=True):
        if i != j or with_own_images:
            found[slots[i]].append((slots[j], tuple(shift)))
    return [
        _surround(rod, crowd, cell, found[rod.slot])
        if found.get(rod.slot)
        else None
        for rod in rods
    ]


def _surround(
    rod: _Rod,
    crowd: _Crowd,
    cell: NDArray[np.float64],
    near: list[tuple[int, Image]],
) -> _Surroundings:
    """Return the :class:`_Surroundings` of a rod.

    ``near`` lists the slot and the lattice translation of all blocks close by.
    """
    shifts = np.array([shift for _, shift in near]) @ cell
    sizes = [len(crowd.atoms[slot]) for slot, _ in near]
    starts = dict(zip(near, np.cumsum([0, *sizes]).tolist(), strict=False))
    own_atoms = crowd.atoms[rod.slot].tolist()
    bonded = [
        (own_atoms.index(own), starts[node, image] + int(place))
        for own, node, image, atom in rod.adjacent
        if own in own_atoms and (node, image) in starts
        for place in np.flatnonzero(crowd.atoms[node] == atom)
    ]
    rows = np.arange(len(crowd.radii))
    return _Surroundings(
        {slot for slot, _ in near},
        np.concatenate([rows[crowd.rows[slot]] for slot, _ in near]),
        np.repeat(shifts, sizes, axis=0),
        np.reshape(bonded, (-1, 2)).astype(int).T,
    )


def _clash_function(rod: _Rod, crowd: _Crowd, around: _Surroundings) -> Clash:
    """Return a function from twists of a linker to its overlap with others.

    On a full turn, most atoms never come near any other. Only the pairs that
    do are kept, with the terms of their squared distance
    ``base - 2 * (cosine * cos(twist) + sine * sin(twist))``.
    """
    own_radii = crowd.radii[crowd.rows[rod.slot]]
    along, right, up = rod.body[crowd.atoms[rod.slot]].T[:, :, np.newaxis]
    distance = np.hypot(right, up)

    radii = crowd.radii[around.rows]
    others = crowd.positions[around.rows] + around.shifts - rod.center
    other_along, other_right, other_up = (others @ rod.frame.T).T
    other_distance = np.hypot(other_right, other_up)
    # Most atoms are outside of the cylinder in which the linker turns.
    reach = own_radii.max() + radii
    inside = (
        (other_along > along.min() - reach)
        & (other_along < along.max() + reach)
        & (other_distance < distance.max() + reach)
    )
    radii, other_along, other_right, other_up, other_distance = (
        values[inside]
        for values in (
            radii,
            other_along,
            other_right,
            other_up,
            other_distance,
        )
    )

    limits = own_radii[:, np.newaxis] + radii
    apart = (along - other_along) ** 2
    close = apart + (distance - other_distance) ** 2 < limits**2
    own, other = around.bonded[:, inside[around.bonded[1]]]
    close[own, (np.cumsum(inside) - 1)[other]] = False

    limits = limits[close]
    base = (apart + distance**2 + other_distance**2)[close]
    cosine = (right * other_right + up * other_up)[close]
    sine = (right * other_up - up * other_right)[close]

    def clash(twists: ArrayLike) -> NDArray[np.float64]:
        """Return the overlap at each twist."""
        twists = np.asarray(twists)[..., np.newaxis]
        squares = base - 2 * (cosine * np.cos(twists) + sine * np.sin(twists))
        distances = np.sqrt(np.maximum(squares, 0.0))
        return np.sum(np.maximum(1 - distances / limits, 0.0) ** 2, axis=-1)

    return clash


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
    cell = topology.atoms.cell[:]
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
            _hook(filled(bbs, slot), filled(groups, slot), point)
            for slot, point in (first, second)
        )
        strain += STRETCH_WEIGHT * np.sum((there + shift - here) ** 2)
        # Blocks that only touch have a distance but no angle.
        if out is not None and back is not None:
            strain += float(BEND_WEIGHT * _bend(out @ back) ** 2)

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
            residuals[edge.slot] = [
                twist(node, own.tips(point, frame, side))
                for node, point, side in zip(
                    (near, far), order, (-1, 1), strict=True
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
    start = _coplanar_twist(first, second)
    twists = np.append((start or 0.0) + TWISTS, 0.0)
    energies = joint_energy(first, second.turned(twists), gap)
    scan, now = energies[:-1], energies[-1]
    # The scan may just miss the lowest energy, and nothing is better than that.
    energy = max(float(now - scan.min()), 0.0)
    if start is None:
        return np.nan, energy
    # Planes are the same after half a turn, and after a reflection.
    angles = np.degrees([start, preferred_twist(scan)]) % 180
    angles = np.minimum(angles, 180 - angles)
    return abs(angles[0] - angles[1]), energy


def _bend(cosine: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the angle between two halves of a bond and a straight line."""
    return np.arccos(np.clip(-cosine, -1.0, 1.0))


def _hook(
    bb: BuildingBlock, groups: Groups, point: int
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Return a connection point and the direction of the bond through it.

    There is no direction at an open end.
    """
    here = bb.connection_points[point]
    if groups.attached[point] < 0:
        return here, None
    return here, unit(here - bb.atoms.positions[groups.attached[point]])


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
    scaled: NDArray[np.float64] = vectors / np.linalg.norm(
        vectors, axis=-1, keepdims=True
    )
    return scaled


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
