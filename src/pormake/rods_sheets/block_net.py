"""Nets whose vertices are blocks that repeat in directions of their own.

A framework is a periodic graph of rigid blocks. Some of them are finite, some
repeat along one lattice vector of the crystal (rods), some along two (sheets), and
these directions may differ from block to block. Every edge joins a connection
point of one block to one of another and says in which unit cell the other one
lies. This is all of the chemistry: whatever happens to the geometry, the bonds of
the framework are those of the graph. Where a bond is longer or shorter than the two
connection points say, see :mod:`~pormake.rods_sheets.joint_lengths`, they are moved
along their bonds for the search and back to their blocks in the end.

:func:`solve` finds the geometry: the cell, and the place and the turn of every
block, such that connection points meet, bonds go on straight, and every rod and
sheet repeats along its lattice vectors. It starts from an approximate cell and
approximate places and goes to the nearest arrangement of least strain:

1. *Turn* every block towards the blocks around it. Rods can only turn about
   their axis then, and sheets not at all.
2. *Close* the joints. With all turns fixed, the gaps are linear in the cell and in
   the places of the blocks. Both steps are repeated, since each improves the
   start of the other.
3. *Relax* everything together with
   :class:`~pormake.assembly.rigid_blocks.RigidBlocks`, which knows bends, twists
   and overlapping atoms, first without the overlap.
4. *Lay linkers.* A block with two neighbors can turn about the line between them.
   Every such turn is tried.
"""

from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..assembly.contacts import CLASH_FRACTION
from ..assembly.moving_vectors import Arrangement
from ..assembly.rigid_blocks import RigidBlocks
from ..assembly.twist import have_directions, outward_directions, unit
from ..blocks.building_block import BuildingBlock
from ..blocks.metals import is_metal
from ..blocks.periodic_block import Block, PeriodicBlock
from .joint_lengths import (
    Arm,
    count_changes,
    extension,
    find_arms,
    total_strangeness,
)

# Joints that fit worse than this are not bonds any more (angstrom, degrees).
MAX_GAP = 0.5
MAX_BEND = 30.0

# Blocks are stretched along their lattice by at most this. It is the difference
# between two periods that have to be the same.
MAX_STRAIN = 0.02

# How often blocks are turned and joints closed before all is relaxed together.
# After 40 rounds, or after 4, none of the arrangements of 79 crystals differed from
# this by 0.05 angstrom.
_ROUNDS = 12
# Angstrom. What a bend of one radian counts in these rounds, see
# :data:`~pormake.rods_sheets.overlays.BEND_LENGTH`.
_ARM = 0.5
# In the linear equations, a period counts this many times as much as a joint, and
# the wish to stay where a block is this small part of it.
_PERIOD_FACTOR = 30.0
_STAY_FACTOR = 1e-3

# Steps (degrees) in which blocks with two neighbors are turned about the line
# between them.
_TURN_STEP = 30


class PeriodicBuildError(ValueError):
    """The blocks cannot be joined on the net."""


class Partner(NamedTuple):
    """The other side of a joint, as seen from a connection point.

    Attributes
    ----------
    body : int
        The other block.
    point : int
        The number of its connection point.
    image : numpy.ndarray of int, shape (3,)
        Its unit cell.
    """

    body: int
    point: int
    image: NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class BlockNet:
    """A periodic graph of building blocks.

    Attributes
    ----------
    blocks : list of BuildingBlock or PeriodicBlock
        The vertices.
    periods : list of numpy.ndarray of int, shape (d, 3)
        For every block the translations of the crystal along which it
        repeats, one for each of its own lattice vectors.
    joints : numpy.ndarray of int, shape (m, 7)
        The edges: a block, the number of its connection point, the other block and
        its connection point, and the unit cell of the other one.
    """

    blocks: list[Block]
    periods: list[NDArray[np.int64]]
    joints: NDArray[np.int64]

    def __post_init__(self) -> None:
        """Refuse a graph that leaves something open.

        Raises
        ------
        PeriodicBuildError
            If a connection point is not used exactly once, or a block repeats
            in more or fewer directions than the graph says.
        """
        used = Counter(
            pair
            for joint in np.asarray(self.joints).tolist()
            for pair in (tuple(joint[:2]), tuple(joint[2:4]))
        )
        for k, (block, rows) in enumerate(
            zip(self.blocks, self.periods, strict=True)
        ):
            rank = block.periodicity
            # NumPy 1.26 has no rank for a matrix without rows.
            if len(rows) != rank or (
                rank and np.linalg.matrix_rank(np.reshape(rows, (-1, 3))) < rank
            ):
                raise PeriodicBuildError(
                    f"{block.name} repeats in {rank} directions, but the net "
                    f"gives it {len(rows)}"
                )
            for point in range(block.n_connection_points):
                if (n := used.pop((k, point), 0)) != 1:
                    raise PeriodicBuildError(
                        f"connection point {point} of {block.name} has {n} "
                        "partners, not 1"
                    )
        if used:
            raise PeriodicBuildError(
                f"the net joins connection points that no block has: "
                f"{sorted(used)[:3]}"
            )

    @cached_property
    def ends(self) -> list[list[Partner]]:
        """list of list of Partner: That of every connection point of a block."""
        partners = {}
        for a, p, b, q, *image in np.asarray(self.joints).tolist():
            partners[a, p] = Partner(b, q, np.array(image))
            partners[b, q] = Partner(a, p, -np.array(image))
        return [
            [partners[k, p] for p in range(block.n_connection_points)]
            for k, block in enumerate(self.blocks)
        ]


@dataclass(frozen=True)
class Junction:
    """How well two blocks fit together at one bond between them.

    Attributes
    ----------
    edge : int
        Edge slot of the net.
    node : int
        Node slot on this side of the bond.
    connection_point : int
        Atom index of the connection point in the block at ``node``.
    elements : (str, str)
        The atoms that are bonded, that of the block at ``node`` first.
    length : float
        Length of the bond in angstrom.
    gap : float
        Distance in angstrom between the connection points of both blocks, or from
        where they should be if a bond of the usual length keeps them apart.
    bend : float
        Angle in degrees by which the bonds to them miss a straight line.
    twist : float
        Angle in degrees between the planes that meet here, from 0 to 90.
        NaN if one side has no planar group.
    copy : int
        Which block at ``node`` it is. Beside a rod, one slot can hold several
        copies of a block, one above the other.
    """

    edge: int
    node: int
    connection_point: int
    elements: tuple[str, str]
    length: float
    gap: float
    bend: float
    twist: float
    copy: int = 0


@dataclass(frozen=True, eq=False)
class Solution:
    """Blocks at their places.

    Attributes
    ----------
    net : BlockNet
        What is joined to what.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows, right-handed.
    blocks : list of BuildingBlock or PeriodicBlock
        The placed blocks. Rods and sheets repeat exactly along the lattice.
    strain : float
        Sum of the squares that were made small, in the units of
        ``info["strain"]`` of the finite builder.
    strains : list of float
        Largest relative change of a period of each block.
    min_contact : float
        Closest distance between atoms of different blocks, relative to the sum of
        their van der Waals radii, 1 at most.
    gaps, bends : numpy.ndarray of shape (m,)
        Misfit of every joint (angstrom, degrees).
    """

    net: BlockNet
    cell: NDArray[np.float64]
    blocks: list[Block]
    strain: float
    strains: list[float]
    min_contact: float
    gaps: NDArray[np.float64] = field(repr=False)
    bends: NDArray[np.float64] = field(repr=False)

    @cached_property
    def _arm_pairs(self) -> list[tuple[Arm, Arm]]:
        arms = [find_arms(block) for block in self.net.blocks]
        return [
            (arms[a][p], arms[b][q])
            for a, p, b, q, *_ in np.asarray(self.net.joints).tolist()
        ]

    @property
    def strangeness(self) -> float:
        """float: How little the joined ends were made for each other.

        See :func:`~pormake.rods_sheets.joint_lengths.strangeness`.
        """
        return total_strangeness(self._arm_pairs)

    @cached_property
    def changes(self) -> tuple[int, int]:
        """Changes in the bonds to choose among similar fits."""
        return count_changes(self._arm_pairs)

    @property
    def is_joined(self) -> bool:
        """bool: Whether all joints fit well enough to be bonds."""
        return bool(
            (self.gaps <= MAX_GAP).all()
            and (self.bends <= MAX_BEND).all()
            and max(self.strains, default=0.0) <= MAX_STRAIN
        )

    def turned(self, turn: NDArray[np.float64]) -> "Solution":
        """Return the solution after a rotation of the whole crystal."""
        blocks: list[Block] = [block.transformed(turn) for block in self.blocks]
        return replace(self, cell=self.cell @ turn, blocks=blocks)

    def check(self, name: str) -> None:
        """Raise an error that names the worst joint if the blocks do not fit.

        Parameters
        ----------
        name : str
            Name of the net.

        Raises
        ------
        PeriodicBuildError
            If the blocks are not :attr:`joined <is_joined>`.
        """
        if self.is_joined:
            return
        stretched = int(np.argmax(self.strains))
        if self.strains[stretched] > MAX_STRAIN:
            raise PeriodicBuildError(
                f"the blocks do not fit together on {name}: "
                f"{self.net.blocks[stretched].name} would have to be stretched "
                f"by {100 * self.strains[stretched]:.1f}% to repeat with the "
                f"others, the limit is {100 * MAX_STRAIN:.0f}%"
            )
        worst = int(
            np.argmax(np.maximum(self.gaps / MAX_GAP, self.bends / MAX_BEND))
        )
        a, p, b, q, *_ = self.net.joints[worst].tolist()
        one, other = self.net.blocks[a], self.net.blocks[b]
        raise PeriodicBuildError(
            f"the blocks do not fit together on {name}: at best, connection "
            f"point {one.connection_point_indices[p]} of {one.name} (block {a}) "
            f"is {self.gaps[worst]:.2f} angstrom away from its partner, point "
            f"{other.connection_point_indices[q]} of {other.name} (block {b}), "
            f"and bent by {self.bends[worst]:.0f} degrees; the limits are "
            f"{MAX_GAP} angstrom and {MAX_BEND:.0f} degrees"
        )


def regular_start(
    net: BlockNet,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Find a cell and places for blocks that follow from their bonds alone.

    Every block is put in the middle of its neighbors, and the cell is the one in
    which the edges point in all directions alike (the standard realization of a
    periodic graph). Its size follows from how far the connection points are from the
    middles of their blocks.

    Parameters
    ----------
    net : BlockNet

    Returns
    -------
    cell : numpy.ndarray of shape (3, 3)
        Right-handed.
    centers : numpy.ndarray of shape (n, 3)

    Raises
    ------
    PeriodicBuildError
        If the net does not repeat in three directions.
    """
    n = len(net.blocks)
    joints = np.asarray(net.joints)
    reaches = [
        np.linalg.norm(
            block.connection_points - block.connection_points.mean(axis=0),
            axis=1,
        )
        for block in net.blocks
    ]
    edges = [
        (a, b, image, reaches[a][p] + reaches[b][q])
        for a, p, b, q, *image in joints.tolist()
    ]
    # A rod is bonded to itself in the next period.
    for body, (block, rows) in enumerate(
        zip(net.blocks, net.periods, strict=True)
    ):
        for row, vector in zip(rows, block.lattice, strict=False):
            edges.append((body, body, row, np.linalg.norm(vector)))
    ends = np.zeros((len(edges), n))
    for k, (a, b, *_) in enumerate(edges):
        ends[k, b] += 1.0
        ends[k, a] -= 1.0
    images = np.array([image for *_, image, _ in edges], dtype=float)
    places = np.linalg.lstsq(ends, -images, rcond=None)[0]
    vectors = ends @ places + images
    spread = vectors.T @ vectors
    if np.linalg.matrix_rank(spread) < 3:
        raise PeriodicBuildError(
            "the blocks are not joined in three directions, so the size of "
            "their cell is not determined"
        )
    size = sum(length**2 for *_, length in edges) / 3
    cell: NDArray[np.float64]
    cell = np.linalg.cholesky(size * np.linalg.inv(spread))
    return cell, places @ cell


def solve(
    net: BlockNet,
    cell: ArrayLike,
    centers: ArrayLike,
    turns: Sequence[NDArray[np.float64] | None] | None = None,
) -> Solution:
    """Find the arrangement of least strain next to an approximate one.

    Parameters
    ----------
    net : BlockNet
        The blocks and what is joined to what.
    cell : array_like of shape (3, 3)
        Approximate lattice vectors as rows. They must have a volume.
    centers : array_like of shape (n, 3)
        Approximate places of the blocks: the means of their connection points.
    turns : list of (numpy.ndarray of shape (3, 3) or None), optional
        How the blocks are turned at first, for row vectors. Those without a turn
        are turned towards their neighbors, and if they have only two of them,
        every turn about the line between these is tried.

    Returns
    -------
    Solution
        It may fit badly, see :attr:`Solution.is_joined`.

    Raises
    ------
    TimeIsOver
        If a limit was set with :func:`pormake.platform.time_limit.until`.
    """
    turns = [None] * len(net.blocks) if turns is None else turns
    moves = find_moves(net)
    reaching = with_moved_points(net, moves)
    start = Start(
        reaching, np.array(cell, float), np.array(centers, float), turns
    )
    model = RigidBlocks(
        reaching.blocks, net.joints, start.cell, reaching.periods
    )
    arrangement, strain = relax(
        model,
        Arrangement(start.centers, start.turns, start.cell),
        [k for k, turn in enumerate(turns) if turn is None],
    )
    return finish(net, moves, model, arrangement, strain)


def relax(
    model: RigidBlocks,
    start: Arrangement,
    loose: list[int],
    goal: float | None = None,
) -> tuple[Arrangement, float]:
    """Find the arrangement of least strain next to one with closed joints.

    Parameters
    ----------
    model : RigidBlocks
        The blocks.
    start : Arrangement
        Where they are at first.
    loose : list of int
        The blocks of which every turn is tried if they have two neighbors.
    goal : float, optional
        A strain that is good enough to go on for. The search is given up where it
        does not come down to that.

    Returns
    -------
    arrangement : Arrangement
    strain : float
    """
    model.min_volume = 0.5 * abs(np.linalg.det(start.cell))
    model.clearance = 0.0
    arrangement, strain = model.relax(start, goal=goal)
    model.clearance = 1.0
    if goal is not None and strain > goal:
        # Atoms can only add to that.
        return arrangement, strain
    arrangement = _lay_linkers(model, arrangement, loose)
    arrangement, strain = model.relax(arrangement, goal=goal)
    return model.lay_hinges(arrangement), strain


def _shared(block: Block, point: int) -> bool:
    """Tell whether one point stands for several bonds."""
    match block:
        case BuildingBlock():
            return block.has_several_bonds and len(block.holders[point]) > 1
        case PeriodicBlock():
            return False


def _chelate_move(donor: Block, point: int, metal: Block, other: int) -> float:
    """Return how far out a pair of donors needs its point at a metal atom.

    The metal atom was cut from a crystal, where its arm is half of the distance to
    the middle of two donors. The new pair gets the same distance, wherever its own
    point lies.
    """
    match donor, metal:
        case BuildingBlock(), BuildingBlock():
            group = donor.holders[point]
            partners = metal.holders[other]
            if len(group) != 2 or len(set(partners)) != 1:
                return 0.0
            atom = partners[0]
            if not is_metal(metal.atoms.numbers[atom]):
                return 0.0
            middle = donor.atoms.positions[group].mean(axis=0)
            return float(
                np.linalg.norm(
                    metal.connection_points[other] - metal.atoms.positions[atom]
                )
                - np.linalg.norm(donor.connection_points[point] - middle)
            )
        case (PeriodicBlock(), _) | (_, PeriodicBlock()):
            return 0.0


def find_moves(
    net: BlockNet, cut: Collection[int] = ()
) -> list[NDArray[np.float64]]:
    """Return how far out each connection point of all blocks has to be.

    A finite block takes all of it at a joint with a rod or sheet, and two rods share
    it.

    Parameters
    ----------
    net : BlockNet
        The blocks and what is joined to what.
    cut : collection of int, optional
        Finite blocks whose connection points are in the middle of the bonds that
        were cut in a crystal, as those of rods and sheets are.

    Returns
    -------
    list of numpy.ndarray of shape (k,)
        For every block one number (angstrom) for each connection point.
    """
    moves = [np.zeros(block.n_connection_points) for block in net.blocks]
    arms = [find_arms(block) for block in net.blocks]
    for k in cut:
        arms[k] = [arm._replace(is_cut=True) for arm in arms[k]]
    for a, p, b, q, *_ in np.asarray(net.joints).tolist():
        # The distance to one holder is not half a bond for a shared point.
        if _shared(net.blocks[a], p) or _shared(net.blocks[b], q):
            if arms[a][p].is_cut != arms[b][q].is_cut:
                if arms[a][p].is_cut:
                    a, p, b, q = b, q, a, p
                moves[a][p] = _chelate_move(net.blocks[a], p, net.blocks[b], q)
            continue
        step = extension(arms[a][p], arms[b][q])
        both = arms[a][p].is_cut and arms[b][q].is_cut
        for body, point in ((a, p), (b, q)):
            if both:
                moves[body][point] = step / 2
            elif not arms[body][point].is_cut:
                moves[body][point] = step
    return moves


def with_moved_points(
    net: BlockNet, moves: list[NDArray[np.float64]]
) -> BlockNet:
    """Return a net whose connection points are moved along their bonds."""
    if not any(move.any() for move in moves):
        return net
    blocks = [
        _reaching(block, move)
        for block, move in zip(net.blocks, moves, strict=True)
    ]
    return BlockNet(blocks, net.periods, net.joints)


def _reaching(block: Block, moves: NDArray[np.float64]) -> Block:
    """Return a block whose connection points are moved along their bonds."""
    if not moves.any():
        return block
    points = block.connection_point_indices.tolist()
    steps = moves[:, np.newaxis] * outward(block)
    moved = block.copy()
    positions = block.atoms.positions.copy()
    positions[points] += steps
    moved.atoms.set_positions(positions)
    match moved:
        case BuildingBlock():
            # Its bonds follow from the positions.
            pass
        case PeriodicBlock():
            for bond, (i, j) in enumerate(moved.bonds.tolist()):
                if i in points:
                    moved.bond_vectors[bond] -= steps[points.index(i)]
                elif j in points:
                    moved.bond_vectors[bond] += steps[points.index(j)]
    return moved


class Start:
    """Blocks that are turned and moved one after the other.

    Attributes
    ----------
    cell, centers, turns
        As for :func:`solve`.
    """

    def __init__(
        self,
        net: BlockNet,
        cell: NDArray[np.float64],
        centers: NDArray[np.float64],
        turns: Sequence[NDArray[np.float64] | None],
    ) -> None:
        """Turn the blocks towards each other and close the joints."""
        self.net, self.cell, self.centers = net, cell, centers
        self._sites = [
            (
                block.connection_points - block.connection_points.mean(axis=0),
                outward(block),
            )
            for block in net.blocks
        ]
        # Those of all rods and sheets.
        self._lattices = {
            k: block.lattice
            for k, block in enumerate(net.blocks)
            if isinstance(block, PeriodicBlock)
        }
        n = len(net.blocks)
        self.turns = np.tile(np.eye(3), (n, 1, 1))
        known = {k for k, turn in enumerate(turns) if turn is not None}
        for body in known:
            self.turns[body] = turns[body]
        # The turn of a rod about its axis does not depend on where along it its
        # neighbors are, so it comes before that of all others.
        for body in sorted(range(n), key=lambda k: (-len(net.periods[k]), k)):
            if body not in known:
                self._turn_to_centers(body, known)
                known.add(body)
        for _ in range(_ROUNDS):
            self._close()
            for body in range(n):
                self._turn_to_partners(body)
        self._close()

    def wanted(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the places and the cell to take where the joints leave a choice.

        By default everything stays where it is.
        """
        return self.centers, self.cell

    def _axes(
        self, body: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the lattice of a rod or sheet, in the block and in space."""
        return (
            self._lattices[body],
            np.asarray(self.net.periods[body]) @ self.cell,
        )

    def _best_turn(
        self, body: int, own: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the rotation that brings vectors closest to others."""
        covariance = own.T @ targets
        if not len(self.net.periods[body]):
            # The turn so far decides what the vectors leave open.
            return _rotation(covariance + 1e-6 * self.turns[body])
        lattice, wanted = self._axes(body)
        first = onto_lattice(lattice, wanted)
        if len(lattice) == 2:
            return first
        axis = unit(wanted[0])
        turned = own @ first
        across = turned - np.outer(turned @ axis, axis)
        cosine = np.sum(across * targets)
        sine = np.sum(np.cross(axis, across) * targets)
        if np.hypot(cosine, sine) < 1e-6:
            return first
        return first @ _about(axis, np.arctan2(sine, cosine))

    def _turn_to_centers(self, body: int, known: Collection[int]) -> None:
        """Turn a block towards its neighbors, wherever these have their ends."""
        towards = []
        for partner, point, image in self.net.ends[body]:
            place = self.centers[partner] + image @ self.cell
            if partner in known:
                place = (
                    place + self._sites[partner][0][point] @ self.turns[partner]
                )
            towards.append(place - self.centers[body])
        targets = np.array(towards)
        # A finite block between two known ones is where these meet.
        if not len(self.net.periods[body]):
            targets = targets - targets.mean(axis=0)
        lengths = np.linalg.norm(targets, axis=1, keepdims=True)
        self.turns[body] = self._best_turn(
            body,
            unit(self._sites[body][0]),
            targets / np.maximum(lengths, 1e-9),
        )

    def _turn_to_partners(self, body: int) -> None:
        """Turn a block such that its joints fit best where the others are."""
        points, directions = self._sites[body]
        ends, towards = [], []
        for partner, point, image in self.net.ends[body]:
            theirs = self._sites[partner]
            turn = self.turns[partner]
            ends.append(
                self.centers[partner]
                + image @ self.cell
                + theirs[0][point] @ turn
            )
            towards.append(-theirs[1][point] @ turn)
        places = np.array(ends)
        self.turns[body] = self._best_turn(
            body,
            np.vstack([points, _ARM * directions]),
            np.vstack([places - places.mean(axis=0), _ARM * np.array(towards)]),
        )

    def _close(self) -> None:
        """Move the blocks and change the cell until the gaps are smallest."""
        n = len(self.net.blocks)
        rows, targets = [], []
        for a, p, b, q, *image in np.asarray(self.net.joints).tolist():
            row = np.zeros(n + 3)
            row[b] += 1.0
            row[a] -= 1.0
            row[n:] = image
            rows.append(row)
            targets.append(
                self._sites[a][0][p] @ self.turns[a]
                - self._sites[b][0][q] @ self.turns[b]
            )
        for body, lattice in self._lattices.items():
            for period, vector in zip(
                self.net.periods[body], lattice, strict=True
            ):
                row = np.zeros(n + 3)
                row[n:] = period
                rows.append(_PERIOD_FACTOR * row)
                targets.append(_PERIOD_FACTOR * vector @ self.turns[body])
        rows.extend(_STAY_FACTOR * np.eye(n + 3))
        targets.extend(_STAY_FACTOR * np.vstack(self.wanted()))
        found = np.linalg.lstsq(np.array(rows), np.array(targets), rcond=None)[
            0
        ]
        # A bad start can turn the cell inside out, which no later step undoes.
        if np.linalg.det(found[n:]) * np.linalg.det(self.cell) > 0:
            self.centers, self.cell = found[:n], found[n:]


def outward(block: Block) -> NDArray[np.float64]:
    """Return the unit vectors along the bonds to all connection points."""
    match block:
        case BuildingBlock():
            return outward_directions(block, block.anchors.tolist())
        case PeriodicBlock():
            points = block.connection_point_indices.tolist()
            directions = np.zeros((len(points), 3))
            for (i, j), vector in zip(
                block.bonds.tolist(), block.bond_vectors, strict=True
            ):
                if i in points:
                    directions[points.index(i)] = -unit(vector)
                elif j in points:
                    directions[points.index(j)] = unit(vector)
            return directions


def _rotation(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the rotation closest to a covariance (Kabsch algorithm)."""
    u, _, vt = np.linalg.svd(covariance)
    u[:, 2] *= np.sign(np.linalg.det(u @ vt))
    turn: NDArray[np.float64] = u @ vt
    return turn


def onto_lattice(
    lattice: NDArray[np.float64], wanted: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the rotation that lays the lattice of a block onto vectors."""
    if len(lattice) == 2:
        lattice, wanted = (
            np.vstack([v, np.cross(*v) / np.linalg.norm(v[0])])
            for v in (lattice, wanted)
        )
        return _rotation(lattice.T @ wanted)
    axis, new = unit(lattice[0]), unit(wanted[0])
    cross, cosine = np.cross(axis, new), axis @ new
    if cosine < -1 + 1e-9:
        # Turned over about the axis farthest from its own.
        size = np.abs(axis)
        first = np.argmax(size <= size.min() + 1e-6)
        side = unit(np.cross(axis, np.eye(3)[first]))
        half_turn: NDArray[np.float64] = 2 * np.outer(side, side) - np.eye(3)
        return half_turn
    skew = np.array(
        [
            [0.0, cross[2], -cross[1]],
            [-cross[2], 0.0, cross[0]],
            [cross[1], -cross[0], 0.0],
        ]
    )
    turn: NDArray[np.float64] = np.eye(3) + skew + skew @ skew / (1 + cosine)
    return turn


def _about(axis: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    """Return the matrix that turns row vectors about an axis."""
    x, y, z = axis
    skew = np.array([[0.0, z, -y], [-z, 0.0, x], [y, -x, 0.0]])
    turn: NDArray[np.float64] = (
        np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew
    )
    return turn


def _lay_linkers(
    model: RigidBlocks, arrangement: Arrangement, bodies: list[int]
) -> Arrangement:
    """Turn those of some blocks with two neighbors about the line between these.

    Nothing holds a straight linker in its turn but the planes and the atoms around
    it. The search for the least strain only finds the nearest valley.
    """
    movable = [
        body
        for body in bodies
        if model.linkers[body] and not model.hinges[body]
    ]
    for body in movable:
        points = model.points[body]
        axis = unit(points[1] - points[0]) @ arrangement.rotations[body]
        least: float | None = None
        best = arrangement
        for angle in range(0, 360, _TURN_STEP):
            rotations = arrangement.rotations.copy()
            rotations[body] = rotations[body] @ _about(axis, np.radians(angle))
            trial = arrangement._replace(rotations=rotations)
            strain = model.strain(trial)
            if least is None or strain < least - 1e-3 * max(1.0, least):
                least, best = strain, trial
        arrangement = best
    return arrangement


def finish(
    net: BlockNet,
    moves: list[NDArray[np.float64]],
    model: RigidBlocks,
    arrangement: Arrangement,
    strain: float,
) -> Solution:
    """Return the solution with rods and sheets that repeat exactly.

    Parameters
    ----------
    net, moves, model
        See :func:`relax`.
    arrangement : Arrangement
        Where the blocks are.
    strain : float
        What is left of it.
    """
    given, net = net, with_moved_points(net, moves)
    cell = arrangement.cell
    placed = model.placed_blocks(arrangement)
    strains = []
    for k, (block, rows) in enumerate(zip(placed, net.periods, strict=True)):
        match block:
            case BuildingBlock():
                strains.append(0.0)
            case PeriodicBlock():
                wanted = np.asarray(rows) @ cell
                change = np.linalg.pinv(block.lattice) @ (
                    wanted - block.lattice
                )
                strains.append(float(np.linalg.norm(change, 2)))
                center = arrangement.centers[k]
                placed[k] = (
                    block.transformed(np.eye(3), -center)
                    .fitted([1] * len(rows), wanted)
                    .transformed(np.eye(3), center)
                )
    gaps, bends = _measure(net, placed, cell)
    contact = min(1.0, model.closest(arrangement) * CLASH_FRACTION)
    placed = [
        _reaching(block, -move)
        for block, move in zip(placed, moves, strict=True)
    ]
    return Solution(given, cell, placed, strain, strains, contact, gaps, bends)


def _measure(
    net: BlockNet, placed: list[Block], cell: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the gap (angstrom) and the bend (degrees) of every joint.

    A joint between a ring and an ion in the middle of it has no direction that could
    be bent.
    """
    directions = [outward(block) for block in placed]
    can_bend = [have_directions(block) for block in placed]
    points = [block.connection_points for block in placed]
    gaps, bends = [], []
    for a, p, b, q, *image in np.asarray(net.joints).tolist():
        gaps.append(points[b][q] + image @ cell - points[a][p])
        sine = np.linalg.norm(directions[a][p] + directions[b][q]) / 2
        bend = 2 * np.degrees(np.arcsin(min(sine, 1.0)))
        bends.append(bend if can_bend[a][p] and can_bend[b][q] else 0.0)
    return np.linalg.norm(np.reshape(gaps, (-1, 3)), axis=1), np.array(bends)
