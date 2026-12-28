"""Rigid blocks of which some are at rest where they were given.

What :class:`~pormake.assembly.rigid_blocks.RigidBlocks` makes small are the deviations
from an ideal joint. In a crystal the joints are seldom ideal: the packing turns a ring
out of the plane of its carboxylate, and a hydrogen bond pulls two atoms together. Whoever
exchanges one block of a crystal does not want the others to become ideal. So here the
joints between blocks of the crystal are without strain as they are, and pull back when
something moves them.

Joints say nothing about how separate nets lie in each other and how far apart layers are, so
a search that makes the joints ideal may move them anywhere. :meth:`RestingBlocks.hold` ties them
to their places by threads that are much weaker than atoms that touch.

A new block can take over a part of this. If a ring takes the place of a ring, it is best
turned against its neighbor by the same angle.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, override

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..blocks.periodic_block import Block
from .block_periods import finite_around
from .moving_vectors import (
    STRAINED,
    Arrangement,
    Change,
    Ends,
    Moving,
    Residuals,
    lengths_of,
)
from .rigid_blocks import RigidBlocks
from .twist import (
    Groups,
    connection_groups,
    cross,
    cross_rows,
    outward_directions,
    unit,
)

# Weight of the squared way (angstrom) of a net or layer from its place. It is small enough
# not to push atoms together, and large enough for the search to notice.
HOLD_WEIGHT = 1e-3


@dataclass(frozen=True, eq=False)
class Newcomer:
    """What a new block takes over from the one in whose place it is.

    Attributes
    ----------
    turn : numpy.ndarray of shape (3, 3)
        How the block is turned at first, for row vectors.
    lays : numpy.ndarray of shape (n, 3, 3)
        For every connection point the rotation that lays the planar group there on that
        of the crystal, for row vectors as well. It is zero where the crystal has another
        kind of group, which says nothing about this one.
    is_same : numpy.ndarray of bool, shape (n,)
        Whether even the atoms around are the same, so that they can be as close to
        those of the neighbor as in the crystal.
    is_copy : bool
        Whether the entire block fits the old one and lies in its place.
    """

    turn: NDArray[np.float64]
    lays: NDArray[np.float64]
    is_same: NDArray[np.bool_]
    is_copy: bool = False


def compare_ends(
    new: Block,
    old: Block,
    points: NDArray[np.int64],
    turn: NDArray[np.float64],
    *,
    is_copy: bool = False,
) -> Newcomer:
    """Compare the ends of a block with those of the one whose place it takes.

    Parameters
    ----------
    new, old : BuildingBlock or PeriodicBlock
        The new block, and the other one at its place in the crystal.
    points : numpy.ndarray of int
        The connection point of the new block for every one of the old one.
    turn : numpy.ndarray of shape (3, 3)
        How the new block is turned at first, for row vectors.
    is_copy : bool, optional
        Whether the entire block already lies on a copy of itself.
    """
    if is_copy:
        return Newcomer(
            turn,
            np.tile(turn, (len(points), 1, 1)),
            np.ones(len(points), bool),
            True,
        )
    ours, theirs = (_Ends.of(block) for block in (new, old))
    lays = np.zeros((len(points), 3, 3))
    is_same = np.zeros(len(points), dtype=bool)
    for old_point, point in enumerate(points.tolist()):
        mine, other = ours.elements_at(point), theirs.elements_at(old_point)
        normal = ours.groups.normals[point]
        old_normal = theirs.groups.normals[old_point]
        if mine[:2] != other[:2] or not (normal.any() and old_normal.any()):
            continue
        # The sign of a normal is arbitrary, but not which side is up.
        if normal @ turn @ old_normal < 0:
            normal = -normal
        frame = _frame(ours.ways[point], normal)
        lays[point] = frame.T @ _frame(theirs.ways[old_point], old_normal)
        is_same[point] = mine == other
    return Newcomer(turn, lays, is_same)


class _Ends(NamedTuple):
    """What is around the connection points of a block.

    ``ways`` has the unit vectors along the bonds to them, and ``held`` the elements of
    the atoms that hold them.
    """

    groups: Groups
    ways: NDArray[np.float64]
    held: list[int]

    @classmethod
    def of(cls, block: Block) -> "_Ends":
        """Look at a block."""
        around = finite_around(block)
        groups = connection_groups(around)
        atoms = around.atoms[groups.attached]
        ways = outward_directions(around, groups.attached)
        return cls(groups, ways, atoms.numbers.tolist())

    def elements_at(self, point: int) -> tuple[int, list[int], list[int]]:
        """Return the elements of the atom at a point, its neighbors, and theirs."""
        numbers, bonds = self.groups.numbers[point], self.groups.bonds[point]
        first, second = (sorted(numbers[bonds == n].tolist()) for n in (1, 2))
        return self.held[point], first, second


def _frame(
    way: NDArray[np.float64], normal: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return axes as rows: a bond, the normal of its group, and across both."""
    across = unit(cross(way, normal))
    return np.array([way, cross(across, way), across])


class RestingBlocks(RigidBlocks):
    """Building blocks of which some have no strain where they are.

    Parameters
    ----------
    blocks : list of BuildingBlock or PeriodicBlock
        The blocks. Those at rest have to be placed as in the crystal, where
        their connection points meet.
    joints, cell, periods
        See :class:`~pormake.assembly.rigid_blocks.RigidBlocks`. The cell is that of
        the crystal.
    newcomers : sequence of (Newcomer or None)
        For every block what it takes over, or ``None`` if it is at rest. A joint is
        if the blocks on both sides are.
    """

    def __init__(
        self,
        blocks: Sequence[Block],
        joints: ArrayLike,
        cell: ArrayLike,
        periods: Sequence[ArrayLike],
        newcomers: Sequence[Newcomer | None],
    ) -> None:
        """Collect the interactions, and what they are at rest."""
        self.newcomers = list(newcomers)
        self.at_rest = np.array([one is None for one in newcomers], dtype=bool)
        self._held: _Held | None = None
        super().__init__(blocks, joints, cell, periods)
        same = np.array([one is None or one.is_copy for one in newcomers])
        self._pairs.accept(self.placed, same)

    def hold(
        self,
        arrangement: Arrangement,
        pieces: Sequence[NDArray[np.int64]],
        open_vectors: Sequence[int],
    ) -> None:
        """Keep separate nets and layers where they are unless atoms push them.

        Parameters
        ----------
        arrangement : Arrangement
            Where they are.
        pieces : list of numpy.ndarray of int
            The blocks of each net or layer. The fractional coordinates of its middle
            are kept.
        open_vectors : list of int
            The vectors of the cell along which nothing repeats that is joined. They
            are kept in angstrom, but for steps along the other vectors.
        """
        self._held = _Held(arrangement, pieces, list(open_vectors))

    @override
    def _rows(self, arrangement: Arrangement) -> Residuals:
        """Add the threads to all other interactions."""
        rows = super()._rows(arrangement)
        if self._held is not None:
            self._held.add_to(rows, arrangement)
        return rows

    def _rest(self, *ends: Ends) -> NDArray[np.int64]:
        """Return the interactions of which all blocks are at rest."""
        rest = np.logical_and.reduce([self.at_rest[e.bodies] for e in ends])
        return np.flatnonzero(rest)

    @override
    def _collect_twists(self) -> None:
        """Take the twists of the crystal for the best ones."""
        super()._collect_twists()
        planes, contacts = self._planes, self._contacts
        plane = contact = 0
        for a, b, axis, span in self._facing():
            is_plane = all(self.groups[k].normals[p].any() for k, p in (a, b))
            pairs = slice(
                contact, contact + len(self._close_atoms(a, b, axis, span))
            )
            if axis in (None, a[0], b[0]) or self.at_rest[axis]:
                here, there = self._lay(*a), self._lay(*b)
                if is_plane and here.any() and there.any():
                    # The twist is best where both are the same in the crystal.
                    # Nobody else uses these normals.
                    planes[1].vectors[plane] = (
                        planes[0].vectors[plane] @ here @ there.T
                    )
                if self._is_same(*a) and self._is_same(*b):
                    _accept(
                        contacts.limits,
                        pairs,
                        contacts.second.vectors[pairs] @ there
                        + contacts.span.vectors[pairs]
                        - contacts.first.vectors[pairs] @ here,
                    )
            plane += is_plane
            contact = pairs.stop

    def _lay(self, body: int, point: int) -> NDArray[np.float64]:
        """Return the rotation that lays a group on that of the crystal, or zeros."""
        new = self.newcomers[body]
        lay: NDArray[np.float64] = np.eye(3) if new is None else new.lays[point]
        return lay

    def _is_same(self, body: int, point: int) -> bool:
        """Return whether the atoms at a point are as in the crystal."""
        new = self.newcomers[body]
        return new is None or bool(new.is_same[point])

    @override
    def _collect_hinge_twists(self) -> None:
        """Do the same around atoms with a soft angle."""
        super()._collect_hinge_twists()
        hinges = np.flatnonzero(self.hinges)
        pairs = self._planes_across
        rows = self._rest(pairs.first, pairs.second)
        rows = rows[self.at_rest[hinges[pairs.hinges[rows]]]]
        pairs.second.vectors[rows] = pairs.first.vectors[rows]

        pairs = self._contacts_across
        rows = self._rest(pairs.first, pairs.second)
        rows = rows[self.at_rest[hinges[pairs.hinges[rows]]]]
        spans = np.zeros_like(pairs.first.vectors)
        for row in rows.tolist():
            start, stop = self.points[hinges[pairs.hinges[row]]]
            spans[row] = stop - start
        _accept(
            self._reach_across,
            rows,
            (pairs.second.vectors + spans - pairs.first.vectors)[rows],
        )

        beside, normals = self._planes_beside
        rows = self._rest(normals)
        rows = rows[self.at_rest[hinges[beside[rows]]]]
        if len(rows):
            arms = np.array([self.directions[k] for k in hinges[beside[rows]]])
            planes = cross_rows(arms[:, 0], arms[:, 1])
            normals.vectors[rows] = planes / lengths_of(planes)[:, None]


class _Held:
    """Where separate nets, layers and chains are to stay.

    Parameters
    ----------
    arrangement, pieces, open_vectors
        See :meth:`RestingBlocks.hold`.
    """

    def __init__(
        self,
        arrangement: Arrangement,
        pieces: Sequence[NDArray[np.int64]],
        open_vectors: list[int],
    ) -> None:
        """Remember the middles and the vectors."""
        self._pieces = pieces
        # What the open vectors are but for steps along the others.
        cell = arrangement.cell
        closed = np.delete(cell, open_vectors, axis=0)
        steps = np.rint(cell[open_vectors] @ np.linalg.pinv(closed))
        self._combined = np.eye(3)[open_vectors]
        self._combined[:, np.delete(np.arange(3), open_vectors)] = -steps
        self._vectors = self._combined @ cell
        self._fractions = self._ways(arrangement.centers) @ np.linalg.inv(
            arrangement.cell
        )

    def _ways(self, centers: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the ways from the middle of the first piece to the others."""
        middles = np.array([centers[p].mean(axis=0) for p in self._pieces])
        ways: NDArray[np.float64] = middles[1:] - middles[0]
        return ways

    def add_to(self, rows: Residuals, arrangement: Arrangement) -> None:
        """Add how far everything is from its place."""
        weight = HOLD_WEIGHT**0.5
        motion = np.array([6 * len(arrangement.centers)])
        if len(self._pieces) > 1:
            apart = (
                self._ways(arrangement.centers)
                - self._fractions @ arrangement.cell
            )
            moving = Moving(
                apart,
                lambda: self._changes(apart, np.repeat(motion, len(apart))),
            )
            rows.add(weight * moving.value, lambda: moving.scaled(weight))
        if len(self._vectors):
            now = self._combined @ arrangement.cell
            changes: Change = (
                np.repeat(motion, len(now)),
                weight * (now @ STRAINED).reshape(-1, 3, 6),
            )
            rows.add(weight * (now - self._vectors), lambda: [changes])

    def _changes(
        self, apart: NDArray[np.float64], strains: NDArray[np.int64]
    ) -> list[Change]:
        """Return how the ways between the middles change with all motions."""
        changes: list[Change] = [
            (strains, (apart @ STRAINED).reshape(-1, 3, 6))
        ]
        first, *others = self._pieces
        for k in range(max(map(len, others))):
            # The pieces need not have equally many blocks.
            bodies = np.array([p[min(k, len(p) - 1)] for p in others])
            shares = np.array([(k < len(p)) / len(p) for p in others])
            changes.append((3 * bodies, shares[:, None, None] * np.eye(3)))
        for body in first.tolist():
            changes.append((np.full(len(others), 3 * body), -1.0 / len(first)))
        return changes


def _accept(
    limits: NDArray[np.float64],
    rows: NDArray[np.int64] | slice,
    apart: NDArray[np.float64],
) -> None:
    """Lower limits of distances to what some of them are."""
    limits[rows] = np.minimum(limits[rows], lengths_of(apart))
