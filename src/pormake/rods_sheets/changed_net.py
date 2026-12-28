"""Change some blocks of a crystal, and let the others keep what they have.

A crystal says more than which blocks are joined: how large its cell is, where separate
nets lie in each other, how far apart its layers are and how everything is turned. None of
this follows from the joints. :func:`change` starts from all of it. Blocks that stay are
at rest in the crystal, see :class:`~pormake.assembly.resting_blocks.RestingBlocks`, so
nothing moves unless a new block pushes or pulls.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property, partial
from typing import override

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
from ase.geometry import find_mic, minkowski_reduce
from numpy.typing import NDArray

from ..assembly.moving_vectors import Arrangement
from ..assembly.resting_blocks import Newcomer, RestingBlocks
from .block_net import (
    BlockNet,
    Solution,
    Start,
    find_moves,
    finish,
    with_moved_points,
)
from .joint_lengths import SAME_ARM
from .new_block_starts import settle_new_blocks
from .periodic_joints import rank, ranked

# The vectors of the cell along which layers and chains do not repeat.
_OPEN_VECTORS = {3: [], 2: [2], 1: [0, 1]}

# Ways that lay a layer on the next one equally well, but for this (angstrom).
_SAME_PLACE = 0.1


@dataclass(frozen=True, eq=False)
class Places:
    """Where the blocks of a crystal are, and where they go if its cell changes.

    Attributes
    ----------
    net : BlockNet
        What is joined to what.
    cell : numpy.ndarray of shape (3, 3)
        That of the crystal. The first two vectors of layers, and the last one of
        chains, are those along which they repeat.
    centers : numpy.ndarray of shape (n, 3)
        The means of the connection points.
    rank : int
        In how many directions the net repeats.
    """

    net: BlockNet
    cell: NDArray[np.float64]
    centers: NDArray[np.float64]
    rank: int

    @cached_property
    def pieces(self) -> list[NDArray[np.int64]]:
        """list of numpy.ndarray of int: The blocks of every separate net."""
        n = len(self.net.blocks)
        joints = np.asarray(self.net.joints)
        ends = (joints[:, 0], joints[:, 2])
        n_pieces, labels = scipy.sparse.csgraph.connected_components(
            scipy.sparse.coo_matrix((np.ones(len(joints)), ends), (n, n)),
            directed=False,
        )
        return [np.flatnonzero(labels == k) for k in range(n_pieces)]

    @cached_property
    def _steps(self) -> list["_Step"]:
        """The way from every layer to the next one above it.

        The last one leads to the first layer of the next cell.
        """
        normal = _normal(self.cell)
        period = self.cell[2] @ normal
        # The blocks of a layer may be given in any cell.
        found = []
        for piece in self.pieces:
            height = self.centers[piece].mean(axis=0) @ normal / period
            level = int(np.floor(height + 1e-6))
            found.append((float(height - level), level, piece))
        found = ranked(
            found,
            (lambda one: one[0], 1e-6),
            (lambda one: int(one[2].min()), 0),
        )
        following = [*found[1:], found[0]]
        return [
            self._step(
                piece,
                level,
                after,
                next_level - (after is found[0][2]),
            )
            for (_, level, piece), (_, next_level, after) in zip(
                found, following, strict=True
            )
        ]

    def _step(
        self,
        below: NDArray[np.int64],
        level: int,
        above: NDArray[np.int64],
        next_level: int,
    ) -> "_Step":
        """Return the shortest way that lays a layer on the next one.

        Equal layers have such a way from every block to the one like it. It is
        ambiguous only by the lattice of the layers. Of other ones, as many blocks as
        possible are laid close to one with the same name.

        Parameters
        ----------
        below, above : numpy.ndarray of int
            The blocks of two layers.
        level, next_level : int
            In which cell along the third vector they are.
        """
        names = np.array([block.name for block in self.net.blocks])
        common = [
            name for name in dict.fromkeys(names[below]) if name in names[above]
        ]
        here = self.centers[below] - level * self.cell[2]
        there = self.centers[above] - next_level * self.cell[2]
        ways = there[np.newaxis] - here[:, np.newaxis]
        is_like = names[below][:, np.newaxis] == names[above]
        if not common:
            is_like[:] = True
        # The fewer there are of a kind, the fewer ways have to be compared.
        rare = min(
            common,
            key=lambda name: (np.sum(names[below] == name), name),
            default=None,
        )
        starts, ends = np.nonzero(
            is_like
            if rare is None
            else is_like & (names[below] == rare)[:, np.newaxis]
        )
        misfits = np.array(
            [self._misfit(ways - way, is_like) for way in ways[starts, ends]]
        )
        shortest = self._shortest(ways[starts, ends])
        lengths = np.linalg.norm(shortest, axis=1)
        good = np.flatnonzero(misfits <= misfits.min() + _SAME_PLACE)
        best = good[next(rank(lengths[good], 1e-3))]
        return _Step(
            below,
            level,
            int(starts[best]),
            int(ends[best]),
            ways[starts[best], ends[best]],
            shortest[best],
        )

    def _misfit(
        self, ways: NDArray[np.float64], is_like: NDArray[np.bool_]
    ) -> float:
        """Return how far blocks are from the next ones of their kind.

        Parameters
        ----------
        ways : numpy.ndarray of shape (n, m, 3)
            From the blocks of a layer that was moved to those of the next one.
        is_like : numpy.ndarray of bool, shape (n, m)
            Which of them have the same name.
        """
        plane, to_plane = self._plane
        # Short ones are as short as they can be, and nothing else counts here.
        rest = ways - np.rint(ways @ to_plane) @ plane
        squares = np.where(is_like, np.sum(rest**2, axis=2), np.inf)
        nearest = squares.min(axis=1)
        return float(np.sqrt(np.mean(nearest[np.isfinite(nearest)])))

    @cached_property
    def _plane(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Two short vectors of the lattice of the layers, and their inverse."""
        # ASE takes one flag for every vector as well.
        reduced, _ = minkowski_reduce(
            self._upright,
            pbc=[True, True, False],  # pyright: ignore[reportArgumentType]
        )
        plane: NDArray[np.float64] = np.asarray(reduced)[:2]
        return plane, np.linalg.pinv(plane)

    @cached_property
    def _upright(self) -> NDArray[np.float64]:
        """The lattice of the layers with their normal as the third vector.

        That of the crystal may lean by many steps along the layers.
        """
        return np.vstack([self.cell[:2], _normal(self.cell)])

    def _shortest(self, ways: NDArray[np.float64]) -> NDArray[np.float64]:
        """Make vectors as short as steps along the layers can make them."""
        # ASE takes one flag for every vector as well.
        found: NDArray[np.float64] = find_mic(
            ways,
            self._upright,
            pbc=[True, True, False],  # pyright: ignore[reportArgumentType]
        )[0]
        return found

    def follow(
        self, cell: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return where the blocks are, and the cell, after the net has changed.

        Where nets go through each other, all keep their fractional coordinates.
        So do the blocks of a layer. But the layers keep their distance in angstrom,
        and so does a small slip between them, which holds rings at a good distance
        from each other. An offset as wide as the distance of the layers belongs to
        their pattern and grows with it.

        Parameters
        ----------
        cell : numpy.ndarray of shape (3, 3)
            The cell that the joints ask for. Only what the net determines of
            it counts.

        Returns
        -------
        centers : numpy.ndarray of shape (n, 3)
        cell : numpy.ndarray of shape (3, 3)
            The one with the shape of that of the crystal, as large as ``cell``.
        """
        if self.rank == 3:
            size = np.sum(cell * self.cell) / np.sum(self.cell**2)
            return (
                self.centers @ np.linalg.solve(self.cell, cell),
                size * self.cell,
            )
        if self.rank == 1:
            size = np.linalg.norm(cell[2]) / np.linalg.norm(self.cell[2])
            stretch = np.eye(3) + (size - 1) * _along(self.cell[2])
            return self.centers @ stretch, self.cell @ stretch
        return self._follow_layers(cell)

    def _follow_layers(
        self, cell: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Do so for layers, see :meth:`follow`."""
        own, new = self.cell[:2], cell[:2]
        # Both frames have the normal of the layers as their last vector.
        first, second = _frame(self.cell), _frame(cell)
        turn = first.T @ second
        size = np.sum(new * (own @ turn)) / np.sum(own**2)
        inside = np.linalg.pinv(own) @ new
        across = np.outer(first[2], second[2])

        matrix = inside + across
        centers = np.empty_like(self.centers)
        # Where a layer goes follows from the place of one of its blocks.
        body, place = 0, self.centers[self._steps[0].below[0]] @ matrix
        for step in self._steps:
            here = self.centers[step.below]
            centers[step.below] = place + (here - here[body]) @ matrix
            along = step.shortest - (step.shortest @ first[2]) * first[2]
            is_slip = np.linalg.norm(along) < abs(step.shortest @ first[2])
            slip = along if is_slip else np.zeros(3)
            place = (
                centers[step.below[step.start]]
                + (step.way - slip) @ matrix
                + slip @ turn
            )
            body = step.end
        # The place of a block of the first layer, one cell further.
        first_layer = self._steps[0].below
        beyond = place - centers[first_layer[body]]
        for step in self._steps:
            centers[step.below] += step.level * beyond
        return centers, np.vstack([size * own @ turn, beyond])


@dataclass(frozen=True, eq=False)
class _Step:
    """The way from one layer to the next.

    Attributes
    ----------
    below : numpy.ndarray of int
        The blocks of the lower layer.
    level : int
        How many cells along the third vector it is from the cell in which the layers are
        in order.
    start, end : int
        Two blocks, by their numbers in the lower and the upper layer.
    way : numpy.ndarray of shape (3,)
        From one to the other.
    shortest : numpy.ndarray of shape (3,)
        The same but for steps along the lattice of the layers.
    """

    below: NDArray[np.int64]
    level: int
    start: int
    end: int
    way: NDArray[np.float64]
    shortest: NDArray[np.float64]


def _normal(cell: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the unit vector across the first two vectors of a cell."""
    normal: NDArray[np.float64] = np.cross(cell[0], cell[1])
    return normal / np.linalg.norm(normal)


def _frame(cell: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return axes as rows: along the first vector, across it, and the normal."""
    normal = _normal(cell)
    along: NDArray[np.float64] = cell[0] / np.linalg.norm(cell[0])
    return np.array([along, np.cross(normal, along), normal])


def _along(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the matrix that leaves the part of a vector along another one."""
    along: NDArray[np.float64] = np.outer(vector, vector) / (vector @ vector)
    return along


class _FollowingStart(Start):
    """Blocks that keep their places in the crystal as far as the joints let them."""

    def __init__(
        self,
        net: BlockNet,
        places: Places,
        turns: Sequence[NDArray[np.float64]],
    ) -> None:
        """Close the joints, beginning in the crystal."""
        self._places = places
        super().__init__(net, places.cell, places.centers, turns)

    @override
    def wanted(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the places in the crystal, scaled to the present cell."""
        return self._places.follow(self.cell)


def change(
    places: Places,
    newcomers: Sequence[Newcomer | None],
) -> Solution:
    """Find the arrangement of least strain that a crystal goes to with new blocks.

    Parameters
    ----------
    places : Places
        The net with the new blocks, and the places in the crystal. Every block that
        stays has the coordinates that it has there.
    newcomers : list of (Newcomer or None)
        What each new block takes over from the one in whose place it is. ``None`` marks
        the blocks that stay.

    Returns
    -------
    Solution
        It may fit badly, see :attr:`Solution.is_joined`.

    Raises
    ------
    TimeIsOver
        If a limit was set with :func:`pormake.platform.time_limit.until`.
    """
    net = places.net
    at_rest = [new is None for new in newcomers]
    moves = find_moves(net, [k for k, stays in enumerate(at_rest) if stays])
    reaching = with_moved_points(net, moves)
    model = RestingBlocks(
        reaching.blocks,
        net.joints,
        places.cell,
        reaching.periods,
        newcomers,
    )
    if all(at_rest):
        return finish(net, moves, model, model.placed, 0.0)
    if all(new is None or new.is_copy for new in newcomers):
        # Averages over several bonds leave the turn about a joint free.
        # Keep the turn given by all atoms if the rigid copies already meet.
        here = model.placed
        placed = finish(net, moves, model, here, model.strain(here))
        if placed.is_joined and np.all(placed.gaps <= SAME_ARM):
            return placed
    start = _FollowingStart(
        reaching,
        places,
        [np.eye(3) if new is None else new.turn for new in newcomers],
    )
    # The model has the atom in the middle of a block that has only one.
    offsets = model.placed.centers - np.array(
        [block.connection_points.mean(axis=0) for block in reaching.blocks]
    )
    centers = start.centers + np.einsum("ni,nij->nj", offsets, start.turns)
    first = Arrangement(centers, start.turns, start.cell)
    model.hold(first, places.pieces, _OPEN_VECTORS[places.rank])
    new = [k for k, stays in enumerate(at_rest) if not stays]
    return settle_new_blocks(
        model, first, new, partial(finish, net, moves, model)
    )
