"""Change some blocks of a crystal, and let the others keep what they have.

A crystal says more than which blocks are joined: how large its cell is, where separate
nets lie in each other, how far apart its layers are and how everything is turned. None of
this follows from the joints. :func:`change` starts from all of it. Blocks that stay are
at rest in the crystal, see :class:`~pormake.assembly.resting_blocks.RestingBlocks`, so
nothing moves unless a new block pushes or pulls.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
from numpy.typing import NDArray

from ..assembly.resting_blocks import Newcomer, RestingBlocks
from ..assembly.rigid_blocks import Arrangement
from .block_net import (
    BlockNet,
    Solution,
    Start,
    find_moves,
    finish,
    relax,
    with_moved_points,
)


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
    def _steps(self) -> list[tuple[NDArray[np.int64], NDArray[np.float64]]]:
        """Every layer from below to above, and the way from it to the next one.

        The way is that between the middles. It leads from the last layer to the first
        one of the next cell.
        """
        middles = [self.centers[piece].mean(axis=0) for piece in self.pieces]
        normal = _normal(self.cell)
        order = sorted(
            range(len(middles)), key=lambda k: float(middles[k] @ normal)
        )
        ways = [middles[k] for k in order]
        ways.append(ways[0] + self.cell[2])
        return [
            (self.pieces[k], after - before)
            for k, before, after in zip(order, ways[:-1], ways[1:], strict=True)
        ]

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

        centers = np.empty_like(self.centers)
        steps = self._steps
        middle = self.centers[steps[0][0]].mean(axis=0) @ (inside + across)
        start = middle
        for piece, way in steps:
            here = self.centers[piece]
            centers[piece] = middle + (here - here.mean(axis=0)) @ (
                inside + across
            )
            whole = np.rint(way @ np.linalg.pinv(own)) @ own
            slip = way - whole - (way @ first[2]) * first[2]
            is_slip = np.linalg.norm(slip) < abs(way @ first[2])
            middle = (
                middle
                + (way - slip) @ (inside + across)
                + slip @ (turn if is_slip else inside)
            )
        return centers, np.vstack([size * own @ turn, middle - start])


def _normal(cell: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the unit vector across the first two vectors of a cell."""
    normal: NDArray[np.float64] = np.cross(cell[0], cell[1])
    return normal / np.linalg.norm(normal)


def _frame(cell: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return axes as rows: along the first vector, across it, and the normal."""
    normal, along = _normal(cell), cell[0] / np.linalg.norm(cell[0])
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
    return relax(
        net,
        moves,
        model,
        Arrangement(centers, start.turns, start.cell),
        [k for k, stays in enumerate(at_rest) if not stays],
    )
