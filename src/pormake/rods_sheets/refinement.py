"""Fit rigid blocks, linkers and the cell to each other by least squares."""

from dataclasses import dataclass, replace

import numpy as np
import scipy.optimize
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ..blocks.periodic_block import nearest
from .layouts import Solution, Start, lay, make_cell, make_solution
from .parallel_task import ParallelTask
from .periodic_joints import BEND_LENGTH, TWIST_WEIGHT, Link, joined

# Pull towards the start of a refinement, as a gap in angstrom per angstrom.
# Bent linkers often fit equally well over a wide range. The result is then the
# nearest place to the start instead of one that depends on rounding errors.
# Real misfits are 100 times steeper at least.
START_WEIGHT = 3e-4

# Refinements of arrangements that fit take 5 to 30 steps.
MAX_STEPS = 100


def refine(task: ParallelTask, start: Start) -> Solution:
    """Move the blocks and change the cell until the joints fit best."""
    task.check_time()
    poses = start.poses
    positions = np.array([start.positions[i] for i in task.nodes])
    refinement = Refinement(
        *_rows(task, start),
        vectors=start.cell[task.net_axes],
        shifts=positions[1:],
        turns=task.block_axes == [2],
    )
    free, shifts, angles, turned = refinement.solve()

    # A cell vector may be exchanged for one that is a period further.
    periods = nearest(free @ np.linalg.pinv(task.lattice))
    free = free - periods @ task.lattice
    links: dict[int, list[Link]] = {}
    matrices = iter(turned)
    for edge in task.edges:
        shift = edge.image[task.net_axes] @ periods
        links[edge.slot] = [
            replace(link.moved(shift), matrix=next(matrices))
            for link, *_ in start.links[edge.slot]
        ]

    return make_solution(
        task, lay(task, poses, angles, shifts, make_cell(task, free), links)
    )


def _rows(
    task: ParallelTask, start: Start
) -> "tuple[Rows, Rows, NDArray[np.float64]]":
    """List what has to match at the joints, for the refinement.

    A straight linker may turn about its axis to be coplanar with its
    neighbors, so the normals of the planes count as directions that have
    to match, too. They point to the side that is closer at the start.

    Returns
    -------
    points, directions : Rows
    matrices : numpy.ndarray of shape (n_links, 3, 3)
        The rotations of the linkers at the start.
    """
    sites = [task.poses[i][start.poses[i]].sites for i in task.nodes]
    points, directions = [], []
    matrices: list[NDArray[np.float64]] = []
    for edge in task.edges:
        i, j = (task.nodes.index(node) for node in edge.nodes)
        linker = task.linkers[edge.slot]
        q = linker.size
        # Two unit normals are as far apart as their angle, and the
        # mismatch 1 - cos(2 * angle) is twice its square.
        weight = linker.is_straight * (2 * TWIST_WEIGHT) ** 0.5
        for link, _, matrix, _ in start.links[edge.slot]:
            targets = joined(link, sites[i], sites[j], task.lattice)
            own = linker.reaching(link.order, targets)
            cosines = np.sum(own.normals @ matrix * targets.normals, axis=1)
            for k in range(2 * q):
                place = (
                    len(matrices),
                    i if k < q else j,
                    (k >= q) * edge.image[task.net_axes],
                )
                points.append((*place, targets.points[k], own.points[k]))
                directions.append(
                    (
                        *place,
                        -BEND_LENGTH * targets.directions[k],
                        BEND_LENGTH * own.directions[k],
                    )
                )
                if weight and own.normals[k].any():
                    # At right angles, neither side is closer.
                    side = -weight if cosines[k] < -1e-6 else weight
                    directions.append(
                        (
                            *place,
                            side * targets.normals[k],
                            weight * own.normals[k],
                        )
                    )
            matrices.append(matrix)
    return (
        Rows(*map(np.array, zip(*points, strict=True))),
        Rows(*map(np.array, zip(*directions, strict=True))),
        np.array(matrices),
    )


@dataclass(frozen=True)
class Rows:
    """Vectors of linkers that have to match vectors of the blocks.

    Attributes
    ----------
    links, nodes : numpy.ndarray of int, shape (n,)
        The linker and the block that each pair belongs to.
    images : numpy.ndarray of int, shape (n, n_free)
        Cell the block lies in, along the free cell vectors.
    targets, own : numpy.ndarray of shape (n, 3)
        Vectors of the block and of the linker, each in its own frame.
    """

    links: NDArray[np.int64]
    nodes: NDArray[np.int64]
    images: NDArray[np.int64]
    targets: NDArray[np.float64]
    own: NDArray[np.float64]


class Refinement:
    """Least squares fit of blocks, linkers and cell to each other.

    The variables are the free cell vectors, the positions of all blocks but
    the first, the angles by which these turn about the rod axis, and one
    rotation vector for every linker. A linker could be superposed on its
    connection points instead. But where these lie in one line, many rotations
    fit equally well, and the misfit has a kink from which rounding errors
    choose the way down.

    Parameters
    ----------
    points, directions : Rows
        Connection points, for which only differences within a linker count
        because it is free to move, and directions multiplied by their weights.
    matrices : numpy.ndarray of shape (n_links, 3, 3)
        Rotations of the linkers at the start.
    vectors, shifts : numpy.ndarray of shape (n, 3)
        Free cell vectors and positions of the blocks at the start.
    turns : bool
        Whether the blocks may turn.
    """

    def __init__(
        self,
        points: Rows,
        directions: Rows,
        matrices: NDArray[np.float64],
        *,
        vectors: NDArray[np.float64],
        shifts: NDArray[np.float64],
        turns: bool,
    ) -> None:
        """Prepare the arrays that do not change."""
        self.points, self.directions = points, directions
        self.matrices = matrices
        self.turns = turns
        n = len(shifts)
        sizes = [3 * len(vectors), 3 * n, n * turns, 3 * len(matrices)]
        self.splits = np.cumsum(sizes)
        self.initial = np.zeros(self.splits[-1])
        self.initial[: self.splits[1]] = np.concatenate([vectors, shifts]).flat
        # Takes the mean over each linker off.
        same = points.links[:, np.newaxis] == points.links
        self.centering = np.eye(len(same)) - same / same.sum(axis=1)

    def solve(
        self,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Return the best cell vectors, positions, angles and rotations."""
        result = scipy.optimize.least_squares(
            self._residuals,
            self.initial,
            jac=self._jacobian,
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=MAX_STEPS,
        )
        vectors, shifts, angles, turns = self._unpack(result.x)
        return vectors, shifts, angles, self.matrices @ _rotations(turns)

    def _unpack(
        self, x: NDArray[np.float64]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Return the variables, including the block that is kept in place."""
        vectors, shifts, angles, turns = np.split(x, self.splits[:-1])
        return (
            vectors.reshape(-1, 3),
            np.vstack([np.zeros(3), shifts.reshape(-1, 3)]),
            np.concatenate([[0.0], angles])
            if self.turns
            else np.zeros(1 + len(shifts) // 3),
            turns.reshape(-1, 3),
        )

    def _moved(
        self,
        rows: Rows,
        angles: NDArray[np.float64],
        turns: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the vectors of blocks and linkers after their rotations."""
        cos, sin = np.cos(angles)[rows.nodes], np.sin(angles)[rows.nodes]
        x, y, z = rows.targets.T
        matrices = self.matrices @ _rotations(turns)
        return (
            np.column_stack([x * cos - y * sin, x * sin + y * cos, z]),
            np.einsum("nx,nxy->ny", rows.own, matrices[rows.links]),
        )

    def _residuals(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return gaps, bends and the distance from the start."""
        vectors, shifts, angles, turns = self._unpack(x)
        rows = self.points
        targets, own = self._moved(rows, angles, turns)
        gaps = own - targets - shifts[rows.nodes] - rows.images @ vectors
        targets, own = self._moved(self.directions, angles, turns)
        return np.concatenate(
            [
                (self.centering @ gaps).ravel(),
                (own - targets).ravel(),
                START_WEIGHT * (x - self.initial),
            ]
        )

    def _jacobian(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the derivatives of all residuals."""
        _, _, angles, turns = self._unpack(x)
        axes = _rotation_axes(turns)
        blocks = []
        for rows in (self.points, self.directions):
            targets, own = self._moved(rows, angles, turns)
            n = np.arange(len(rows.links))
            derivative = np.zeros((len(n), 3, len(x)))
            moves = rows.nodes > 0
            if self.turns:
                at = self.splits[1] + rows.nodes[moves] - 1
                derivative[n[moves], :, at] = -np.cross(
                    [0.0, 0.0, 1.0], targets[moves]
                )
            for k in range(3):
                at = self.splits[2] + 3 * rows.links + k
                derivative[n, :, at] = np.cross(axes[rows.links, k], own)
                if rows is self.directions:
                    continue
                at = self.splits[0] + 3 * (rows.nodes[moves] - 1) + k
                derivative[n[moves], k, at] = -1.0
                for c in range(rows.images.shape[1]):
                    derivative[:, k, 3 * c + k] = -rows.images[:, c]
            if rows is self.points:
                derivative = np.tensordot(self.centering, derivative, axes=1)
            blocks.append(derivative.reshape(-1, len(x)))
        return np.vstack([*blocks, START_WEIGHT * np.eye(len(x))])


def _rotations(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the matrices, for row vectors, of some rotation vectors."""
    matrices: NDArray[np.float64] = Rotation.from_rotvec(vectors).as_matrix()
    return matrices.swapaxes(1, 2)


def _rotation_axes(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return about which axes a change of rotation vectors turns.

    Returns
    -------
    numpy.ndarray of shape (n, 3, 3)
        Row ``k`` of each matrix is the rotation, on top of the present one,
        per change of component ``k``.
    """
    angles = np.linalg.norm(vectors, axis=1)[:, np.newaxis, np.newaxis]
    small = angles < 1e-4
    safe = np.where(small, 1.0, angles)
    first = np.where(small, 0.5, (1.0 - np.cos(safe)) / safe**2)
    second = np.where(small, 1.0 / 6.0, (safe - np.sin(safe)) / safe**3)
    # Row k is the cross product of the rotation vector and unit vector k.
    cross = np.cross(vectors[:, np.newaxis], np.eye(3))
    return np.eye(3) + first * cross + second * (cross @ cross)
