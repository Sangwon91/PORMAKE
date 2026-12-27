"""Fit rigid blocks, linkers and the cell to each other by least squares.

A search leaves many starts, and all of them are refined together: every array has
one more axis at the front, which counts the starts.

What a linker contributes depends on few numbers. However many connection points it
joins, the squares of its gaps and bends only contain sums over products of
coordinates, and these sums are the same in every step. They are the :class:`Springs`
between the blocks.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import copy
from dataclasses import replace
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ..blocks.periodic_block import nearest
from .layouts import Solution, Start, lay, make_cell, make_solution
from .overlays import BEND_LENGTH, TWIST_WEIGHT
from .parallel_task import Edge, ParallelTask
from .periodic_joints import Link, joined
from .sites import Sites

# Pull towards the start of a refinement, as a gap in angstrom per angstrom.
# Bent linkers often fit equally well over a wide range. The result is then the
# nearest place to the start instead of one that depends on rounding errors.
# Real misfits are 100 times steeper at least.
START_WEIGHT = 3e-4

# The same for the orientation of a bent linker, as a gap in angstrom per radian. If its
# two bonds are parallel, it may turn about them while the block at one end moves around
# the other. The misfit hardly changes then, but the search has laid it such that planes
# are coplanar or at right angles, and it should stay so. A quarter of a turn counts as
# much as a gap of 0.02 angstrom or a bend of 3 degrees.
HOLD_WEIGHT = 0.015

# Most refinements take 5 to 20 steps, and the longest known one 114. It follows a linker
# whose ends are nearly in line while it turns about that line.
MAX_STEPS = 300

# A refinement is over when no variable changes by more than this (angstrom, radians).
SMALL_STEP = 1e-9

# How much a step is held back at first, and at least after one that was too long
# (square angstrom per square angstrom or radian).
FIRST_DAMPING = 1e-3
LEAST_DAMPING = 1e-7

# Rounding error of the sum of all squares, relative to its largest terms.
NOISE = 1e-13

# Turns a row vector by a right angle about the axis of the rods.
_QUARTER = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def refine(task: ParallelTask, starts: Sequence[Start]) -> list[Solution]:
    """Move the blocks and change the cell until the joints fit best.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    starts : sequence of Start
        Where to begin.

    Returns
    -------
    list of Solution
        One for every start, followed by alternatives for linkers whose
        turns the joints leave free.
    """
    if not starts:
        return []
    refinement = Refinement(
        read_springs(task, starts),
        vectors=np.array([start.cell[task.net_axes] for start in starts]),
        shifts=np.array(
            [[start.positions[i] for i in task.nodes[1:]] for start in starts]
        ).reshape(len(starts), -1, 3),
        turns=task.block_axes == [2],
    )
    vectors, shifts, angles, turned = refinement.solve(task.check_time)
    solutions = [
        _lay(task, start, vectors[k], shifts[k], angles[k], turned[k])
        for k, start in enumerate(starts)
    ]
    for k, start in enumerate(starts):
        free = _free_turns(task, start)
        if free:
            together = turned[k].copy()
            together[free] = refinement.springs.matrices[k, free]
            solutions.append(
                _lay(task, start, vectors[k], shifts[k], angles[k], together)
            )
    return solutions


def _free_turns(task: ParallelTask, start: Start) -> list[int]:
    """Return the indices of rings to try at their starting turns as well.

    Without planes on the blocks, tiny departures from a straight line can
    turn neighboring rings by very different angles during refinement.
    With their original turns in the refined cell, the rings can turn
    together to make room. The atoms decide which way is better.
    """
    links = (
        (task.linkers[edge.slot], laid.targets)
        for edge in task.edges
        for laid in start.links[edge.slot]
    )
    return [
        k
        for k, (linker, targets) in enumerate(links)
        if linker.is_straight
        and linker.has_planes
        and not targets.normals.any()
    ]


def _lay(
    task: ParallelTask,
    start: Start,
    vectors: NDArray[np.float64],
    shifts: NDArray[np.float64],
    angles: NDArray[np.float64],
    turned: NDArray[np.float64],
) -> Solution:
    """Return the arrangement that a refinement ended in."""
    task.check_time()
    # A cell vector may be exchanged for one that is a period further.
    periods = nearest(vectors @ np.linalg.pinv(task.lattice))
    vectors = vectors - periods @ task.lattice
    links: dict[int, list[Link]] = {}
    matrices = iter(turned)
    for edge in task.edges:
        shift = edge.image[task.net_axes] @ periods
        links[edge.slot] = [
            replace(link.moved(shift), matrix=next(matrices))
            for link, *_ in start.links[edge.slot]
        ]
    cell = make_cell(task, vectors)
    return make_solution(
        task, lay(task, start.poses, angles, shifts, cell, links)
    )


class Springs(NamedTuple):
    """What pulls at the blocks of ``m`` starts, for up to ``n`` linkers each.

    The squares of all gaps and bends of a linker are the sum of ``|own - target|**2``
    over pairs of vectors: connection points, relative to their mean because the linker
    is free to move, and directions multiplied by their weights. Only the products of
    ``own`` and ``target`` change with the rotations.

    Attributes
    ----------
    nodes : numpy.ndarray of int, shape (m, n, 2)
        The blocks at its two ends.
    images : numpy.ndarray of int, shape (m, n, d)
        Cell the second one lies in, along the free cell vectors.
    sizes : numpy.ndarray of shape (m, n)
        Number of connection points at each end. It is 0 where a start has fewer
        linkers than others.
    products : numpy.ndarray of shape (m, n, 2, 3, 3)
        For each end, the sum over its pairs of the products of the three coordinates
        of ``own`` and those of ``target``, each in its own frame.
    arms : numpy.ndarray of shape (m, n, 3)
        Sum of the connection points of the second end of the linker.
    points : numpy.ndarray of shape (m, n, 2, 3)
        For each end, the sum of the connection points of the block.
    matrices : numpy.ndarray of shape (m, n, 3, 3)
        Rotations of the linkers at the start.
    holds : numpy.ndarray of shape (m, n)
        How strongly each linker is pulled back to these (square angstrom per square
        radian).
    """

    nodes: NDArray[np.int64]
    images: NDArray[np.int64]
    sizes: NDArray[np.float64]
    products: NDArray[np.float64]
    arms: NDArray[np.float64]
    points: NDArray[np.float64]
    matrices: NDArray[np.float64]
    holds: NDArray[np.float64]


def read_springs(task: ParallelTask, starts: Sequence[Start]) -> Springs:
    """Return what the linkers of some starts pull at.

    A straight linker may turn about its axis to be coplanar with its neighbors, so the
    normals of the planes count as directions that have to match, too. They point to
    the side that is closer at the start.
    """
    m = len(starts)
    n = max(sum(map(len, start.links.values())) for start in starts)
    springs = Springs(
        nodes=np.zeros((m, n, 2), dtype=int),
        images=np.zeros((m, n, len(task.net_axes)), dtype=int),
        sizes=np.zeros((m, n)),
        products=np.zeros((m, n, 2, 3, 3)),
        arms=np.zeros((m, n, 3)),
        points=np.zeros((m, n, 2, 3)),
        matrices=np.broadcast_to(np.eye(3), (m, n, 3, 3)).copy(),
        holds=np.full((m, n), START_WEIGHT**2),
    )
    places = {node: k for k, node in enumerate(task.nodes)}
    for number, start in enumerate(starts):
        sites = {i: task.poses[i][start.poses[i]].sites for i in task.nodes}
        links = (
            (edge, link, matrix)
            for edge in task.edges
            for link, _, matrix, _ in start.links[edge.slot]
        )
        for k, (edge, link, matrix) in enumerate(links):
            at = number, k
            i, j = edge.nodes
            springs.nodes[at] = places[i], places[j]
            springs.images[at] = edge.image[task.net_axes]
            linker = task.linkers[edge.slot]
            # The joint was first laid while the two blocks could move
            # apart. On a second try, start there and let the cell follow
            # the turn, with only the weak pull towards the start.
            loose = linker.has_offset and linker.more_turns
            springs.matrices[at] = link.matrix if loose else matrix
            if not linker.is_straight and not loose:
                springs.holds[at] = HOLD_WEIGHT**2
            _add_spring(springs, at, task, edge, link, sites, matrix)
    return springs


def _add_spring(
    springs: Springs,
    at: tuple[int, int],
    task: ParallelTask,
    edge: Edge,
    link: Link,
    sites: dict[int, Sites],
    matrix: NDArray[np.float64],
) -> None:
    """Write down the sums of one linker."""
    linker = task.linkers[edge.slot]
    i, j = edge.nodes
    targets = joined(link, sites[i], sites[j], task.lattice)
    own = linker.reaching(link.order, targets)
    points = own.points - own.points.mean(axis=0)
    # Two unit normals are as far apart as their angle, and the mismatch
    # 1 - cos(2 * angle) is twice its square.
    weight = 2 * TWIST_WEIGHT * linker.is_straight
    cosines = np.sum(own.normals @ matrix * targets.normals, axis=1)
    # At right angles, neither side is closer.
    sides = np.where(cosines < -1e-6, -weight, weight)
    for end in range(2):
        part = np.s_[end * linker.size : (end + 1) * linker.size]
        springs.products[at][end] = (
            points[part].T @ targets.points[part]
            - BEND_LENGTH**2 * own.directions[part].T @ targets.directions[part]
            + (sides[part] * own.normals[part].T) @ targets.normals[part]
        )
        springs.points[at][end] = targets.points[part].sum(axis=0)
    springs.sizes[at] = linker.size
    springs.arms[at] = points[linker.size :].sum(axis=0)


class Place(NamedTuple):
    """Where the blocks and linkers of ``m`` starts are: the variables of a refinement.

    Attributes
    ----------
    x : numpy.ndarray of shape (m, k)
        The free cell vectors, the positions of all blocks but the first, and the angles
        by which these turn about the axis of the rods.
    matrices : numpy.ndarray of shape (m, n, 3, 3)
        Rotations of the linkers.
    """

    x: NDArray[np.float64]
    matrices: NDArray[np.float64]

    def after(
        self, moves: NDArray[np.float64], turns: NDArray[np.float64]
    ) -> "Place":
        """Return the place after a step, see :meth:`Slope.step`."""
        rotations = Rotation.from_rotvec(turns.reshape(-1, 3)).as_matrix()
        return Place(
            self.x + moves,
            self.matrices
            @ rotations.reshape(self.matrices.shape).swapaxes(2, 3),
        )


class Slope(NamedTuple):
    """The misfit in one place, and how it changes from there.

    The linkers of a start do not pull at each other, only at the blocks.

    Attributes
    ----------
    misfit : numpy.ndarray of shape (m,)
        Half the sum of squares, up to a constant.
    blocks, linkers : numpy.ndarray of shape (m, k) and (m, n, 3)
        First derivatives by the ``k`` variables of the blocks, and by the rotations of
        the linkers on top of the present ones.
    of_blocks : numpy.ndarray of shape (m, k, k)
        Second derivatives, and so are the next two.
    of_linkers : numpy.ndarray of shape (m, n, 3, 3)
    between : numpy.ndarray of shape (m, n, 3, k)
    """

    misfit: NDArray[np.float64]
    blocks: NDArray[np.float64]
    linkers: NDArray[np.float64]
    of_blocks: NDArray[np.float64]
    of_linkers: NDArray[np.float64]
    between: NDArray[np.float64]

    def step(
        self, damping: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the changes of the variables that lead to the lowest misfit.

        They are held back by a pull to the present place, whose strength is the
        ``damping`` of every start.
        """
        m, k = self.blocks.shape
        held = damping[:, np.newaxis, np.newaxis]
        # The best answer of every linker to a move of the blocks.
        answers = np.linalg.solve(
            self.of_linkers + held[..., np.newaxis] * np.eye(3),
            np.concatenate(
                [self.between, self.linkers[..., np.newaxis]], axis=-1
            ),
        )
        flat = self.between.reshape(m, -1, k)
        pulls = flat.swapaxes(1, 2) @ answers.reshape(m, -1, k + 1)
        moves = np.linalg.solve(
            self.of_blocks + held * np.eye(k) - pulls[..., :k],
            (pulls[..., k] - self.blocks)[..., np.newaxis],
        )
        turns = answers[..., :k] @ moves[:, np.newaxis] + answers[..., k:]
        return moves[..., 0], -turns[..., 0]

    def expected(
        self,
        moves: NDArray[np.float64],
        turns: NDArray[np.float64],
        damping: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return by how much the misfit falls in a step if it is a parabola.

        It is not positive if the step leads up, which happens near a maximum.
        """
        down = _dot(self.blocks, moves) + _dot(self.linkers, turns).sum(axis=1)
        length = _dot(moves, moves) + _dot(turns, turns).sum(axis=1)
        return 0.5 * (damping * length - down)


class Refinement:
    """Least squares fit of blocks, linkers and cell to each other.

    A linker could be superposed on its connection points instead of having a rotation
    of its own. But where these lie in one line, many rotations fit equally well, and
    the misfit has a kink from which rounding errors choose the way down.

    Parameters
    ----------
    springs : Springs
        The linkers of ``m`` starts.
    vectors, shifts : numpy.ndarray of shape (m, n, 3)
        Free cell vectors, and positions of all blocks but the first, at the start.
    turns : bool
        Whether the blocks may turn.
    """

    def __init__(
        self,
        springs: Springs,
        *,
        vectors: NDArray[np.float64],
        shifts: NDArray[np.float64],
        turns: bool,
    ) -> None:
        """Prepare the arrays that do not change."""
        self.springs = springs
        m, n = shifts.shape[:2]
        self.n_blocks = n + 1
        self.n_vectors = vectors.shape[1]
        self.start = np.concatenate(
            [vectors, shifts, np.zeros((m, n * turns, 3))], axis=1
        ).reshape(m, -1)[:, : 3 * (self.n_vectors + n) + n * turns]
        self.turns = turns
        self.reach = self._reach(n)

    def _reach(self, n: int) -> NDArray[np.float64]:
        """Return how the variables of the blocks move the two ends of a linker.

        Returns
        -------
        numpy.ndarray of shape (m, n_links, 5, n_variables)
            The derivatives of the angles of its two blocks, and of the vector from
            the first one to the second.
        """
        m, n_links = self.springs.sizes.shape
        reach = np.zeros((m, n_links, 5, self.start.shape[1]))
        starts, links = np.indices((m, n_links))
        for axis in range(3):
            for vector in range(self.n_vectors):
                reach[..., 2 + axis, 3 * vector + axis] = self.springs.images[
                    ..., vector
                ]
            for end, sign in enumerate((-1.0, 1.0)):
                # The first block stays where it is.
                nodes = self.springs.nodes[..., end]
                at = 3 * (self.n_vectors + nodes - 1) + axis
                moves = nodes > 0
                reach[starts[moves], links[moves], 2 + axis, at[moves]] += sign
        if self.turns:
            for end in range(2):
                nodes = self.springs.nodes[..., end]
                at = 3 * (self.n_vectors + n) + nodes - 1
                moves = nodes > 0
                reach[starts[moves], links[moves], end, at[moves]] = 1.0
        return reach

    def solve(
        self, check_time: Callable[[], None]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Return the best cell vectors, positions, angles and rotations.

        Newton's method, with steps that are held back as long as they lead to a higher
        misfit than expected (Levenberg-Marquardt). Those of most starts are over long
        before the last one.

        Parameters
        ----------
        check_time : callable
            Called in every step. Raises an error if there is no time left.
        """
        x, matrices = self.start.copy(), self.springs.matrices.copy()
        place = Place(self.start, self.springs.matrices)
        slope = self.slope(place)
        damping: NDArray[np.float64] = np.full(len(x), FIRST_DAMPING)
        growth = np.full(len(x), 2.0)
        numbers = np.arange(len(x))
        rest = self
        for _ in range(MAX_STEPS):
            check_time()
            moves, turns = slope.step(damping)
            new_place = place.after(moves, turns)
            new_slope = rest.slope(new_place)
            # Rounding errors must not decide.
            noise = NOISE * (1.0 + np.abs(slope.misfit))
            expected = slope.expected(moves, turns, damping)
            gain = (slope.misfit - new_slope.misfit + noise) / np.where(
                expected > 0, expected + noise, -np.inf
            )
            good = (expected > 0) & (gain > 0)
            place = Place(*_chosen(good, new_place, place))
            slope = Slope(*_chosen(good, new_slope, slope))
            damping = np.where(
                good,
                damping
                * np.where(gain > 0.75, 0.3, np.where(gain > 0.25, 1.0, 4.0)),
                np.maximum(damping, LEAST_DAMPING) * growth,
            )
            growth = np.where(good, 2.0, 2.0 * growth)
            sizes = np.maximum(
                np.abs(moves).max(axis=1), np.abs(turns).max(axis=(1, 2))
            )
            x[numbers], matrices[numbers] = place
            goes_on = sizes > SMALL_STEP
            if not goes_on.any():
                break
            if not goes_on.all():
                rest = rest.only(goes_on)
                numbers = numbers[goes_on]
                damping, growth = damping[goes_on], growth[goes_on]
                place = Place(*(each[goes_on] for each in place))
                slope = Slope(*(each[goes_on] for each in slope))
        return *self._unpack(x), matrices

    def only(self, which: NDArray[np.bool_]) -> "Refinement":
        """Return the refinement of some of the starts."""
        rest = copy(self)
        rest.springs = Springs._make(each[which] for each in self.springs)
        rest.start, rest.reach = self.start[which], self.reach[which]
        return rest

    def _unpack(
        self, x: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return the variables, including the block that is kept in place."""
        m, n = len(x), self.n_blocks
        a = 3 * self.n_vectors
        b = a + 3 * (n - 1)
        shifts, angles = np.zeros((m, n, 3)), np.zeros((m, n))
        shifts[:, 1:] = x[:, a:b].reshape(m, n - 1, 3)
        if self.turns:
            angles[:, 1:] = x[:, b:]
        return x[:, :a].reshape(m, -1, 3), shifts, angles

    def slope(self, place: Place) -> Slope:
        """Return the misfit of a place and its derivatives.

        For one linker, half the sum of squares is a constant minus the trace of
        ``pulls``, the sum of the products of ``own`` and ``target``, plus what depends
        on the blocks alone.
        """
        springs, matrices = self.springs, place.matrices
        local = np.einsum("mnab,mb->mna", self.reach, place.x)
        across = local[..., 2:]
        frames = _about_z(local[..., :2])
        points = (springs.points[..., np.newaxis, :] @ frames)[..., 0, :]
        turned = points @ _QUARTER
        flat = points * [1.0, 1.0, 0.0]
        back = matrices.swapaxes(2, 3)
        arms = np.einsum("mna,mnab->mnb", springs.arms, matrices)
        ends = back[:, :, np.newaxis] @ springs.products @ frames
        pulls = (
            ends.sum(axis=2)
            + arms[..., :, np.newaxis] * across[..., np.newaxis, :]
            + springs.holds[..., np.newaxis, np.newaxis]
            / 2
            * back
            @ springs.matrices
        )
        traces = np.trace(pulls, axis1=2, axis2=3)
        shares = np.divide(
            1.0,
            springs.sizes,
            out=np.zeros_like(springs.sizes),
            where=springs.sizes > 0,
        )
        away = place.x - self.start
        misfit = (
            0.5
            * (
                _dot(across, points[:, :, 1] - points[:, :, 0])
                - shares * _dot(points[:, :, 0], points[:, :, 1])
                + springs.sizes / 2 * _dot(across, across)
            )
            - traces
        ).sum(axis=1) + START_WEIGHT**2 / 2 * _dot(away, away)

        first = np.zeros((*springs.sizes.shape, 5))
        second = np.zeros((*springs.sizes.shape, 5, 5))
        mixed = np.zeros((*springs.sizes.shape, 3, 5))
        for end, sign in enumerate((-1.0, 1.0)):
            other = points[:, :, 1 - end] * shares[..., np.newaxis]
            lever = 0.5 * (sign * across - other)
            pull = ends[:, :, end]
            first[..., end] = _dot(lever, turned[:, :, end]) - (
                pull[..., 1, 0] - pull[..., 0, 1]
            )
            second[..., end, end] = (
                pull[..., 0, 0] + pull[..., 1, 1] - _dot(lever, flat[:, :, end])
            )
            second[..., end, 2:] = 0.5 * sign * turned[:, :, end]
            second[..., 2:, end] = second[..., end, 2:]
            mixed[..., end] = -_axial(pull @ _QUARTER)
        second[..., 0, 1] = second[..., 1, 0] = (
            -0.5 * shares * _dot(turned[:, :, 0], turned[:, :, 1])
        )
        for axis in range(3):
            second[..., 2 + axis, 2 + axis] = springs.sizes / 2
        first[..., 2:] = (
            0.5
            * (
                points[:, :, 1]
                - points[:, :, 0]
                + springs.sizes[..., np.newaxis] * across
            )
            - arms
        )
        mixed[..., 2:] = _crossing(arms)
        m, n, _, k = self.reach.shape
        reach = self.reach.reshape(m, 5 * n, k)
        return Slope(
            misfit,
            np.einsum("mab,ma->mb", reach, first.reshape(m, -1))
            + START_WEIGHT**2 * away,
            -_axial(pulls),
            reach.swapaxes(1, 2) @ (second @ self.reach).reshape(m, 5 * n, k)
            + START_WEIGHT**2 * np.eye(k),
            traces[..., np.newaxis, np.newaxis] * np.eye(3)
            - (pulls + pulls.swapaxes(2, 3)) / 2,
            mixed @ self.reach,
        )


def _chosen(
    which: NDArray[np.bool_],
    new: Iterable[NDArray[np.float64]],
    old: Iterable[NDArray[np.float64]],
) -> Iterator[NDArray[np.float64]]:
    """Yield the new values of some starts and the old ones of the others."""
    for one, other in zip(new, old, strict=True):
        shape = (len(which),) + (1,) * (one.ndim - 1)
        yield np.where(which.reshape(shape), one, other)


def _dot(
    one: NDArray[np.float64], other: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the scalar products of vectors."""
    products: NDArray[np.float64] = np.sum(one * other, axis=-1)
    return products


def _axial(products: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the sums of cross products, given those of the products of coordinates."""
    return np.stack(
        [
            products[..., 1, 2] - products[..., 2, 1],
            products[..., 2, 0] - products[..., 0, 2],
            products[..., 0, 1] - products[..., 1, 0],
        ],
        axis=-1,
    )


def _crossing(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the cross products of the three unit vectors, as columns, with others."""
    x, y, z = np.moveaxis(vectors, -1, 0)
    zero = np.zeros_like(x)
    return np.stack(
        [
            np.stack([zero, z, -y], axis=-1),
            np.stack([-z, zero, x], axis=-1),
            np.stack([y, -x, zero], axis=-1),
        ],
        axis=-2,
    )


def _about_z(angles: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the matrices that turn row vectors about the axis of the rods."""
    matrices = np.zeros((*angles.shape, 3, 3))
    matrices[..., 0, 0] = matrices[..., 1, 1] = np.cos(angles)
    matrices[..., 0, 1] = np.sin(angles)
    matrices[..., 1, 0] = -matrices[..., 0, 1]
    matrices[..., 2, 2] = 1.0
    return matrices
