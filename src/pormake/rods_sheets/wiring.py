"""Choose which connection points of rods, sheets and finite blocks are joined.

A net says which blocks are neighbors. It does not say which of its connection points
a block turns to which neighbor, nor which of the several places along a rod a linker
takes. Both are chosen here, one bond after the other. After each choice, all blocks
are turned and moved until the bonds made so far fit as well as they can, and only
the best partial choices are kept (a beam search).

To judge a choice takes the two steps with which
:mod:`~pormake.rods_sheets.block_net` starts, turn and close. They are written here for
many choices at a time, as arrays whose first axis counts the choices. Atoms play no
part: whether they overlap is seen when :func:`~pormake.rods_sheets.block_net.solve`
works out the best choices.
"""

import itertools
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from ..blocks.periodic_block import Block
from .block_net import BlockNet, PeriodicBuildError, outward
from .joint_lengths import changes, extension, find_arms, strangeness
from .overlays import BEND_LENGTH
from .periodic_joints import order_cost, ranked

# Partial choices that are kept, and complete ones that are worked out.
BEAM_WIDTH = 100
N_SOLVED = 24
# The first bond of a block says little about its turn, so more are kept after it.
FIRST_WIDTH = 400
# Number of entries of the joint equations processed across a layer.
MAX_ENTRIES = 1_500_000
# Ways to share the connection points of a finite block among its neighbors that are
# tried, the best ones for the directions in the net.
MAX_DIVISIONS = 24

# A place on a rod is one of a row. If a linker would reach about halfway between two
# of them, both are tried: from this part of a period on.
HALFWAY = 0.25

# Up to this many connection points, every order of them is looked at. For more,
# the orders come from turning the block to N_TURNS directions.
MAX_ORDERED = 6
N_TURNS = 500
# Two orders of the connection points differ by a symmetry of the block if they
# are this close (angstrom, and for the unit vectors along the bonds).
SAME_POINTS = 0.3

# How often blocks are turned and joints closed after each choice.
_ROUNDS = 5
# The same in the end, before the best choices are taken.
_LAST_ROUNDS = 12
# Weights in the least-squares equations, see block_net: of a period against that of
# a joint, and of the wish of blocks to stay where they are.
_PERIOD_WEIGHT = 900.0
_STAY_WEIGHT = 1e-6
# Weight of the lattice of a rod or sheet against its joints when it is turned.
_AXIS_WEIGHT = 1e4
# Misfits (square angstrom) and volumes (relative) that are the same.
_SAME_MISFIT = 1e-3
_SAME_VOLUME = 1e-2


# An end of an edge of the net: the slot of the edge, and which of its ends.
type End = tuple[int, int]


@dataclass(frozen=True)
class Place:
    """A connection point that is free for a joint.

    Attributes
    ----------
    body : int
        The block that has it.
    point : int
        Its number there.
    image : tuple of int
        The unit cell of the block for which this place lies where the net says.
    """

    body: int
    point: int
    image: tuple[int, ...] = (0, 0, 0)


@dataclass(frozen=True, eq=False)
class Turn:
    """One way to turn a block and to share its connection points.

    Attributes
    ----------
    variant : int
        Which of the variants of the block is used.
    matrix : numpy.ndarray of shape (3, 3)
        Its rotation at first, for row vectors.
    places : dict
        For every end of the block the places that it offers there.
    misfit : float
        How badly it suits the directions in the net. It only counts between
        choices whose bonds fit equally well.
    """

    variant: int
    matrix: NDArray[np.float64]
    places: Mapping[End, list[Place]]
    misfit: float = 0.0


@dataclass(frozen=True, eq=False)
class Body:
    """A block of the framework.

    Attributes
    ----------
    variants : list of BuildingBlock or PeriodicBlock
        The block, and what else may take its place: its mirror image, or the
        same with its lattice vectors in another order.
    periods : numpy.ndarray of int, shape (d, 3)
        The lattice vectors of the crystal along which it repeats.
    center : numpy.ndarray of shape (3,)
        Where it is approximately.
    """

    variants: Sequence[Block]
    periods: NDArray[np.int64]
    center: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class TurnStage:
    """The choice of a turn for a block."""

    body: int
    turns: list[Turn]


@dataclass(frozen=True, eq=False)
class BondStage:
    """The choice of a partner for one connection point.

    Attributes
    ----------
    end : (int, int)
        The end of an edge on which the connection point is.
    body : int or None
        The block that has it. ``None`` for any block that has one left.
    is_first : bool
        Whether this is the first bond of the block, which is moved to its partner
        then.
    is_forced : bool
        Whether only the first free partner is taken. Copies of a block are alike,
        so that all other choices come up with another copy.
    """

    end: End
    body: int | None
    is_first: bool = False
    is_forced: bool = False


@dataclass(eq=False)
class _State:
    """A partial choice, and where its blocks are."""

    variants: list[int]
    turns: NDArray[np.float64]
    centers: NDArray[np.float64]
    cell: NDArray[np.float64]
    joints: list[list[int]]
    ends: list[tuple[End, tuple[int, ...]]]
    places: dict[End, list[Place]]
    prior: float = 0.0
    misfit: float = 0.0
    strangeness: float = 0.0
    changes: tuple[int, int] = (0, 0)


@dataclass(frozen=True, eq=False)
class Wiring:
    """A complete choice, as the start for a solution.

    Attributes
    ----------
    net : BlockNet
    ends : list of ((int, int), tuple of int)
        For every joint the end of an edge at its first block, and the unit cell of
        that block for which the end lies where the net says.
    variants : list of int
        Which variant of every block is used.
    cell, centers, turns
        As :func:`~pormake.rods_sheets.block_net.solve` takes them.
    misfit : float
        Sum of the squares of gaps and bends (square angstrom).
    strangeness : float
        How little the ends that meet were made for each other, on the same scale, see
        :func:`~pormake.rods_sheets.joint_lengths.strangeness`.
    changes : (int, int)
        Changes of partner element and surroundings among the joined ends.
    """

    net: BlockNet
    ends: list[tuple[End, tuple[int, ...]]]
    variants: list[int]
    cell: NDArray[np.float64]
    centers: NDArray[np.float64]
    turns: list[NDArray[np.float64]]
    misfit: float
    strangeness: float
    changes: tuple[int, int]


class _Side(NamedTuple):
    """The connection points on one side of all joints, for many states.

    Attributes
    ----------
    bodies : numpy.ndarray of int, shape (s, m)
        The block of each.
    points, targets : numpy.ndarray of shape (s, m, 3)
        Where it is in the block, and where it should be in space.
    directions, wanted : numpy.ndarray of shape (s, m, 3)
        The bond to it in the block, and where that should point.
    """

    bodies: NDArray[np.int64]
    points: NDArray[np.float64]
    targets: NDArray[np.float64]
    directions: NDArray[np.float64]
    wanted: NDArray[np.float64]


class WorkLimit(PeriodicBuildError):
    """The next choice of partners would exceed the budget of the layer."""


@dataclass
class Work:
    """Count the joint equations across all spreads in a layer."""

    left: int = MAX_ENTRIES

    def count(self, entries: int) -> None:
        """Stop before allocating a large batch."""
        self.left -= entries
        if self.left < 0:
            raise WorkLimit(
                "too many ways to join the blocks along the rods: "
                f"the search reached {MAX_ENTRIES} joint equation entries"
            )


@dataclass(eq=False)
class Puzzle:
    """Blocks to be joined, and the choices that this takes.

    Attributes
    ----------
    bodies : list of Body
    stages : list of TurnStage or BondStage
        In the order in which they are decided. A bond comes after the turns of
        both blocks.
    edges : dict
        Maps an end to the one on the other side of its edge, and the unit cell of
        that one. Holds every edge in both directions.
    cell : numpy.ndarray of shape (3, 3)
        Approximate lattice vectors.
    loose : list of numpy.ndarray of int, shape (k, 3)
        For every block the lattice vectors along which the net does not say which
        image of its places is meant. The nearest one is taken.
    check : callable
        Called again and again during the search, which it can end by an error.
    """

    bodies: list[Body]
    stages: list[TurnStage | BondStage]
    edges: Mapping[End, tuple[End, NDArray[np.int64]]]
    cell: NDArray[np.float64]
    loose: list[NDArray[np.int64]]
    check: Callable[[], None] = field(default=lambda: None)
    # What __post_init__ collects.
    _points: NDArray[np.float64] = field(init=False, repr=False)
    _out: NDArray[np.float64] = field(init=False, repr=False)
    _kinds: NDArray[np.int64] = field(init=False, repr=False)
    _extensions: NDArray[np.float64] = field(init=False, repr=False)
    _strangeness: NDArray[np.float64] = field(init=False, repr=False)
    _changes: NDArray[np.int64] = field(init=False, repr=False)
    _lattices: list[NDArray[np.float64]] = field(init=False, repr=False)
    _rows: NDArray[np.int64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Collect the connection points of all blocks in arrays."""
        n = len(self.bodies)
        blocks = [body.variants for body in self.bodies]
        shape = (
            max(map(len, blocks)),
            n,
            max(own[0].n_connection_points for own in blocks),
            3,
        )
        self._points, self._out = np.zeros(shape), np.zeros(shape)
        # The kind of every connection point, and what a joint of two kinds needs.
        # The variants of a block have the same ones in the same order.
        arms = [find_arms(own[0]) for own in blocks]
        kinds = list(dict.fromkeys(arm for own in arms for arm in own))
        number = {arm: k for k, arm in enumerate(kinds)}
        self._kinds = np.zeros(shape[1:3], dtype=int)
        for k, held in enumerate(arms):
            self._kinds[k, : len(held)] = [number[arm] for arm in held]
        self._extensions, self._strangeness = (
            np.array([[value(one, other) for other in kinds] for one in kinds])
            for value in (extension, strangeness)
        )
        self._changes = np.array(
            [[changes(one, other) for other in kinds] for one in kinds]
        )
        rows, self._lattices = [], []
        for k, body in enumerate(self.bodies):
            for v, block in enumerate(body.variants):
                own = block.connection_points
                self._points[v, k, : len(own)] = own - own.mean(axis=0)
                self._out[v, k, : len(own)] = outward(block)
            for d, row in enumerate(body.periods):
                rows.append((k, *row))
                lattices = np.zeros((shape[0], 3))
                for v, block in enumerate(body.variants):
                    lattices[v] = block.lattice[d]
                self._lattices.append(lattices)
        self._rows = np.array(rows, dtype=int).reshape(-1, 4)

    # --- The search --------------------------------------------------------

    def solve(self, work: Work | None = None) -> list[Wiring]:
        """Return the best ways to join all blocks.

        Returns
        -------
        list of Wiring
            At most ``N_SOLVED``, the best one first.
        """
        n = len(self.bodies)
        # Even a rod awaiting its first bond contributes to the common
        # period. Its first variant can name the axis the other way round.
        initial = np.array([np.eye(3)] * n)
        for stage in self.stages:
            match stage:
                case TurnStage(body, turns):
                    if len(self.bodies[body].periods) == 1:
                        initial[body] = turns[0].matrix
                case BondStage():
                    pass
        states = [
            _State(
                variants=[0] * n,
                turns=initial,
                centers=np.array([body.center for body in self.bodies], float),
                cell=np.array(self.cell, dtype=float),
                joints=[],
                ends=[],
                places={},
            )
        ]
        for stage in self.stages:
            self.check()
            match stage:
                case TurnStage():
                    # Nothing tells the turns apart before the next bond.
                    if work is not None:
                        work.count(len(states) * len(stage.turns) * (n + 3))
                    states = [
                        self._turned(state, stage.body, turn)
                        for state in states
                        for turn in stage.turns
                    ]
                case BondStage():
                    grown = self._grow(states, stage, work)
                    width = FIRST_WIDTH if stage.is_first else BEAM_WIDTH
                    states = self._best(self._relaxed(grown, _ROUNDS))[:width]
        states = self._best(self._relaxed(states, _LAST_ROUNDS))
        return [self._wiring(state) for state in _distinct(states)[:N_SOLVED]]

    def _grow(
        self, states: list[_State], stage: BondStage, work: Work | None
    ) -> list[_State]:
        """Count the rows of the next solve as the partners are chosen."""
        size = (len(states[0].joints) + 1) * (len(self.bodies) + 3)
        grown = []
        for state in states:
            more = self._bonded(state, stage)
            if work is not None:
                work.count(len(more) * size)
            grown.extend(more)
        return grown

    def _best(self, states: list[_State]) -> list[_State]:
        """Return the states by their misfits.

        A net that was joined a period further along its rods is the same crystal in
        a skewed cell. Of equal ones, that with a cell of the shape of the net's comes
        first.
        """
        cells = np.array([state.cell for state in states]).reshape(-1, 3, 3)
        stretch = np.linalg.svd(
            np.linalg.inv(self.cell) @ cells, compute_uv=False
        )
        skew = stretch[:, 0] / np.maximum(stretch[:, -1], 1e-9)
        order = ranked(
            range(len(states)),
            (lambda k: states[k].misfit + states[k].strangeness, _SAME_MISFIT),
            (lambda k: states[k].changes[0], 0),
            (lambda k: states[k].changes[1], 0),
            (lambda k: states[k].prior, _SAME_MISFIT),
            (lambda k: float(skew[k]), 0.01),
        )
        return [states[k] for k in order]

    def _wiring(self, state: _State) -> Wiring:
        """Return a complete state as the start for a solution."""
        net = BlockNet(
            [
                body.variants[variant]
                for body, variant in zip(
                    self.bodies, state.variants, strict=True
                )
            ],
            [body.periods for body in self.bodies],
            np.array(state.joints, dtype=int),
        )
        return Wiring(
            net,
            state.ends,
            state.variants,
            state.cell,
            state.centers,
            list(state.turns),
            state.misfit,
            state.strangeness,
            state.changes,
        )

    @staticmethod
    def _turned(state: _State, body: int, turn: Turn) -> _State:
        """Return a state in which one more block is turned."""
        turns, variants = state.turns.copy(), list(state.variants)
        turns[body], variants[body] = turn.matrix, turn.variant
        places = dict(state.places)
        for end, new in turn.places.items():
            places[end] = places.get(end, []) + new
        return _State(
            variants,
            turns,
            state.centers,
            state.cell,
            state.joints,
            state.ends,
            places,
            state.prior + turn.misfit,
        )

    def _bonded(self, state: _State, stage: BondStage) -> list[_State]:
        """Return a state for every partner of a connection point."""
        other, image = self.edges[stage.end]
        own = state.places[stage.end]
        first = next(p for p in own if stage.body in (None, p.body))
        grown = []
        for place in state.places[other]:
            if place == first and other == stage.end:
                continue
            far = Place(
                place.body,
                place.point,
                tuple(np.add(place.image, image).tolist()),
            )
            images = [far.image]
            if not stage.is_first:
                images = self._nearest(state, first, far)
            for near in images:
                grown.append(self._joined(state, stage, first, place, near))
            if stage.is_forced:
                break
        return grown

    def _joined(
        self,
        state: _State,
        stage: BondStage,
        first: Place,
        place: Place,
        image: tuple[int, ...],
    ) -> _State:
        """Return a state with one more bond."""
        other = self.edges[stage.end][0]
        places = dict(state.places)
        for end, used in ((stage.end, first), (other, place)):
            places[end] = [q for q in places[end] if q != used]
        centers = state.centers
        body = first.body
        if stage.is_first and not len(self.bodies[body].periods):
            centers = centers.copy()
            centers[body] += self._position(
                state, Place(place.body, place.point, image)
            ) - self._position(state, first)
        step = np.subtract(image, first.image)
        joint = [
            first.body,
            first.point,
            place.body,
            place.point,
            *step.tolist(),
        ]
        return _State(
            state.variants,
            state.turns,
            centers,
            state.cell,
            [*state.joints, joint],
            [*state.ends, (stage.end, first.image)],
            places,
            state.prior,
        )

    def _position(self, state: _State, place: Place) -> NDArray[np.float64]:
        """Return where a place is."""
        body = place.body
        own = self._points[state.variants[body], body, place.point]
        position: NDArray[np.float64] = (
            state.centers[body]
            + own @ state.turns[body]
            + np.array(place.image) @ state.cell
        )
        return position

    def _nearest(
        self, state: _State, first: Place, place: Place
    ) -> list[tuple[int, ...]]:
        """Return the unit cells in which a place is next to another one."""
        rows = self.loose[place.body]
        if not len(rows):
            rows = self.loose[first.body]
        if not len(rows):
            return [place.image]
        gap = self._position(state, place) - self._position(state, first)
        # Other lattice vectors are not at right angles to these in general, but
        # blocks are shifted along the loose ones only.
        along = np.round(gap @ np.linalg.pinv(rows @ state.cell), 6)
        options = []
        for part in along.tolist():
            nearest = round(part)
            options.append([nearest])
            if abs(part - nearest) > HALFWAY:
                options[-1].append(nearest + (1 if part > nearest else -1))
        images = []
        for steps in itertools.product(*options):
            image = np.array(place.image) - np.array(steps) @ rows
            images.append(tuple(image.tolist()))
        return images

    # --- Turn and close, for many states at a time -------------------------

    def _relaxed(self, states: list[_State], rounds: int) -> list[_State]:
        """Turn and move the blocks of all states until their joints fit."""
        n_joints = len(states[0].joints)
        if not n_joints:
            return states
        size = max(1, 200_000 // (n_joints + 10) // (len(self.bodies) + 3))
        for start in range(0, len(states), size):
            self.check()
            self._relax(states[start : start + size], rounds)
        return states

    def _relax(self, states: list[_State], rounds: int) -> None:
        """Do the same for a number of states that fits into memory."""
        joints = np.array([state.joints for state in states], dtype=int)
        variants = np.array([state.variants for state in states], dtype=int)
        turns = np.array([state.turns for state in states])
        centers = np.array([state.centers for state in states])
        cells = np.array([state.cell for state in states])
        a, p, b, q = np.moveaxis(joints[:, :, :4], 2, 0)
        images = joints[:, :, 4:]
        here = np.arange(len(states))[:, np.newaxis]
        own = self._points[variants[here, a], a, p]
        their = self._points[variants[here, b], b, q]
        out, back = (
            self._out[variants[here, a], a, p],
            self._out[variants[here, b], b, q],
        )
        kinds = self._kinds[a, p], self._kinds[b, q]
        own = own + self._extensions[kinds][:, :, np.newaxis] * out

        def measure() -> tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ]:
            """Return the ends of the joints and the gaps between them."""
            one = np.einsum("smi,smij->smj", own, turns[here, a])
            two = np.einsum("smi,smij->smj", their, turns[here, b])
            ends = centers[here, a] + one
            far = centers[here, b] + two + images @ cells
            return one, two, ends, far

        for _ in range(rounds):
            one, two, *_ = measure()
            centers, cells = self._closed(
                a, b, images, one - two, variants, turns, centers, cells
            )
            one, two, ends, far = measure()
            inward = -np.einsum("smi,smij->smj", back, turns[here, b])
            onward = -np.einsum("smi,smij->smj", out, turns[here, a])
            turns = self._turns_towards(
                [
                    _Side(a, own, far, out, inward),
                    _Side(b, their, ends - images @ cells, back, onward),
                ],
                variants,
                turns,
                cells,
            )
        one, two, *_ = measure()
        centers, cells = self._closed(
            a, b, images, one - two, variants, turns, centers, cells
        )
        _, _, ends, far = measure()
        bends = np.einsum("smi,smij->smj", out, turns[here, a]) + np.einsum(
            "smi,smij->smj", back, turns[here, b]
        )
        misfits = np.sum(
            (far - ends) ** 2, axis=(1, 2)
        ) + BEND_LENGTH**2 * np.sum(bends**2, axis=(1, 2))
        strangeness = self._strangeness[kinds].sum(axis=1)
        changed = self._changes[kinds].sum(axis=1)
        for k, state in enumerate(states):
            state.turns, state.centers, state.cell = (
                turns[k],
                centers[k],
                cells[k],
            )
            state.misfit = float(misfits[k])
            state.strangeness = float(strangeness[k])
            state.changes = int(changed[k, 0]), int(changed[k, 1])

    def _closed(
        self,
        a: NDArray[np.int64],
        b: NDArray[np.int64],
        images: NDArray[np.int64],
        wanted: NDArray[np.float64],
        variants: NDArray[np.int64],
        turns: NDArray[np.float64],
        centers: NDArray[np.float64],
        cells: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the centers and cells for which the gaps are smallest."""
        n_states, n_joints = a.shape
        n = len(self.bodies)
        rows = np.zeros((n_states, n_joints, n + 3))
        here, joint = np.ogrid[:n_states, :n_joints]
        np.add.at(rows, (here, joint, b), 1.0)
        np.add.at(rows, (here, joint, a), -1.0)
        rows[:, :, n:] = images
        transposed = np.swapaxes(rows, 1, 2)
        matrix = transposed @ rows
        right = transposed @ wanted
        for (body, *row), lattices in zip(
            self._rows.tolist(), self._lattices, strict=True
        ):
            vectors = lattices[variants[:, body]]
            turned = np.einsum("si,sij->sj", vectors, turns[:, body])
            matrix[:, n:, n:] += _PERIOD_WEIGHT * np.outer(row, row)
            right[:, n:] += _PERIOD_WEIGHT * (
                np.array(row, dtype=float)[:, np.newaxis]
                * turned[:, np.newaxis]
            )
        before = np.concatenate([centers, cells], axis=1)
        matrix += _STAY_WEIGHT * np.eye(n + 3)
        right += _STAY_WEIGHT * before
        found = np.linalg.solve(matrix, right)
        # A bad choice can turn the cell inside out. It stays as it was, then.
        flipped = np.linalg.det(found[:, n:]) * np.linalg.det(cells) <= 0
        found[flipped] = before[flipped]
        return found[:, :n], found[:, n:]

    def _turns_towards(
        self,
        sides: Iterable[_Side],
        variants: NDArray[np.int64],
        turns: NDArray[np.float64],
        cells: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the rotations that bring all blocks closest to their joints.

        ``sides`` has either end of the joints.
        """
        n_states, n = variants.shape
        size = n_states * n
        offset = n * np.arange(n_states)[:, np.newaxis]
        covariance = np.zeros((size, 3, 3))
        sums, goals = np.zeros((size, 3)), np.zeros((size, 3))
        counts = np.zeros(size)
        for side in sides:
            index = (offset + side.bodies).ravel()
            points = side.points.reshape(-1, 3)
            targets = side.targets.reshape(-1, 3)
            np.add.at(
                covariance,
                index,
                points[:, :, np.newaxis] * targets[:, np.newaxis]
                + BEND_LENGTH**2
                * side.directions.reshape(-1, 3)[:, :, np.newaxis]
                * side.wanted.reshape(-1, 3)[:, np.newaxis],
            )
            np.add.at(sums, index, points)
            np.add.at(goals, index, targets)
            np.add.at(counts, index, 1.0)
        joined = counts > 0
        covariance -= (
            sums[:, :, np.newaxis]
            * goals[:, np.newaxis]
            / np.maximum(counts, 1.0)[:, np.newaxis, np.newaxis]
        )
        covariance += 1e-6 * turns.reshape(-1, 3, 3)
        covariance = covariance.reshape(n_states, n, 3, 3)
        for (body, *row), lattices in zip(
            self._rows.tolist(), self._lattices, strict=True
        ):
            vectors = lattices[variants[:, body]]
            covariance[:, body] += (
                _AXIS_WEIGHT
                * vectors[:, :, np.newaxis]
                * (np.array(row) @ cells)[:, np.newaxis]
            )
        new = _rotations(covariance.reshape(-1, 3, 3))
        new[~joined] = turns.reshape(-1, 3, 3)[~joined]
        return new.reshape(n_states, n, 3, 3)


def _rotations(covariances: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the rotations closest to covariances (Kabsch algorithm)."""
    u, _, vt = np.linalg.svd(covariances)
    u[..., 2] *= np.sign(np.linalg.det(u @ vt))[..., np.newaxis]
    turns: NDArray[np.float64] = u @ vt
    return turns


# --- Finite blocks -----------------------------------------------------------


class Division(NamedTuple):
    """A way to share the connection points of a block among its neighbors.

    Attributes
    ----------
    parts : list of list of int
        The connection points for every neighbor.
    matrix : numpy.ndarray of shape (3, 3)
        The rotation that turns them there, for row vectors.
    misfit : float
        How badly it does so.
    """

    parts: list[list[int]]
    matrix: NDArray[np.float64]
    misfit: float


def divide(
    block: Block, counts: Sequence[int], towards: ArrayLike
) -> list[Division]:
    """Share the connection points of a finite block among its neighbors.

    Parameters
    ----------
    block : BuildingBlock
    counts : list of int
        How many connection points belong to each neighbor.
    towards : numpy.ndarray of shape (n, 3)
        Unit vectors to the neighbors.

    Returns
    -------
    list of Division
        At most ``MAX_DIVISIONS``, the best one first. Ways that differ by a
        symmetry of the block come once.
    """
    out = outward(block)
    owners = np.repeat(np.arange(len(counts)), counts)
    wanted = np.asarray(towards)[owners]
    symmetries = _orders(block, out, out, SAME_POINTS)
    found: list[Division] = []
    seen: set[tuple[tuple[int, ...], ...]] = set()
    for order in _orders(block, out, wanted, None):
        parts = [
            tuple(sorted(np.array(order)[owners == k].tolist()))
            for k in range(len(counts))
        ]
        if tuple(parts) in seen:
            continue
        for symmetry in symmetries:
            seen.add(
                tuple(tuple(sorted(symmetry[p] for p in q)) for q in parts)
            )
        covariance = out[list(order)].T @ wanted
        # What the directions leave open is chosen in the same way every time.
        turn = _rotations(covariance + 1e-3 * np.eye(3))
        misfit = np.sum((out[list(order)] @ turn - wanted) ** 2)
        found.append(Division([list(p) for p in parts], turn, float(misfit)))
    return ranked(found, (lambda d: d.misfit, _SAME_MISFIT))[:MAX_DIVISIONS]


def _orders(
    block: Block,
    out: NDArray[np.float64],
    wanted: NDArray[np.float64],
    within: float | None,
) -> list[tuple[int, ...]]:
    """Return orders of the connection points that a rotation may lead to.

    With ``within``, only those are returned that map the block onto itself.
    """
    points = block.connection_points - block.connection_points.mean(axis=0)
    n = len(points)
    if n <= MAX_ORDERED:
        orders = list(itertools.permutations(range(n)))
    else:
        found: dict[tuple[int, ...], None] = {}
        for matrix in Rotation.random(N_TURNS, random_state=0).as_matrix():
            order = _nearest_order(out, wanted, matrix)
            matrix = _rotations(out[order].T @ wanted + 1e-3 * np.eye(3))
            found[tuple(_nearest_order(out, wanted, matrix).tolist())] = None
        orders = [tuple(range(n)), *found]
    if within is None:
        return orders
    kept = []
    for order in dict.fromkeys(orders):
        index = list(order)
        covariance = points.T @ points[index] + out.T @ out[index]
        matrix = _rotations(covariance + 1e-6 * np.eye(3))
        if (
            np.abs(points @ matrix - points[index]).max() < within
            and np.abs(out @ matrix - out[index]).max() < within
        ):
            kept.append(order)
    return kept


def _nearest_order(
    out: NDArray[np.float64],
    wanted: NDArray[np.float64],
    matrix: NDArray[np.float64],
) -> NDArray[np.int64]:
    """Return which bond of a block is nearest to each wanted one after a turn."""
    costs = -(wanted @ (out @ matrix).T)
    return linear_sum_assignment(costs + order_cost(len(out), 1e-6))[1]


def _distinct(states: list[_State]) -> list[_State]:
    """Return states without those that are most likely copies of others.

    Nets and blocks have symmetries, so the same framework is found many times. The
    misfit and the volume tell nearly all different ones apart.
    """
    groups: defaultdict[int, list[tuple[float, float]]] = defaultdict(list)
    kept = []
    for state in states:
        misfit = state.misfit + state.strangeness
        # The bucket only narrows the search. Compare the actual misfits
        # on both sides of a boundary.
        bucket = int(misfit / _SAME_MISFIT)
        volume = abs(np.linalg.det(state.cell))
        if any(
            abs(misfit - cost) <= _SAME_MISFIT
            and abs(volume / other - 1.0) < _SAME_VOLUME
            for k in (bucket - 1, bucket, bucket + 1)
            for cost, other in groups[k]
        ):
            continue
        groups[bucket].append((misfit, volume))
        kept.append(state)
    return kept
