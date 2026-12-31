"""Pair up the connection points of two blocks through linkers.

An edge of the net joins two rods or sheets with several linkers per period, and it is
not known which connection points belong together. So a linker is laid between all pairs
of places where it fits, which fixes how the second block is shifted. Other linkers that
ask for nearly the same shift complete the set.

Every pair of orientations of the two blocks is such a question, and a search asks
thousands of them. They are answered together, see :mod:`~pormake.rods_sheets.overlays`.
"""

import itertools
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..blocks.periodic_block import nearest
from .joint_lengths import count_changes
from .overlays import SAME_MISFIT, TWIST_WEIGHT, Ends, lay_apart, misfits
from .periodic_joints import Joint, Link, Linker, rank, ranked, stacked
from .sites import Sites

# A linker with several points at one end only fits connection points whose
# mutual distances differ by less than this (angstrom).
PORT_TOLERANCE = 0.3

# Linkers that are laid at a time. Each takes about 3 kB for the moment.
LINKERS_AT_ONCE = 10_000


class Side(NamedTuple):
    """One of the two blocks at an edge, in one orientation.

    Attributes
    ----------
    sites : Sites
        Its connection points.
    ports : list of int
        Those that belong to this edge.
    """

    sites: Sites
    ports: list[int]


def find_joints(
    firsts: Sequence[Side],
    seconds: Sequence[Side],
    pairs: Sequence[tuple[int, int]],
    linker: Linker,
    lattice: NDArray[np.float64],
    crosswise: bool = False,
    check: Callable[[], None] | None = None,
) -> list[list[Joint]]:
    """Find the ways to join two blocks along one edge of the net.

    Every connection point listed is used exactly once per period.

    Parameters
    ----------
    firsts, seconds : sequence of Side
        The orientations of each of the two blocks. Blocks of different
        orientations have the same connection points in the same order.
    pairs : sequence of tuple of int
        Which orientations of the two are to be joined.
    linker : Linker
        The linker between them.
    lattice : numpy.ndarray of shape (d, 3)
        Common lattice vectors of the blocks.
    crosswise : bool, optional
        See :func:`~pormake.rods_sheets.overlays.lay_apart`.
    check : callable, optional
        Called again and again during the search, which it can end by an error.

    Returns
    -------
    list of list of Joint
        For every pair, different pairings of the connection points, best first. Empty
        if there is none.
    """
    q = linker.size
    joints: list[list[Joint]] = [[] for _ in pairs]
    fitting = [
        number
        for number, (one, two) in enumerate(pairs)
        # Every linker takes as many connection points of one block as of the other.
        if len(firsts[one].ports) == len(seconds[two].ports)
        and len(firsts[one].ports) % q == 0
    ]
    if not fitting:
        return joints
    search = _Search(firsts, seconds, linker, lattice, crosswise, check)
    for batch in search.batches([(k, *pairs[k]) for k in fitting]):
        if check is not None:
            check()
        for number, trials in search.lay(batch):
            one, two = pairs[number]
            joints[number] = _complete(
                trials,
                firsts[one].ports,
                seconds[two].ports,
                search.splits,
                lattice,
            )
    return joints


class _Ways(NamedTuple):
    """Where one end of a linker may lie on a block.

    Attributes
    ----------
    ports : numpy.ndarray of int, shape (n, q)
        One connection point of the block for each of the ``q`` points of the linker.
    shifts : numpy.ndarray of int, shape (n, q, d)
        Periods they belong to, zero for the first.
    """

    ports: NDArray[np.int64]
    shifts: NDArray[np.int64]


class _Ports:
    """Connection points of a block where one end of a linker may be placed.

    Parameters
    ----------
    side : Side
        The block.
    lattice : numpy.ndarray of shape (d, 3)
        Its lattice vectors.
    """

    def __init__(self, side: Side, lattice: NDArray[np.float64]) -> None:
        nearby = np.array(
            list(itertools.product((0, -1, 1), repeat=len(lattice)))
        )
        self.n_home = len(side.ports)
        # Every port in its own period, and in those next to it.
        self.ports = np.tile(side.ports, len(nearby))
        self.shifts = np.repeat(nearby, self.n_home, axis=0)
        points = side.sites.points[self.ports] + self.shifts @ lattice
        self.distances = np.linalg.norm(points[:, np.newaxis] - points, axis=-1)
        # Even distances that round alike can straddle PORT_TOLERANCE.
        self.key = self.distances.tobytes()

    def ways(self, linker: Linker, end: tuple[int, ...]) -> _Ways:
        """Return the places for one end of a linker.

        Parameters
        ----------
        linker : Linker
            The linker. It remembers the answer.
        end : tuple of int
            The connection points at this end.
        """
        known, key = linker.known_ways, (end, self.key)
        if key not in known:
            known[key] = self._find_ways(linker.sites.points[list(end)])
        places = np.array(known[key], dtype=int).reshape(-1, len(end))
        return _Ways(self.ports[places], self.shifts[places])

    def _find_ways(self, points: NDArray[np.float64]) -> list[list[int]]:
        """Return the numbers of the places that match some points."""
        lengths = np.linalg.norm(points[:, np.newaxis] - points, axis=-1)
        ways = [[place] for place in range(self.n_home)]
        for k in range(1, len(points)):
            ways = self.extend(ways, lengths[k, :k])
        n = self.n_home
        ways.sort(key=lambda way: ([c % n for c in way], [c // n for c in way]))
        return ways

    def extend(
        self, ways: list[list[int]], lengths: NDArray[np.float64]
    ) -> list[list[int]]:
        """Add one place at the given distances from the earlier places."""
        return [
            [*way, place] for way in ways for place in self._next(way, lengths)
        ]

    def _next(self, way: list[int], lengths: NDArray[np.float64]) -> list[int]:
        """Return the places at some distances from those that were chosen."""
        misfit = np.abs(self.distances[way] - lengths[:, np.newaxis])
        # Points that both fit to the first one may be off by twice as much.
        misfit[1:] /= 2
        used = {place % self.n_home for place in way}
        return [
            place
            for place in np.flatnonzero(
                misfit.max(axis=0) < PORT_TOLERANCE
            ).tolist()
            if place % self.n_home not in used
        ]


type _Split = tuple[tuple[int, ...], tuple[int, ...]]
type _Places = list[tuple[_Ports, list[list[int]]]]


def _splits(
    linker: Linker,
    sides: list[list[_Ports]],
    check: Callable[[], None] | None,
) -> list[_Split]:
    """Divide the linker points in order, keeping only ends that can fit.

    Adding a point keeps all distances already tested. When an end has
    no places left on any orientation, no completion can use it. Visit
    the first end first to preserve the order of the combinations.
    """
    if linker.size == 1:
        return linker.splits
    points = linker.sites.points
    distances = np.linalg.norm(points[:, np.newaxis] - points, axis=-1)

    def add(end: tuple[int, ...], k: int, places: _Places) -> _Places:
        """Keep the placements that also fit point k at this end."""
        if len(end) == linker.size:
            return []
        if not end:
            return places
        lengths = distances[k, list(end)]
        return [
            (ports, more)
            for ports, ways in places
            if (more := ports.extend(ways, lengths))
        ]

    def starts(group: list[_Ports]) -> _Places:
        """One search serves all orientations with the same distances."""
        distinct: dict[bytes, _Ports] = {}
        for ports in group:
            distinct.setdefault(ports.key, ports)
        return [
            (ports, [[k] for k in range(ports.n_home)])
            for ports in distinct.values()
        ]

    firsts, seconds = map(starts, sides)
    stack: list[tuple[_Split, _Places, _Places]] = [(((), ()), firsts, seconds)]
    splits = []
    while stack:
        if check is not None:
            check()
        (first, second), one, two = stack.pop()
        k = len(first) + len(second)
        if k == len(points):
            splits.append((first, second))
            continue
        if right := add(second, k, two):
            stack.append(((first, (*second, k)), one, right))
        if left := add(first, k, one):
            stack.append((((*first, k), second), left, two))
    return splits


class _Trials(NamedTuple):
    """Single linkers between two blocks that are free to move apart.

    Attributes
    ----------
    numbers : numpy.ndarray of int, shape (t,)
        The question each of them belongs to.
    splits : numpy.ndarray of int, shape (t,)
        Index of the division into ends in this search.
    ports : numpy.ndarray of int, shape (t, 2 * q)
        Connection points of the two blocks, those of the first one first.
    shifts : numpy.ndarray of int, shape (t, 2 * q, d)
        Period of the block each of these belongs to.
    matrices : numpy.ndarray of shape (t, 3, 3)
        Rotations of the linkers.
    displacements : numpy.ndarray of shape (t, 3)
        How far the second block has to move.
    costs : numpy.ndarray of shape (t,)
        Remaining misfits (square angstrom).
    """

    numbers: NDArray[np.int64]
    splits: NDArray[np.int64]
    ports: NDArray[np.int64]
    shifts: NDArray[np.int64]
    matrices: NDArray[np.float64]
    displacements: NDArray[np.float64]
    costs: NDArray[np.float64]
    changes: NDArray[np.int64]


class _Search:
    """Lays single linkers between two blocks in all ways that fit.

    The parameters are those of :func:`find_joints`.
    """

    def __init__(
        self,
        firsts: Sequence[Side],
        seconds: Sequence[Side],
        linker: Linker,
        lattice: NDArray[np.float64],
        crosswise: bool,
        check: Callable[[], None] | None,
    ) -> None:
        """Find the places for both ends of the linker on every block."""
        self.linker, self.lattice, self.crosswise = linker, lattice, crosswise
        self.ends = tuple(
            stacked([side.sites for side in sides])
            for sides in (firsts, seconds)
        )
        arms = [*firsts[0].sites.arms, *seconds[0].sites.arms]
        self.arms = list(dict.fromkeys(arms))
        kinds = [self.arms.index(arm) for arm in arms]
        n = len(firsts[0].sites.arms)
        self.kinds = np.array(kinds[:n]), np.array(kinds[n:])
        groups = [
            [_Ports(side, lattice) for side in sides]
            for sides in (firsts, seconds)
        ]
        self.splits = _splits(linker, groups, check)
        self.ways = [
            [
                [ports.ways(linker, split[end]) for split in self.splits]
                for ports in group
            ]
            for end, group in enumerate(groups)
        ]

    def batches(
        self, questions: Sequence[tuple[int, int, int]]
    ) -> Iterator[list[tuple[int, int, int]]]:
        """Divide questions such that the answers fit into the memory.

        A question is a number of the caller and the orientations of the two blocks.
        """
        batch: list[tuple[int, int, int]] = []
        size = 0
        for question in questions:
            _, one, two = question
            n_ways = sum(
                len(start.ports) * len(stop.ports)
                for start, stop in zip(
                    self.ways[0][one], self.ways[1][two], strict=True
                )
            )
            if batch and size + n_ways > LINKERS_AT_ONCE:
                yield batch
                batch, size = [], 0
            batch.append(question)
            size += n_ways
        if batch:
            yield batch

    def lay(
        self, questions: Sequence[tuple[int, int, int]]
    ) -> Iterator[tuple[int, _Trials]]:
        """Yield all linkers for each question that has any."""
        laid = [
            trials
            for split in range(len(self.splits))
            if (trials := self._lay(questions, split)) is not None
        ]
        if not laid:
            return
        together = _Trials(*map(np.concatenate, zip(*laid, strict=True)))
        # The greedy pairing keeps input order for tied geometry. Put
        # the linker directions that keep more partners first on such ties.
        elements, neighbors = together.changes.T
        order = np.lexsort((neighbors, elements, together.numbers))
        numbers, starts = np.unique(together.numbers[order], return_index=True)
        for number, own in zip(
            numbers.tolist(), np.split(order, starts[1:]), strict=True
        ):
            yield number, _Trials._make(array[own] for array in together)

    def _lay(
        self, questions: Sequence[tuple[int, int, int]], split: int
    ) -> _Trials | None:
        """Lay the linkers whose ends are divided in one way."""
        q = self.linker.size
        parts = []
        for number, one, two in questions:
            start, stop = self.ways[0][one][split], self.ways[1][two][split]
            n, m = len(start.ports), len(stop.ports)
            if not n * m:
                continue
            of_start = np.repeat(np.arange(n), m)
            of_stop = np.tile(np.arange(m), n)
            parts.append(
                (
                    np.repeat([[number, one, two]], n * m, axis=0),
                    np.hstack([start.ports[of_start], stop.ports[of_stop]]),
                    np.hstack([start.shifts[of_start], stop.shifts[of_stop]]),
                )
            )
        if not parts:
            return None
        asked, ports, shifts = (
            np.concatenate(arrays) for arrays in zip(*parts, strict=True)
        )
        fixed = Ends(
            *(
                np.concatenate(
                    [
                        one[asked[:, 1, np.newaxis], ports[:, :q]],
                        two[asked[:, 2, np.newaxis], ports[:, q:]],
                    ],
                    axis=1,
                )
                for one, two in zip(*self.ends, strict=True)
            )
        )
        fixed = fixed._replace(points=fixed.points + shifts @ self.lattice)
        reached, strange, changes = self._reaching(split, ports)
        places, matrices = lay_apart(
            reached,
            fixed,
            self.lattice[0],
            self.linker.has_offset,
            self.crosswise,
        )
        reached, targets = (
            Ends(*(array[places] for array in ends))
            for ends in (reached, fixed)
        )
        gaps = reached.points @ matrices - targets.points
        moves = gaps[:, q:].mean(axis=1) - gaps[:, :q].mean(axis=1)
        # The indices made a copy.
        targets.points[:, q:] += moves[:, np.newaxis]
        laid = reached.moved(*self.linker.lay(reached, targets, matrices))
        costs = (
            misfits(laid, targets)
            + TWIST_WEIGHT * self.linker.mismatches(laid, targets)
            + strange[places]
        )
        return _Trials(
            asked[places, 0],
            np.full(len(places), split),
            ports[places],
            shifts[places],
            matrices,
            moves,
            costs,
            changes[places],
        )

    def _reaching(
        self, split: int, ports: NDArray[np.int64]
    ) -> tuple[Ends, NDArray[np.float64], NDArray[np.int64]]:
        """Return the points of the linker where the joints need them.

        Returns
        -------
        reached : Ends
        strange : numpy.ndarray of shape (n,)
            How little its ends were made for the connection points.
        changes : numpy.ndarray of shape (n, 2)
            Changes of element and surroundings, used only on ties.
        """
        q = self.linker.size
        order = sum(self.splits[split], ())
        own = self.linker.sites.ordered(order)
        kinds = np.hstack(
            [self.kinds[0][ports[:, :q]], self.kinds[1][ports[:, q:]]]
        )
        # Few connection points differ in what decides about their bonds.
        distinct, which = np.unique(kinds, axis=0, return_inverse=True)
        which = which.reshape(-1)
        arms = [[self.arms[k] for k in row] for row in distinct.tolist()]
        steps = np.array([self.linker.steps(order, there) for there in arms])
        strange = np.array(
            [self.linker.strangeness(order, there) for there in arms]
        )
        changes = np.array(
            [count_changes(self.linker.pairs(order, there)) for there in arms]
        )
        shape = len(ports), 2 * q, 3
        return (
            Ends(
                own.points + steps[which][..., np.newaxis] * own.directions,
                np.broadcast_to(own.directions, shape),
                np.broadcast_to(own.normals, shape),
            ),
            strange[which],
            changes[which],
        )


class _Set(NamedTuple):
    """Linkers that use every connection point once.

    Attributes
    ----------
    chosen : list of int
        The numbers of the trials.
    pairs : frozenset of tuple of int
        Which connection points of the two blocks each of them joins.
    shifts : numpy.ndarray of int, shape (n, d)
        How many periods further the second block is for each of them.
    displacement : numpy.ndarray of shape (3,)
    cost : float
        As in :class:`~pormake.rods_sheets.periodic_joints.Joint`.
    """

    chosen: list[int]
    pairs: frozenset[tuple[int, int]]
    shifts: NDArray[np.int64]
    displacement: NDArray[np.float64]
    cost: float
    changes: tuple[int, int]

    def is_like(self, other: "_Set") -> bool:
        """Return whether two differ at most by the ends of the linkers."""
        return (
            self.pairs == other.pairs
            and self.changes == other.changes
            and abs(self.cost - other.cost) < SAME_MISFIT
            and bool(
                np.abs(self.displacement - other.displacement).max() < 1e-3
            )
        )


def _complete(
    trials: _Trials,
    first_ports: list[int],
    second_ports: list[int],
    splits: list[_Split],
    lattice: NDArray[np.float64],
) -> list[Joint]:
    """Return the joints that single linkers make up, best first."""
    sets: list[_Set] = []
    for found in _sets(trials, first_ports, second_ports, lattice):
        if not any(found.is_like(other) for other in sets):
            sets.append(found)
    q = trials.ports.shape[1] // 2
    joints = []
    for found in ranked(
        sets,
        (lambda each: each.cost, SAME_MISFIT),
        (lambda each: each.changes[0], 0),
        (lambda each: each.changes[1], 0),
    ):
        links = []
        for k, shift in zip(found.chosen, found.shifts, strict=True):
            ports = trials.ports[k].tolist()
            periods = [*map(tuple, trials.shifts[k].tolist())]
            link = Link(
                order=sum(splits[trials.splits[k]], ()),
                first=tuple(ports[:q]),
                second=tuple(ports[q:]),
                first_shifts=tuple(periods[:q]),
                second_shifts=tuple(periods[q:]),
                matrix=trials.matrices[k],
            )
            # The displacement was found for the second block in its own
            # period. Seen from the common one, that is a different period.
            links.append(link.moved(shift))
        joints.append(
            Joint(tuple(links), found.displacement, found.cost, found.changes)
        )
    return joints


def _sets(
    trials: _Trials,
    first_ports: list[int],
    second_ports: list[int],
    lattice: NDArray[np.float64],
) -> Iterator[_Set]:
    """Extend every linker to a full set for the same displacement.

    Those that leave connection points over are left out. It is enough to start with
    the linkers at one connection point, since every set has one of them.
    """
    q = trials.ports.shape[1] // 2
    # A set of connection points is a number with one bit for each.
    ones, twos = (
        _bits(ports, taken)
        for ports, taken in (
            (first_ports, trials.ports[:, :q]),
            (second_ports, trials.ports[:, q:]),
        )
    )
    everything = (1 << len(first_ports)) - 1
    starts = np.flatnonzero((trials.ports[:, :q] == first_ports[0]).any(axis=1))
    offsets = trials.displacements - trials.displacements[starts][:, np.newaxis]
    shifts = nearest(offsets @ np.linalg.pinv(lattice))
    offsets = offsets - shifts @ lattice
    costs = trials.costs + np.sum(offsets**2, axis=2)
    for k, start in enumerate(starts):
        free, other_free, chosen = everything, everything, []
        for trial in rank(costs[k], SAME_MISFIT):
            one, two = ones[trial], twos[trial]
            if one & free == one and two & other_free == two:
                free ^= one
                other_free ^= two
                chosen.append(trial)
                if not free:
                    break
        if free:
            continue
        own = offsets[k, chosen]
        mean = own.mean(axis=0)
        elements, neighbors = trials.changes[chosen].sum(axis=0)
        yield _Set(
            chosen,
            frozenset((ones[trial], twos[trial]) for trial in chosen),
            shifts[k, chosen],
            trials.displacements[start] + mean,
            float(trials.costs[chosen].sum() + np.sum((own - mean) ** 2)),
            (int(elements), int(neighbors)),
        )


def _bits(ports: list[int], taken: NDArray[np.int64]) -> list[int]:
    """Return each row of connection points as a number with one bit for each."""
    bits = {port: 1 << k for k, port in enumerate(ports)}
    return [sum(bits[port] for port in row) for row in taken.tolist()]
