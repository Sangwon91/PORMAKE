"""Try to which sides bent and stepped linkers lean.

The bend of a linker lies on one side of the line between its neighbors, and
the search for the least strain would not find its way to another side. So it
tries several combinations of sides allowed by each group of operations.
"""

import itertools
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.sparse
from numpy.typing import NDArray

from .block_images import Action, best_rotations
from .candidates import TURN_LIMITS, Candidate, Given, make_candidate, tolerated
from .joint_symmetry import (
    NEARLY_EXACT,
    kept_directions,
    symmetric_motions,
    symmetrized,
)
from .moving_vectors import Arrangement
from .relaxation import MAX_STEPS, Path
from .twist import REFERENCE, cross, unit

# Bounds of the search over groups: groups looked at, steps down from the
# full group, and blocks relaxed, counted once for each start. The first one
# also bounds how many arrangements are found below ridges.
MAX_GROUPS = 40
MAX_DEPTH = 3
MAX_RELAXED_BLOCKS = 3000

# Linkers that no operation connects can lean to their sides independently. If
# there are no more combinations than this in a group, all of them are tried.
MAX_COMBINATIONS = 16

# The two ways to begin with a start are compared after this many steps, and
# only the better one goes on.
FIRST_STEPS = 10

# Atoms are not in each other's way if they add no more than this fraction of a
# strain that is noticeable, and if the last two steps lowered the strain by less
# than the second fraction. Then there is only one way to begin.
NO_HINDRANCE = 0.1
STEADY = 1e-3

# Two ways are the same if their strains differ by less than this fraction.
SAME_WAY = 1e-4

# Two starts are the same if no bend differs by more than this (radians).
SAME_BEND = 1e-2

# Directions of a bend, as angles about the line between the neighbors that
# are counted from the other arms of these neighbors.
BEND_ANGLES = (0, 180, 90, 270)


def settle_bends(given: Given, same: float) -> list[Candidate]:
    """Lay bent and stepped linkers anew in every way that is worth trying.

    The groups are visited downwards from that of all operations that the
    shapes of the blocks allow. An arrangement without noticeable strain ends
    the search after the groups of the same size, as no smaller one can do
    better. Otherwise it goes on below the best group of a step, as long as
    that is noticeably better than those above it, and below all groups that
    the blocks cannot have.

    Parameters
    ----------
    given : Given
        The arrangement to start from.
    same : float
        Strain that is not noticeable.

    Returns
    -------
    list of Candidate
    """
    bends = _Bends(given)
    symmetry = given.symmetry
    candidates: list[Candidate] = []
    best = np.inf
    budget = MAX_RELAXED_BLOCKS
    fitting = 0  # Size of the groups that leave no noticeable strain.
    seen: set[bytes] = set()
    level = [symmetry.common(given.comparison)]
    n_groups = 1
    for _ in range(MAX_DEPTH + 1):
        impossible, possible = [], []
        for group in level:
            if len(group.members) < fitting:
                return candidates
            attempt = bends.settle(group.members, same)
            budget -= attempt.n_relaxed * given.model.n
            if attempt.strain is None:
                impossible.append(group)
                continue
            possible.append((attempt.strain, group))
            candidates += attempt.candidates
            if attempt.strain <= same:
                fitting = len(group.members)
            if budget < 0:
                return candidates
        if fitting:
            return candidates
        parents = impossible
        if possible:
            strain, group = min(possible, key=lambda pair: pair[0])
            if strain < best - same:
                best = strain
                parents = [*impossible, group]
        level = []
        for parent in parents:
            level += symmetry.subgroups(parent, seen)
        level.sort(key=lambda group: -len(group.members))
        level = level[: MAX_GROUPS - n_groups]
        n_groups += len(level)
    return candidates


class _Attempt(NamedTuple):
    """What came out of the starts that a group allows.

    Attributes
    ----------
    strain : float or None
        The least strain, or None if the blocks cannot have the symmetry.
    candidates : list of Candidate
        Those arrangements that a larger group did not lead to already.
    n_relaxed : int
        How many arrangements were relaxed.
    """

    strain: float | None
    candidates: list[Candidate]
    n_relaxed: int


@dataclass(slots=True)
class _Way:
    """What comes out of a start if atoms have no size in the first steps.

    Attributes
    ----------
    least : float
        The strain when they get their size back, without that of the atoms.
    path : Path
        The first steps with it.
    is_hindered : bool
        Whether atoms add strain where these steps lead, or whether it is still
        falling there or was so before, without the atoms.
    end : Path or None
        Those after them, if they were taken already.
    """

    least: float
    path: Path
    is_hindered: bool
    end: Path | None = None


class _Bends:
    """Starts of the search for the sides that linkers lean to.

    The bend of a bent linker lies on one side of the line between its
    neighbors. A stepped linker leaves this line to one side at its start and
    to the opposite one at its end. The start is where its axis begins.

    Parameters
    ----------
    given : Given
        The arrangement to start from.
    """

    def __init__(self, given: Given) -> None:
        """Find the line and the sides of every bent or stepped linker."""
        self.given = given
        self.model = model = given.model
        self.action = given.action
        self.linkers = np.flatnonzero(model.bent | model.stepped)
        self.number = {int(k): i for i, k in enumerate(self.linkers)}
        self.own_axes = self._find_own_axes()
        self.tried: list[tuple[NDArray[np.float64], float]] = []
        self.best: float = np.inf
        cell = self.action.cell
        self.reference = unit(REFERENCE @ cell)
        self.axes, self.leans = self._sides(self._joint_vectors())
        self.senses = self._find_senses()

    def _joint_vectors(self) -> NDArray[np.float64]:
        """Return the vectors of the joints, to tell to which side linkers lean.

        They are those of the net, with every block at the mean of its
        neighbors, because these have its symmetry. In some nets, joined blocks
        are at the same place then, and only the identity is searched. So the
        vectors between them may be those of the given arrangement.

        Returns
        -------
        numpy.ndarray of shape (m, 3)
        """
        net, model = self.given.symmetry.net, self.model
        vectors = net.vectors()
        lost = np.linalg.norm(vectors @ net.cell, axis=1) <= net.tolerance
        vectors = vectors @ self.action.cell
        if lost.any():
            placed = model.placed
            vectors[lost] = (
                placed.centers[model.second[lost, 0]]
                + model.images[lost] @ placed.cell
                - placed.centers[model.first[lost, 0]]
            )
        return vectors

    def _sides(
        self, vectors: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], dict[int, NDArray[np.float64]]]:
        """Return the line of every linker and to which side it may lean.

        Parameters
        ----------
        vectors : numpy.ndarray of shape (m, 3)
            Vectors of the joints between the blocks.

        Returns
        -------
        axes : numpy.ndarray of shape (n, 3)
            Direction of the line between the neighbors, zero for nodes.
        leans : dict of int to numpy.ndarray
            Direction across it towards the other joints of the neighbors,
            for a stepped linker those of the neighbor at its start. It is
            zero if they cancel each other.
        """
        model = self.model
        arms = unit(vectors)
        total = np.zeros((model.n, 3))
        np.add.at(total, model.first[:, 0], arms)
        np.add.at(total, model.second[:, 0], -arms)
        outward: dict[
            int, dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]]
        ] = {int(k): {} for k in self.linkers}
        for sides, others, sign in (
            (model.first, model.second, 1),
            (model.second, model.first, -1),
        ):
            for (body, point), (other, _), arm in zip(
                sides.tolist(), others.tolist(), sign * arms, strict=True
            ):
                if body in outward:
                    outward[body][point] = arm, total[other] + arm
        axes, leans = np.zeros((model.n, 3)), {}
        for body, ends in outward.items():
            (start, near), (stop, far) = ends[0], ends[1]
            axis = unit(stop - start)
            sense = 1 if axis @ self.reference > 0 else -1
            axes[body] = sense * axis
            lean = sense * (near - far) if model.stepped[body] else near + far
            leans[body] = lean - (lean @ axis) * axis
        return axes, leans

    def _find_senses(self) -> NDArray[np.int64]:
        """Return the sign that each operation gives to the side of a block.

        It is -1 for a stepped linker whose image has its start where the
        linker has its end.

        Returns
        -------
        numpy.ndarray of shape (g, n)
        """
        turned = np.einsum("bi,gij->gbj", self.axes, self.action.turns)
        along = np.einsum("gbj,gbj->gb", turned, self.axes[self.action.bodies])
        return np.where(self.model.stepped & (along < 0), -1, 1)

    def _choices(
        self, members: NDArray[np.int64], action: Action, body: int
    ) -> list[NDArray[np.float64]]:
        """Return the sides that a linker may lean to, best guess first.

        Only a direction that all operations keep that leave the linker in
        place is possible.
        """
        axis, lean = self.axes[body], self.leans[body]
        across = np.eye(3) - np.outer(axis, axis)
        fixed = action.bodies[:, body] == body
        senses = self.senses[members[fixed], body, None, None]
        kept = kept_directions(across @ (senses * action.turns[fixed]) @ across)
        if not len(kept):
            return []
        clear = np.linalg.norm(lean) > 1e-3
        toward = lean if clear else across @ self.reference
        if len(kept) == 1:
            side = kept[0] @ toward
            if abs(side) < 1e-3:
                side = kept[0] @ self.reference
            return [
                kept[0] * sign * (1 if side > 0 else -1) for sign in (1, -1)
            ]
        toward = unit(toward)
        beside = cross(axis, toward)
        return [
            np.cos(angle) * toward + np.sin(angle) * beside
            for angle in np.radians(BEND_ANGLES)
        ]

    def settle(self, members: NDArray[np.int64], same: float) -> _Attempt:
        """Relax the starts that a group allows.

        Parameters
        ----------
        members : numpy.ndarray of int
            Its elements in the full group.
        same : float
            Strain that is not noticeable.

        Returns
        -------
        _Attempt
        """
        given = self.given
        action = self.action.subset(members)
        first, element = action.orbits()
        bodies = [int(k) for k in self.linkers if first[k] == k]
        choices = [self._choices(members, action, body) for body in bodies]
        if not all(choices):
            return _Attempt(None, [], 0)

        placed = symmetrized(
            given.symmetry,
            action,
            given.comparison.subset(members),
            self.model.placed,
        )
        motions = symmetric_motions(action, given.symmetry.layers)
        found: list[Candidate] = []
        ways: list[_Way] = []
        least, n_relaxed = np.inf, 0
        free = self.model.n if len(members) == 1 else 0
        for sides in _combinations(choices, free):
            start = self._laid(
                action, element, placed, dict(zip(bodies, sides, strict=True))
            )
            if least == np.inf and not self._obeys(action, start):
                return _Attempt(None, [], 0)
            bends = self._bends_of(start)
            strain = self._known(bends)
            if strain is None:
                n_relaxed += 1
                with given.symmetric_shapes(action, start):
                    path, is_new = self._try(motions, start, same, ways)
                strain = path.strains[-1]
                self.tried.append((bends, strain))
                self.best = min(self.best, strain)
                if is_new:
                    relaxed = path.arrangement, strain
                    found.append(
                        make_candidate(given, members, action, relaxed)
                    )
            least = min(least, strain)
        return _Attempt(least, found, n_relaxed)

    def _bends_of(self, arrangement: Arrangement) -> NDArray[np.float64]:
        """Return to which side each linker leans, zero for nodes."""
        rotations = arrangement.rotations[self.linkers]
        sides = self._turned_axes(arrangement)[:, 1]
        bends = np.zeros((self.model.n, 3))
        bends[self.linkers] = np.einsum("mi,mij->mj", sides, rotations)
        return bends

    def _known(self, bends: NDArray[np.float64]) -> float | None:
        """Return the strain that an equivalent start has led to, or None.

        A start that a larger group has led to keeps the symmetry of that
        group while it relaxes, so nothing new can come out of it. The same
        holds for the image of a start under any operation of the joints.
        """
        if not self.tried:
            return None
        # Operation g maps block b onto bodies[g, b]. Few linkers tell most of
        # the operations apart.
        bodies, turns = self.action.bodies, self.action.turns
        some = self.linkers[:: max(1, len(self.linkers) // 4)]
        known = np.array([bends for bends, _ in self.tried])
        images = self.senses[:, some, None] * (bends[some] @ turns)
        far = np.abs(known[:, bodies[:, some]] - images).max(axis=(2, 3))
        k, g = np.nonzero(far < SAME_BEND)
        images = self.senses[g][:, self.linkers, None] * (
            bends[self.linkers] @ turns[g]
        )
        found = known[k[:, None], bodies[g][:, self.linkers]]
        far = np.abs(found - images).max(axis=(1, 2))
        same = np.flatnonzero(far < SAME_BEND)
        return self.tried[int(k[same[0]])][1] if len(same) else None

    def _try(
        self,
        motions: scipy.sparse.csr_matrix,
        start: Arrangement,
        same: float,
        ways: list[_Way],
    ) -> tuple[Path, bool]:
        """Relax a start.

        In many drafts the linkers are in each other's way, and a relaxation
        that never lets them pass gets stuck. So the first steps are taken as
        if atoms had no size, and the next ones with it. Where the atoms still
        add strain after that, the first steps are also taken with it, and the
        better way is followed. A start is given up if it cannot become as good
        as another one even without atoms.

        Parameters
        ----------
        motions : scipy.sparse.csr_matrix
            Motions that keep the symmetry.
        start : Arrangement
            Where the linkers lean to the sides that are tried.
        same : float
            Strain that is not noticeable.
        ways : list of _Way
            Those that other starts with this symmetry took. Many starts are
            the same one as soon as the linkers have passed each other.

        Returns
        -------
        path : Path
        is_new : bool
            Whether no other start has led there.
        """
        model = self.model
        goal = tolerated(self.best, same)
        model.clearance = 0.0
        free = model.descend(start, motions, FIRST_STEPS, goal)
        model.clearance = 1.0
        least = free.strains[-1]
        after = model.strain(free.arrangement)
        if least > goal and not _is_falling(free, same):
            # Atoms can only add to that.
            return free._replace(strains=[after], is_done=True), True
        for way in ways:
            if (
                abs(way.least - least) < SAME_WAY * max(least, same)
                and abs(way.path.strains[0] - after) < SAME_WAY * after
            ):
                break
        else:
            path = model.descend(free.arrangement, motions, FIRST_STEPS, goal)
            added = model.overlap(path.arrangement)
            is_hindered = (
                added > NO_HINDRANCE * same
                or _is_falling(free, same)
                or _is_falling(path, same)
            )
            way = _Way(least, path, is_hindered)
            ways.append(way)
        if way.is_hindered:
            straight = model.descend(start, motions, FIRST_STEPS, goal)
            if straight.strains[-1] < way.path.strains[-1]:
                return self._followed(straight, motions, goal), True
        if way.end is not None:
            return way.end, False
        way.end = self._followed(way.path, motions, goal)
        return way.end, True

    def _followed(
        self, path: Path, motions: scipy.sparse.csr_matrix, goal: float
    ) -> Path:
        """Go on with the first steps unless they led to a minimum."""
        if path.is_done:
            return path
        return self.model.descend(path.arrangement, motions, MAX_STEPS, goal)

    def _obeys(self, action: Action, arrangement: Arrangement) -> bool:
        """Return whether all blocks have the symmetry of a group."""
        comparison = self.given.shapes.compare(
            action, arrangement, NEARLY_EXACT
        )
        return bool(comparison.turns.max() < TURN_LIMITS[-1])

    def _laid(
        self,
        action: Action,
        element: NDArray[np.int64],
        arrangement: Arrangement,
        sides: dict[int, NDArray[np.float64]],
    ) -> Arrangement:
        """Turn linkers so that they lean to the given sides.

        Parameters
        ----------
        action : Action
            Operations of the group.
        element : numpy.ndarray of int, shape (n,)
            What leads to each block from the first of its equivalents.
        arrangement : Arrangement
            A symmetric arrangement.
        sides : dict of int to numpy.ndarray
            Direction for the first linker of each set of equivalents.
        """
        model = self.model
        centers = arrangement.centers.copy()
        rotations = arrangement.rotations.copy()
        first = action.bodies.min(axis=0)
        own_axes = self._turned_axes(arrangement)
        for body, side in sides.items():
            local = own_axes[self.number[body]]
            rotation = local.T @ _axes_of(self.axes[body], side)
            # The center of the connection points stays on the line. That of
            # a hinge is its atom.
            shift = -model.points[body].mean(axis=0) @ rotation
            images = np.flatnonzero(first == body)
            chosen = element[images]
            rotations[images] = self._images(
                action, chosen, body, images, rotation
            )
            centers[images] += shift @ action.turns[chosen]
        return Arrangement(centers, rotations, arrangement.cell)

    def _find_own_axes(self) -> NDArray[np.float64]:
        """Return the line of each linker and its side in the axes of the block.

        Returns
        -------
        numpy.ndarray of shape (k, 3, 3)
            The direction from the first connection point to the second one,
            the side, and the normal of both.
        """
        axes = []
        for body in self.linkers:
            points = self.model.points[body]
            directions = self.model.directions[body]
            if self.model.stepped[body]:
                side = directions[0] - directions[1]
            else:
                # The atoms are on the side that the connections point away
                # from.
                side = -directions.sum(axis=0)
            axes.append(_axes_of(unit(points[1] - points[0]), side))
        return np.reshape(axes, (-1, 3, 3))

    def _turned_axes(self, arrangement: Arrangement) -> NDArray[np.float64]:
        """Return the same with the direction from start to end.

        How a linker is turned tells the end that is at its start. The side of
        a stepped one belongs to the direction, so both change together.
        """
        rotations = arrangement.rotations[self.linkers]
        along = np.einsum(
            "mi,mij,mj->m",
            self.own_axes[:, 0],
            rotations,
            self.axes[self.linkers],
        )
        sense = np.where(along > 0, 1, -1)
        stepped = self.model.stepped[self.linkers]
        signs = np.column_stack(
            [sense, np.where(stepped, sense, 1), np.where(stepped, 1, sense)]
        )
        turned: NDArray[np.float64] = signs[:, :, None] * self.own_axes
        return turned

    def _images(
        self,
        action: Action,
        chosen: NDArray[np.int64],
        body: int,
        images: NDArray[np.int64],
        rotation: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Turn each image with the first block, preserving its hand.

        Parameters
        ----------
        action : Action
            Operations of the group.
        chosen : numpy.ndarray of int, shape (k,)
            Those that lead to the images.
        body : int
            The other block.
        images : numpy.ndarray of int, shape (k,)
            The images. The block itself may be one of them.
        rotation : numpy.ndarray of shape (3, 3)
            How the block is turned.
        """
        shapes = self.given.shapes
        source = np.flatnonzero(shapes.owners == body)
        targets = action.points[chosen][:, source]
        products = np.zeros((len(chosen), 3, 3))
        for v in (shapes.points, shapes.directions):
            products += np.einsum("kpi,pj->kij", v[targets], v[source])
        turns = action.turns[chosen]
        turned = best_rotations(products @ (rotation @ turns))
        if self.model.stepped[body] and len(images) > 1:
            # Nearly parallel bonds can give the wrong twist when a copy
            # exchanges the ends. If that would fail the symmetry check,
            # use the fit of the whole block. In each image's frame the
            # extra rotation is Q.T @ rotation @ Q, even for a reflection.
            comparison = self.given.comparison
            members = action.members[chosen]
            rows = comparison.rows[members]
            aligned = comparison.corrections[rows, images]
            whole = aligned @ np.swapaxes(turns, 1, 2) @ rotation @ turns
            # The trace of the relative rotation is 1 + 2 cos(angle).
            trace = np.einsum("kij,kij->k", turned, whole)
            limit = 1 + 2 * math.cos(math.radians(TURN_LIMITS[-1]))
            missed = (trace <= limit) & np.isfinite(comparison.turns[members])
            turned[missed] = whole[missed]
        turned[images == body] = rotation
        return turned


def _is_falling(path: Path, same: float) -> bool:
    """Return whether the strain still changes when a path ends."""
    strains = path.strains
    if path.is_done or len(strains) < 3:
        return False
    return strains[-3] - strains[-1] > STEADY * max(strains[-1], same)


def _combinations(
    choices: list[list[NDArray[np.float64]]], free: int
) -> list[tuple[NDArray[np.float64], ...]]:
    """Return which sides are tried together, one for each linker.

    Parameters
    ----------
    choices : list of list of numpy.ndarray
        The sides of each linker, best guess first.
    free : int
        Number of blocks in an unrestricted relaxation, zero for a symmetry.

    Returns
    -------
    list of tuple of numpy.ndarray
        All combinations if they are few. Otherwise all linkers go on to
        their next side at the same time.
    """
    if math.prod(map(len, choices)) <= MAX_COMBINATIONS:
        return [*itertools.product(*choices)]
    count = max(map(len, choices))
    if free:
        # With no symmetry every block moves independently. Charge each
        # start to the budget, keeping at least the two opposite bends.
        count = min(count, max(2, MAX_RELAXED_BLOCKS // free))
    return [
        tuple(directions[k % len(directions)] for directions in choices)
        for k in range(count)
    ]


def _axes_of(
    along: NDArray[np.float64], towards: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return a right-handed set of axes from a direction and a side."""
    across = unit(towards - (towards @ along) * along)
    return np.array([along, across, cross(along, across)])
