"""Tell whether two building units are the same, and how their atoms correspond.

Units are the same if their atoms are bonded in the same way. That is decided on
the graph alone, see :class:`Colors` and :func:`isomorphism`. Copies of one unit in
a crystal are then laid on top of each other, see :func:`superpose`, which gives the
correspondence of their atoms and measures how much they differ.
"""

import heapq
import itertools
from collections import Counter, defaultdict
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from .elements import HYDROGEN, is_metal

# Steps after which a search for an isomorphism gives up.
MAX_STEPS = 200_000
# Steps per atom after which it pays to tell more atoms apart first.
_PATIENCE = 8

# Distances between three atoms may differ by this (angstrom) in two copies.
_ANCHOR_TOLERANCE = 0.7
# Placements that are tried for one pair of units.
_MAX_PLACEMENTS = 600
# Stands for the distance of two atoms that cannot correspond.
_NO_PARTNER = 1e6
# Copies that differ by less (angstrom) are not compared any further.
_GOOD_ENOUGH = 0.03


@dataclass(eq=False)
class Shape:
    """Atoms of a unit with its bonds, in space.

    Attributes
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers, 0 for connection points.
    positions : numpy.ndarray of shape (n, 3)
        Cartesian coordinates.
    bonds : list of (int, int)
        Bonded atoms. A pair that is bonded through two images is listed twice.
    lattice : numpy.ndarray of shape (k, 3)
        Translations that map the unit onto itself.
    colors : tuple of int
        Classes of equivalent atoms, see :class:`Colors`.
    ties : list of (int, int)
        Atoms that belong together although no bonds connect them.
    types : list of str or None
        The type of each bond if they are known. Units with other types are not told
        apart, because a program may write a ring in several ways.
    images : numpy.ndarray of int, shape (m, k), or None
        For a rod or sheet cut from a crystal, the image of the second atom of
        each bond in periods of this unit.
    """

    numbers: NDArray[np.int64]
    positions: NDArray[np.float64]
    bonds: list[tuple[int, int]]
    lattice: NDArray[np.float64]
    colors: tuple[int, ...] = ()
    ties: list[tuple[int, int]] = field(default_factory=list)
    types: list[str] | None = None
    images: NDArray[np.int64] | None = None

    @cached_property
    def neighbors(self) -> list[list[int]]:
        """list of list of int: Atoms bonded or tied to each one.

        Bonds between metal atoms are missing.

        Catalogues can use different radii. When rebuilding a crystal, units.py
        also checks the actual bonds under the correspondence.
        """
        neighbors: list[list[int]] = [[] for _ in self.numbers]
        metal = [is_metal(n) for n in self.numbers.tolist()]
        pairs = [(i, j) for i, j in self.bonds if not (metal[i] and metal[j])]
        for i, j in pairs + self.ties:
            neighbors[i].append(j)
            neighbors[j].append(i)
        return neighbors

    @cached_property
    def extent(self) -> float:
        """float: Sum of the distances between all atoms except hydrogen.

        The same for all copies of a unit, whatever the order of their atoms,
        and for mirror images. In rods and sheets the nearest images count.
        """
        places = self.positions[self.numbers != HYDROGEN]
        gaps = to_nearest_image(places[:, np.newaxis] - places, self.lattice)
        return float(np.linalg.norm(gaps, axis=-1).sum())

    @property
    def signature(self) -> tuple[tuple[int, int], ...]:
        """tuple: Equal for equal units, and almost never for others."""
        # Not cached, because the same unit may be painted again.
        return tuple(sorted(Counter(self.colors).items()))


class Colors:
    """Names for the surroundings of atoms that are the same for all units.

    Atoms start with their element as color. Then the colors of the neighbors
    are added to that of each atom until no more atoms can be told apart. Equal
    surroundings get equal numbers for all units that one instance has seen.
    """

    def __init__(self) -> None:
        """Start without any names."""
        self._names: dict[Hashable, int] = {}

    def _name(self, key: Hashable) -> int:
        return self._names.setdefault(key, len(self._names))

    def paint(self, shape: Shape) -> Shape:
        """Set the colors of a unit and return it.

        Parameters
        ----------
        shape : Shape
            The unit.

        Returns
        -------
        Shape
            The same object.
        """
        shape.colors = self.refine(shape.numbers.tolist(), shape.neighbors)
        return shape

    def refine(
        self,
        kinds: Iterable[Hashable],
        neighbors: Sequence[Collection[int]],
    ) -> tuple[int, ...]:
        """Return the colors of atoms that differ in kind to begin with.

        Parameters
        ----------
        kinds : iterable of hashable
            What tells the atoms apart before their neighbors are looked at.
        neighbors : list of collection of int
            The atoms that are bonded to each one.
        """
        colors = [self._name(kind) for kind in kinds]
        n_colors = 0
        while len(set(colors)) > n_colors:
            n_colors = len(set(colors))
            colors = [
                self._name((color, tuple(sorted(colors[j] for j in near))))
                for color, near in zip(colors, neighbors, strict=True)
            ]
        return tuple(colors)


def isomorphism(
    a: Shape,
    b: Shape,
    max_steps: int = MAX_STEPS,
    agrees: Callable[[int, int, Mapping[int, int]], bool] | None = None,
) -> list[int] | None:
    """Return which atoms of two units correspond, if they are the same.

    Parameters
    ----------
    a, b : Shape
        Units painted by the same :class:`Colors`.
    max_steps : int, optional
        Steps after which the search ends without a result.
    agrees : callable, optional
        Another condition for a correspondence. It is called with an atom of each
        unit and with a dict of all atoms that already have a counterpart.

    Returns
    -------
    list of int or None
        For every atom of ``a`` its counterpart in ``b``, or ``None`` if there
        is no correspondence that keeps all bonds.
    """
    if a.signature != b.signature:
        return None
    try:
        return _Search(a, b, max_steps, agrees).run(a.colors, b.colors)
    except _GivenUpError:
        return None


class _GivenUpError(Exception):
    """A search has taken too many steps altogether."""


class _TooLongError(Exception):
    """There may be a faster way."""


class _Search:
    """Look for a correspondence of the atoms of two units.

    Attributes
    ----------
    near_a, near_b : list of Counter
        How often each atom of the units is bonded to each other one.
    steps_left : int
        Steps until the search ends without a result.
    agrees : callable or None
        See :func:`isomorphism`.
    """

    def __init__(
        self,
        a: Shape,
        b: Shape,
        max_steps: int,
        agrees: Callable[[int, int, Mapping[int, int]], bool] | None,
    ) -> None:
        self.near_a = [Counter(near) for near in a.neighbors]
        self.near_b = [Counter(near) for near in b.neighbors]
        self.steps_left = max_steps
        self.agrees = agrees

    def _spend(self, steps: int) -> None:
        self.steps_left -= steps
        if self.steps_left < 0:
            raise _GivenUpError

    def run(
        self, colors_a: Sequence[int], colors_b: Sequence[int]
    ) -> list[int] | None:
        """Return a correspondence of atoms with equal colors, or ``None``.

        Most units need one step per atom. In a large cage, however, a wrong choice
        may show only after a whole turn. If it takes long, one atom is therefore
        given each of its possible counterparts, which tells most others apart.
        """
        try:
            return self._walk(colors_a, colors_b, _PATIENCE * len(colors_a))
        except _TooLongError:
            pass
        sizes = Counter(colors_a)
        i = min(
            (i for i, color in enumerate(colors_a) if sizes[color] > 1),
            key=lambda i: (sizes[colors_a[i]], i),
        )
        for j, color in enumerate(colors_b):
            if color != colors_a[i]:
                continue
            names = Colors()
            finer = [
                names.refine(
                    ((c, k == fixed) for k, c in enumerate(colors)), near
                )
                for colors, fixed, near in (
                    (colors_a, i, self.near_a),
                    (colors_b, j, self.near_b),
                )
            ]
            self._spend(len(colors_a))
            if Counter(finer[0]) == Counter(finer[1]):
                found = self.run(*finer)
                if found is not None:
                    return found
        return None

    def _walk(
        self, colors_a: Sequence[int], colors_b: Sequence[int], patience: int
    ) -> list[int] | None:
        """Choose the counterparts one by one, and go back where none is left."""
        near_a, near_b, n = self.near_a, self.near_b, len(colors_a)
        by_color = defaultdict(list)
        for j, color in enumerate(colors_b):
            by_color[color].append(j)
        order = _order_along_bonds(near_a, [len(by_color[c]) for c in colors_a])
        forward: dict[int, int] = {}
        backward: dict[int, int] = {}

        def fits(i: int, j: int) -> bool:
            return (
                j not in backward
                and colors_a[i] == colors_b[j]
                and near_a[i][i] == near_b[j][j]
                and all(
                    near_b[j][forward[k]] == count
                    for k, count in near_a[i].items()
                    if k in forward
                )
                and all(
                    near_a[i][backward[k]] == count
                    for k, count in near_b[j].items()
                    if k in backward
                )
                and (self.agrees is None or self.agrees(i, j, forward))
            )

        def candidates(i: int) -> Iterator[int]:
            known = next((k for k in near_a[i] if k in forward), None)
            pool = (
                by_color[colors_a[i]]
                if known is None
                else near_b[forward[known]]
            )
            return iter(sorted(j for j in pool if fits(i, j)))

        stack = [candidates(order[0])] if order else []
        while stack:
            self._spend(1)
            patience -= 1
            if patience < 0:
                raise _TooLongError
            i = order[len(stack) - 1]
            if i in forward:
                del backward[forward.pop(i)]
            found = next(stack[-1], None)
            if found is None:
                stack.pop()
                continue
            forward[i], backward[found] = found, i
            if len(forward) == n:
                return [forward[k] for k in range(n)]
            stack.append(candidates(order[len(stack)]))
        return [] if n == 0 else None


def _order_along_bonds(
    near: Sequence[Collection[int]], choices: Sequence[int]
) -> list[int]:
    """Return all atoms, those first that the ones before them leave least choice.

    The next atom is always one that is bonded to the most atoms before it, so a wrong
    counterpart shows soon. Among these, it is a neighbor of the last atom if possible,
    which closes one ring after the other.

    Parameters
    ----------
    near : list of collection of int
        The atoms that are bonded to each one.
    choices : list of int
        How many counterparts each atom could have by itself. Every molecule begins
        with the atom that has the fewest.
    """
    order: list[int] = []
    n_before = [0] * len(near)
    placed: set[int] = set()
    waiting = [(0, 0, size, i) for i, size in enumerate(choices)]
    heapq.heapify(waiting)
    while waiting:
        n, _, _, i = heapq.heappop(waiting)
        # An atom is entered again whenever one of its neighbors is placed.
        if i in placed or -n < n_before[i]:
            continue
        placed.add(i)
        order.append(i)
        for j in near[i]:
            if j not in placed:
                n_before[j] += 1
                entry = (-n_before[j], -len(order), choices[j], j)
                heapq.heappush(waiting, entry)
    return order


@dataclass(frozen=True, eq=False)
class Placement:
    """How one unit lies on top of another one.

    Attributes
    ----------
    matrix : numpy.ndarray of shape (3, 3)
        Rotation, applied to row vectors from the right. Its determinant is
        negative if the unit is mirrored.
    shift : numpy.ndarray of shape (3,)
        Translation applied afterwards.
    order : numpy.ndarray of int
        For every atom of the first unit its counterpart in the second one.
    offsets : numpy.ndarray of shape (n, 3)
        Vector from each atom to its counterpart, before the rotation.
    """

    matrix: NDArray[np.float64]
    shift: NDArray[np.float64]
    order: NDArray[np.int64]
    offsets: NDArray[np.float64]

    @cached_property
    def distances(self) -> NDArray[np.float64]:
        """numpy.ndarray: How far each atom is from its counterpart."""
        return np.linalg.norm(self.offsets, axis=1)

    @property
    def rmsd(self) -> float:
        """float: Root mean square distance of corresponding atoms."""
        return float(np.sqrt(np.mean(self.distances**2)))

    @property
    def is_mirrored(self) -> bool:
        """bool: Whether the unit is mirrored."""
        return bool(np.linalg.det(self.matrix) < 0)


def superpose(
    a: Shape,
    b: Shape,
    *,
    tolerance: float = 1.0,
    accepts: Callable[[Placement], bool] | None = None,
) -> tuple[Placement | None, Placement | None]:
    """Lay a unit on another one with the same signature.

    Parameters
    ----------
    a : Shape
        The unit to move.
    b : Shape
        The unit that stays.
    tolerance : float, optional
        Largest distance (angstrom) of corresponding atoms.
    accepts : callable, optional
        Check a correspondence before it can displace another of the same hand.

    Returns
    -------
    tuple of (Placement or None, Placement or None)
        The best placement by a rotation, and the best one that mirrors the
        unit. Either is ``None`` if there is none within the tolerance.
    """
    if a.signature != b.signature:
        return None, None
    masks = np.array(a.colors)[:, np.newaxis] == np.array(b.colors)
    best: list[Placement | None] = [None, None]
    for matrix, shift in _placements(a, b):
        hand = int(np.linalg.det(matrix) < 0)
        known = best[hand]
        if known is not None and known.rmsd < _GOOD_ENOUGH:
            if all(p is not None and p.rmsd < _GOOD_ENOUGH for p in best):
                break
            continue
        placement = _refine(a, b, matrix, shift, masks, tolerance)
        if placement is None or (
            accepts is not None and not accepts(placement)
        ):
            continue
        if known is None or placement.rmsd < known.rmsd - 1e-6:
            best[hand] = placement
    return best[0], best[1]


def _refine(
    a: Shape,
    b: Shape,
    matrix: NDArray[np.float64],
    shift: NDArray[np.float64],
    masks: NDArray[np.bool_],
    tolerance: float,
) -> Placement | None:
    """Pair the atoms for a first placement and improve it."""
    order = np.empty(0, dtype=int)
    for attempt in range(4):
        vectors = to_nearest_image(
            b.positions - (a.positions @ matrix + shift)[:, np.newaxis],
            b.lattice,
        )
        distances = np.linalg.norm(vectors, axis=-1)
        distances[~masks] = np.inf
        pairs = distances.argmin(axis=1)
        rows = np.arange(len(pairs))
        # The first placement is only right for three of the atoms.
        limit = tolerance if attempt else 2.0 * tolerance
        if distances[rows, pairs].max() > limit:
            return None
        if len(set(pairs.tolist())) < len(pairs):
            # Each hydrogen atom of a turned methyl group is between two others.
            distances[distances > limit] = _NO_PARTNER
            pairs = linear_sum_assignment(distances)[1]
            if distances[rows, pairs].max() > limit:
                return None
        if attempt and (pairs == order).all():
            break
        order = pairs
        targets = a.positions @ matrix + shift + vectors[rows, order]
        matrix, shift = fit(
            a.positions, targets, mirrored=np.linalg.det(matrix) < 0
        )
        if len(b.lattice):
            matrix = _keep_lattice(a.lattice, b.lattice, matrix)
            shift = np.mean(targets - a.positions @ matrix, axis=0)
    vectors = to_nearest_image(
        b.positions[order] - (a.positions @ matrix + shift), b.lattice
    )
    placement = Placement(matrix, shift, order, vectors @ matrix.T)
    return placement if placement.distances.max() <= tolerance else None


def to_nearest_image(
    vectors: NDArray[np.float64], lattice: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Shorten vectors by translations of a lattice.

    Parameters
    ----------
    vectors : numpy.ndarray of shape (..., 3)
        Cartesian vectors.
    lattice : numpy.ndarray of shape (k, 3)
        The translations as rows. Without any, the vectors stay as they are.

    Returns
    -------
    numpy.ndarray of shape (..., 3)
    """
    if not len(lattice):
        return vectors
    return vectors - np.rint(vectors @ np.linalg.pinv(lattice)) @ lattice


def _keep_lattice(
    lattice: NDArray[np.float64],
    other: NDArray[np.float64],
    matrix: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Turn a rotation a little so that it maps one lattice onto another."""
    moved = lattice @ matrix
    images = np.rint(moved @ np.linalg.pinv(other)) @ other
    normals = _normals(moved)
    return (
        matrix
        @ fit(
            np.vstack([moved, normals]),
            np.vstack([images, _towards(_normals(images), normals)]),
            centered=False,
        )[0]
    )


def _normals(lattice: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return unit vectors perpendicular to one or two lattice vectors."""
    _, _, axes = np.linalg.svd(lattice)
    return axes[len(lattice) :]


def _towards(
    basis: NDArray[np.float64], vectors: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return vectors projected into the span of an orthonormal basis."""
    projected = vectors @ basis.T @ basis
    lengths = np.linalg.norm(projected, axis=1, keepdims=True)
    return projected / np.maximum(lengths, 1e-9)


def fit(
    points: NDArray[np.float64],
    targets: NDArray[np.float64],
    *,
    mirrored: bool = False,
    centered: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the rotation and shift that bring points closest to targets.

    Parameters
    ----------
    points, targets : numpy.ndarray of shape (n, 3)
        Corresponding positions.
    mirrored : bool, optional
        Whether to mirror the points as well.
    centered : bool, optional
        Whether a shift is allowed.

    Returns
    -------
    matrix : numpy.ndarray of shape (3, 3)
        Orthogonal matrix, applied to row vectors from the right.
    shift : numpy.ndarray of shape (3,)
        Translation applied afterwards.
    """
    start = points.mean(axis=0) if centered else np.zeros(3)
    goal = targets.mean(axis=0) if centered else np.zeros(3)
    u, _, vt = np.linalg.svd((points - start).T @ (targets - goal))
    hand = np.linalg.det(u) * np.linalg.det(vt)
    if (hand < 0) != bool(mirrored):
        u[:, 2] *= -1.0
    matrix = u @ vt
    return matrix, goal - start @ matrix


def _placements(
    a: Shape, b: Shape
) -> Iterator[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Yield rotations and shifts that bring three atoms to counterparts."""
    anchors = _anchors(a)
    p = a.positions[anchors]
    images = np.zeros((1, 3))
    if len(b.lattice):
        steps = itertools.product((0, 1, -1, 2, -2), repeat=len(b.lattice))
        images = np.array(list(steps)) @ b.lattice
    lattices = _lattice_images(a.lattice, b.lattice)
    pools = [np.flatnonzero(np.array(b.colors) == a.colors[k]) for k in anchors]
    count = 0
    for targets in _counterparts(
        [], p, [b.positions[k] for k in pools], images
    ):
        for mirrored, lattice in itertools.product((False, True), lattices):
            matrix, shift = _fit_with_lattice(
                p, targets, a.lattice, lattice, mirrored
            )
            misfit = p @ matrix + shift - targets
            if np.linalg.norm(misfit, axis=1).max() > _ANCHOR_TOLERANCE:
                continue
            yield matrix, shift
            count += 1
            if count >= _MAX_PLACEMENTS:
                return


def _counterparts(
    known: list[NDArray[np.float64]],
    points: NDArray[np.float64],
    pools: list[NDArray[np.float64]],
    images: NDArray[np.float64],
) -> Iterator[NDArray[np.float64]]:
    """Yield counterparts of a few points that are as far from each other.

    Parameters
    ----------
    known : list of numpy.ndarray of shape (3,)
        Those of the first points, which were chosen before.
    points : numpy.ndarray of shape (k, 3)
        All points.
    pools : list of numpy.ndarray of shape (n, 3)
        For every point the positions that its counterpart can have.
    images : numpy.ndarray of shape (m, 3)
        Translations that can be added to all but the first of them.
    """
    n = len(known)
    if n == len(points):
        yield np.array(known)
        return
    places = pools[n]
    if n:
        pairs = zip(known, points, strict=False)
        places = _at_distance(places, images, pairs, points[n])
    for place in places:
        yield from _counterparts([*known, place], points, pools, images)


def _lattice_images(
    lattice: NDArray[np.float64], other: NDArray[np.float64]
) -> list[NDArray[np.float64]]:
    """List the vectors of a lattice that those of another one can become.

    Lengths and angles may differ by about 15 percent.
    """
    k = len(lattice)
    if k == 0:
        return [other]
    if len(other) != k:
        return []
    lengths = np.linalg.norm(lattice, axis=1)
    found = []
    for factors in itertools.product((1, 0, -1), repeat=k * k):
        steps = np.reshape(factors, (k, k))
        if abs(round(np.linalg.det(steps))) != 1:
            continue
        image = steps @ other
        misfit = (image @ image.T - lattice @ lattice.T) / np.outer(
            lengths, lengths
        )
        if np.abs(misfit).max() < 0.3:
            found.append(image)
    return found


def _fit_with_lattice(
    points: NDArray[np.float64],
    targets: NDArray[np.float64],
    lattice: NDArray[np.float64],
    image: NDArray[np.float64],
    mirrored: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lay a few atoms on others while the lattice falls on its image.

    The atoms alone would tell the direction only roughly, as they are near each
    other.
    """
    if not len(lattice):
        return fit(points, targets, mirrored=mirrored)
    start, goal = points.mean(axis=0), targets.mean(axis=0)
    # So long that the atoms have no say in where the lattice goes.
    weight = 1e3 / np.linalg.norm(lattice, axis=1, keepdims=True)
    matrix, _ = fit(
        np.vstack([points - start, weight * lattice]),
        np.vstack([targets - goal, weight * image]),
        mirrored=mirrored,
        centered=False,
    )
    return matrix, goal - start @ matrix


def _at_distance(
    candidates: NDArray[np.float64],
    images: NDArray[np.float64],
    known: Iterable[tuple[NDArray[np.float64], NDArray[np.float64]]],
    point: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the candidates with the same distances to known atoms."""
    points = (candidates[:, np.newaxis] + images).reshape(-1, 3)
    good = np.ones(len(points), dtype=bool)
    misfit = np.zeros(len(points))
    for target, origin in known:
        # Use the same sum of three squares on both sides. Without an
        # axis, norm can use a dot product with fused multiply-adds for
        # just the reference. One last bit then reorders equal partners.
        error = np.abs(
            np.linalg.norm(points - target, axis=1)
            - np.linalg.norm(point - origin, axis=0)
        )
        good &= error < _ANCHOR_TOLERANCE
        misfit += error
    order = np.argsort(misfit[good], kind="stable")
    return points[good][order]


def _anchors(a: Shape) -> list[int]:
    """Choose up to three atoms that fix the orientation of a unit."""
    classes = Counter(a.colors)
    rarity = np.array([classes[color] for color in a.colors], dtype=float)
    positions = a.positions
    if len(a.lattice):
        return _anchors_of_periodic(positions, a.lattice, rarity)
    spread = np.linalg.norm(positions - positions.mean(axis=0), axis=1)
    chosen = [int(np.lexsort([-spread.round(3), rarity])[0])]
    offsets = positions - positions[chosen[0]]
    for _ in range(2):
        if len(chosen) == 1:
            reach = np.linalg.norm(offsets, axis=1)
        else:
            axis = offsets[chosen[1]] / np.linalg.norm(offsets[chosen[1]])
            reach = np.linalg.norm(np.cross(offsets, axis), axis=1)
        far = reach > min(1.0, 0.5 * reach.max() + 1e-3)
        if not far.any() or reach.max() < 0.3:
            break
        # Rare colors first, and among them the farthest atom.
        order = np.lexsort([-reach.round(3), rarity, ~far])
        chosen.append(int(order[0]))
    return chosen


def _anchors_of_periodic(
    positions: NDArray[np.float64],
    lattice: NDArray[np.float64],
    rarity: NDArray[np.float64],
) -> list[int]:
    """Choose one or two atoms that fix the orientation together with the lattice.

    Two lattice vectors leave only the side open. One leaves a turn about itself
    open, for which an atom far from this axis is needed.
    """
    first = int(rarity.argmin())
    offsets = positions - positions[first]
    across = offsets - offsets @ np.linalg.pinv(lattice) @ lattice
    reach = np.linalg.norm(across, axis=1)
    if len(lattice) == 2 or reach.max() < 0.3:
        return [first]
    # Among those of a rare color the nearest one, as periods can differ in length.
    along = np.linalg.norm(offsets, axis=1).round(3)
    order = np.lexsort([along, rarity, reach < 0.5 * reach.max()])
    return [first, int(order[0])]
