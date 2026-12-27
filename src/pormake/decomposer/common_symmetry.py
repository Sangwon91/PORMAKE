"""Choose the positions of a disordered crystal so that much symmetry is left.

A part of a crystal that is disordered about a symmetry element has several equally
good arrangements, which the operations of that element turn into each other. If
one is chosen at every place by itself, hardly any operation of the crystal
survives. Here all places are chosen together: the copies of one place get the
images of its arrangement under a subgroup of the operations.

A subgroup suits a place if one of the best selections there is mapped onto
itself by all operations of the subgroup that map the place onto itself. The
largest subgroup that suits all places is taken. This module knows positions
only by their numbers. What makes a selection good is said by a
:class:`~pormake.decomposer.selection.Problem` for each place.
"""

import heapq
import itertools
from collections.abc import Collection, Sequence
from functools import cached_property, partial
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..nets.group_names import NotASpaceGroup, name_space_group
from ..nets.operations import (
    NetGroup,
    Operations,
    subgroups_of,
    wrap_into_cell,
)
from .selection import Problem, cost_of, merge, select

if TYPE_CHECKING:
    from scipy.sparse import csr_array

# Translations are equal up to this fraction of the cell.
_SAME_SHIFT = 1e-2
# Selections whose costs differ by less are equally good.
_SAME_COST = 0.01
# Subgroups that are looked at, and selections that are searched for, before
# the search is given up. Both count work, never time.
_MAX_SUBGROUPS = 400
_MAX_SEARCHES = 300
# Combinations of equally good arrangements that are compared.
_MAX_COMBINATIONS = 4096


class PositionSymmetry:
    """How the symmetry operations of a file move the positions of its atoms.

    Parameters
    ----------
    rotations, translations : numpy.ndarray
        The operations, for fractional coordinates as columns.
    sites : list of int
        Entry of the file that each position comes from.
    copies : list of set of int
        Numbers of the operations that lead from the entry to each position.
    """

    def __init__(
        self,
        rotations: ArrayLike,
        translations: ArrayLike,
        sites: ArrayLike,
        copies: Sequence[Collection[int]],
    ) -> None:
        self._rotations = np.rint(rotations).astype(int)
        self._translations = wrap_into_cell(np.asarray(translations))
        self._sites = np.asarray(sites)
        self._copies = copies

    def is_kept_by(self, chosen: NDArray[np.bool_]) -> bool:
        """Return whether all copies of an atom are chosen, or none."""
        n = self._sites.max(initial=-1) + 1
        some = np.zeros(n, dtype=bool)
        some[self._sites[chosen]] = True
        return bool((some[self._sites] == chosen).all())

    @cached_property
    def group(self) -> NetGroup | None:
        """NetGroup or None: The operations, if they are a group.

        Its slots are its own elements, so the elements of a subgroup are the
        slots to which the subgroup moves the identity.
        """
        identity = np.eye(3, dtype=int)
        is_shift = (self._rotations == identity).all(axis=(1, 2))
        shifts = _distinct([np.zeros(3), *self._translations[is_shift]])
        _, first = np.unique(self._rotations, axis=0, return_index=True)
        others = [k for k in sorted(first) if not is_shift[k]]
        operations = Operations(
            np.concatenate([[identity], self._rotations[others]]),
            np.concatenate([np.zeros((1, 3)), self._translations[others]]),
            shifts,
        )
        try:
            group = NetGroup(operations, None, ([], []))
            table = _multiply(group)
        except (KeyError, ValueError):
            return None
        rotate = table[np.arange(group.n_p) * group.n_t]
        translate = table[: group.n_t]
        return NetGroup(operations, None, (rotate, translate))

    @cached_property
    def table(self) -> NDArray[np.integer]:
        """numpy.ndarray: Number of the product of any two elements."""
        return _known(self.group).slot_permutations

    @cached_property
    def conjugates(self) -> NDArray[np.integer]:
        """numpy.ndarray: Element ``g h g^-1`` in row g and column h."""
        inverse = np.argmin(self.table, axis=1)
        products: NDArray[np.integer] = self.table[self.table, inverse[:, None]]
        return products

    @cached_property
    def images(self) -> NDArray[np.int64] | None:
        """numpy.ndarray or None: Position to which an element moves another.

        ``None`` if the operations do not map the positions onto each other.
        """
        if self.group is None:
            return None
        element = self._number_operations()
        if element is None:
            return None
        order = self.group.order
        place = np.full((self._sites.max() + 1, order), -1)
        one = np.empty(len(self._sites), dtype=int)
        for i, (site, copies) in enumerate(
            zip(self._sites.tolist(), self._copies, strict=True)
        ):
            made_by = element[list(copies)]
            place[site, made_by] = i
            one[i] = made_by[0]
        images = place[self._sites, self.table[:, one]]
        # The copies that make up one position have to stay together.
        for i, copies in enumerate(self._copies):
            made_by = element[list(copies)]
            others = place[self._sites[i], self.table[:, made_by]]
            if (others != images[:, i, None]).any():
                return None
        return images if (images >= 0).all() else None

    def _number_operations(self) -> NDArray[np.int64] | None:
        """Return the element of the group for every operation of the file."""
        group = _known(self.group)
        rotations, offsets, shifts = group.operations
        index = {r.tobytes(): p for p, r in enumerate(rotations)}
        found = []
        for r, t in zip(self._rotations, self._translations, strict=True):
            p = index[r.tobytes()]
            off = _distance_to_cell_vector(t - offsets[p] - shifts)
            if off.min() > _SAME_SHIFT:
                return None
            found.append(p * group.n_t + int(np.argmin(off)))
        return np.array(found)


def _known[Item](item: Item | None) -> Item:
    """Return what there is of operations that are a group."""
    if item is None:
        raise ValueError("the symmetry operations do not form a group")
    return item


def _distance_to_cell_vector(
    shifts: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return how far translations are from whole cells, as fractions."""
    return np.linalg.norm(shifts - np.rint(shifts), axis=-1)


def _distinct(shifts: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Leave out translations that are listed twice."""
    kept = shifts[:1]
    for shift in shifts[1:]:
        if _distance_to_cell_vector(shift - np.array(kept)).min() > _SAME_SHIFT:
            kept.append(shift)
    return np.array(kept)


def _multiply(group: NetGroup) -> NDArray[np.int64]:
    """Return the multiplication table of a group with its translations."""
    n_t = group.n_t
    add = group.translation_index(group.t[:, None] + group.t[None])
    # Rows and columns are (p, t) and (q, s).
    inner = add[group.excess[:, :, None], group.rotated[:, None, :]]
    shift = add[inner[:, None], np.arange(n_t)[None, :, None, None]]
    table = group.product[:, None, :, None] * n_t + shift
    return table.reshape(group.order, group.order)


class Place:
    """Positions of which some are to be chosen, together with all copies.

    Parameters
    ----------
    symmetry : PositionSymmetry
        The operations.
    positions : list of int
        One of the equivalent sets of positions.
    problem : Problem
        What a selection of them costs.

    Attributes
    ----------
    is_best : bool
        Whether there is certainly no selection better than those of `limit`.
    limit : float
        What a selection may cost.
    """

    def __init__(
        self,
        symmetry: PositionSymmetry,
        positions: Sequence[int],
        problem: Problem,
    ) -> None:
        self.positions = np.array(positions)
        self.problem = problem
        moved = _known(symmetry.images)
        images = moved[:, self.positions]
        index = np.full(moved.shape[1], -1)
        index[self.positions] = np.arange(len(self.positions))
        # Operations that map the set onto itself, and how they do it.
        self.stabilizer = np.flatnonzero((index[images] >= 0).all(axis=1))
        self._moves = index[images[self.stabilizer]]
        self._conjugates = np.searchsorted(
            self.stabilizer,
            symmetry.conjugates[np.ix_(self.stabilizer, self.stabilizer)],
        )
        # What g s g^-1 is for every element g and every s of them. If it is in
        # a subgroup, s is what the subgroup does to the copy made by g.
        self.turned = symmetry.conjugates[:, self.stabilizer]
        # One element for each copy of the set.
        _, self.cosets = np.unique(images.min(axis=1), return_index=True)
        self.searches = 0
        chosen, self.is_best = select(problem)
        self.limit = cost_of(problem, chosen) + _SAME_COST
        # What was found for subgroups: a selection that they keep, or none.
        self._good: list[tuple[NDArray[np.bool_], NDArray[np.bool_]]] = []
        self._bad: list[NDArray[np.bool_]] = []

    def selection(self, members: NDArray[np.bool_]) -> NDArray[np.bool_] | None:
        """Return one of the best selections that a subgroup keeps.

        Parameters
        ----------
        members : numpy.ndarray of bool
            Which elements of the stabilizer are in the subgroup.

        Returns
        -------
        numpy.ndarray of bool or None
            ``None`` if the subgroup spoils the selection.
        """
        for larger, chosen in self._good:
            if not (members & ~larger).any():
                return chosen
        for smaller in self._bad:
            if not (smaller & ~members).any():
                return None
        self.searches += 1
        orbits = self._moves[members].min(axis=0)
        _, orbits = np.unique(orbits, return_inverse=True)
        chosen, _ = select(merge(self.problem, orbits))
        chosen = chosen[orbits]
        cost = cost_of(self.problem, chosen)
        works = np.isfinite(cost) and cost <= self.limit
        # The same holds for the conjugate subgroups.
        seen = set()
        for conjugates, moves in zip(
            self._conjugates, self._moves, strict=True
        ):
            other = np.zeros(len(members), dtype=bool)
            other[conjugates[members]] = True
            if other.tobytes() in seen:
                continue
            seen.add(other.tobytes())
            if works:
                moved = np.zeros(len(chosen), dtype=bool)
                moved[moves[chosen]] = True
                self._good.append((other, moved))
            else:
                self._bad.append(other)
        return chosen if works else None

    def suits(self, inside: NDArray[np.bool_]) -> bool:
        """Return whether a subgroup leaves one of the best selections.

        Parameters
        ----------
        inside : numpy.ndarray of bool
            Which elements of the group are in the subgroup.
        """
        stabilizers = np.unique(inside[self.turned[self.cosets]], axis=0)
        # Large ones are more likely to fail.
        order = np.argsort(-stabilizers.sum(axis=1), kind="stable")
        return all(self.selection(stabilizers[k]) is not None for k in order)

    def options(
        self, symmetry: PositionSymmetry, inside: NDArray[np.bool_]
    ) -> list[NDArray[np.bool_]]:
        """Return the equivalent ways to arrange the place and its copies.

        Returns
        -------
        list of numpy.ndarray of bool, shape (m, n)
            For each set of copies that the subgroup maps onto each other, all
            `m` choices among the `n` positions of the crystal.
        """
        images, members = _known(symmetry.images), np.flatnonzero(inside)
        firsts = images[:, self.positions].min(axis=1)
        done, found = set(), []
        for g in self.cosets.tolist():
            if int(firsts[g]) in done:
                continue
            done.update(firsts[symmetry.table[members, g]].tolist())
            here = inside[self.turned[g]]
            chosen = _known(self.selection(here))
            ways: dict[bytes, NDArray[np.bool_]] = {}
            for conjugates, moves in zip(
                self._conjugates, self._moves, strict=True
            ):
                if not here[conjugates[here]].all():
                    continue
                atoms = self.positions[moves[chosen]]
                mask = np.zeros(images.shape[1], dtype=bool)
                mask[images[np.ix_(members, images[g, atoms])]] = True
                ways.setdefault(mask.tobytes(), mask)
            found.append(np.array(list(ways.values())))
        return found


class _GivenUp(Exception):
    """The search takes too much work."""


def arrange(
    symmetry: PositionSymmetry,
    places: list[Place],
    closeness: "csr_array",
    cell: NDArray[np.float64],
) -> tuple[NDArray[np.bool_], list[Place]] | None:
    """Choose positions at all places so that much symmetry is left.

    Parameters
    ----------
    symmetry : PositionSymmetry
        The operations of the crystal.
    places : list of Place
        One of each kind.
    closeness : scipy.sparse.csr_array of shape (n, n)
        How close any two positions are. Of equally symmetric choices the one
        with the least sum is taken, which depends neither on the order of the
        positions nor on the cell.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.

    Returns
    -------
    chosen : numpy.ndarray of bool, shape (n,)
        The positions that were chosen.
    arranged : list of Place
        The places that were arranged. No symmetry is left with the others.

    ``None`` is returned if nothing is gained or the search was given up.
    """
    try:
        found = _largest(symmetry, places)
        while found[0].sum() == 1 and len(places) > 1:
            # Nothing suits all of them. Leave out the one in the way.
            rest = [places[:k] + places[k + 1 :] for k in range(len(places))]
            results = [_largest(symmetry, some) for some in rest]
            best = max(
                range(len(rest)),
                key=lambda k: (
                    results[k][0].sum(),
                    -len(places[k].positions),
                ),
            )
            places, found = rest[best], results[best]
    except _GivenUp:
        return None
    if found[0].sum() == 1:
        return None
    candidates = []
    for inside in found:
        options = [w for p in places for w in p.options(symmetry, inside)]
        candidates.append((*_least_crowded(options, closeness), inside))
    score = min(score for _, score, _ in candidates)
    candidates = [c for c in candidates if c[1] == score]
    if len(candidates) > 1:
        # Numbers of space groups do not depend on the setting.
        candidates.sort(key=lambda c: _space_group(symmetry, c[2], cell))
    return candidates[0][0], places


def _space_group(
    symmetry: PositionSymmetry,
    inside: NDArray[np.bool_],
    cell: NDArray[np.float64],
) -> int:
    """Return the number of the space group of a subgroup."""
    operations = _known(symmetry.group).subset(np.flatnonzero(inside))
    try:
        return name_space_group(cell, operations)[1]
    except NotASpaceGroup:
        return 0


def _largest(
    symmetry: PositionSymmetry, places: Sequence[Place]
) -> list[NDArray[np.bool_]]:
    """Return the largest subgroups that suit all places.

    Of subgroups with the same number of operations, those with the most
    translations come first, because they leave a smaller primitive cell. P1,
    which has nothing but translations, comes last.

    Returns
    -------
    list of numpy.ndarray of bool
        The elements of each, up to equivalence.
    """
    group = _known(symmetry.group)
    whole = np.arange(group.order)
    queue: list[tuple[tuple[int, bool, int], int, NDArray[np.integer]]] = [
        (_rank(group, whole), 0, whole)
    ]
    seen, found, best = set(), [], None
    counter = itertools.count(1)
    looked_at = 0
    while queue:
        size, _, members = heapq.heappop(queue)
        if best is not None and size > best:
            break
        looked_at += 1
        if (
            looked_at > _MAX_SUBGROUPS
            or sum(place.searches for place in places) > _MAX_SEARCHES
        ):
            raise _GivenUp
        inside = np.zeros(group.order, dtype=bool)
        inside[members] = True
        if all(place.suits(inside) for place in places):
            found.append(inside)
            best = size
            continue
        part = group.subgroup(members.astype(np.int64))
        elements = part.slot_permutations[:, 0]
        for _, some, _ in subgroups_of(part):
            smaller = elements[some]
            key = np.sort(symmetry.conjugates[:, smaller], axis=1)
            key = key[np.lexsort(key.T[::-1])[0]]
            if key.tobytes() in seen:
                continue
            seen.add(key.tobytes())
            heapq.heappush(queue, (_rank(group, key), next(counter), key))
    return found


def _rank(
    group: NetGroup, members: NDArray[np.integer]
) -> tuple[int, bool, int]:
    """Return a key that sorts subgroups, the most symmetric ones first."""
    n_shifts = int((members < group.n_t).sum())
    return -len(members), n_shifts == len(members), -n_shifts


def _least_crowded(
    options: list[NDArray[np.bool_]], closeness: "csr_array"
) -> tuple[NDArray[np.bool_], float]:
    """Return the combination of options in which positions are least close.

    Returns
    -------
    chosen : numpy.ndarray of bool
        The union of one option of each kind.
    score : float
        Sum of their closeness, rounded so that errors do not decide.
    """
    ends = np.cumsum([len(ways) for ways in options])
    ways = np.concatenate(options).astype(float)
    table = ways @ (closeness @ ways.T)
    ranges = [
        range(end - len(some), end)
        for end, some in zip(ends.tolist(), options, strict=True)
    ]

    def score(chosen: Sequence[int]) -> float:
        return float(f"{table[np.ix_(chosen, chosen)].sum():.8g}")

    if np.prod([float(len(r)) for r in ranges]) <= _MAX_COMBINATIONS:
        best = min(map(list, itertools.product(*ranges)), key=score)
    else:
        # Improve one after the other until nothing gets better.
        best = [r[0] for r in ranges]

        def score_with(k: int, i: int) -> float:
            """Return the score with another option of one kind."""
            return score([*best[:k], i, *best[k + 1 :]])

        while True:
            before = list(best)
            for k, r in enumerate(ranges):
                best[k] = min([best[k], *r], key=partial(score_with, k))
            if best == before:
                break
    return ways[best].any(axis=0), score(best)
