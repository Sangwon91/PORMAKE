"""Decide whether two connected periodic graphs are the same.

Two graphs are the same if their vertices correspond one to one such that
edges correspond to edges. The unit cells may differ in every respect: shape,
size, origin, and numbering.

Method
------
Put every vertex at the center of its neighbors. A connected periodic graph
has exactly one such *equilibrium placement*, up to an affine map (Delgado-
Friedrichs and O'Keeffe, Acta Cryst. A59 (2003) 351-360), and it does not
depend on the chosen cell. An isomorphism takes neighbors to neighbors, hence
one placement to the other: it acts on coordinates as an affine map, which is
known as soon as the images of one vertex and of a few edges in independent
directions are known. There are finitely many choices for them:

1. Pick a vertex of the first graph, and edges that lead from it in
   independent directions. Try every vertex and every edge of the second
   graph as their images (:func:`_affine_maps`).
2. Follow the edges from there. The affine map tells which edge corresponds to
   which (:func:`_spread`).

The placement is rational. All arithmetic is done modulo a large prime, which
is exact: whatever is equal stays equal. In return, two different numbers might
look equal, with a chance of one to two billion each. That could only make the
search try more, never miss anything.

Vertices may collide, that is, get the same place. Then several edges of a
vertex may point the same way, and step 2 tries every assignment. Colliding
vertices are also the reason why the common translations of both cells may not
be enough to describe an isomorphism; see :func:`_extend`.

What comes out
--------------
An isomorphism is a finite list of integers, and :func:`match_edges` checks it
edge by edge without any of the above. This is the proof that two graphs are
the same. That they are not the same is proven by the search having tried
everything, or by an invariant that differs. Where the search would take too
long, :class:`SearchLimitError` says that nothing is known.
"""

import dataclasses
import operator
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..nets.periodic_graph import (
    Component,
    PeriodicGraph,
    adjugate,
    coordinates,
    determinant,
    lattice_basis,
    reduce_modulo,
)

# Products of two residues must fit into 64 bits. The later ones are for
# graphs whose equations have no solution modulo the first.
_PRIMES = (2**31 - 1, 2**31 - 19, 2**31 - 61)

# Largest denominator of an affine map between two lattices. The cells of known
# nets are at most a few times larger than necessary.
_MAX_DENOMINATOR = 1000

# Neighborhoods up to this distance are compared before any search.
_ROUNDS = 8

# Bounds of the search. The equations for this many vertices take 200 MB and
# half a minute; a step follows one edge and takes about a microsecond.
_MAX_VERTICES = 5000
_MAX_STEPS = 20_000_000

# If translations are not assumed to be preserved, the surroundings of a vertex
# are compared up to four times as many vertices as there are, or this many.
_LEAST_SURROUNDINGS = 500

# By how much the common translations are thinned out before giving up. Three
# threads that change places along the way need three times the distance.
_MULTIPLES = range(1, 13)


# A vertex of a net, and the cell in which it is.
type _Place = tuple[int, tuple[int, ...]]
# A vertex of a supercell: its number, or also the cell in which it is.
type _Vertex = int | _Place
# A vertex and a half-edge that leaves it.
type _Edge = tuple[_Vertex, int]


class SearchLimitError(Exception):
    """The search was stopped before it could decide."""


@dataclass(frozen=True, eq=False)
class Isomorphism:
    """A one-to-one correspondence between the vertices of two graphs.

    In row ``k``, vertex ``first[k]`` in the cell ``first_cells[k]`` of the
    first graph corresponds to vertex ``second[k]`` in the cell
    ``second_cells[k]`` of the second. All others follow from the rows by
    translation: moving by a row of ``first_periods`` in the first graph
    corresponds to moving by the same row of ``second_periods`` in the second.

    Attributes
    ----------
    first, second : numpy.ndarray of int, shape (n,)
        Vertices.
    first_cells, second_cells : numpy.ndarray of int, shape (n, 3)
        Their cells.
    first_periods, second_periods : numpy.ndarray of int, shape (r, 3)
        Bases of the translations that both graphs have in common, in units of
        the cell of either graph.
    """

    first: NDArray[np.int64]
    first_cells: NDArray[np.int64]
    second: NDArray[np.int64]
    second_cells: NDArray[np.int64]
    first_periods: NDArray[np.int64]
    second_periods: NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class EdgeMatching:
    """Which edges correspond to each other in an isomorphism.

    In row ``k``, edge ``first[k]`` whose first end lies in the cell
    ``first_cells[k]`` corresponds to edge ``second[k]`` whose first end lies
    in the cell ``second_cells[k]``. If ``flipped[k]``, the first end of one
    corresponds to the second end of the other. The rows repeat like those of
    the vertices.
    """

    first: NDArray[np.int64]
    first_cells: NDArray[np.int64]
    second: NDArray[np.int64]
    second_cells: NDArray[np.int64]
    flipped: NDArray[np.bool_]


class _Net:
    """A connected graph in terms of its own lattice.

    There is one vertex per vertex of the component, and lattice vectors have
    as many coordinates as the graph has directions of repetition. Every edge
    is listed from both of its ends. These half-edges are sorted by the vertex
    they start from; those of vertex ``i`` are ``first[i] ... first[i + 1]``.
    Parallel edges are one half-edge with a count.
    """

    def __init__(self, component: Component) -> None:
        """Express the edges of a component in the basis of its lattice."""
        graph, steps = component.graph, component.steps
        starts, stops = graph.ends.T
        rows = np.vstack(
            [
                np.column_stack([starts, stops, steps]),
                np.column_stack([stops, starts, -steps]),
            ]
        )
        rows, self.counts = np.unique(rows, axis=0, return_counts=True)
        self.component = component
        self.n = graph.n_vertices
        self.tails, self.heads = rows[:, :2].T
        self.steps = rows[:, 2:]
        self.first = np.searchsorted(self.tails, np.arange(self.n + 1)).tolist()


class _PlacedNet:
    """A net with its equilibrium placement modulo a prime.

    Attributes
    ----------
    vectors : numpy.ndarray of shape (2m, r)
        Vector along each half-edge.
    colors : list of int
        A number for each vertex, the same for vertices with equal
        surroundings.
    heads, steps : list
        Vertex to which each half-edge leads, and the cell of that vertex.
    kinds : list of tuple
        For each half-edge, what an isomorphism preserves: its length, how
        many edges it stands for, and the color of the vertex it leads to.
    """

    def __init__(self, net: _Net, prime: int) -> None:
        """Place the vertices; raises ``ZeroDivisionError`` if impossible."""
        self.net = net
        self.prime = prime
        places = _equilibrium(net, prime)
        self.vectors = (
            places[net.heads] + net.steps - places[net.tails]
        ) % prime
        # The sum of the squares of all edges is a quadratic form that belongs
        # to the graph; divided by the number of edges, it does not depend on
        # the cell. Its inverse is a metric in which the graph is as symmetric
        # as it can be.
        weighted = self.vectors * net.counts[:, np.newaxis] % prime
        squares = _product(weighted.T, self.vectors, prime)
        metric = _inverse(squares, prime) * int(net.counts.sum()) % prime
        duals = _product(self.vectors, metric, prime)
        lengths = (duals * self.vectors % prime).sum(axis=1) % prime
        self.colors = _colors(net, lengths)
        self.heads = net.heads.tolist()
        self.steps = list(map(tuple, net.steps.tolist()))
        self.kinds = [
            (length, count, self.colors[head])
            for length, count, head in zip(
                lengths.tolist(),
                net.counts.tolist(),
                self.heads,
                strict=True,
            )
        ]
        self._duals = duals.tolist()
        self._rows = self.vectors.tolist()

    def products(self, h: int, others: list[int]) -> list[int]:
        """Return the scalar products of the vector of a half-edge.

        They refer to the metric that belongs to the graph, so an isomorphism
        preserves them.
        """
        dual = self._duals[h]
        return [
            sum(x * y for x, y in zip(dual, self._rows[other], strict=True))
            % self.prime
            for other in others
        ]


def isomorphisms(
    first: Component, second: Component, max_steps: int = _MAX_STEPS
) -> Iterator[Isomorphism]:
    """Find the ways in which two connected graphs are the same.

    Parameters
    ----------
    first, second : Component
        The graphs, which must repeat in at least one direction.
    max_steps : int, optional
        How many edges the search may follow before it is stopped.

    Yields
    ------
    Isomorphism
        One for every affine map between the graphs, two of which count as
        the same if they differ by a lattice vector of the second graph. If
        vertices collide, one for each that some vertex may be mapped to.
        Nothing if the graphs are not isomorphic.

    Raises
    ------
    ValueError
        If a graph is finite.
    SearchLimitError
        If no isomorphism was found within the limits, but there may be one.
        After the first one, the search just ends.
    """
    if not first.periodicity or not second.periodicity:
        raise ValueError("a graph that does not repeat has no lattice")
    nets = _Net(first), _Net(second)
    if not _may_be_equal(*nets):
        return
    if max(net.n for net in nets) > _MAX_VERTICES:
        raise SearchLimitError(
            f"a graph with more than {_MAX_VERTICES} vertices per cell"
        )
    a, b = _place(*nets)
    if not _have_equal_colors(a, b):
        return
    # The vertex with the fewest possible images.
    color = min(set(b.colors), key=b.colors.count)
    search = _Search(a, b, a.colors.index(color), max_steps)
    found = False
    doubt: Exception | None = None
    try:
        for target in range(b.net.n):
            if b.colors[target] != color:
                continue
            for change in _affine_maps(search, target):
                try:
                    result = _extend(search, target, change, not found)
                except _UndecidedError as error:
                    doubt = error
                    continue
                if result is not None:
                    found = True
                    yield result
    except SearchLimitError as error:
        doubt = error
    if doubt and not found:
        raise SearchLimitError(str(doubt))


class _UndecidedError(Exception):
    """One affine map could neither be extended nor ruled out."""


def _may_be_equal(a: _Net, b: _Net) -> bool:
    """Compare the number of directions and the edges per vertex."""
    return (
        a.steps.shape[1] == b.steps.shape[1]
        and int(a.counts.sum()) * b.n == int(b.counts.sum()) * a.n
    )


def _place(a: _Net, b: _Net) -> tuple[_PlacedNet, _PlacedNet]:
    """Place two nets modulo the same prime."""
    for prime in _PRIMES:
        try:
            return _PlacedNet(a, prime), _PlacedNet(b, prime)
        except ZeroDivisionError:
            continue
    raise SearchLimitError("the equilibrium placement cannot be computed")


def _equilibrium(net: _Net, prime: int) -> NDArray[np.int64]:
    """Put every vertex at the center of its neighbors, modulo a prime."""
    matrix = np.zeros((net.n, net.n), dtype=np.int64)
    right = np.zeros((net.n, net.steps.shape[1]), dtype=np.int64)
    np.add.at(matrix, (net.tails, net.tails), net.counts)
    np.add.at(matrix, (net.tails, net.heads), -net.counts)
    np.add.at(right, net.tails, net.counts[:, np.newaxis] * net.steps)
    places = np.zeros_like(right)
    # The first vertex may be anywhere; it stays at the origin.
    places[1:] = _solve(matrix[1:, 1:] % prime, right[1:] % prime, prime)
    return places


def _solve(
    matrix: NDArray[np.int64], right: NDArray[np.int64], prime: int
) -> NDArray[np.int64]:
    """Solve symmetric linear equations modulo a prime, using their zeros.

    The unknown that occurs in the fewest equations is eliminated first. The
    arguments are overwritten.
    """
    n = len(matrix)
    left = np.ones(n, dtype=bool)
    occurrences = np.count_nonzero(matrix, axis=1)
    pivots = []
    for _ in range(n):
        k = int(np.where(left, occurrences, n + 1).argmin())
        left[k] = False
        others = np.flatnonzero(matrix[k] * left)
        inverse = _inverse_number(int(matrix[k, k]), prime)
        row = matrix[k, others] * inverse % prime
        value = right[k] * inverse % prime
        pivots.append((k, others, row, value))
        factors = matrix[others, k, np.newaxis]
        block = np.ix_(others, others)
        before = matrix[block]
        after = (before - factors * row) % prime
        matrix[block] = after
        # Unknown k is gone from the other equations.
        occurrences[others] += (
            np.count_nonzero(after, axis=1)
            - np.count_nonzero(before, axis=1)
            - 1
        )
        right[others] = (right[others] - factors * value) % prime
    solution = np.zeros_like(right)
    for k, others, row, value in reversed(pivots):
        known = _product(row[np.newaxis], solution[others], prime)[0]
        solution[k] = (value - known) % prime
    return solution


def _inverse_number(value: int, prime: int) -> int:
    """Invert a number modulo a prime."""
    if value % prime == 0:
        raise ZeroDivisionError
    return pow(value, -1, prime)


def _inverse(matrix: NDArray[np.int64], prime: int) -> NDArray[np.int64]:
    """Invert a small matrix modulo a prime."""
    n = len(matrix)
    rows = [
        [*map(int, row), *(int(i == j) for j in range(n))]
        for i, row in enumerate(matrix)
    ]
    for k in range(n):
        pivot = next((i for i in range(k, n) if rows[i][k] % prime), None)
        if pivot is None:
            raise ZeroDivisionError
        rows[k], rows[pivot] = rows[pivot], rows[k]
        inverse = _inverse_number(rows[k][k], prime)
        rows[k] = [value * inverse % prime for value in rows[k]]
        for i in range(n):
            if i != k:
                factor = rows[i][k]
                rows[i] = [
                    (x - factor * y) % prime
                    for x, y in zip(rows[i], rows[k], strict=True)
                ]
    return np.array([row[n:] for row in rows], dtype=np.int64)


def _product(
    a: NDArray[np.int64], b: NDArray[np.int64], prime: int
) -> NDArray[np.int64]:
    """Multiply matrices of residues without overflow."""
    products = a[:, :, np.newaxis] * b[np.newaxis] % prime
    product: NDArray[np.int64] = products.sum(axis=1) % prime
    return product


def _colors(net: _Net, lengths: NDArray[np.int64]) -> list[int]:
    """Give the same number to vertices whose surroundings look the same.

    The number combines the lengths of the edges of a vertex and, repeatedly,
    the numbers of its neighbors. If two different surroundings get the same
    number by accident, the search has more to try.
    """
    edges = _mixed(lengths) + net.counts.astype(np.uint64)
    colors = np.zeros(net.n, dtype=np.uint64)
    for _ in range(_ROUNDS):
        sums = np.zeros_like(colors)
        np.add.at(sums, net.tails, _mixed(edges + _mixed(colors[net.heads])))
        colors = _mixed(colors + _mixed(sums))
    return colors.tolist()


def _mixed(
    values: NDArray[np.int64] | NDArray[np.uint64],
) -> NDArray[np.uint64]:
    """Scramble 64-bit numbers one to one (the finalizer of SplitMix64)."""
    x = values.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    mixed: NDArray[np.uint64] = x ^ (x >> np.uint64(31))
    return mixed


def _have_equal_colors(a: _PlacedNet, b: _PlacedNet) -> bool:
    """Compare how often each color occurs per vertex."""
    first, second = Counter(a.colors), Counter(b.colors)
    return first.keys() == second.keys() and all(
        first[color] * b.net.n == second[color] * a.net.n for color in first
    )


@dataclass(frozen=True, slots=True)
class _Ray:
    """One step of a walk that visits independent directions.

    Attributes
    ----------
    start : int
        The step at whose end this one starts, or -1 for the root.
    half_edge : int
        The half-edge it follows.
    independent : bool
        Whether its direction is a new one.
    products : list of int
        Scalar products with the independent rays before it.
    """

    start: int
    half_edge: int
    independent: bool
    products: list[int]


def _frame(a: _PlacedNet, root: int) -> list[_Ray]:
    """Find the shortest walks from a vertex that span all directions."""
    net, prime = a.net, a.prime
    zero = (0,) * net.steps.shape[1]
    seen = {(root, zero)}
    places = [(root, zero)]
    rays: list[_Ray] = []
    basis: list[int] = []
    echelon: list[tuple[int, list[int]]] = []
    for start, (vertex, cell) in enumerate(places, start=-1):
        for h in range(net.first[vertex], net.first[vertex + 1]):
            place = (a.heads[h], _sum(cell, a.steps[h]))
            row = _reduced(a.vectors[h].tolist(), echelon, prime)
            if row is None and place in seen:
                continue
            seen.add(place)
            places.append(place)
            rays.append(_Ray(start, h, row is not None, a.products(h, basis)))
            if row is not None:
                echelon.append(row)
                basis.append(h)
            if len(basis) == len(zero):
                return _pruned(rays)
    raise AssertionError("a connected graph spans its own lattice")


def _reduced(
    vector: list[int], echelon: list[tuple[int, list[int]]], prime: int
) -> tuple[int, list[int]] | None:
    """Return what is new in a vector and where, or None if nothing is."""
    pivot: int | None
    for pivot, row in echelon:
        factor = vector[pivot]
        vector = [
            (x - factor * y) % prime for x, y in zip(vector, row, strict=True)
        ]
    pivot = next((k for k, x in enumerate(vector) if x), None)
    if pivot is None:
        return None
    inverse = _inverse_number(vector[pivot], prime)
    return pivot, [x * inverse % prime for x in vector]


def _pruned(rays: list[_Ray]) -> list[_Ray]:
    """Drop the steps that lead to no independent direction."""
    needed = set()
    for k in reversed(range(len(rays))):
        if rays[k].independent or k in needed:
            needed |= {k, rays[k].start}
    numbers = {-1: -1}
    kept: list[_Ray] = []
    for k in sorted(needed - {-1}):
        numbers[k] = len(kept)
        kept.append(dataclasses.replace(rays[k], start=numbers[rays[k].start]))
    return kept


@dataclass(frozen=True, eq=False)
class _Supercell:
    """A net in a larger cell, which is spanned by some of its translations.

    Attributes
    ----------
    basis : numpy.ndarray of shape (r, r)
        The translations.
    vertices, cells : numpy.ndarray of shape (n,), (n, r)
        Which vertex of the net each vertex is, and in which cell.
    first : list of int
        As in ``_Net``.
    half_edges, heads : list of int
        The half-edge of the net that each half-edge is an image of, and where
        it leads.
    shifts : numpy.ndarray of shape (2m, r)
        By how many vectors of the basis it leaves the cell.
    """

    basis: NDArray[np.int64]
    vertices: NDArray[np.int64]
    cells: NDArray[np.int64]
    first: list[int]
    half_edges: list[int]
    heads: list[int]
    shifts: NDArray[np.int64]


def _supercell(net: _Net, basis: NDArray[np.int64]) -> _Supercell:
    """Describe a net in the cell with the given triangular basis."""
    shape = tuple(basis.diagonal())
    cells = np.indices(shape).reshape(len(shape), -1).T
    size = len(cells)
    if net.n * size > _MAX_VERTICES:
        raise _UndecidedError(
            f"a cell with more than {_MAX_VERTICES} vertices would be needed"
        )
    # Vertex i in cell number c becomes vertex i * size + c.
    half_edges = np.repeat(np.arange(len(net.tails)), size)
    starts = np.tile(np.arange(size), len(net.tails))
    rest, shifts = reduce_modulo(cells[starts] + net.steps[half_edges], basis)
    heads = net.heads[half_edges] * size + np.ravel_multi_index(rest.T, shape)
    tails = net.tails[half_edges] * size + starts
    order = np.argsort(tails, kind="stable")
    n = net.n * size
    return _Supercell(
        basis=basis,
        vertices=np.repeat(np.arange(net.n), size),
        cells=np.tile(cells, (net.n, 1)),
        first=np.searchsorted(tails[order], np.arange(n + 1)).tolist(),
        half_edges=half_edges[order].tolist(),
        heads=heads[order].tolist(),
        shifts=shifts[order],
    )


class _Search:
    """What the steps of one search share, and how long it may go on."""

    def __init__(
        self, a: _PlacedNet, b: _PlacedNet, root: int, max_steps: int
    ) -> None:
        """Prepare the search for images of ``root``."""
        self.a = a
        self.b = b
        self.root = root
        self.frame = _frame(a, root)
        self.steps_left = max_steps
        # By how much the common translations had to be thinned out so far.
        self.multiple = 1
        basis = [ray.half_edge for ray in self.frame if ray.independent]
        self.from_basis = _inverse(a.vectors[basis], a.prime)
        # Vertex -> vector -> the half-edges of b that lead along it.
        self.leading: list[dict[tuple[int, ...], list[int]]] = [
            {} for _ in range(b.net.n)
        ]
        for h, (tail, vector) in enumerate(
            zip(b.net.tails.tolist(), b.vectors.tolist(), strict=True)
        ):
            self.leading[tail].setdefault(tuple(vector), []).append(h)
        # Half-edge of a -> all that start from the same vertex and lead along
        # the same vector.
        self.twins: list[list[int]] = []
        groups: dict[tuple[int, ...], list[int]] = {}
        for h, (tail, vector) in enumerate(
            zip(a.net.tails.tolist(), a.vectors.tolist(), strict=True)
        ):
            group = groups.setdefault((tail, *vector), [])
            group.append(h)
            self.twins.append(group)
        self._supercells: dict[bytes, _Supercell] = {}
        self._surroundings: set[tuple[int, tuple[int, ...]]] | None = None

    def spend(self, steps: int) -> None:
        """Count some steps, and stop the search if they were too many."""
        self.steps_left -= steps
        if self.steps_left < 0:
            raise SearchLimitError("too many possibilities")

    def supercell(self, basis: NDArray[np.int64]) -> _Supercell:
        """Return the first net in a larger cell."""
        key = basis.tobytes()
        if key not in self._supercells:
            self._supercells[key] = _supercell(self.a.net, basis)
        return self._supercells[key]

    def surroundings(self) -> set[tuple[int, tuple[int, ...]]]:
        """Return the vertices around the root, as numbers and cells."""
        if self._surroundings is None:
            net = self.a.net
            steps = list(map(tuple, net.steps.tolist()))
            heads = net.heads.tolist()
            order = [(self.root, (0,) * net.steps.shape[1])]
            found = set(order)
            limit = 4 * net.n + _LEAST_SURROUNDINGS
            for vertex, cell in order:
                for h in range(net.first[vertex], net.first[vertex + 1]):
                    other = (heads[h], _sum(cell, steps[h]))
                    if other not in found and len(order) < limit:
                        found.add(other)
                        order.append(other)
            self._surroundings = found
        return self._surroundings


def _affine_maps(search: _Search, target: int) -> Iterator[NDArray[np.int64]]:
    """Find the linear maps that may belong to an isomorphism.

    Parameters
    ----------
    search : _Search
        The nets and the vertex of the first one to start from.
    target : int
        Its image in the second.

    Yields
    ------
    numpy.ndarray of shape (r, r)
        Matrix by which vectors of the first net, as rows, have to be
        multiplied. No matrix comes twice.
    """
    a, b, frame = search.a, search.b, search.frame
    seen = set()

    def images(nodes: list[int], basis: list[int]) -> Iterator[list[int]]:
        """Complete the images of the rays from the first few."""
        k = len(nodes) - 1
        if k == len(frame):
            yield basis
            return
        ray = frame[k]
        start = nodes[ray.start + 1]
        for h in range(b.net.first[start], b.net.first[start + 1]):
            search.spend(1)
            if (
                a.kinds[ray.half_edge] == b.kinds[h]
                and b.products(h, basis) == ray.products
            ):
                yield from images(
                    [*nodes, b.heads[h]],
                    [*basis, h] if ray.independent else basis,
                )

    for basis in images([target], []):
        change = _product(search.from_basis, b.vectors[basis], b.prime)
        key = change.tobytes()
        if key not in seen:
            seen.add(key)
            yield change


def _extend(
    search: _Search, target: int, change: NDArray[np.int64], thorough: bool
) -> Isomorphism | None:
    """Find an isomorphism with a given affine map.

    If no vertices collide, there is at most one, and it maps the translations
    that the cells of both graphs have in common onto each other. Colliding
    vertices can spoil that. A ladder whose rails swap places from one cell to
    the next is the same graph as a ladder with separate rails, but only every
    second translation of one is a translation of the other. So, larger
    distances are tried as well.

    Parameters
    ----------
    search : _Search
        The nets and the vertex of the first one to start from.
    target : int
        Its image in the second.
    change : numpy.ndarray of shape (r, r)
        Linear part of the affine map.
    thorough : bool
        Whether larger distances than before may be tried.

    Returns
    -------
    Isomorphism or None
        ``None`` if there is none; unless ``thorough``, there might be one
        that needs a larger distance.

    Raises
    ------
    _UndecidedError
        If ``thorough`` and neither of them can be shown.
    """
    a, b = search.a.net, search.b.net
    fractions = _fractions(change, search.a.prime)
    if fractions is None:
        return None
    numerators, denominator = fractions
    if abs(determinant(numerators)) * b.n != denominator ** len(change) * a.n:
        return None  # The densities of the vertices would not match.
    products = _product(search.a.vectors, change, search.a.prime)
    vectors = [tuple(vector) for vector in products.tolist()]
    common = _common_translations(numerators, denominator)
    for multiple in _MULTIPLES:
        if multiple > search.multiple and not thorough:
            return None
        supercell = search.supercell(common * multiple)
        periods = supercell.basis @ numerators // denominator
        images, certain = _spread(search, target, vectors, supercell, periods)
        if images:
            search.multiple = max(multiple, search.multiple)
            return _isomorphism(search, supercell, periods, images)
        if certain:
            return None
        if (
            thorough
            and multiple == 1
            and not _spread(search, target, vectors)[0]
        ):
            return None
    raise _UndecidedError("colliding vertices")


def _fractions(
    matrix: NDArray[np.int64], prime: int
) -> tuple[NDArray[np.int64], int] | None:
    """Find the small common denominator that residues stand for.

    Two fractions with small numerators and denominators are never equal
    modulo the prime, so there is at most one answer.
    """
    largest = (prime - 1) // (2 * _MAX_DENOMINATOR)
    denominators = np.arange(1, _MAX_DENOMINATOR + 1)
    numerators = denominators[:, np.newaxis] * matrix.ravel() % prime
    numerators = np.where(
        numerators > prime // 2, numerators - prime, numerators
    )
    small = (np.abs(numerators) <= largest).all(axis=1)
    if not small.any():
        return None
    k = int(small.argmax())
    return numerators[k].reshape(matrix.shape), k + 1


def _common_translations(
    numerators: NDArray[np.int64], denominator: int
) -> NDArray[np.int64]:
    """Find the integer vectors that a rational matrix maps to such vectors.

    They are the dual lattice of the one that the unit vectors and the columns
    of the matrix generate.

    Returns
    -------
    numpy.ndarray of int, shape (r, r)
        Triangular basis.
    """
    units = denominator * np.eye(len(numerators), dtype=int)
    dual = lattice_basis(np.vstack([units, numerators.T]))
    inverse = adjugate(dual).T
    return lattice_basis(denominator * inverse // determinant(dual))


def _spread(
    search: _Search,
    target: int,
    vectors: list[tuple[int, ...]],
    supercell: _Supercell | None = None,
    periods: NDArray[np.int64] | None = None,
) -> tuple[dict[_Vertex, _Place], bool]:
    """Follow the edges of both nets from one vertex and its image.

    Parameters
    ----------
    search : _Search
        The nets and the vertex of the first one to start from.
    target : int
        Its image in the second net.
    vectors : list of tuple of int
        What the affine map makes of the vector along each half-edge.
    supercell : _Supercell, optional
        The first net in a cell whose translations the isomorphism is assumed
        to preserve. Without it, there is no such assumption, but only the
        surroundings of the first vertex are compared.
    periods : numpy.ndarray of int, shape (r, r)
        Images of the basis of that cell.

    Returns
    -------
    images : dict
        Vertex and cell in the second net for each vertex of the supercell;
        empty if there is no isomorphism.
    certain : bool
        Whether a failure does not depend on the assumption about the
        translations.
    """
    return _Walk(search, vectors, supercell, periods).follow_from(target)


class _Choice(NamedTuple):
    """Where a walk could have gone on, and how much was known then."""

    edge: _Edge
    others: list[int]
    n_done: int
    n_seen: int
    n_waiting: int
    n_images: int
    n_chosen: int


class _Walk:
    """A walk along the edges of both nets at the same time.

    A vertex is its number in the supercell or, if there is no assumption about
    translations, that and its cell. See :func:`_spread` for the parameters.

    A half-edge with several possible images has to wait until everything that
    follows from the last choice is known. So a wrong choice is noticed early,
    however the colliding vertices are joined.
    """

    def __init__(
        self,
        search: _Search,
        vectors: list[tuple[int, ...]],
        supercell: _Supercell | None,
        periods: NDArray[np.int64] | None,
    ) -> None:
        self.search = search
        self.vectors = vectors
        self.origin = (0,) * len(vectors[0])
        # Without a supercell, only these vertices are compared.
        self.region = search.surroundings() if supercell is None else None
        if supercell is None:
            supercell = search.supercell(np.eye(len(vectors[0]), dtype=int))
        self.supercell = supercell
        self.steps = list(map(tuple, supercell.shifts.tolist()))
        self.shifts = self.steps
        if periods is not None:
            shifts = supercell.shifts @ periods
            self.shifts = list(map(tuple, shifts.tolist()))

        self.images: dict[_Vertex, _Place] = {}
        self.chosen: dict[_Edge, int] = {}
        self.certain = True
        # Half-edges to follow, those that wait, and how many of them are done.
        self.agenda: list[_Edge] = []
        self.waiting: list[_Edge] = []
        self.n_seen = self.n_done = 0
        self.choices: list[_Choice] = []

    def follow_from(self, target: int) -> tuple[dict[_Vertex, _Place], bool]:
        """Find the images of all vertices, given that of the first one.

        Returns
        -------
        images : dict
        certain : bool
            See :func:`_spread`.
        """
        root = self.search.root * (
            len(self.supercell.vertices) // self.search.a.net.n
        )
        start = root if self.region is None else (root, self.origin)
        self._enter(start, (target, self.origin))
        while True:
            self.search.spend(1)
            if self.n_seen < len(self.agenda):
                edge = self.agenda[self.n_seen]
                self.n_seen += 1
                options = self._possible_images(*edge)
                if len(options) > 1:
                    self.waiting.append(edge)
                    continue
            elif self.n_done < len(self.waiting):
                edge = self.waiting[self.n_done]
                self.n_done += 1
                options = self._possible_images(*edge)
            else:
                return self.images, True
            if not options:
                if not self.choices:
                    return {}, self.certain
                edge, options = self._go_back()
            if len(options) > 1:
                self._remember(edge, options[1:])
            self._choose(*edge, options[0])

    def _enter(self, vertex: _Vertex, image: _Place) -> None:
        """Set the image of a vertex and plan to follow its edges."""
        self.images[vertex] = image
        if self.region is None or vertex in self.region:
            number = vertex[0] if isinstance(vertex, tuple) else vertex
            first = self.supercell.first
            edges = range(first[number], first[number + 1])
            self.agenda.extend((vertex, h) for h in edges)

    def _head_of(
        self, vertex: _Vertex, h: int
    ) -> tuple[_Vertex, tuple[int, ...]]:
        """Return where a half-edge leads and by how much its cell differs."""
        head = self.supercell.heads[h]
        if isinstance(vertex, tuple):
            return (head, _sum(vertex[1], self.steps[h])), self.origin
        return head, self.shifts[h]

    def _possible_images(self, vertex: _Vertex, h: int) -> list[int]:
        """List the half-edges of b that one of a may be mapped to."""
        search, b = self.search, self.search.b
        half_edge = self.supercell.half_edges[h]
        kind = search.a.kinds[half_edge]
        image, cell = self.images[vertex]
        taken = [
            self.chosen.get((vertex, twin)) for twin in search.twins[half_edge]
        ]
        options = [
            g
            for g in search.leading[image].get(self.vectors[half_edge], ())
            if b.kinds[g] == kind and g not in taken
        ]
        head, shift = self._head_of(vertex, h)
        if head not in self.images:
            return options
        other, other_cell = self.images[head]
        place = (other, _sum(other_cell, shift))
        fitting = [
            g for g in options if (b.heads[g], _sum(cell, b.steps[g])) == place
        ]
        # Without translations, there might be another way.
        if self.region is None and fitting != options:
            self.certain = False
        return fitting

    def _choose(self, vertex: _Vertex, h: int, g: int) -> None:
        """Map a half-edge of a to one of b, and so the vertex at its end."""
        self.chosen[vertex, self.supercell.half_edges[h]] = g
        head, shift = self._head_of(vertex, h)
        if head not in self.images:
            b = self.search.b
            place = _difference(_sum(self.images[vertex][1], b.steps[g]), shift)
            self._enter(head, (b.heads[g], place))

    def _remember(self, edge: _Edge, others: list[int]) -> None:
        """Note what else could be chosen here, and what is known so far."""
        self.choices.append(
            _Choice(
                edge,
                others,
                self.n_done,
                self.n_seen,
                len(self.waiting),
                len(self.images),
                len(self.chosen),
            )
        )

    def _go_back(self) -> tuple[_Edge, list[int]]:
        """Forget what followed from the last choice; return what is left."""
        last = self.choices.pop()
        self.n_done, self.n_seen = last.n_done, last.n_seen
        del self.agenda[last.n_seen :], self.waiting[last.n_waiting :]
        while len(self.images) > last.n_images:
            self.images.popitem()  # the last one
        while len(self.chosen) > last.n_chosen:
            self.chosen.popitem()
        return last.edge, last.others


def _sum(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    """Add two cells."""
    return tuple(map(operator.add, x, y))


def _difference(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    """Subtract two cells."""
    return tuple(map(operator.sub, x, y))


def _isomorphism(
    search: _Search,
    supercell: _Supercell,
    periods: NDArray[np.int64],
    images: dict[_Vertex, _Place],
) -> Isomorphism:
    """Express the result of the search in the cells of both graphs."""
    a, b = search.a.net.component, search.b.net.component
    ordered = [images[k] for k in range(len(supercell.vertices))]
    second = np.array([vertex for vertex, _ in ordered])
    cells = np.array([cell for _, cell in ordered])
    return Isomorphism(
        first=supercell.vertices,
        first_cells=(a.cells[supercell.vertices] + supercell.cells @ a.lattice),
        second=second,
        second_cells=b.cells[second] + cells @ b.lattice,
        first_periods=supercell.basis @ a.lattice,
        second_periods=periods @ b.lattice,
    )


def match_edges(
    first: PeriodicGraph, second: PeriodicGraph, isomorphism: Isomorphism
) -> EdgeMatching:
    """Check an isomorphism and find out which edges correspond.

    This uses nothing but the edges of both graphs. If it returns, then
    different vertices have different images, every edge has an edge as its
    image, and vertices have as many edges as their images. As the second
    graph is connected, nothing of it is left over.

    Parameters
    ----------
    first, second : PeriodicGraph
        The graphs, both connected.
    isomorphism : Isomorphism
        What to check.

    Returns
    -------
    EdgeMatching
        One row for each edge of the first graph and each of the cells that
        ``isomorphism`` distinguishes.

    Raises
    ------
    ValueError
        If it is not an isomorphism.
    """
    map_ = isomorphism
    if len(lattice_basis(map_.second_periods)) < len(map_.first_periods):
        raise ValueError("two translations have the same image")
    for vertices, cells, periods in [
        (map_.first, map_.first_cells, map_.first_periods),
        (map_.second, map_.second_cells, map_.second_periods),
    ]:
        if len(_numbered(vertices, cells, periods)) < len(vertices):
            raise ValueError("two vertices have the same image")
    degrees = [
        np.bincount(graph.ends.ravel(), minlength=graph.n_vertices)
        for graph in (first, second)
    ]
    if (degrees[0][map_.first] != degrees[1][map_.second]).any():
        raise ValueError("a vertex and its image have different edges")

    edges, tails, heads, moves = edge_rows(first, map_)
    near_cells = map_.second_cells[tails]
    far_cells = map_.second_cells[heads] + moves @ map_.second_periods

    # An edge can be read from either end, so it is looked up the way that
    # comes first in sorted order.
    known: dict[tuple, list[tuple[int, bool]]] = {}
    for edge, key in enumerate(
        zip(
            *second.ends.T.tolist(),
            map(tuple, second.images.tolist()),
            strict=True,
        )
    ):
        key, reverse = _sorted_ends(*key)
        known.setdefault(key, []).append((edge, reverse))
    periods = lattice_basis(map_.second_periods)
    near, far = (
        list(map(tuple, reduce_modulo(cells, periods)[0].tolist()))
        for cells in (near_cells, far_cells)
    )
    used: Counter[tuple] = Counter()
    matched = np.empty(len(edges), dtype=int)
    flipped = np.empty(len(edges), dtype=bool)
    for k, ends in enumerate(
        zip(
            map_.second[tails].tolist(),
            map_.second[heads].tolist(),
            map(tuple, (far_cells - near_cells).tolist()),
            strict=True,
        )
    ):
        key, reverse = _sorted_ends(*ends)
        place = (key, far[k] if reverse else near[k])
        parallel = known.get(key, [])
        if used[place] == len(parallel):
            raise ValueError("an edge has no image")
        matched[k], other_way = parallel[used[place]]
        flipped[k] = reverse != other_way
        used[place] += 1
    return EdgeMatching(
        first=edges,
        first_cells=map_.first_cells[tails],
        second=matched,
        second_cells=np.where(flipped[:, np.newaxis], far_cells, near_cells),
        flipped=flipped,
    )


def edge_rows(
    graph: PeriodicGraph, isomorphism: Isomorphism
) -> tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]
]:
    """List the edges of the first graph between the rows of an isomorphism.

    Parameters
    ----------
    graph : PeriodicGraph
        The first graph.
    isomorphism : Isomorphism
        Its rows.

    Returns
    -------
    edges : numpy.ndarray of int, shape (k,)
        Every edge, once for each row that holds its first end.
    tails, heads : numpy.ndarray of int, shape (k,)
        Rows of its first and second end.
    moves : numpy.ndarray of int, shape (k, r)
        By how many periods the second end has to be moved from its row.

    Raises
    ------
    ValueError
        If no row holds the second end of an edge.
    """
    map_ = isomorphism
    rows = _numbered(map_.first, map_.first_cells, map_.first_periods)
    by_vertex = np.argsort(map_.first, kind="stable")
    starts = np.searchsorted(map_.first[by_vertex], graph.ends[:, 0])
    counts = np.bincount(map_.first, minlength=graph.n_vertices)
    counts = counts[graph.ends[:, 0]]
    edges = np.repeat(np.arange(graph.n_edges), counts)
    offsets = np.arange(len(edges)) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    tails = by_vertex[starts[edges] + offsets]
    far_cells = map_.first_cells[tails] + graph.images[edges]
    residues = reduce_modulo(far_cells, lattice_basis(map_.first_periods))[0]
    try:
        heads = np.array(
            [
                rows[key]
                for key in zip(
                    graph.ends[edges, 1].tolist(),
                    map(tuple, residues.tolist()),
                    strict=True,
                )
            ],
            dtype=int,
        )
    except KeyError:
        raise ValueError("a vertex has no image") from None
    moves = coordinates(far_cells - map_.first_cells[heads], map_.first_periods)
    return edges, tails, heads, moves


def _numbered(
    vertices: NDArray[np.int64],
    cells: NDArray[np.int64],
    periods: NDArray[np.int64],
) -> dict[tuple[int, tuple[int, ...]], int]:
    """Number vertices, those that differ by a period being the same."""
    residues = reduce_modulo(cells, lattice_basis(periods))[0]
    keys = zip(vertices.tolist(), map(tuple, residues.tolist()), strict=True)
    return {key: k for k, key in enumerate(keys)}


def _sorted_ends(
    start: int, stop: int, step: tuple[int, ...]
) -> tuple[tuple[int, int, tuple[int, ...]], bool]:
    """Read an edge the way that sorts first; tell if that is backwards."""
    forward = (start, stop, step)
    backward = (stop, start, tuple(-x for x in step))
    return min(forward, backward), backward < forward
