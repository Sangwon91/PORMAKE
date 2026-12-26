"""Put every vertex of a net at the center of its neighbors, modulo a prime.

:mod:`~pormake.database.graph_isomorphism` says why nets are compared like this.
"""

import numpy as np
from numpy.typing import NDArray

from ..nets.periodic_graph import Component

# Products of two residues must fit into 64 bits. The later ones are for
# graphs whose equations have no solution modulo the first.
_PRIMES = (2**31 - 1, 2**31 - 19, 2**31 - 61)

# Neighborhoods up to this distance are compared before any search.
_ROUNDS = 8


class SearchLimitError(Exception):
    """The search was stopped before it could decide."""


class LatticeNet:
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


class PlacedNet:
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

    def __init__(self, net: LatticeNet, prime: int) -> None:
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
        squares = multiply(weighted.T, self.vectors, prime)
        metric = invert(squares, prime) * int(net.counts.sum()) % prime
        duals = multiply(self.vectors, metric, prime)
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


def place_nets(a: LatticeNet, b: LatticeNet) -> tuple[PlacedNet, PlacedNet]:
    """Place two nets modulo the same prime."""
    for prime in _PRIMES:
        try:
            return PlacedNet(a, prime), PlacedNet(b, prime)
        except ZeroDivisionError:
            continue
    raise SearchLimitError("the equilibrium placement cannot be computed")


def _equilibrium(net: LatticeNet, prime: int) -> NDArray[np.int64]:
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
        inverse = invert_number(int(matrix[k, k]), prime)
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
        known = multiply(row[np.newaxis], solution[others], prime)[0]
        solution[k] = (value - known) % prime
    return solution


def invert_number(value: int, prime: int) -> int:
    """Invert a number modulo a prime."""
    if value % prime == 0:
        raise ZeroDivisionError
    return pow(value, -1, prime)


def invert(matrix: NDArray[np.int64], prime: int) -> NDArray[np.int64]:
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
        inverse = invert_number(rows[k][k], prime)
        rows[k] = [value * inverse % prime for value in rows[k]]
        for i in range(n):
            if i != k:
                factor = rows[i][k]
                rows[i] = [
                    (x - factor * y) % prime
                    for x, y in zip(rows[i], rows[k], strict=True)
                ]
    return np.array([row[n:] for row in rows], dtype=np.int64)


def multiply(
    a: NDArray[np.int64], b: NDArray[np.int64], prime: int
) -> NDArray[np.int64]:
    """Multiply matrices of residues without overflow."""
    products = a[:, :, np.newaxis] * b[np.newaxis] % prime
    product: NDArray[np.int64] = products.sum(axis=1) % prime
    return product


def _colors(net: LatticeNet, lengths: NDArray[np.int64]) -> list[int]:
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
