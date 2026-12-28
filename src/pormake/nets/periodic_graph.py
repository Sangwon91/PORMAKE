"""Graphs that repeat along the vectors of a lattice.

A crystal, a net or a layer has infinitely many vertices, but a
:class:`PeriodicGraph` describes it by the vertices of one unit cell. An edge
is given by the vertices ``i`` and ``j`` it joins and the lattice vector from
the cell of the first to the cell of the second. There are no coordinates, so
nothing here depends on a tolerance.

:func:`components` takes a graph apart. A piece may repeat in fewer directions
than the graph, and only after several cells: two nets that interpenetrate may
well have one vertex per cell between them, because a lattice vector leads from
one to the other. How a piece repeats is told by the closed walks in the cell.
Along each edge that closes a cycle, one arrives at an image of the vertex one
started from, and these lattice vectors generate all translations that map the
piece onto itself.
"""

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..platform.input_checks import check_type

# Shells of how many vertices are counted at once. Bounds the memory.
_ORIGINS_AT_ONCE = 100


@dataclass(frozen=True, eq=False)
class PeriodicGraph:
    """Vertices of one unit cell and the edges that start in it.

    Attributes
    ----------
    n_vertices : int
        Number of vertices per cell. They are numbered from 0.
    ends : numpy.ndarray of int, shape (m, 2)
        The two vertices each edge joins, in any order.
    images : numpy.ndarray of int, shape (m, 3)
        Cell of the second end of each edge relative to that of the first.
        Several edges may join the same two vertices, and an edge may join a
        vertex to its own image in another cell.

    Raises
    ------
    ValueError
        If the arrays do not describe such edges.
    """

    n_vertices: int
    ends: NDArray[np.int64]
    images: NDArray[np.int64]

    if TYPE_CHECKING:
        # The arrays above are made of whatever is given.
        def __init__(
            self, n_vertices: int, ends: ArrayLike, images: ArrayLike
        ) -> None: ...

    def __post_init__(self) -> None:
        """Check the arrays and keep private copies of them."""
        ends = _integers(self.ends, 2, "ends")
        images = _integers(self.images, 3, "images")
        if len(ends) != len(images):
            raise ValueError(
                f"{len(ends)} pairs of ends, but {len(images)} images"
            )
        if ends.size and not 0 <= ends.min() <= ends.max() < self.n_vertices:
            raise ValueError(
                f"an edge ends at a vertex that is not in 0 ... "
                f"{self.n_vertices - 1}"
            )
        loops = (ends[:, 0] == ends[:, 1]) & ~images.any(axis=1)
        if loops.any():
            raise ValueError(
                f"edge {loops.argmax()} joins vertex "
                f"{ends[loops.argmax(), 0]} to itself in the same cell"
            )
        object.__setattr__(self, "ends", ends)
        object.__setattr__(self, "images", images)

    @property
    def n_edges(self) -> int:
        """Number of edges per cell."""
        return len(self.ends)

    def subgraph(
        self, vertices: NDArray[np.int64], edges: NDArray[np.int64]
    ) -> "PeriodicGraph":
        """Return some vertices and edges, numbered in the order given.

        Parameters
        ----------
        vertices, edges : numpy.ndarray of int
            What to keep. Both ends of every edge must be among the vertices.

        Returns
        -------
        PeriodicGraph
            The part, on the same lattice.
        """
        numbers = np.full(self.n_vertices, -1)
        numbers[vertices] = np.arange(len(vertices))
        return PeriodicGraph(
            len(vertices), numbers[self.ends[edges]], self.images[edges]
        )

    def without_parallel_edges(self) -> "PeriodicGraph":
        """Return the graph with one edge where several join two vertices.

        The first of them stays. The vertices keep their numbers.
        """
        ends, images = self.ends, self.images
        # An edge read from its other end is the same edge.
        rows = np.column_stack([ends, images])
        backward = np.column_stack([ends[:, ::-1], -images])
        different = rows != backward
        first = different.argmax(axis=1)[:, np.newaxis]
        swap = np.take_along_axis(rows > backward, first, axis=1)
        rows = np.where(swap, backward, rows)
        kept = np.sort(np.unique(rows, axis=0, return_index=True)[1])
        return self.subgraph(np.arange(self.n_vertices), kept)

    def shell_sizes(
        self, shells: int, origins: NDArray[np.int64] | None = None
    ) -> NDArray[np.int64]:
        """Count the vertices at each distance from some vertices.

        Parameters
        ----------
        shells : int
            Number of shells to count. The first holds the neighbors.
        origins : numpy.ndarray of int, optional
            Vertices to start from; all of them by default.

        Returns
        -------
        numpy.ndarray of int, shape (number of origins, shells)
            The coordination sequence of each origin.
        """
        if origins is None:
            origins = np.arange(self.n_vertices)
        counts = [
            self._shell_sizes(shells, origins[k : k + _ORIGINS_AT_ONCE])
            for k in range(0, len(origins), _ORIGINS_AT_ONCE)
        ]
        return np.concatenate([np.empty((0, shells), dtype=np.int64), *counts])

    def _shell_sizes(
        self, shells: int, origins: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """Count the shells around all origins at the same time."""
        n = self.n_vertices
        reach = shells * int(np.abs(self.images).max(initial=0)) + 1
        base = 2 * reach + 1
        # A vertex of the infinite graph is one integer: the origin its shell
        # grows from, its cell and its index. Adding a constant follows an
        # edge.
        strides = np.array([base * base, base, 1], dtype=np.int64) * n
        starts, stops = self.ends.T
        jumps = self.images @ strides
        tails = np.concatenate([starts, stops])
        steps = np.concatenate([stops - starts + jumps, starts - stops - jumps])
        order = np.argsort(tails, kind="stable")
        degrees = np.bincount(tails, minlength=n)
        # Pad short rows with a repeated step, which adds no new vertex.
        rows = np.cumsum(degrees) - degrees
        columns = np.arange(degrees.max(initial=0))
        padded = np.minimum(columns, np.maximum(degrees, 1)[:, np.newaxis] - 1)
        table = steps[order][rows[:, np.newaxis] + padded]

        block = base**3 * n
        if block * len(origins) > np.iinfo(np.int64).max:
            raise ValueError(
                "the edges reach too many cells away to count shells; choose "
                "a less skewed cell"
            )
        shell = (
            np.arange(len(origins), dtype=np.int64) * block
            + reach * strides.sum()
            + origins
        )
        previous = np.empty(0, dtype=np.int64)
        sizes = []
        for _ in range(shells):
            reached = np.unique(shell[:, np.newaxis] + table[shell % n])
            # Neighbors of a shell lie in it, before it or after it.
            reached = np.setdiff1d(reached, previous, assume_unique=True)
            reached = np.setdiff1d(reached, shell, assume_unique=True)
            previous, shell = shell, reached
            sizes.append(np.bincount(shell // block, minlength=len(origins)))
        return np.stack(sizes, axis=1)


@dataclass(frozen=True, eq=False)
class Component:
    """A connected piece of a periodic graph.

    Attributes
    ----------
    vertices, edges : numpy.ndarray of int
        Which vertices and edges of the graph belong to it, in ascending
        order.
    graph : PeriodicGraph
        These alone, in the same order and with the same cell.
    copies : int
        How many separate copies there are per cell. They are images of each
        other under lattice vectors. For a piece that repeats in fewer than
        three directions, copies that lie in different cells along the others
        are not counted.
    lattice : numpy.ndarray of int, shape (periodicity, 3)
        A basis of the lattice vectors that map a copy onto itself, chosen
        short. For a rod it is the direction of the rod.
    cells : numpy.ndarray of int, shape (len(vertices), 3)
        The vertices of one copy: vertex ``k`` of ``graph``, taken from the
        cell ``cells[k]``, belongs to the same copy as all others.
    """

    vertices: NDArray[np.int64]
    edges: NDArray[np.int64]
    graph: PeriodicGraph
    copies: int
    lattice: NDArray[np.int64]
    cells: NDArray[np.int64]

    @property
    def periodicity(self) -> int:
        """In how many directions the piece repeats, 0 to 3."""
        return len(self.lattice)

    @functools.cached_property
    def steps(self) -> NDArray[np.int64]:
        """Images of the edges of ``graph`` in terms of ``lattice``.

        They refer to the vertices of one copy, i.e. those in ``cells``. The
        shape is ``(graph.n_edges, periodicity)``.
        """
        starts, stops = self.graph.ends.T
        return coordinates(
            self.cells[starts] + self.graph.images - self.cells[stops],
            self.lattice,
        )

    def shell_sizes(self, shells: int) -> NDArray[np.int64]:
        """Return ``graph.shell_sizes(shells)``, even for a skewed cell."""
        steps = np.zeros_like(self.graph.images)
        steps[:, : self.periodicity] = self.steps
        return PeriodicGraph(
            self.graph.n_vertices, self.graph.ends, steps
        ).shell_sizes(shells)


def components(graph: PeriodicGraph) -> list[Component]:
    """Take a periodic graph apart into its connected pieces.

    Parameters
    ----------
    graph : PeriodicGraph
        Any graph.

    Returns
    -------
    list of Component
        The pieces, in the order of their first vertices.

    Raises
    ------
    TypeError
        If something else than a graph is given.
    """
    wanted = "a PeriodicGraph, which graph_from_topology makes from a Topology"
    check_type(graph, PeriodicGraph, wanted)
    numbers, cells, cycles = walk(graph)
    pieces = []
    for number in range(numbers.max(initial=-1) + 1):
        vertices = np.flatnonzero(numbers == number)
        edges = np.flatnonzero(numbers[graph.ends[:, 0]] == number)
        basis = lattice_basis(cycles[edges])
        pieces.append(
            Component(
                vertices=vertices,
                edges=edges,
                graph=graph.subgraph(vertices, edges),
                copies=count_cosets(basis),
                lattice=short_basis(basis, cycles[edges]),
                cells=cells[vertices],
            )
        )
    return pieces


def walk(
    graph: PeriodicGraph,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Find what is connected and how it repeats.

    Returns
    -------
    components : numpy.ndarray of shape (n,)
        Number of the connected piece each vertex belongs to.
    cells : numpy.ndarray of shape (n, 3)
        Cell in which a walk from the first vertex of the piece, which is in
        cell 0, reaches each vertex.
    cycles : numpy.ndarray of shape (m, 3)
        Lattice vector between the ends of the cycle that each edge closes
        with a spanning tree. Those of one piece generate all lattice vectors
        along which it repeats.
    """
    neighbors: list[list[tuple[int, NDArray[np.int64]]]] = [
        [] for _ in range(graph.n_vertices)
    ]
    for (i, j), image in zip(graph.ends.tolist(), graph.images, strict=True):
        neighbors[i].append((j, image))
        neighbors[j].append((i, -image))
    components = np.full(graph.n_vertices, -1)
    # Place every vertex in the cell a walk reaches it in. The edges the
    # walks did not use close cycles, which end where they began or in
    # another cell.
    cells = np.zeros((graph.n_vertices, 3), dtype=np.int64)
    for number, origin in enumerate(iter(lambda: _first(components), -1)):
        components[origin] = number
        reached = [origin]
        for i in reached:
            for j, image in neighbors[i]:
                if components[j] < 0:
                    components[j] = number
                    cells[j] = cells[i] + image
                    reached.append(j)
    starts, stops = graph.ends.T
    return components, cells, cells[starts] + graph.images - cells[stops]


def _first(components: NDArray[np.int64]) -> int:
    """Return the first vertex without a number, or -1."""
    left = np.flatnonzero(components < 0)
    return int(left[0]) if len(left) else -1


def lattice_basis(vectors: NDArray[np.int64]) -> NDArray[np.int64]:
    """Reduce integer vectors to a triangular basis of what they span.

    The first component that is not zero is positive in every row and moves to
    the right from row to row.
    """
    left = np.unique(vectors.astype(np.int64), axis=0)
    basis = []
    for axis in range(vectors.shape[1]):
        # Euclid's algorithm on one coordinate of all vectors at once.
        while len(left := left[left.any(axis=1)]):
            size = np.abs(left[:, axis])
            size[size == 0] = np.iinfo(size.dtype).max
            pivot = left[size.argmin()].copy()
            if pivot[axis] == 0:
                break
            left = left - left[:, axis, np.newaxis] // pivot[axis] * pivot
            if not left[:, axis].any():
                basis.append(pivot * np.sign(pivot[axis]))
                break
            left = np.vstack([left, pivot])
    return np.array(basis, dtype=np.int64).reshape(-1, vectors.shape[1])


def count_cosets(basis: NDArray[np.int64]) -> int:
    """Count the lattice points per point of the sublattice with this basis.

    Only points in the span of the sublattice count. Their number is the
    greatest common divisor of all minors of the triangular basis.
    """
    if len(basis) == 0:
        return 1
    if len(basis) > 2:
        return int(basis.diagonal().prod())
    minors = basis[0] if len(basis) == 1 else np.cross(*basis)
    return int(np.gcd.reduce(minors))


def reduce_modulo(
    vectors: NDArray[np.int64], basis: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Take multiples of the rows of a triangular basis off integer vectors.

    Parameters
    ----------
    vectors : numpy.ndarray of int, shape (n, d)
        What to reduce.
    basis : numpy.ndarray of int, shape (r, d)
        A basis as returned by :func:`lattice_basis`.

    Returns
    -------
    rest : numpy.ndarray of int, shape (n, d)
        The same for vectors that differ by a vector of the lattice, and 0 for
        vectors of the lattice.
    multiples : numpy.ndarray of int, shape (n, r)
        ``vectors == rest + multiples @ basis``.
    """
    # A basis far from reduced needs products of more than 32 bits.
    rest, basis = vectors.astype(np.int64), basis.astype(np.int64)
    multiples = np.empty((len(vectors), len(basis)), dtype=np.int64)
    for k, row in enumerate(basis):
        axis = np.flatnonzero(row)[0]
        multiples[:, k] = rest[:, axis] // row[axis]
        rest -= multiples[:, k, np.newaxis] * row
    return rest, multiples


def short_basis(
    basis: NDArray[np.int64], cycles: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Choose short vectors as the basis of the lattice of a graph.

    Without coordinates, a vector is short if few steps through the graph lead
    along it. What serves as the squared length is the quadratic form that is
    dual to the sum of the squares of all cycles. It belongs to the graph, so
    the result does not get worse if the unit cell is a skewed one.

    Parameters
    ----------
    basis : numpy.ndarray of int, shape (r, d)
        Triangular basis of the lattice.
    cycles : numpy.ndarray of int, shape (m, d)
        Vectors that generate it, one per edge.

    Returns
    -------
    numpy.ndarray of int, shape (r, d)
        Another basis of the same lattice.
    """
    multiples = reduce_modulo(cycles, basis)[1].astype(object)
    products = adjugate(multiples.T @ multiples)
    basis = basis.astype(object)
    pairs = [
        (i, j) for i in range(len(basis)) for j in range(len(basis)) if i != j
    ]
    shorter = True
    while shorter:
        shorter = False
        for i, j in pairs:
            square = products[j, j]
            if 2 * abs(products[i, j]) > square:
                times = (2 * products[i, j] + square) // (2 * square)
                basis[i] -= times * basis[j]
                products[i] -= times * products[j]
                products[:, i] -= times * products[:, j]
                shorter = True
    return basis.astype(np.int64)


def coordinates(
    vectors: NDArray[np.int64], basis: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Express lattice vectors in a basis of the lattice.

    Parameters
    ----------
    vectors : numpy.ndarray of int, shape (n, d)
        Vectors of the lattice.
    basis : numpy.ndarray of int, shape (r, d)
        Any basis of it.

    Returns
    -------
    numpy.ndarray of int, shape (n, r)
        ``vectors == coordinates @ basis``.
    """
    triangular = lattice_basis(basis)
    change = reduce_modulo(basis, triangular)[1].astype(object)
    multiples = reduce_modulo(vectors, triangular)[1].astype(object)
    if not len(basis):
        return multiples.astype(np.int64)
    # The determinant is 1 or -1, as both are bases of the same lattice.
    inverse = adjugate(change) * determinant(change)
    coordinates: NDArray[np.int64] = (multiples @ inverse).astype(np.int64)
    return coordinates


def adjugate[Integer: (np.int64, np.object_)](
    matrix: NDArray[Integer],
) -> NDArray[Integer]:
    """Return the inverse of a small integer matrix times its determinant.

    Where the numbers may exceed 64 bits, the matrix holds Python integers.
    """
    if len(matrix) < 2:
        return np.ones_like(matrix)
    if len(matrix) == 2:
        (a, b), (c, d) = matrix
        return np.array([[d, -b], [-c, a]], dtype=matrix.dtype)
    x, y, z = matrix
    columns = [_cross(y, z), _cross(z, x), _cross(x, y)]
    return np.array(columns, dtype=matrix.dtype).T


def determinant[Integer: (np.int64, np.object_)](
    matrix: NDArray[Integer],
) -> int:
    """Return the determinant of an integer matrix of one to three rows."""
    return int((matrix[0] * adjugate(matrix)[:, 0]).sum())


def _cross[Integer: (np.int64, np.object_)](
    x: NDArray[Integer], y: NDArray[Integer]
) -> list[int]:
    """Return the cross product of vectors of Python integers."""
    return [x[k - 2] * y[k - 1] - x[k - 1] * y[k - 2] for k in range(3)]


def _integers(values: ArrayLike, width: int, what: str) -> NDArray[np.int64]:
    """Return a read-only integer array of the given width."""
    array = np.asarray(values)
    if array.size == 0:
        array = array.reshape(0, width)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(
            f"{what} must have the shape (m, {width}), not {array.shape}"
        )
    result = array.astype(np.int64)
    if (result != array).any():
        raise ValueError(f"{what} must be integers")
    result.flags.writeable = False
    return result
