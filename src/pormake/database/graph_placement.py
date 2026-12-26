"""Give a periodic graph a cell and coordinates.

A graph that was taken from a crystal has both, but the cell may not be one
that :class:`~pormake.nets.topology.Topology` can use: layers have to repeat along
``a`` and ``b`` and rods along ``c``. :func:`standard_cell` finds another cell
of the same lattice then.

A graph without coordinates is drawn by :func:`place`. Every vertex goes to the
center of its neighbors, and the cell becomes the one in which the edges point
in all directions evenly. This is the most symmetric way to draw a net. Some
nets have vertices that would get the same place, though. They are pushed
apart, because building blocks could not be put there.
"""

import itertools

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.sparse import coo_array
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from ..nets.net import SPACING
from ..nets.periodic_graph import (
    PeriodicGraph,
    adjugate,
    determinant,
    lattice_basis,
    walk,
)

# The root mean square length of the edges at equilibrium is 1. Vertices closer
# than the first number have to be pushed apart. For this, those closer than
# the second one repel each other.
_TOO_CLOSE = 0.3
_FREE_DISTANCE = 0.9

# So many vertices repel each one at most, the nearest ones. It bounds the
# memory if all vertices are at the same place.
_MAX_CONTACTS = 50

# Pushing vertices apart is tried with more and more noise. Without any, the
# drawing stays symmetric, but vertices at the same place stay together.
_NOISE = (0.0, 0.03, 0.1, 0.3)
_MAX_ITERATIONS = 300

# Places tried for each further piece of a graph.
_OFFSETS = 200


def standard_cell(
    graph: PeriodicGraph, cell: NDArray[np.float64] | None = None
) -> NDArray[np.int64]:
    """Find a cell whose vectors are those along which a graph repeats.

    Parameters
    ----------
    graph : PeriodicGraph
        A graph that repeats in at least one direction.
    cell : numpy.ndarray of shape (3, 3), optional
        Cell vectors, one per row. With them, the result is a right-handed cell
        with short vectors.

    Returns
    -------
    numpy.ndarray of int, shape (3, 3)
        The new cell vectors in terms of the old ones. A net keeps its cell. A
        layer repeats along the first two vectors, a rod along the third.

    Raises
    ------
    ValueError
        If the graph does not repeat.
    """
    lattice = lattice_basis(walk(graph)[2])
    match len(lattice):
        case 0:
            raise ValueError("the graph is finite and has no cell")
        case 1:
            repeating = [2]
        case 2:
            repeating = [0, 1]
        case _:
            repeating = [0, 1, 2]
    others = [k for k in range(3) if k not in repeating]
    basis = np.eye(3, dtype=int)
    if lattice[:, others].any():
        # What is orthogonal to the normals of a layer is the layer.
        normals = _orthogonal(lattice)[len(lattice) :]
        basis[[*others, *repeating]] = _orthogonal(normals)
        if cell is not None:
            basis = _shortened(basis, cell @ cell.T, repeating)
    if cell is not None and np.linalg.det(basis @ cell) < 0:
        if others:
            basis[others[0]] *= -1
        else:
            basis = -basis
    return basis


def _orthogonal(vectors: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return a basis of all integer vectors that ends with orthogonal ones.

    The last rows are a basis of all integer vectors that are orthogonal to
    the given ones.
    """
    units = np.eye(3, dtype=int)
    rows = lattice_basis(np.hstack([units @ vectors.T, units]))
    basis: NDArray[np.int64] = rows[:, len(vectors) :]
    return basis


def _shortened(
    basis: NDArray[np.int64], metric: NDArray[np.float64], repeating: list[int]
) -> NDArray[np.int64]:
    """Subtract vectors of a basis from each other while this shortens them.

    Parameters
    ----------
    basis : numpy.ndarray of int, shape (3, 3)
        Vectors, one per row.
    metric : numpy.ndarray of shape (3, 3)
        Metric tensor to which they refer.
    repeating : list of int
        Rows that may only change by each other.
    """
    basis = basis.copy()
    pairs = [
        (i, j)
        for i, j in itertools.permutations(range(3), 2)
        if j in repeating or i not in repeating
    ]
    shorter = True
    while shorter:
        shorter = False
        for i, j in pairs:
            times = round(
                float(basis[i] @ metric @ basis[j])
                / float(basis[j] @ metric @ basis[j])
            )
            changed = basis[i] - times * basis[j]
            old, new = (float(v @ metric @ v) for v in (basis[i], changed))
            if new < old * (1 - 1e-9):
                basis[i] = changed
                shorter = True
    return basis


def in_cell(graph: PeriodicGraph, basis: NDArray[np.int64]) -> PeriodicGraph:
    """Describe a graph in another cell of the same lattice.

    Parameters
    ----------
    graph : PeriodicGraph
        The graph.
    basis : numpy.ndarray of int, shape (3, 3)
        The new cell vectors in terms of the old ones.
    """
    inverse = adjugate(basis) * determinant(basis)
    return PeriodicGraph(graph.n_vertices, graph.ends, graph.images @ inverse)


def place(
    graph: PeriodicGraph,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Draw a graph.

    Parameters
    ----------
    graph : PeriodicGraph
        A graph that repeats in at least one direction. It may have several
        pieces. How they are entangled is not part of a graph, so they are
        just put where they do not touch.

    Returns
    -------
    basis : numpy.ndarray of int, shape (3, 3)
        The cell vectors of the drawing in terms of those of the graph; see
        :func:`standard_cell`.
    cell : numpy.ndarray of shape (3, 3)
        The cell vectors themselves. Edges have about unit length.
    positions : numpy.ndarray of shape (n, 3)
        Fractional coordinates in this cell, to which the images of
        ``in_cell(graph, basis)`` refer.

    Raises
    ------
    ValueError
        If the graph does not repeat, or some vertices cannot be kept apart.
    """
    basis = standard_cell(graph)
    graph = in_cell(graph, basis)
    pieces, cells, cycles = walk(graph)
    positions = _equilibrium(graph, pieces, cells)
    change, cell = _even_cell(graph, positions, cycles)
    graph = in_cell(graph, change)
    places = positions @ np.linalg.inv(change) @ cell
    places = _separated(places, cell, pieces)
    if _closest(places, cell) < _TOO_CLOSE:
        # Every vertex needs room: as much as in pcu, the volume 1.
        swelling = max(1.0, len(places) / np.linalg.det(cell)) ** (1 / 3)
        cell = swelling * cell
        places = _pushed_apart(graph, swelling * places, cell)
    return change @ basis, cell, places @ np.linalg.inv(cell)


def _equilibrium(
    graph: PeriodicGraph, pieces: NDArray[np.int64], cells: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Put every vertex at the center of its neighbors.

    The first vertex of every piece is at the origin.
    """
    n = graph.n_vertices
    starts, stops = graph.ends.T
    steps = (cells[starts] + graph.images - cells[stops]).astype(float)
    right = np.zeros((n, 3))
    np.add.at(right, starts, steps)
    np.add.at(right, stops, -steps)
    rows = np.concatenate([starts, stops, starts, stops])
    columns = np.concatenate([starts, stops, stops, starts])
    values = np.repeat([1.0, -1.0], 2 * graph.n_edges)
    matrix = coo_array((values, (rows, columns)), shape=(n, n)).tocsr()
    free = np.ones(n, dtype=bool)
    free[np.unique(pieces, return_index=True)[1]] = False
    positions = np.zeros((n, 3))
    if free.any():
        solved = spsolve(matrix[free][:, free].tocsc(), right[free])
        positions[free] = solved.reshape(-1, 3)
    # Back from the vertices of one copy to those in cell 0.
    return positions - cells


def _even_cell(
    graph: PeriodicGraph,
    positions: NDArray[np.float64],
    cycles: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Find the cell in which the edges point in all directions evenly.

    Returns
    -------
    change : numpy.ndarray of int, shape (3, 3)
        The new cell vectors in terms of those of the graph.
    cell : numpy.ndarray of shape (3, 3)
        The new cell vectors.
    """
    starts, stops = graph.ends.T
    vectors = positions[stops] + graph.images - positions[starts]
    repeating = np.flatnonzero(cycles.any(axis=0)).tolist()
    # Vectors with the metric tensor M have the sum of squares V^T V @ M along
    # the axes. It is a multiple of the unit matrix if M is the inverse.
    squares = vectors[:, repeating].T @ vectors[:, repeating]
    metric = np.eye(3) * SPACING**2
    metric[np.ix_(repeating, repeating)] = (
        np.linalg.inv(squares) * graph.n_edges / len(repeating)
    )
    change = np.eye(3, dtype=int)
    if len(repeating) > 1:
        shortened = _shortened(change, metric, repeating)
        change[repeating] = shortened[repeating]
    # Rows whose scalar products are the metric tensor.
    return change, np.linalg.cholesky(change @ metric @ change.T)


def _separated(
    places: NDArray[np.float64],
    cell: NDArray[np.float64],
    pieces: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Move the pieces of a graph relative to each other to avoid contacts."""
    places = places.copy()
    rng = np.random.default_rng(0)
    for piece in range(1, pieces.max() + 1):
        moving, fixed = pieces == piece, pieces < piece
        offsets = rng.random((_OFFSETS, 3)) @ cell
        tree = _tree(places[fixed], cell)
        nearest = [
            tree.query(_wrapped(places[moving] + offset, cell))[0].min()
            for offset in offsets
        ]
        places[moving] += offsets[int(np.argmax(nearest))]
    return places


def _wrapped(
    places: NDArray[np.float64], cell: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Move points into the cell."""
    fractional = places @ np.linalg.inv(cell)
    return (fractional - np.floor(fractional)) @ cell


def _tree(places: NDArray[np.float64], cell: NDArray[np.float64]) -> cKDTree:
    """Index points and their images within unit distance of the cell.

    Image ``k`` of point ``i`` has the number ``k * len(places) + i``.
    """
    heights = 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    counts = np.ceil(1 / heights).astype(int)
    images = np.array(
        list(itertools.product(*(range(-c, c + 1) for c in counts)))
    )
    copies = _wrapped(places, cell) + (images @ cell)[:, np.newaxis]
    return cKDTree(copies.reshape(-1, 3))


def _closest(places: NDArray[np.float64], cell: NDArray[np.float64]) -> float:
    """Return the shortest distance between two points, images included.

    It is right if it is less than 1.
    """
    # The nearest point of the tree is the point itself.
    distances, _ = _tree(places, cell).query(_wrapped(places, cell), k=2)
    return float(distances[:, 1].min())


def _contacts(
    places: NDArray[np.float64], cell: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Find the pairs of points, images included, that repel each other.

    Returns
    -------
    first, second : numpy.ndarray of int, shape (k,)
        The points. Every pair is listed twice.
    vectors : numpy.ndarray of shape (k, 3)
        Vector from the first to the second.
    """
    tree = _tree(places, cell)
    origins = _wrapped(places, cell)
    k = min(_MAX_CONTACTS + 1, tree.n)
    distances, found = tree.query(
        origins, k=k, distance_upper_bound=_FREE_DISTANCE
    )
    # The nearest point is the point itself, and missing ones are infinite.
    first, column = np.nonzero(np.isfinite(distances[:, 1:]))
    second = found[first, column + 1]
    return (
        first,
        second % len(places),
        tree.data[second] - origins[first],
    )


def _pushed_apart(
    graph: PeriodicGraph, places: NDArray[np.float64], cell: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Move colliding vertices apart.

    Edges act as springs of unit length, and vertices that are close repel
    each other.

    Raises
    ------
    ValueError
        If some vertices stay too close.
    """
    starts, stops = graph.ends.T
    offsets = graph.images @ cell

    def energy(flat: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        points = flat.reshape(-1, 3)
        edges = points[stops] - points[starts] + offsets
        first, second, away = _contacts(points, cell)
        total = 0.0
        gradient = np.zeros_like(points)
        for i, j, vectors, length, weight in (
            (starts, stops, edges, 1.0, 1.0),
            # Every contact is listed twice.
            (first, second, away, _FREE_DISTANCE, 0.5),
        ):
            distances = np.linalg.norm(vectors, axis=1)
            excess = distances - length
            total += weight * (excess**2).sum()
            force = 2 * weight * excess / np.maximum(distances, 1e-9)
            force = force[:, np.newaxis] * vectors
            np.add.at(gradient, i, -force)
            np.add.at(gradient, j, force)
        return total, gradient.ravel()

    rng = np.random.default_rng(0)
    for noise in _NOISE:
        start = places + noise * rng.normal(size=places.shape)
        result = minimize(
            energy,
            start.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": _MAX_ITERATIONS},
        )
        moved: NDArray[np.float64] = result.x.reshape(-1, 3)
        if _closest(moved, cell) >= _TOO_CLOSE:
            return moved
    raise ValueError("found no way to draw the graph with separate vertices")
