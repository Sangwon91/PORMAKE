"""Tests for periodic graphs and the pieces they consist of."""

import numpy as np
import pytest
from sympy import Matrix

from pormake.nets.periodic_graph import PeriodicGraph, components, coordinates

AXES = np.eye(3, dtype=int)
# A change of cell that keeps the lattice and makes it hard to recognize.
SKEWED = np.array([[1, 40, 0], [0, 1, -30], [0, 0, 1]]) @ np.array(
    [[1, 0, 0], [25, 1, 0], [-7, 60, 1]]
)


def one_vertex(vectors):
    """Return a graph whose only vertex is joined to its images."""
    return PeriodicGraph(1, np.zeros((len(vectors), 2)), vectors)


def spans_same_lattice(first, second):
    """Tell whether each basis has integer coordinates in the other."""
    first, second = (Matrix(basis.tolist()).T for basis in (first, second))
    return all(
        all(value.is_integer for value in b.gauss_jordan_solve(a)[0])
        for a, b in [(first, second), (second, first)]
    )


def test_pieces_keep_their_numbers():
    # A chain along b through the vertices 0 and 2, a molecule 1-3, and a
    # single vertex 4.
    graph = PeriodicGraph(
        5,
        [[0, 2], [3, 1], [2, 0]],
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    )
    chain, molecule, vertex = components(graph)
    assert chain.vertices.tolist() == [0, 2]
    assert chain.edges.tolist() == [0, 2]
    assert chain.graph.ends.tolist() == [[0, 1], [1, 0]]
    assert chain.periodicity == 1
    assert np.abs(chain.lattice).tolist() == [[0, 1, 0]]
    assert molecule.vertices.tolist() == [1, 3]
    assert molecule.periodicity == 0
    assert molecule.cells.tolist() == [[0, 0, 0], [-1, 0, 0]]
    assert (vertex.graph.n_vertices, vertex.graph.n_edges) == (1, 0)
    assert vertex.copies == 1


@pytest.mark.parametrize(
    "vectors, periodicity, copies",
    [
        (AXES, 3, 1),
        (2 * AXES, 3, 8),
        ([[1, 1, 0], [1, -1, 0], [0, 0, 1]], 3, 2),
        ([[1, 0, 0], [0, 3, 0]], 2, 3),
        ([[2, 2, 0]], 1, 2),
        ([[2, 2, 0], [3, 3, 0]], 1, 1),
    ],
)
@pytest.mark.parametrize("change", [AXES, SKEWED])
def test_copies_do_not_depend_on_the_cell(vectors, periodicity, copies, change):
    vectors = np.array(vectors) @ change
    (piece,) = components(one_vertex(vectors))
    assert piece.periodicity == periodicity
    assert piece.copies == copies
    if len(vectors) == periodicity:
        assert spans_same_lattice(piece.lattice, vectors)


def test_the_lattice_of_a_skewed_cell_gets_a_short_basis():
    (piece,) = components(one_vertex(AXES @ SKEWED))
    # In terms of the edges, no vector of the basis needs more than one step.
    steps = coordinates(piece.lattice, SKEWED)
    assert np.abs(steps).sum(axis=1).tolist() == [1, 1, 1]


# In a web browser, integers have 32 bits unless a dtype says otherwise.
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("rank", [1, 2, 3])
def test_coordinates_are_exact(rank, dtype):
    basis = SKEWED[:rank]
    given = np.random.default_rng(3).integers(-9, 9, (20, rank))
    found = coordinates((given @ basis).astype(dtype), basis.astype(dtype))
    assert found.tolist() == given.tolist()


def test_cells_put_a_copy_together():
    # Two copies of one net share a cell; a lattice vector maps them onto
    # each other.
    graph = PeriodicGraph(
        2,
        [[0, 1], [0, 1], [0, 1], [0, 1]],
        [[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]],
    )
    (piece,) = components(graph)
    assert piece.copies == 2
    steps = (
        piece.cells[graph.ends[:, 0]]
        + graph.images
        - piece.cells[graph.ends[:, 1]]
    )
    coordinates = steps @ np.linalg.inv(piece.lattice)
    assert np.allclose(coordinates, np.rint(coordinates))


def test_parallel_edges_and_loops_count_as_steps_once():
    graph = PeriodicGraph(
        2,
        [[0, 1], [1, 0], [0, 0]],
        [[1, 0, 0], [-1, 0, 0], [0, 0, 1]],
    )
    assert graph.n_edges == 3
    assert graph.shell_sizes(2).tolist() == [[3, 4], [1, 2]]


def test_shells_of_many_vertices_are_counted_in_parts():
    n = 250
    ring = PeriodicGraph(
        n,
        np.column_stack([np.arange(n), (np.arange(n) + 1) % n]),
        np.outer(np.arange(n) == n - 1, [0, 0, 1]),
    )
    assert ring.shell_sizes(3).tolist() == [[2, 2, 2]] * n
    assert ring.shell_sizes(3, np.array([7])).tolist() == [[2, 2, 2]]


@pytest.mark.parametrize(
    "ends, images, message",
    [
        ([[0, 2]], [[0, 0, 0]], "not in 0 ... 1"),
        ([[0, 1]], [], "1 pairs of ends, but 0 images"),
        ([[0, 1]], [[0, 0]], r"shape \(m, 3\)"),
        ([[0, 1]], [[0.5, 0, 0]], "images must be integers"),
        ([[0, 1], [1, 1]], [[0, 0, 0]] * 2, "edge 1 joins vertex 1 to itself"),
    ],
)
def test_impossible_edges_are_refused(ends, images, message):
    with pytest.raises(ValueError, match=message):
        PeriodicGraph(2, ends, images)


def test_a_graph_does_not_change_with_the_arrays_it_was_made_from():
    ends = np.array([[0, 1]])
    graph = PeriodicGraph(2, ends, [[0, 0, 0]])
    ends[:] = 0
    assert graph.ends.tolist() == [[0, 1]]
    with pytest.raises(ValueError, match="read-only"):
        graph.images[0, 0] = 1


def test_shells_that_cannot_be_numbered_are_refused():
    with pytest.raises(ValueError, match="less skewed cell"):
        one_vertex(AXES * 10**6).shell_sizes(10)
