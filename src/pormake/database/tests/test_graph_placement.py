"""Tests for drawing periodic graphs."""

from types import SimpleNamespace

import numpy as np
import pytest
from net_tools import disguised, skewed

from pormake.database import graph_placement
from pormake.database.graph_placement import in_cell, place, standard_cell
from pormake.nets.periodic_graph import PeriodicGraph, components, walk

PCU = PeriodicGraph(1, [[0, 0]] * 3, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
DIA = PeriodicGraph(
    2, [[0, 1]] * 4, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
)
SRS = PeriodicGraph(
    4,
    [[0, 1], [0, 2], [0, 3], [1, 2], [2, 3], [3, 1]],
    [[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
)
HCB = PeriodicGraph(2, [[0, 1]] * 3, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
LADDER = PeriodicGraph(
    2, [[0, 0], [1, 1], [0, 1]], [[1, 0, 0], [1, 0, 0], [0, 0, 0]]
)


def edge_vectors(graph, cell, positions):
    """Return the vector along each edge."""
    starts, stops = graph.ends.T
    return (positions[stops] - positions[starts] + graph.images) @ cell


def shortest_distance(cell, positions):
    """Return the distance between the closest two vertices, images included."""
    images = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    distances = [
        np.linalg.norm((positions - p + image) @ cell, axis=1)
        for p in positions
        for image in images
    ]
    distances = np.array(distances)
    return distances[distances > 1e-9].min(), (distances <= 1e-9).sum()


def drawn(graph):
    """Draw a graph; return it in the new cell, the cell and the positions."""
    basis, cell, positions = place(graph)
    assert round(np.linalg.det(basis)) in (1, -1)
    assert np.linalg.det(cell) > 0
    return in_cell(graph, basis), cell, positions


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("graph", [PCU, DIA, SRS], ids=["pcu", "dia", "srs"])
def test_nets_get_their_most_symmetric_shape(graph, seed):
    graph = disguised(graph, np.random.default_rng(seed))
    graph, cell, positions = drawn(graph)
    vectors = edge_vectors(graph, cell, positions)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-9)
    # The angles between the edges at the first vertex.
    out = [
        sign * v
        for ends, v in zip(graph.ends, vectors, strict=True)
        for end, sign in zip(ends, (1, -1), strict=True)
        if end == 0
    ]
    cosines = np.round(np.array(out) @ np.array(out).T, 9)
    others = cosines[~np.eye(len(out), dtype=bool)]
    expected = {6: {0, -1}, 4: {-0.333333333}, 3: {-0.5}}[len(out)]
    assert set(others.tolist()) == expected


@pytest.mark.parametrize("seed", range(5))
def test_layers_repeat_along_a_and_b(seed):
    graph = disguised(HCB, np.random.default_rng(seed))
    graph, cell, positions = drawn(graph)
    assert not walk(graph)[2][:, 2].any()
    lengths = np.linalg.norm(edge_vectors(graph, cell, positions), axis=1)
    np.testing.assert_allclose(lengths, 1, atol=1e-9)
    assert abs(cell[0] @ cell[1]) == pytest.approx(1.5)
    np.testing.assert_allclose(cell[:2] @ cell[2], 0, atol=1e-9)
    assert np.linalg.norm(cell[2]) == pytest.approx(10)


@pytest.mark.parametrize("seed", range(5))
def test_rods_repeat_along_c(seed):
    # Both rails of the ladder would be on the same line.
    graph, cell, positions = drawn(
        disguised(LADDER, np.random.default_rng(seed))
    )
    assert not walk(graph)[2][:, :2].any()
    distance, same = shortest_distance(cell, positions)
    assert distance > 0.3
    assert same == graph.n_vertices


def test_a_restart_perturbs_the_draw_only_by_the_requested_noise(monkeypatch):
    """A failed drawing starts again close to the given places."""
    places = np.zeros((2, 3))
    starts = []

    def stuck(energy, start, **options):
        """Leave the two vertices together so every restart is needed."""
        starts.append(start.copy())
        return SimpleNamespace(x=places.ravel())

    monkeypatch.setattr(graph_placement, "minimize", stuck)
    monkeypatch.setattr(graph_placement, "_NOISE", (0, 1e-5, 1e-4))
    with pytest.raises(ValueError, match="separate vertices"):
        graph_placement._pushed_apart(DIA, places, np.eye(3))
    first, *others = starts
    np.testing.assert_array_equal(first, places.ravel())
    for start in others:
        assert 0 < np.linalg.norm(start) < 1e-3


def test_colliding_vertices_are_pushed_apart():
    # Two vertices on every edge of pcu, side by side, and a dangling one.
    ends, images = [[0, 7]], [[0, 0, 0]]
    for k, image in enumerate(np.eye(3, dtype=int).tolist()):
        for middle in (1 + 2 * k, 2 + 2 * k):
            ends += [[0, middle], [middle, 0]]
            images += [[0, 0, 0], image]
    graph, cell, positions = drawn(PeriodicGraph(8, ends, images))
    distance, same = shortest_distance(cell, positions)
    lengths = np.linalg.norm(edge_vectors(graph, cell, positions), axis=1)
    assert same == 8
    assert distance > 0.3 * np.sqrt((lengths**2).mean())
    assert lengths.max() < 3 * lengths.min()


def test_separate_nets_do_not_overlap():
    twice = PeriodicGraph(
        2,
        np.vstack([PCU.ends, PCU.ends + 1]),
        np.vstack([PCU.images, PCU.images]),
    )
    _, cell, positions = drawn(twice)
    distance, same = shortest_distance(cell, positions)
    assert same == 2
    assert distance > 0.5


def test_a_finite_graph_has_no_cell():
    triangle = PeriodicGraph(3, [[0, 1], [1, 2], [2, 0]], [[0, 0, 0]] * 3)
    with pytest.raises(ValueError, match="finite"):
        place(triangle)


def test_crowded_vertices_get_room():
    # In the most even drawing, 24 vertices share the volume of 2 in pcu.
    ends, images = [], []
    for k in range(1, 25):
        for image in np.eye(3, dtype=int)[k % 3 : k % 3 + 2].tolist():
            ends += [[0, k], [k, 0]]
            images += [[0, 0, 0], image]
    _, cell, positions = drawn(PeriodicGraph(25, ends, images))
    distance, same = shortest_distance(cell, positions)
    assert same == 25
    assert distance > 0.3


def test_vertices_that_cannot_be_kept_apart_are_an_error(monkeypatch):
    monkeypatch.setattr("pormake.database.graph_placement._MAX_ITERATIONS", 0)
    monkeypatch.setattr("pormake.database.graph_placement._NOISE", (0.0,))
    with pytest.raises(ValueError, match="separate"):
        place(LADDER)


def test_a_cell_of_a_net_stays_as_it_is():
    cell = np.array([[8.0, 0, 0], [0.5, 9, 0], [1, 2, 10]])
    np.testing.assert_array_equal(standard_cell(DIA, cell), np.eye(3))


@pytest.mark.parametrize("graph", [PCU, HCB, LADDER], ids=["3", "2", "1"])
def test_a_left_handed_cell_becomes_right_handed(graph):
    cell = np.array([[8.0, 0, 0], [0.5, 9, 0], [1, 2, -10]])
    basis = standard_cell(graph, cell)
    assert np.linalg.det(basis @ cell) > 0


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("graph", [HCB, LADDER], ids=["layer", "rod"])
def test_the_cell_of_a_crystal_is_turned_to_the_directions_of_repeat(
    graph, seed
):
    rng = np.random.default_rng(seed)
    cell = np.diag([5.0, 6, 20]) + rng.normal(size=(3, 3))
    change = skewed(rng)
    turned = in_cell(graph, change)
    basis = standard_cell(turned, change @ cell)
    assert round(np.linalg.det(basis)) in (1, -1)
    assert np.linalg.det(basis @ change @ cell) > 0
    repeats = walk(in_cell(turned, basis))[2].any(axis=0).tolist()
    assert repeats == ([1, 1, 0] if graph is HCB else [0, 0, 1])
    # Skewing the cell does not matter, because the short vectors are found.
    shortest = np.linalg.norm(basis @ change @ cell, axis=1)
    assert shortest.max() < 25


def test_another_cell_is_the_same_graph():
    change = skewed(np.random.default_rng(3))
    there = in_cell(SRS, change)
    back = in_cell(there, np.rint(np.linalg.inv(change)).astype(int))
    np.testing.assert_array_equal(back.images, SRS.images)
    (piece,) = components(there)
    np.testing.assert_array_equal(piece.shell_sizes(4)[0], [3, 6, 12, 24])
