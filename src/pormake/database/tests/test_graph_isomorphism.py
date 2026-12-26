"""Tests for the exact comparison of periodic graphs."""

from dataclasses import replace

import numpy as np
import pytest
from net_tools import disguised, graph_of, rcsr_nets

from pormake.database.edge_matching import match_edges
from pormake.database.equilibrium import SearchLimitError
from pormake.database.graph_isomorphism import isomorphisms
from pormake.nets.connectivity import expand
from pormake.nets.periodic_graph import PeriodicGraph, components

SUPERCELLS = [
    np.eye(3, dtype=int),
    np.diag([1, 3, 1]),
    np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 2]]),
]


@pytest.fixture(scope="module")
def graph(database):
    """Return a function that loads a net as a graph, bundled ones first."""

    def load(name):
        if name in database.topology_list:
            return graph_of(expand(database.get_topology(name).net))
        return graph_of(expand(rcsr_nets()[name]))

    return load


def only_piece(graph):
    (piece,) = components(graph)
    return piece


def count_maps(first, second):
    """Check every isomorphism that is found, and count them."""
    n = 0
    for isomorphism in isomorphisms(only_piece(first), only_piece(second)):
        match_edges(first, second, isomorphism)
        n += 1
    return n


def tower(following):
    """Stack rings of vertices.

    Vertex ``k`` of each ring is joined to vertex ``following[k]`` of the next.
    All vertices of a ring get the same place in the equilibrium placement.
    """
    n = len(following)
    ring = [(k, (k + 1) % n) for k in range(n if n > 2 else 1)]
    ends = [*ring, *enumerate(following)]
    images = [[0, 0, 0]] * len(ring) + [[0, 0, 1]] * n
    return PeriodicGraph(n, ends, images)


@pytest.mark.parametrize("supercell", SUPERCELLS)
@pytest.mark.parametrize(
    "name",
    # One vertex per cell, colliding vertices, several kinds of vertices,
    # layers, rods with neighbors at the same place.
    ["pcu", "bcu", "llw-z", "tbo", "hcb", "sdy", "qbb", "qbj"],
)
def test_a_net_is_recognized_in_any_cell(graph, name, supercell):
    net = graph(name)
    other = disguised(net, np.random.default_rng(5), supercell)
    # A supercell of a layer or rod may hold several of them.
    for piece in components(other):
        isomorphism = next(isomorphisms(piece, only_piece(net)))
        match_edges(piece.graph, net, isomorphism)


# How many symmetry operations modulo the lattice of the cell the space group
# has in the International Tables. The plane group of hcb is p6mm.
@pytest.mark.parametrize(
    "name, order",
    [
        ("pcu", 48),  # Pm-3m
        ("dia", 192),  # Fd-3m
        ("srs", 48),  # I4132
        ("qtz", 12),  # P6222
        ("acs", 24),  # P63/mmc
        ("nbo", 96),  # Im-3m
        ("sra", 16),  # Imma
        ("hcb", 12),
    ],
)
def test_a_net_has_the_known_number_of_symmetries(graph, name, order):
    net = graph(name)
    assert count_maps(net, net) == order


def neighbors(graph, vertex):
    """List the neighbors of a vertex of the infinite graph."""
    number, cell = vertex
    found = []
    for (i, j), image in zip(graph.ends.tolist(), graph.images, strict=True):
        if i == number:
            found.append((j, tuple((cell + image).tolist())))
        if j == number:
            found.append((i, tuple((cell - image).tolist())))
    return found


def rings_of(graph, size):
    """Count the closed walks through each vertex that visit none twice."""

    def close(walk):
        for other in neighbors(graph, walk[-1]):
            if len(walk) == size:
                yield other == walk[0]
            elif other not in walk:
                yield from close([*walk, other])

    origin = np.zeros(3, dtype=int)
    return {
        sum(close([(k, tuple(origin.tolist()))]))
        for k in range(graph.n_vertices)
    }


@pytest.mark.parametrize(
    "names, size",
    # There are triangles in hex, but not in bcu, and so on.
    [(("bcu", "hex"), 3), (("lta", "rho"), 6), (("vcn", "vco"), 5)],
)
def test_equal_sequences_do_not_make_equal_nets(graph, names, size):
    first, second = map(graph, names)
    sequences = [
        set(map(tuple, net.shell_sizes(10).tolist())) for net in (first, second)
    ]
    assert sequences[0] == sequences[1]
    assert count_maps(first, second) == count_maps(second, first) == 0
    # An argument that shares no code with the comparison.
    assert rings_of(first, size) != rings_of(second, size)


@pytest.mark.parametrize(
    "names",
    # Names of one net each: from two sources, given twice by RCSR, and with
    # vertices in two colors.
    [("snz", "ecz"), ("cuz", "eye"), ("bph", "raa"), ("sod", "sod-b")],
)
def test_nets_with_several_names_are_found_equal(graph, names):
    assert count_maps(*map(graph, names)) > 0


@pytest.mark.parametrize(
    "following", [[1, 0], [1, 2, 0], [2, 1, 0], [1, 2, 3, 4, 0]]
)
def test_threads_may_change_places(following):
    # Turning each ring by the same amount gives a net without the twist, but
    # the translation from ring to ring is another one.
    # A vertex may go to any place in a ring, and the tower may be upside down.
    n = len(following)
    assert count_maps(tower(range(n)), tower(following)) == 2 * n
    assert count_maps(tower(following), tower(range(n))) == 2 * n


def test_colliding_vertices_are_told_apart():
    # Neighbors in one ring of five are not neighbors in the next one. Every
    # vertex has four edges, and the placement is the same as without that.
    crossed, straight = tower([0, 2, 4, 1, 3]), tower(range(5))
    assert rings_of(crossed, 4) != rings_of(straight, 4)
    assert count_maps(straight, crossed) == 0
    assert count_maps(crossed, straight) == 0


def test_what_the_limits_leave_open_is_an_error():
    # The threads are back in their places after 13 cells.
    turned = tower([*range(1, 13), 0])
    with pytest.raises(SearchLimitError, match="colliding vertices"):
        count_maps(tower(range(13)), turned)
    first, second = map(only_piece, [tower(range(5))] * 2)
    with pytest.raises(SearchLimitError, match="too many"):
        next(isomorphisms(first, second, max_steps=10))


def test_leaves_can_be_exchanged():
    # Two vertices of a chain, with three and two leaves.
    graph = PeriodicGraph(
        7,
        [[0, 1], [1, 0], [0, 2], [0, 3], [0, 4], [1, 5], [1, 6]],
        [[0, 0, 0], [0, 1, 0], *[[0, 0, 0]] * 5],
    )
    other = disguised(graph, np.random.default_rng(1), SUPERCELLS[1])
    assert count_maps(other, graph) == 2
    # The same number of leaves, in another order: 3, 2, 2, 3 per two cells.
    ends = [[0, 1], [1, 2], [2, 3], [3, 0]]
    leaves = [0, 0, 0, 1, 1, 2, 2, 3, 3, 3]
    ends += [[k, n] for n, k in enumerate(leaves, start=4)]
    images = np.zeros((len(ends), 3), dtype=int)
    images[3, 1] = 1
    assert count_maps(PeriodicGraph(14, ends, images), graph) == 0


def test_each_chain_is_followed_to_its_end():
    """Chains side by side do not multiply the number of possibilities."""
    ends, images = [], []
    n = 1
    for direction in np.eye(3, dtype=int).tolist():
        for _ in range(4):
            ends += [[0, n], [n, n + 1], [n + 1, 0]]
            images += [[0, 0, 0], [0, 0, 0], direction]
            n += 2
    ends += [[0, n + k] for k in range(4)]
    images += [[0, 0, 0]] * 4
    first = PeriodicGraph(n + 4, ends, images)
    for seed in range(5):
        second = disguised(first, np.random.default_rng(seed))
        pieces = only_piece(first), only_piece(second)
        isomorphism = next(isomorphisms(*pieces, max_steps=5000))
        match_edges(first, second, isomorphism)


def test_parallel_edges_count():
    single = PeriodicGraph(1, [[0, 0]] * 2, [[1, 0, 0], [0, 1, 0]])
    double = PeriodicGraph(
        2,
        [[0, 1], [1, 0], [1, 0], [0, 0], [1, 1], [0, 1]],
        [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [-1, 0, 0]],
    )
    assert count_maps(double, single) == 0
    other = disguised(double, np.random.default_rng(2), SUPERCELLS[0])
    # Along the double edges and across them, both ways; the first graph has
    # two vertices per cell of the second.
    assert count_maps(double, other) == 8


def test_only_graphs_with_the_same_directions_are_compared(graph):
    layer = PeriodicGraph(1, [[0, 0]] * 2, [[1, 0, 0], [0, 1, 0]])
    chain = PeriodicGraph(1, [[0, 0]], [[1, 0, 0]])
    dot = PeriodicGraph(1, [], [])
    assert count_maps(graph("pcu"), layer) == 0
    assert count_maps(chain, layer) == 0
    with pytest.raises(ValueError, match="no lattice"):
        count_maps(dot, dot)


def test_a_wrong_correspondence_is_refused(graph):
    net = graph("dia")
    piece = only_piece(net)
    good = next(isomorphisms(piece, piece))
    for name, change in [
        ("second_cells", [1, 0, 0]),
        ("second_periods", [0, 0, 1]),
    ]:
        array = getattr(good, name).copy()
        array[0] += change
        with pytest.raises(ValueError, match=r"image|edges"):
            match_edges(net, net, replace(good, **{name: array}))
    swapped = good.second.copy()
    swapped[:2] = swapped[1]
    with pytest.raises(ValueError, match="same image"):
        match_edges(net, net, replace(good, second=swapped))


def test_matched_edges_join_matched_vertices(graph):
    """Follow each edge in both graphs from one end to the other."""
    net = graph("sod")
    other = disguised(net, np.random.default_rng(8), SUPERCELLS[1])
    vertices = next(isomorphisms(only_piece(other), only_piece(net)))
    edges = match_edges(other, net, vertices)
    images = {
        (i, *cell): (j, *other_cell)
        for i, cell, j, other_cell in zip(
            vertices.first.tolist(),
            vertices.first_cells.tolist(),
            vertices.second.tolist(),
            vertices.second_cells.tolist(),
            strict=True,
        )
    }

    def ends(graph, edge, cell):
        (i, j), image = graph.ends[edge], graph.images[edge]
        return (i, *cell), (j, *(cell + image))

    checked = 0
    for k, flipped in enumerate(edges.flipped):
        first = ends(other, edges.first[k], edges.first_cells[k])
        second = ends(net, edges.second[k], edges.second_cells[k])
        if flipped:
            second = second[::-1]
        for vertex, image in zip(first, second, strict=True):
            if vertex in images:
                assert images[vertex] == image
                checked += 1
    assert len(edges.first) == other.n_edges
    assert checked > other.n_edges
