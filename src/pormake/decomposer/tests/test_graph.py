"""Periodic graphs: exact answers that can be counted by hand."""

import numpy as np
import pytest

from pormake.decomposer.graph import (
    BondGraph,
    Clusters,
    copies_per_cell,
    lattice_basis,
    reduce_cell,
)


@pytest.mark.parametrize("seed", range(20))
def test_equal_lattices_have_equal_bases(seed):
    """Any other generators of a lattice lead to the same basis."""
    rng = np.random.default_rng(seed)
    vectors = rng.integers(-4, 5, (rng.integers(1, 4), 3))
    mixed = np.vstack(
        [rng.integers(-2, 3, (5, len(vectors))) @ vectors, vectors]
    )

    basis = lattice_basis(vectors.tolist())

    assert lattice_basis(mixed.tolist()) == basis
    assert len(basis) == np.linalg.matrix_rank(vectors)
    cell = tuple(rng.integers(-9, 10, 3).tolist())
    moved = tuple((np.array(cell) + mixed[0]).tolist())
    assert reduce_cell(cell, basis) == reduce_cell(moved, basis)


def test_a_molecule_across_the_cell_boundary_does_not_repeat():
    graph = BondGraph(3, [(0, 1), (1, 2)], [(1, 0, 0), (-1, 0, 0)])

    (piece,) = graph.whole

    assert piece.rank == 0
    assert piece.cells == {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 0, 0)}


def test_directions_and_copies_of_interpenetrating_frameworks():
    """Two pcu nets described in a body-centered cell with one vertex."""
    along = [(1, 1, 0), (0, 1, 1), (1, 0, 1)]
    graph = BondGraph(1, [(0, 0)] * 3, along)

    (piece,) = graph.whole

    assert piece.rank == 3
    assert copies_per_cell(piece.lattice) == 2


def test_an_atom_bonded_to_its_own_copy_has_two_neighbors():
    graph = BondGraph(1, [(0, 0)], [(0, 0, 1)])

    assert sorted(cell for _, cell, _ in graph.neighbors[0]) == [
        (0, 0, -1),
        (0, 0, 1),
    ]
    assert graph.whole[0].rank == 1


def test_bridges_of_a_ring_with_a_tail():
    """Only the bonds of the tail fall outside the ring."""
    ends = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)]
    graph = BondGraph(5, ends, np.zeros((5, 3)))
    (piece,) = graph.whole

    assert graph.bridges(piece) == {3, 4}


def test_two_bonds_between_one_pair_are_no_bridge():
    graph = BondGraph(2, [(0, 1), (0, 1)], [(0, 0, 0), (0, 0, 0)])

    assert graph.bridges(graph.whole[0]) == set()


def test_a_path_to_the_next_cell_is_not_a_ring():
    """Three atoms in a chain that repeats, and the same atoms in a ring."""
    ends = [(0, 1), (1, 2), (2, 0)]
    chain = BondGraph(3, ends, [(0, 0, 0), (0, 0, 0), (1, 0, 0)])
    ring = BondGraph(3, ends, np.zeros((3, 3)))

    assert chain.ring_bonds(range(3), 12) == set()
    assert ring.ring_bonds(range(3), 12) == {0, 1, 2}
    assert ring.ring_bonds(range(3), 2) == set()


def test_shortest_path_reaches_the_right_copy():
    chain = BondGraph(1, [(0, 0)], [(1, 0, 0)])

    home = (0, (0, 0, 0))
    assert chain.shortest_path(0, home, 0) == [home]
    assert chain.shortest_path(0, (0, (1, 0, 0)), 0) is None
    assert chain.shortest_path(0, (0, (-1, 0, 0)), 1, skip_bond=0) is None
    walk = chain.shortest_path(0, (0, (3, 0, 0)), 3)

    assert [cell[0] for _, cell in walk] == [0, 1, 2, 3]
    assert chain.shortest_path(0, (0, (3, 0, 0)), 2) is None


def test_clusters_tell_copies_apart():
    """A rod of two atoms: its copies along the rod are the same rod."""
    clusters = Clusters(3)
    clusters.join(0, 1, (0, 0, 0))
    assert clusters.instance(0) != clusters.instance(1, (0, 0, 1))
    clusters.join(1, 0, (0, 0, 1))

    assert clusters.lattice(0) == ((0, 0, 1),)
    assert clusters.instance(0) == clusters.instance(1, (0, 0, 5))
    assert clusters.instance(0) != clusters.instance(1, (0, 1, 0))
    assert clusters.instance(0) != clusters.instance(2)


@pytest.mark.parametrize("seed", range(10))
def test_clusters_agree_with_the_pieces_of_the_graph(seed):
    """Joining along all bonds, in any order, gives the connected parts."""
    rng = np.random.default_rng(seed)
    n, m = 12, 14
    ends, images = rng.integers(0, n, (m, 2)), rng.integers(-1, 2, (m, 3))
    graph = BondGraph(n, ends, images)
    clusters = Clusters(n)
    for k in rng.permutation(m):
        clusters.join(*graph.bonds[k])

    for piece in graph.whole:
        first = next(iter(piece.cells))
        assert clusters.lattice(first) == piece.lattice
        for vertex, cell in piece.cells.items():
            assert clusters.instance(vertex, cell) == clusters.instance(first)
