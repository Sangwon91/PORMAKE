import numpy as np
import pytest
from net_tools import rcsr_nets

from pormake.nets.connectivity import expand
from pormake.nets.expanded_net import (
    ExpandedNet,
    coordination_sequences,
    count_copies,
)


@pytest.mark.parametrize(
    "name, sequence",
    [
        ("pcu", [6, 18, 38, 66, 102, 146]),
        ("dia", [4, 12, 24, 42, 64, 92]),
        ("hcb", [3, 6, 9, 12, 15, 18]),
    ],
)
def test_coordination_sequences_of_textbook_nets(name, sequence):
    """The counter that judges all nets is itself right."""
    net = expand(rcsr_nets()[name])
    assert coordination_sequences(net, 6).tolist() == [sequence]


def one_node_net(vectors):
    """Return the net of one node and edges to its images."""
    n = len(vectors)
    return ExpandedNet(
        cell=np.eye(3),
        positions=np.zeros((1, 3)),
        node_types=np.zeros(1, dtype=int),
        coordination_numbers=np.array([2 * n]),
        ends=np.zeros((n, 2), dtype=int),
        images=np.array(vectors),
        edge_types=np.zeros(n, dtype=int),
    )


def test_copies_of_one_node_nets_are_the_determinant():
    """Lattice points off a sublattice belong to other copies."""
    rng = np.random.default_rng(0)
    lattices = rng.integers(-4, 5, (200, 3, 3))
    volumes = np.rint(np.abs(np.linalg.det(lattices))).astype(int)
    found = [count_copies(one_node_net(vectors)) for vectors in lattices]
    full = volumes > 0
    assert full.sum() > 150
    np.testing.assert_array_equal(np.array(found)[full], volumes[full])


@pytest.mark.parametrize(
    "vectors, copies",
    [
        ([[1, 0, 0]], 1),
        ([[0, 0, 3]], 3),  # three threads, one behind the other
        ([[2, 2, 0]], 2),
        ([[1, 1, 0], [1, -1, 0]], 2),  # two layers through each other
        ([[1, 1, 0], [0, 1, 1], [1, 2, 1]], 1),  # a layer that is not flat
        ([[2, 0, 0], [3, 0, 0]], 1),
        (np.zeros((0, 3), dtype=int), 1),  # a finite piece
    ],
)
def test_copies_of_nets_that_repeat_along_fewer_axes(vectors, copies):
    """Layers and threads count per unit cell, not per layer or thread."""
    assert count_copies(one_node_net(vectors)) == copies
