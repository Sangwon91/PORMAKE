"""Zn4O clusters on ``pcu``, whose tetrahedra can point one of two ways."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pormake.assembly.regular_nodes import NodeSymmetry

SAME, OPPOSITE = np.eye(3), Rotation.from_euler("z", 90, degrees=True)


class Costs:
    """A problem in which the cost of a choice is what a function says."""

    def __init__(self, cost):
        self._cost = cost

    def costs(self, states):
        return np.array([float(self._cost(row)) for row in np.array(states)])


@pytest.fixture
def net(database):
    """Repeat the net, so that neighbors can be different."""
    return database.get_topology("pcu") * 2


@pytest.fixture
def parity(net):
    """Tell for every node which half of a checkerboard it is on."""
    cells = net.atoms.get_scaled_positions()[net.node_indices] * 2
    return np.rint((cells - cells[0]).sum(axis=1)).astype(int) % 2


def symmetry_with(net, blocks, given=None):
    """Let every node point one of two ways, or one that is given."""
    slots = [int(slot) for slot in net.node_indices]
    bbs = [None] * net.n_slots
    for slot, block in zip(slots, blocks, strict=True):
        bbs[slot] = block
    rotations = [np.array([SAME, OPPOSITE.as_matrix()])] * len(slots)
    for n, k in (given or {}).items():
        rotations[n] = rotations[n][[k]]
    return NodeSymmetry(net, slots, bbs, rotations)


@pytest.fixture
def symmetry(net, database):
    return symmetry_with(net, [database.get_building_block("N16")] * 8)


def test_operations_that_keep_a_choice(symmetry, parity):
    # The net has 8 translations times 48 rotations and reflections.
    assert len(symmetry.images) == 8 * 48
    # The tetrahedra have half of the reflections.
    assert symmetry.count_operations([0] * 8) == 8 * 24
    # Half of the translations are left, and the others follow an inversion.
    assert symmetry.count_operations(parity) == 4 * 48
    # Only what leaves the one place where it is.
    assert symmetry.count_operations([1] + [0] * 7) == 24


def test_the_most_regular_choice_is_found(symmetry, parity):
    choices = symmetry.most_regular(Costs(lambda row: 0), 0, 24)
    # The two colors of a checkerboard cost the same.
    assert len({choice for choice, _ in choices}) == 2
    for choice, cost in choices:
        assert cost == 0
        assert symmetry.count_operations(choice) == 4 * 48


def test_it_must_not_cost_more(symmetry, parity):
    def cost(states):
        """Count nodes that differ from a checkerboard."""
        n_wrong = np.count_nonzero(states != parity)
        return min(n_wrong, 8 - n_wrong)

    (choice, _), *_ = symmetry.most_regular(Costs(cost), 0, 24)
    assert cost(np.array(choice)) == 0
    # Nothing costs so little.
    assert symmetry.most_regular(Costs(cost), -1, 24) == []


def test_only_more_operations_are_of_interest(symmetry):
    assert symmetry.most_regular(Costs(lambda row: 0), 0, 4 * 48) == []


def test_different_blocks_are_not_images_of_each_other(net, database):
    """Two clusters are alike only where the same block was asked for."""
    cluster = database.get_building_block("N16")
    other = database.get_building_block("N409")
    symmetry = symmetry_with(net, [other] + [cluster] * 7)
    assert symmetry.count_operations([0] * 8) <= 48


def test_sets_are_changed_one_by_one_if_there_are_many(
    symmetry, parity, monkeypatch
):
    monkeypatch.setattr("pormake.assembly.regular_nodes.MAX_COMBINATIONS", 1)
    problem = Costs(lambda row: np.count_nonzero(row != 1 - parity))
    ((choice, cost),) = symmetry.most_regular(problem, 0, 24)
    assert cost == 0
    assert list(choice) == (1 - parity).tolist()


def test_nodes_with_a_given_orientation(net, database, parity):
    """They have fewer orientations than the others."""
    blocks = [database.get_building_block("N16")] * 8
    symmetry = symmetry_with(net, blocks, given={0: 1})
    # The first node points the other way in its only orientation.
    assert symmetry.count_operations([0] + [1] * 7) == 8 * 24
    (choice, _), *_ = symmetry.most_regular(Costs(lambda row: 0), 0, 24)
    assert symmetry.count_operations(choice) >= 4 * 48
    assert choice[0] == 0
