"""The smallest cell of a net and its layers are found again."""

import numpy as np
import pytest

from pormake.nets.net import NetDescription, NetNode
from pormake.nets.repeats import (
    count_layers,
    describe_repetition,
    find_all_layers,
    fold,
    fold_by,
    number_blocks,
    repeat,
)
from pormake.nets.topology import Topology
from pormake.rods_sheets.periodic_builder import stack


@pytest.fixture(scope="module")
def sql():
    return Topology.from_net(
        NetDescription(
            name="sql",
            space_group="P4/mmm",
            cell=(1.0, 1.0, 10.0, 90.0, 90.0, 90.0),
            nodes=(NetNode("V1", 4, (0.0, 0.0, 0.0)),),
            edges=(),
            periodicity=2,
        )
    )


def test_a_net_that_does_not_repeat_is_left_alone(sql):
    assert fold(describe_repetition(sql), [0, 1]) is None
    assert count_layers(describe_repetition(sql), [2]) == ([1], None)


@pytest.mark.parametrize("cells", [(2, 1), (1, 3), (2, 2), (3, 2)])
def test_repeated_layers_are_folded(sql, cells):
    net = sql * cells
    folding = fold(describe_repetition(net), [0, 1])
    assert abs(round(np.linalg.det(folding.vectors))) == np.prod(cells)
    # One node and two edges are left, and all copies are in other cells.
    assert len(set(folding.originals.values())) == 3
    places = {
        (folding.originals[i], tuple(folding.cells[i]))
        for i in range(net.n_slots)
    }
    assert len(places) == net.n_slots


def test_half_a_net_can_be_chosen(sql):
    """The squares of a chessboard repeat along the diagonals of the net."""
    net = sql * (2, 2)
    folding = fold_by(describe_repetition(net), [0, 1], [0.5, 0.5, 0.0])
    assert abs(round(np.linalg.det(folding.vectors))) == 2
    places = net.atoms.get_scaled_positions()
    copies = {
        frozenset(i for i, start in folding.originals.items() if start == own)
        for own in set(folding.originals.values())
    }
    assert len(copies) == net.n_slots // 2
    for one, two in copies:
        apart = (places[two] - places[one])[:2] % 1
        assert apart == pytest.approx([0.5, 0.5])


def test_a_net_that_does_not_fall_onto_itself_cannot_be_halved(sql):
    """One of four nodes differs."""
    net = sql * (2, 2)
    labels = (net.node_types < 0).astype(int)
    labels[net.node_indices[0]] = 2
    with pytest.raises(ValueError, match="does not repeat itself"):
        fold_by(describe_repetition(net, labels), [0, 1], [0.5, 0.5, 0.0])


def test_what_is_given_for_a_slot_is_repeated(sql):
    """The slots of a repeated net are those of one cell after the other."""
    net = sql * (2, 1)
    [node] = sql.node_indices.tolist()
    assert repeat({node: "x"}, sql.n_slots, 2) == dict.fromkeys(
        net.node_indices.tolist(), "x"
    )


def test_opposite_edges_repeat_only_when_either_direction_is_allowed():
    """Shifting the stack by half a cell exchanges two opposite edges."""
    net = stack(2)
    net.neighbor_list[net.edge_indices[1]].reverse()
    task = describe_repetition(net)
    assert fold(task, [2]) is None
    smaller = fold(task, [2], either_way=True)
    assert smaller.originals == {0: 0, 1: 0, 2: 2, 3: 2}


def test_different_blocks_keep_a_net_from_folding(sql):
    net = sql * (2, 1)
    labels = (net.node_types < 0).astype(int)
    labels[net.node_indices[0]] = 2
    assert fold(describe_repetition(net, labels), [0, 1]) is None
    # Equal rows can still be told from each other.
    net = sql * (2, 2)
    labels = (net.node_types < 0).astype(int)
    row = net.atoms.get_scaled_positions()[:, 0] < 0.25
    labels[row & (net.node_types >= 0)] = 2
    folding = fold(describe_repetition(net, labels), [0, 1])
    assert abs(round(np.linalg.det(folding.vectors))) == 2


def test_layers_are_counted(sql):
    counts, folding = count_layers(describe_repetition(sql * (2, 1, 3)), [2])
    assert counts == [3]
    assert sorted({int(cell[0]) for cell in folding.cells.values()}) == [
        0,
        1,
        2,
    ]
    counts, _ = count_layers(describe_repetition(stack(2) * (2, 3, 1)), [0, 1])
    assert counts == [2, 3]


def test_all_layers_of_a_slot_are_found(sql):
    net = sql * (2, 1, 3)
    heights = net.atoms.get_scaled_positions()
    slots = find_all_layers(net, [int(net.node_indices[-1])])
    assert len(slots) == 3
    assert np.ptp(heights[slots, :2], axis=0) == pytest.approx([0, 0])
    assert len(find_all_layers(net, net.node_indices.tolist())) == 6
    assert find_all_layers(sql, [0]) == [0]


def test_equal_blocks_have_the_same_number(database):
    one, again = database.get_bb("E1"), database.get_bb("E1")
    other = database.get_bb("E2")
    assert number_blocks([one, None, again, other, None]) == [0, 1, 0, 2, 1]
