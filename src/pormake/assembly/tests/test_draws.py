"""Drawing linkers and nodes at random, as a script does it."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import pormake as pm
from pormake.assembly.capping import remove_nodes
from pormake.assembly.draws import draw_linkers, draw_nodes


def net_of(sizes):
    """Return as much of a net as is needed, with types (0, 0), (0, 1), ..."""
    types = [(0, t) for t, size in enumerate(sizes) for _ in range(size)]
    return SimpleNamespace(
        edge_types=np.array(types),
        node_types=np.array([-1 - t for _, t in types]),
        edge_indices=np.arange(len(types)),
    )


def count(sizes, share, seed=1):
    """Return how many linkers types of these sizes lose."""
    net = net_of(sizes)
    amounts = {(0, t): share for t in range(len(sizes))}
    drawn = draw_linkers(net, amounts, seed=seed)
    return [
        sum(net.edge_types[i][1] == t for i in drawn) for t in range(len(sizes))
    ]


@pytest.mark.parametrize(
    ("sizes", "share", "expected"),
    [
        ([10, 20, 30], "10%", [1, 2, 3]),
        ([8, 16], "10%", [1, 1]),  # 0.8 and 1.6, which are 2.4 together
        ([3, 4, 0], "100%", [3, 4, 0]),
        ([1, 99], "50%", [0, 50]),  # both have half a linker left
    ],
)
def test_every_type_gives_its_share(sizes, share, expected):
    counts = [count(sizes, share, seed) for seed in range(1, 9)]
    assert expected in counts
    for each in counts:
        assert sum(each) == sum(expected)
        assert np.abs(np.subtract(each, expected)).max() <= 1


def test_a_larger_amount_contains_the_smaller_one():
    """So a series of structures loses one linker after the other."""
    net = net_of([50])
    draws = [
        set(draw_linkers(net, {(0, 0): amount}))
        for amount in (1, "3", "10%", "12.5%", "100%")
    ]
    assert [len(draw) for draw in draws] == [1, 3, 5, 6, 50]
    assert all(a < b for a, b in itertools.pairwise(draws))


def test_linkers_that_go_anyway_change_no_other_lot():
    """What somebody takes out by hand is replaced by the next in the row."""
    net = net_of([50])
    first = draw_linkers(net, {(0, 0): 10})
    second = draw_linkers(net, {(0, 0): 10}, without=first[:1])
    assert set(first[1:]) < set(second)


@pytest.mark.parametrize("amount", [-1, 1.5, "ten", "101%", "%", ""])
def test_what_is_no_amount_is_refused(amount):
    with pytest.raises(ValueError, match="'10%'"):
        draw_linkers(net_of([5]), {(0, 0): amount})


# Nodes, on a net with two types: of three edges and of four.


@pytest.fixture(scope="module")
def tbo():
    """Return a net and its blocks."""
    database = pm.Database()
    net = database.get_topo("tbo")
    bbs = [None] * net.n_slots
    names = {0: "N10", 1: "N409"}
    for i in net.node_indices.tolist():
        bbs[i] = database.get_bb(names[int(net.node_types[i])])
    return net, bbs


def test_the_nodes_drawn_are_of_the_types_asked_for(tbo):
    net, bbs = tbo
    sizes = np.bincount(net.node_types[net.node_indices]).tolist()
    for node_type, size in enumerate(sizes):
        drawn = draw_nodes(net, bbs, {node_type: 3})
        assert len(drawn) == 3
        assert drawn == sorted(drawn)
        assert set(net.node_types[drawn].tolist()) == {node_type}
        assert len(draw_nodes(net, bbs, {node_type: "25%"})) == size // 4


def test_a_larger_amount_of_nodes_contains_the_smaller_one(tbo):
    net, bbs = tbo
    draws = [set(draw_nodes(net, bbs, {1: n}, seed=4)) for n in range(1, 13)]
    assert [len(draw) for draw in draws] == list(range(1, 13))
    assert all(a < b for a, b in itertools.pairwise(draws))
    assert {
        tuple(draw_nodes(net, bbs, {1: 2}, seed=seed)) for seed in range(20)
    } > {tuple(draw_nodes(net, bbs, {1: 2}, seed=4))}


def test_nodes_that_go_anyway_are_not_drawn(tbo):
    net, bbs = tbo
    first = draw_nodes(net, bbs, {1: 4})
    second = draw_nodes(net, bbs, {1: 4}, without=first[:1])
    assert set(first[1:]) < set(second)
    assert first[0] not in second
    less = remove_nodes(net, bbs, first[0])
    assert draw_nodes(net, less, {1: 4}) == second


def test_the_last_node_is_never_drawn(tbo):
    net, bbs = tbo
    drawn = draw_nodes(net, bbs, {0: "100%", 1: "100%"})
    assert len(drawn) == len(net.node_indices) - 1
    remove_nodes(net, bbs, drawn)  # which refuses to take all


def test_what_is_no_amount_of_nodes_is_refused(tbo):
    with pytest.raises(ValueError, match="no number of nodes"):
        draw_nodes(*tbo, {0: "some"})
