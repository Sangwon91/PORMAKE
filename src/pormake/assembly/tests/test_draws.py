"""Drawing linkers and nodes at random, as a script does it."""

import functools
import itertools

import numpy as np
import pytest
from net_tools import DATA

import pormake as pm
from pormake.assembly.capping import remove_nodes
from pormake.assembly.draws import draw_linkers, draw_nodes
from pormake.assembly.framework_draws import draw_among_blocks, draw_blocks
from pormake.nets.topology import Topology


class EdgesOnly(Topology):
    """As much of a net as is needed, with types (0, 0), (0, 1), ..."""

    edge_types = node_types = edge_indices = n_slots = None

    def __init__(self, sizes):
        """Take the number of edges of each type."""
        types = [(0, t) for t, size in enumerate(sizes) for _ in range(size)]
        self.edge_types = np.array(types)
        self.node_types = np.array([-1 - t for _, t in types])
        self.edge_indices = np.arange(len(types))
        self.n_slots = len(types)


def net_of(sizes):
    """Return a net with edges of these numbers."""
    return EdgesOnly(sizes)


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
        ([1, 99], "50%", [0, 50]),  # both have half a linker left
    ],
)
def test_every_type_gives_its_share(sizes, share, expected):
    counts = [count(sizes, share, seed) for seed in range(1, 9)]
    assert expected in counts
    for each in counts:
        assert sum(each) == sum(expected)
        assert np.abs(np.subtract(each, expected)).max() <= 1


def test_a_type_without_linkers_left_gives_none():
    amounts = dict.fromkeys([(0, 0), (0, 1), (0, 2)], "100%")
    drawn = draw_linkers(net_of([3, 4, 2]), amounts, without=[7, 8])
    assert drawn == list(range(7))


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


def test_a_type_that_the_net_lacks_is_refused(tbo):
    """No linker was drawn, and nothing said why."""
    net, bbs = tbo
    message = r"tbo has no edge type \(1, 0\)\. It has \(0, 1\), -1$"
    with pytest.raises(ValueError, match=message):
        draw_linkers(net, {(0, 1): 1, (1, 0): 1})
    with pytest.raises(ValueError, match=r"no node type 2\. It has 0, 1$"):
        draw_nodes(net, bbs, {2: 1})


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
    with pytest.raises(ValueError, match="not a count of nodes"):
        draw_nodes(*tbo, {0: "some"})


# --- Finished frameworks -----------------------------------------------------


@pytest.fixture(scope="module")
def crystal():
    """Return a function that builds a published crystal from its parts."""

    @functools.cache
    def build(name, repeats=1):
        path = DATA / "crystals" / f"{name}.cif"
        return pm.make_supercell(pm.decompose(path).build(), repeats)

    return build


@pytest.fixture(scope="module")
def built(database):
    """Return UiO-66 on a net of eight cells, as a builder made it."""
    net = database.get_topo("fcu") * 2
    return pm.Builder().build_by_type(
        net, {0: database.get_bb("N419")}, {(0, 0): database.get_bb("E14")}
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_framework_loses_the_same_blocks_as_its_net(built, seed):
    """So nobody has to know in advance that there will be defects."""
    net, bbs = built.info["topology"], built.info["located_bbs"]
    assert draw_blocks(built, {"E14": "15%"}, seed=seed) == draw_linkers(
        net, {(0, 0): "15%"}, seed=seed
    )
    assert draw_blocks(built, {"N419": 3}, seed=seed) == draw_nodes(
        net, bbs, {0: 3}, seed=seed
    )


def test_a_name_may_stand_for_several_units(crystal):
    """The more exact name goes first if both are asked for."""
    framework = crystal("bio-MOF-1")
    units = np.array(framework.info["units"], dtype=object)
    assert np.count_nonzero(units == "linker1a") == 16
    assert np.count_nonzero(units == "linker1b") == 8
    assert len(draw_blocks(framework, {"linker1": "100%"})) == 24
    assert set(units[draw_blocks(framework, {"linker1b": 8})]) == {"linker1b"}
    drawn = draw_among_blocks(
        framework, {"linker1": "50%", "linker1b": 3}, seed=1
    )
    assert drawn.pools == {"linker1b": 8, "linker1": 16}
    assert [len(drawn.units[name]) for name in ("linker1", "linker1b")] == [
        8,
        3,
    ]


def test_a_rod_is_drawn_as_a_whole(crystal):
    """It has a slot in every cell along its axis."""
    framework = crystal("MIL-53-Cr", (2, 1, 3))
    drawn = draw_among_blocks(framework, {"node1": "50%"}, seed=1)
    [rod, *others] = drawn.units["node1"]
    n_rods = drawn.pools["node1"]
    assert len(others) == n_rods // 2 - 1
    assert len(rod) * n_rods == framework.info["units"].count("node1")
    left = pm.remove_blocks(framework, drawn.slots, None)
    assert len(left.atoms) < len(framework.atoms)
    # Asked for by any of its periods, the whole rod is spared.
    spared = draw_among_blocks(
        framework, {"node1": "100%"}, seed=1, without=rod[-1:]
    )
    assert spared.pools["node1"] == n_rods - 1
    assert not set(rod) & set(spared.slots)


def test_a_block_may_lie_on_nodes_and_on_edges(crystal):
    """Between rods, a linker can be a node of the net."""
    framework = crystal("Co-BDP", (2, 1, 1))
    units = framework.info["units"]
    edges = set(framework.info["topology"].edge_indices.tolist())
    slots = [k for k, unit in enumerate(units) if unit == "linker1"]
    assert set(slots) & edges
    assert set(slots) - edges
    assert draw_blocks(framework, {"linker1": "100%"}) == slots


def test_linkers_are_drawn_from_what_the_nodes_leave(crystal):
    framework = crystal("UiO-66")
    net = framework.info["topology"]
    drawn = draw_among_blocks(framework, {"linker1": "50%", "node1": 1}, seed=1)
    [[node]] = drawn.units["node1"]
    beside = {
        int(n.index)
        for n in net.neighbor_list[node]
        if n.index in net.edge_indices
    }
    assert drawn.pools == {"node1": 4, "linker1": 24 - len(beside)}
    linkers = {slot for [slot] in drawn.units["linker1"]}
    assert len(linkers) == (24 - len(beside)) // 2
    assert not linkers & beside


@pytest.mark.parametrize("amount", [4, 100, "100%"])
def test_a_node_is_left_in_a_framework(crystal, amount):
    framework = crystal("UiO-66")
    slots = draw_blocks(framework, {"node1": amount})
    assert len(slots) == 3
    pm.remove_blocks(framework, slots)
    # Nor is one drawn that is the last because others are gone already.
    left = pm.remove_blocks(framework, slots[:2])
    assert len(draw_blocks(left, {"node1": amount})) == 1


def test_what_is_missing_already_is_not_drawn(crystal):
    framework = crystal("MOF-5")
    first = draw_blocks(framework, {"linker1": "25%"})
    assert len(first) == 6
    left = pm.remove_blocks(framework, first)
    second = draw_among_blocks(left, {"linker1": "100%"}, seed=1)
    assert second.pools == {"linker1": 18}
    assert not set(first) & set(second.slots)
    assert not draw_blocks(framework, {"linker1": 0})


@pytest.mark.parametrize(
    ("amounts", "message"),
    [
        (
            {"linker2": 1},
            "There is no block 'linker2' in this framework; available blocks are linker1, node1",
        ),
        ({"linker1": "110%"}, "'110%' is not a count of blocks"),
        ({"linker1": -1}, "-1 is not a count of blocks"),
    ],
)
def test_what_cannot_be_drawn_from_a_framework(crystal, amounts, message):
    with pytest.raises(ValueError, match=message):
        draw_blocks(crystal("UiO-66"), amounts)


def test_atoms_that_nobody_knows_cannot_be_drawn(crystal):
    known = crystal("UiO-66")
    stranger = pm.Framework(known.atoms, known.bonds, known.bond_types, {})
    with pytest.raises(ValueError, match="slot"):
        draw_blocks(stranger, {"linker1": 1})
