"""Leaving linkers and clusters out: which ones, and what is refused."""

import pytest

from pormake.nets.subgroups import lower_symmetry, maximal_subgroups, to_p1
from pormake.web.catalog import Catalog
from pormake.web.defects import Defects, find_missing, parse_amount
from pormake.web.messages import SelectionError
from pormake.web.nets import Net
from pormake.web.selection import Selection, resolve_blocks


@pytest.fixture(scope="module")
def pcu(database):
    """Return a net with 8 nodes and 24 edges."""
    return database.get_topology("pcu") * (2, 2, 2)


@pytest.fixture(scope="module")
def pcu_with_classes(pcu):
    """Return the same net with 16 edges in class -1 and 8 in class -2."""
    net = pcu
    for _ in range(2):
        net = lower_symmetry(net, maximal_subgroups(net)[0])
    classes = net.node_types[net.edge_indices].tolist()
    assert [classes.count(-1), classes.count(-2)] == [16, 8]
    assert {tuple(t) for t in net.edge_types[net.edge_indices]} == {(0, 1)}
    return net


@pytest.fixture(scope="module")
def app_catalog(database):
    """Return the blocks of the page."""
    return Catalog(database, runner=None, max_slots=1000)


def select(defects, **changes):
    """Return a selection for the net."""
    return Selection(
        Net("pcu", (2, 2, 2)),
        nodes={0: "N16"},
        **{"edges": {(0, 0): "E14"}, **changes},
        defects=defects,
    )


def draw(net, amount, seed=1, slots=(), empty=()):
    """Return the linkers that chance chooses."""
    defects = Defects(slots=slots, drawn={(0, 0): amount}, seed=seed)
    return find_missing(defects, net, empty).drawn[0, 0]


@pytest.mark.parametrize(
    ("amount", "n", "expected"),
    [
        ("3", 24, 3),
        ("30", 24, 24),
        ("10%", 24, 2),
        ("12.5%", 24, 3),
        ("1%", 24, 0),
        ("100%", 24, 24),
        ("5", 0, 0),
    ],
)
def test_amounts_count_linkers(pcu, amount, n, expected):
    empty = pcu.edge_indices.tolist()[n:]
    assert len(draw(pcu, parse_amount(amount), empty=empty)) == expected


@pytest.mark.parametrize(
    "text", ["", "0", "-1", "0%", "101%", "1e3", "ten", "5 %", "٣", "1.5"]
)
def test_what_is_no_amount_is_refused(text):
    with pytest.raises(SelectionError, match="10%"):
        parse_amount(text)


def test_the_same_seed_draws_the_same_linkers(pcu):
    """The slots are fixed here, as every version has to draw these."""
    assert draw(pcu, "25%") == [1, 11, 13, 18, 26, 27]
    assert draw(pcu, "25%", seed=2) != draw(pcu, "25%")
    assert set(draw(pcu, "25%")) < set(draw(pcu, "50%"))


def ranks(net, missing):
    """Return which linkers of every class were drawn, counted in the class."""
    classes = net.node_types.tolist()
    edges = net.edge_indices.tolist()
    return [
        [[i for i in edges if classes[i] == t].index(slot) for slot in slots]
        for t, slots in missing.drawn.items()
    ]


def test_classes_are_drawn_independently(pcu_with_classes):
    """Otherwise the linkers of the same nodes would be missing again."""
    net = pcu_with_classes
    n_equal = 0
    for seed in range(1, 41):
        defects = Defects(drawn={-1: "1", -2: "1"}, seed=seed)
        [first], [second] = ranks(net, find_missing(defects, net, ()))
        n_equal += first == second
    assert n_equal < 10  # 2.5 on average


@pytest.mark.parametrize("amount", ["3", "25%"])
def test_other_draws_change_nothing(pcu_with_classes, amount):
    net = pcu_with_classes
    alone = find_missing(Defects(drawn={-1: amount}), net, ())
    both = find_missing(Defects(drawn={-2: "50%", -1: amount}), net, ())
    assert both.drawn[-1] == alone.drawn[-1]


@pytest.mark.parametrize("seed", range(1, 7))
def test_no_linker_is_drawn_twice(pcu_with_classes, seed):
    """A class counts for itself, and no longer for its type of edges."""
    amounts = {(0, 1): "6", -1: "6"}
    missing, same = (
        find_missing(Defects(drawn=drawn, seed=seed), pcu_with_classes, ())
        for drawn in (amounts, dict(reversed(amounts.items())))
    )
    assert missing.pools == {(0, 1): 8, -1: 16}
    assert {t: len(slots) for t, slots in missing.drawn.items()} == {
        (0, 1): 6,
        -1: 6,
    }
    assert len(missing.slots) == 12
    assert same == missing


@pytest.mark.parametrize("share", ["10%", "25%", "50%", "90%"])
def test_shares_stay_when_the_symmetry_is_lowered(pcu, share):
    """Twelve types of two linkers lose as many as one of 24."""
    net = to_p1(pcu)
    types = {tuple(t) for t in net.edge_types[net.edge_indices].tolist()}
    assert len(types) == 12
    drawn = dict.fromkeys(sorted(types), share)
    missing = find_missing(Defects(drawn=drawn), net, ())
    assert len(missing.slots) == len(draw(pcu, share))
    assert not missing.notes


def test_a_share_favors_no_type(pcu):
    """Every type of two linkers gives one of six drawn ones equally often."""
    net = to_p1(pcu)
    types = sorted(
        {tuple(t) for t in net.edge_types[net.edge_indices].tolist()}
    )
    counts = dict.fromkeys(types, 0)
    for seed in range(100):
        defects = Defects(drawn=dict.fromkeys(types, "25%"), seed=seed)
        for t, slots in find_missing(defects, net, ()).drawn.items():
            counts[t] += len(slots)
    assert sum(counts.values()) == 600
    assert min(counts.values()) > 25  # 50 on average, with a spread of 5
    assert max(counts.values()) < 75


def test_what_takes_nothing_out_is_said(pcu_with_classes):
    """The name does not claim what is not so."""
    net = pcu_with_classes
    drawn = {-1: "1%", -2: "1%"}
    missing = find_missing(Defects(drawn=drawn), net, ())
    assert missing.slots == set()
    [note] = missing.notes
    assert note.startswith("1% of 24 linkers is less than one")
    selection = select(Defects(drawn=drawn)).without_idle(missing)
    assert selection.title() == "pcu-N16-E14-2x2x2"

    missing = find_missing(
        Defects(drawn={(0, 1): "2", -1: "1%", -2: "3"}), net, ()
    )
    assert [note[:14] for note in missing.notes] == [
        "Edge type 0-1 ",
        "1% of 16 linke",
    ]


def test_only_linkers_that_are_there_are_drawn(pcu):
    """Those that somebody took out, or that go with a node, do not count."""
    beside = {n.index for n in pcu.neighbor_list[0]}
    left = set(pcu.edge_indices.tolist()) - beside - {9, 10}
    assert set(draw(pcu, "100%", slots=(0, 9), empty=[10])) == left


def test_nodes_and_linkers_are_drawn_together(pcu):
    """Linkers beside a drawn node are gone and do not count."""
    defects = Defects(slots=(0,), drawn={0: "25%", (0, 0): "50%"}, seed=2)
    missing = find_missing(defects, pcu, ())
    assert missing.counts[0] == 2  # of 7, as one was taken out by hand
    assert missing.pools[0] == 7
    assert 0 not in missing.drawn[0]
    beside = {
        n.index for i in [0, *missing.drawn[0]] for n in pcu.neighbor_list[i]
    }
    assert set(missing.beside) == beside
    assert missing.pools[0, 0] == 24 - len(beside)
    assert beside.isdisjoint(missing.drawn[0, 0])


def test_nodes_that_chance_cannot_take_are_said(pcu, database):
    """The name does not claim what is not so."""
    single = database.get_topology("pcu")
    notes = {
        amount: find_missing(Defects(drawn={0: amount}), net, ()).notes
        for net, amount in [(pcu, "5%"), (pcu, "100%"), (single, "1")]
    }
    assert notes["5%"][0].startswith("5% of 8 nodes is less than one")
    assert notes["100%"] == []  # seven of them
    assert notes["1"][0].startswith("Chance takes out no node of type 0")
    drawn = {0: "5%", (0, 0): "5%"}
    missing = find_missing(Defects(drawn=drawn), pcu, ())
    title = select(Defects(drawn=drawn)).without_idle(missing).title()
    assert title == "pcu-N16-E14-2x2x2-5pct-missing"


def test_a_node_takes_its_linkers_along(pcu):
    missing = find_missing(Defects(slots=(0,)), pcu, ())
    assert missing.nodes == [0]
    assert len(missing.beside) == 6
    assert missing.slots == {0, *missing.beside}


@pytest.mark.parametrize(
    ("defects", "changes", "expected"),
    [
        (Defects((99,)), {}, "no slot 99"),
        (Defects((1,)), {"edges": {}}, "Slot 1 of pcu.* has no linker"),
        (Defects((1,)), {"slots": {1: ""}}, "Slot 1 of pcu.* has no linker"),
        (Defects(drawn={(0, 7): "3"}), {}, "no edge type 0-7"),
        (Defects(drawn={7: "3"}), {}, "no node type 7"),
        (Defects((1,), cap="Zz"), {}, "'Zz' is neither the symbol of an"),
        (Defects((1,), cap="X"), {}, "'X' is neither the symbol of an"),
        (Defects((1,), cap="N16"), {}, "6 connection points, but a cap"),
        (Defects((1,), cap="Zn-MOF-74"), {}, "but a cap needs exactly 1"),
        (Defects((1,), cap="no.xyz"), {}, "no.xyz"),
        (Defects((1,), metal_cap="N16"), {}, "6 connection points, but a cap"),
        (Defects((1,), metal_cap="no.xyz"), {}, "no.xyz"),
    ],
)
def test_what_cannot_be_taken_out_is_explained(
    app_catalog, pcu, defects, changes, expected
):
    with pytest.raises(SelectionError, match=expected):
        resolve_blocks(select(defects, **changes), pcu, app_catalog.block)


def test_a_larger_cell_is_offered_before_nothing_is_left(pcu, app_catalog):
    """Most nets have one node per cell, so this is what people meet first."""
    nodes = tuple(pcu.node_indices.tolist())
    with pytest.raises(SelectionError, match=r"all 8 nodes.*4x2x2") as caught:
        resolve_blocks(select(Defects(nodes)), pcu, app_catalog.block)
    assert caught.value.choices == {"cells": [4, 2, 2]}
    resolve_blocks(select(Defects(nodes[1:])), pcu, app_catalog.block)


def test_caps_without_room_are_explained(pcu, app_catalog):
    """The caps of a short linker would touch, whatever they are."""
    selection = select(Defects((1,), cap="Cs"), edges={(0, 0): "E50"})
    blocks = resolve_blocks(selection, pcu, app_catalog.block)
    with pytest.raises(SelectionError, match=r"too short.*they would touch"):
        blocks.by_slot(pcu)


def test_names_tell_what_is_missing():
    """Files of a pristine and a defective structure have different names."""
    names = [
        select(defects).title()
        for defects in (
            Defects(),
            Defects((3, 5)),
            Defects((3,), {(0, 0): "10%"}, seed=7, cap="my cap.xyz"),
            Defects(drawn={(0, 0): "4"}, cap="F"),
            Defects((3,), metal_cap="C_water"),
            Defects(drawn={(0, 1): "25%", (1, 1): "2", (0, 0): "25%"}),
            Defects(drawn={0: "25%", (0, 0): "25%"}),
        )
    ]
    assert names == [
        "pcu-N16-E14-2x2x2",
        "pcu-N16-E14-2x2x2-2-missing",
        "pcu-N16-E14-2x2x2-1-10pct-missing-seed-7-my_cap-caps",
        "pcu-N16-E14-2x2x2-4-missing-F-caps",
        "pcu-N16-E14-2x2x2-1-missing-C_water-on-metals",
        "pcu-N16-E14-2x2x2-2-25pct-missing",
        "pcu-N16-E14-2x2x2-25pct-25pct-nodes-missing",
    ]
