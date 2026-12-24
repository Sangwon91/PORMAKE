"""Leaving linkers and clusters out: which ones, and what is refused."""

import pytest

from pormake.web.catalog import Catalog
from pormake.web.defects import Defects, count_drawn, find_missing, parse_amount
from pormake.web.messages import SelectionError
from pormake.web.nets import Net
from pormake.web.selection import Selection, resolve_blocks


@pytest.fixture(scope="module")
def pcu(database):
    """Return a net with 8 nodes and 24 edges."""
    return database.get_topology("pcu") * (2, 2, 2)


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
def test_amounts_count_linkers(amount, n, expected):
    assert count_drawn(parse_amount(amount), n) == expected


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


def test_only_linkers_that_are_there_are_drawn(pcu):
    """Those that somebody took out, or that go with a node, do not count."""
    beside = {n.index for n in pcu.neighbor_list[0]}
    left = set(pcu.edge_indices.tolist()) - beside - {9, 10}
    assert set(draw(pcu, "100%", slots=(0, 9), empty=[10])) == left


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
        (Defects((1,), cap="Zz"), {}, "'Zz' is neither the symbol of an"),
        (Defects((1,), cap="X"), {}, "'X' is neither the symbol of an"),
        (Defects((1,), cap="N16"), {}, "6 connection points, but a cap"),
        (Defects((1,), cap="Zn-MOF-74"), {}, "but a cap needs exactly 1"),
        (Defects((1,), cap="no.xyz"), {}, "no.xyz"),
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
        )
    ]
    assert names == [
        "pcu-N16-E14-2x2x2",
        "pcu-N16-E14-2x2x2-2-missing",
        "pcu-N16-E14-2x2x2-1-10pct-missing-seed-7-my_cap-caps",
        "pcu-N16-E14-2x2x2-4-missing-F-caps",
    ]
