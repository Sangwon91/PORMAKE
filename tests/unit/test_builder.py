"""Parts of the builder that can be checked without building anything."""

import dataclasses
import logging

import numpy as np
import pytest

from pormake.builder import _Draft


@pytest.fixture(scope="module")
def two_edge_classes(database):
    """A net whose nodes are all alike but whose edges are not."""
    topology = database.get_topo("bnn")
    classes = np.unique(topology.node_types[topology.edge_indices])
    assert classes.tolist() == [-2, -1]
    assert topology.unique_edge_types.tolist() == [[0, 0]]
    return topology


def names_by_class(topology, bbs):
    """Return the linkers used for every symmetry class of edges."""
    names = {}
    for i in topology.edge_indices:
        name = None if bbs[i] is None else bbs[i].name
        names.setdefault(int(topology.node_types[i]), set()).add(name)
    return names


def missing_types(caplog):
    return [m for m in caplog.messages if "No edge building block" in m]


def make(builder, database, topology, edge_bbs):
    return builder.make_bbs_by_type(
        topology, {0: database.get_bb("N133")}, edge_bbs
    )


def test_edge_class_takes_priority_over_the_node_type_pair(
    builder, database, two_edge_classes
):
    e14, e41 = database.get_bb("E14"), database.get_bb("E41")
    bbs = make(builder, database, two_edge_classes, {(0, 0): e14, -2: e41})
    assert names_by_class(two_edge_classes, bbs) == {-1: {"E14"}, -2: {"E41"}}


def test_none_for_an_edge_class_leaves_its_edges_empty(
    builder, database, two_edge_classes
):
    e14 = database.get_bb("E14")
    bbs = make(builder, database, two_edge_classes, {(0, 0): e14, -1: None})
    assert names_by_class(two_edge_classes, bbs) == {-1: {None}, -2: {"E14"}}


def test_pair_covered_by_its_classes_is_not_reported(
    builder, database, two_edge_classes, caplog
):
    e14 = database.get_bb("E14")
    with caplog.at_level(logging.INFO):
        make(builder, database, two_edge_classes, {-1: e14, -2: None})
    assert missing_types(caplog) == []


@pytest.mark.parametrize("with_class", [False, True])
def test_pair_left_open_is_reported_once(
    builder, database, two_edge_classes, caplog, with_class
):
    edge_bbs = {-1: database.get_bb("E14")} if with_class else None
    with caplog.at_level(logging.INFO):
        bbs = make(builder, database, two_edge_classes, edge_bbs)
    (message,) = missing_types(caplog)
    assert "(0, 0)" in message
    assert names_by_class(two_edge_classes, bbs)[-2] == {None}


def test_every_slot_gets_its_own_copy(builder, database, two_edge_classes):
    e14 = database.get_bb("E14")
    bbs = make(builder, database, two_edge_classes, {-1: e14})
    used = [bb for bb in bbs if bb is not None]
    assert len({id(bb) for bb in used}) == len(used)
    assert all(bb is not e14 for bb in used)


def draft(**changes):
    """Return a draft with only the numbers that acceptance looks at."""
    fields = dict.fromkeys(field.name for field in dataclasses.fields(_Draft))
    fields |= {"rmsds": np.array([0.10, 0.02]), "relax_obj": 0.05, **changes}
    return _Draft(**fields)


@pytest.mark.parametrize(
    ("changes", "accepted"),
    [
        ({}, True),
        ({"rmsds": np.array([0.05, 0.02]), "relax_obj": 0.01}, True),
        # One node fits worse although the average improves.
        ({"rmsds": np.array([0.11, 0.00])}, False),
        # The worst node is as before but the average is higher.
        ({"rmsds": np.array([0.10, 0.06])}, False),
        # The nodes fit, but the cell had to give way.
        ({"relax_obj": 0.06}, False),
    ],
)
def test_draft_must_not_fit_worse_in_any_respect(changes, accepted):
    assert draft(**changes).fits_like(draft()) == accepted
