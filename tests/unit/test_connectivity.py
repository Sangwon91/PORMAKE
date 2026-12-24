"""Which nodes the edges of a net join.

RCSR's coordination sequences are the oracle: a wrong edge changes them, and
nothing in the code that places edges can make up the right ones. They are
counted here by a walk that shares no code with the package.
"""

import dataclasses

import numpy as np
import pytest
from net_checks import edge_lengths, rcsr_nets, shell_sizes

from pormake import Topology
from pormake.connectivity import coordination_sequences, expand
from pormake.net import (
    NetConnectivityError,
    NetDescription,
    NetEdge,
    NetNode,
)


def assert_published_sequences(topology, n_shells=5):
    """Compare every node type with the sequence in the description."""
    found = [
        shell_sizes(
            topology, int(np.argmax(topology.node_types == t)), n_shells
        )
        for t in topology.unique_node_types
    ]
    published = [
        list(node.coordination_sequence[:n_shells])
        for node in topology.net.nodes
    ]
    assert sorted(found) == sorted(published)


def pcu(**changes):
    """Describe the primitive cubic net, with some fields changed."""
    net = NetDescription(
        name="pcu",
        space_group="Pm-3m",
        cell=(1.0, 1.0, 1.0, 90.0, 90.0, 90.0),
        nodes=(NetNode("V1", 6, (0.0, 0.0, 0.0)),),
        edges=(NetEdge((0.0, 0.0, 0.5), ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))),),
    )
    return dataclasses.replace(net, **changes)


@pytest.mark.parametrize(
    "name, longest",
    [
        ("pcu", 1.0),
        ("dia", 1.0),  # two origin choices
        ("cdh", 2.0),  # one center bisects two equally distant pairs
        ("nip", 1.0),  # monoclinic, in a wrongly named group
        ("llw-z", 1.0),  # rhombohedral
        ("shb", 1.0),  # misprinted vertex position
        ("xxv", 1.0),  # sequences in another order than the vertices
        ("ecz", 0.955),  # misprinted edge center and coordination number
        ("xat", 1.0),  # misprinted center that bisects distant vertices
        ("hcb", 1.0),  # layers list no edges
        ("sdy", 1.0),  # layer with an angle of 10 degrees
        ("sdc", 1.0),  # layer that is not normal to c
    ],
)
def test_records_with_only_midpoints_give_the_published_net(name, longest):
    """Sequences prove the graph, and lengths that no edge takes a detour."""
    topology = Topology.from_net(rcsr_nets()[name])
    assert_published_sequences(topology)
    assert edge_lengths(topology).max() == pytest.approx(longest, abs=0.01)


@pytest.mark.parametrize(
    "name, reason",
    [
        # The record prints 226 and 678 where its own edges give 228 and 676.
        ("laf", "coordination sequences do not match"),
        # A vertex in a position with half of the declared multiplicity.
        ("qyc", "generates 8 nodes from V4 .* should give 16"),
        # A sequence that belongs to another layer.
        ("cmt", "coordination sequences do not match"),
        # Rods come without sequences. Two nets fit these centers equally
        # well, and one center lies between no two vertices.
        ("qca", "fit more than one net"),
        ("qqs", "no two nodes lie opposite each other"),
    ],
)
def test_contradictory_records_are_refused(name, reason):
    """A net that cannot be proven right must not load."""
    with pytest.raises(NetConnectivityError, match=reason) as error:
        Topology.from_net(rcsr_nets()[name])
    assert f"net {name} (" in str(error.value)


@pytest.mark.parametrize("name", ["cdh", "dia", "ecz", "nip", "hcb"])
def test_a_wrong_sequence_is_never_accepted(name):
    """Sequences are compared, not just used to pick the best candidate."""
    net = rcsr_nets()[name]
    node, *others = net.nodes
    first, second, *rest = node.coordination_sequence
    wrong = dataclasses.replace(
        node, coordination_sequence=(first, second, rest[0] + 1, *rest[1:])
    )
    with pytest.raises(NetConnectivityError, match="do not match"):
        expand(dataclasses.replace(net, nodes=(wrong, *others)))


def test_midpoints_without_sequences_give_the_shortest_edges():
    """Without proof the net with near-equal, short edges is taken."""
    net = rcsr_nets()["cdh"]
    bare = dataclasses.replace(
        net,
        nodes=tuple(
            dataclasses.replace(node, coordination_sequence=())
            for node in net.nodes
        ),
    )
    np.testing.assert_array_equal(expand(bare).ends, expand(net).ends)
    np.testing.assert_array_equal(expand(bare).images, expand(net).images)


def test_equivalent_edges_in_the_source_count_once():
    """Some files list an edge again as one of its images."""
    twice = pcu(
        edges=(
            *pcu().edges,
            NetEdge((0.5, 0.0, 0.0), ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0))),
        )
    )
    assert len(expand(twice).ends) == 3


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"nodes": ()}, "no nodes"),
        ({"space_group": "Pm-3q"}, "unknown space group 'Pm-3q'"),
        (
            {"nodes": (NetNode("V1", 5, (0.0, 0.0, 0.0)),)},
            "6 edges meet at node V1, which should have 5",
        ),
        (
            {"nodes": (NetNode("V1", 6, (0.0, 0.0, 0.0), (6, 18, 39)),)},
            "coordination sequences do not match",
        ),
        (
            {"nodes": (NetNode("V1", 6, (0.0, 0.0, 0.0), (), 2),)},
            "generates 1 nodes from V1 .* should give 2",
        ),
        (
            {"nodes": (NetNode("V1", 6, (0.0, 0.0018, 0.0018)),)},
            "neither on nor clearly off a special position",
        ),
        (
            {"edges": (NetEdge((0, 0, 0.3), ((0, 0, 0), (0, 0, 0.6))),)},
            r"no node lies at the end point \(0, 0, 0.6\)",
        ),
        ({"cell": (1.0, 1.0, 1.2, 90.0, 90.0, 90.0)}, "contradicts Pm-3m"),
        ({"cell": None, "edges": ()}, "without a cell"),
        ({"edges": (NetEdge((0.1, 0.2, 0.3)),)}, "no two nodes lie opposite"),
        ({"periodicity": 2}, "repeats along more than 2 axes"),
    ],
)
def test_inconsistent_descriptions_are_refused(changes, reason):
    """The reason names what is wrong in terms of the source."""
    with pytest.raises(NetConnectivityError, match=reason):
        expand(pcu(**changes))


def test_rounded_coordinates_are_moved_to_their_special_position():
    """Sources print 0.3333 for 1/3, which equivalent nodes must not see."""
    hcb = expand(rcsr_nets()["hcb"])
    thirds = [[1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.0]]
    np.testing.assert_allclose(hcb.positions, thirds, atol=1e-9)


def test_wrong_angles_are_corrected_where_the_group_fixes_them():
    """The lengths of the source are kept."""
    net = rcsr_nets()["sdy"]
    assert net.cell[3:] == (10.0, 90.0, 90.0)
    topology = Topology.from_net(net)
    np.testing.assert_allclose(topology.atoms.cell.angles(), 90.0)
    assert sorted(topology.atoms.cell.lengths()) == pytest.approx(
        sorted(net.cell[:3])
    )


@pytest.mark.parametrize(
    "space_group, coordination, periodicity, lengths",
    [("Pm-3m", 6, 3, [1, 1, 1]), ("P4/mmm", 4, 2, [1, 1, 10])],
)
def test_a_missing_cell_is_derived_from_unit_edges(
    space_group, coordination, periodicity, lengths
):
    """Systre files may leave out the cell of a net with given edges."""
    net = pcu(
        space_group=space_group,
        cell=None,
        nodes=(NetNode("V1", coordination, (0.0, 0.0, 0.0)),),
        edges=(NetEdge((0.5, 0, 0), ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))),),
        periodicity=periodicity,
    )
    np.testing.assert_allclose(expand(net).cell, np.diag(lengths), atol=1e-9)


def test_an_edge_center_may_be_as_inexact_as_a_node():
    """Mirroring a node at a center doubles the error of the center."""
    chain = pcu(
        space_group="P1",
        cell=(2.0, 3.0, 3.0, 90.0, 90.0, 90.0),
        nodes=(
            NetNode("V1", 2, (0.25, 0.5, 0.5)),
            NetNode("V2", 2, (0.75, 0.5, 0.5)),
        ),
        edges=(NetEdge((0.5015, 0.5, 0.5)), NetEdge((0.0, 0.5, 0.5))),
    )
    np.testing.assert_allclose(expand(chain).edge_lengths, 1.0)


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
