"""Which nodes the edges of a net join.

RCSR's coordination sequences are the first oracle: nothing in the code that
places edges can make up the right ones. They are counted here by a walk that
shares no code with the package.

Sequences are blind to interpenetration: one net and five copies of it have
the same. The second oracle is therefore the number of copies, counted here
by brute force. The third is the length of the edges, since RCSR scales nets
to unit edges where their symmetry allows it. What none of the three sees is
how the pieces of a weaving are entangled.
"""

import dataclasses
import pickle
import time
import warnings

import numpy as np
import pytest
from net_tools import (
    count_pieces,
    edge_lengths,
    rcsr_nets,
    shell_sizes,
)

from pormake import Topology
from pormake.nets.cgd import parse_cgd
from pormake.nets.connectivity import (
    ExpandedNet,
    coordination_sequences,
    count_copies,
    expand,
)
from pormake.nets.net import (
    NetConnectivityError,
    NetDescription,
    NetEdge,
    NetNode,
)
from pormake.platform.log import logger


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
    """Every vertex has the right neighbors, and no edge takes a detour."""
    net = rcsr_nets()[name]
    topology = Topology.from_net(net)
    assert_published_sequences(topology)
    assert edge_lengths(topology).max() == pytest.approx(longest, abs=0.01)
    assert count_pieces(expand(net), 6) == 6 ** (3 - net.periodicity)


@pytest.mark.parametrize(
    "name, copies, length",
    [
        ("dia-c5", 5, 1.0),  # three copies have shorter edges
        ("pcu-c21*", 21, 32.404),  # orthogonal edges, as pcu should have
        ("pcu-z", 1, 1.0),  # a shorter edge has the same center
        ("ced", 1, 1.0),  # misprinted vertex position
        ("dmp-c", 2, 1.0),  # center that differs from the symbolic one
        ("qbj", 1, 1.5),  # misprinted group of a rod
        ("qbb", 1, 2.77),
    ],
)
def test_nets_that_sequences_cannot_tell_apart(name, copies, length):
    """One net, several interpenetrating ones and distorted ones."""
    net = rcsr_nets()[name]
    expanded = expand(net)
    n = copies if copies > 1 else 6
    assert count_pieces(expanded, n) == copies * n ** (3 - net.periodicity)
    assert expanded.edge_lengths.max() == pytest.approx(length, abs=2e-3)
    assert expanded.edge_lengths.min() > 0.9 * length


@pytest.mark.parametrize("sequence", [(), (4, 12, 24, 42, 64, 92)])
def test_a_choice_between_numbers_of_copies_is_not_made_silently(sequence):
    """A hand-written file need not tell how many nets it describes."""
    net = rcsr_nets()["dia-c5"]
    nodes = [
        dataclasses.replace(node, coordination_sequence=sequence)
        for node in net.nodes
    ]
    unclear = dataclasses.replace(net, nodes=tuple(nodes), copies=None)
    with pytest.raises(
        NetConnectivityError, match="ambiguous: they fit 3 or 5 interpen"
    ):
        expand(unclear)


def test_honeycombs_have_equal_sides():
    """The center printed for ``hcb-c**`` fits, but makes one twice as long."""
    topology = Topology.from_net(rcsr_nets()["hcb-c**"])
    assert_published_sequences(topology)
    assert edge_lengths(topology) == pytest.approx(5.67, abs=0.01)
    assert count_copies(expand(topology.net)) == 4


def test_a_long_edge_is_logged_if_a_shorter_one_fits(caplog, monkeypatch):
    """A record like ``hcb-c**`` as printed must not go unnoticed."""
    monkeypatch.setattr(logger, "propagate", True)
    net = rcsr_nets()["hcb-c**"]
    expand(net)
    assert not caplog.messages
    printed = (NetEdge((0.75, 0.25, 0.25)), net.edges[1])
    expand(dataclasses.replace(net, edges=printed))
    (message,) = caplog.messages
    assert "edge center (0.75, 0.25, 0.25) may be misprinted" in message
    assert "of length 11.02, while none is longer than 5.678" in message


@pytest.mark.parametrize("copies", [2, 4])
def test_a_long_edge_does_not_decide_the_number_of_copies(copies):
    """RCSR's misprint in ``dmp-c`` gives a consistent net by accident.

    One edge is then 1.6 times as long as in the net that was meant, which
    has another number of copies. No sequence can tell.
    """
    net = rcsr_nets()["dmp-c"]
    first = net.edges[0]
    printed = dataclasses.replace(
        net, edges=(first, NetEdge((0.0, 0.5, 0.0))), copies=None
    )
    with pytest.raises(NetConnectivityError, match="copies=2 or copies=4"):
        expand(printed)
    settled = expand(dataclasses.replace(printed, copies=copies))
    assert count_copies(settled) == copies


@pytest.mark.parametrize(
    "name, reason",
    [
        # The record prints 226 and 678 where its own edges give 228 and 676.
        ("laf", "coordination sequences do not match"),
        # A vertex in a position with half of the declared multiplicity.
        ("qyc", "generates 8 nodes from V4 .* should give 16"),
        # A sequence that belongs to another layer.
        ("cmt", "coordination sequences do not match"),
        # Rods come without sequences. One center lies between no two
        # vertices, and no edges give a "4-thread weave" four threads.
        ("qqs", "no two nodes lie opposite each other"),
        ("qca", "separate net.* not 4"),
        # A "braid" of one strand or of three.
        ("qaa", "ambiguous: they fit 1 or 3 .*copies=1 or copies=3"),
    ],
)
def test_contradictory_records_are_refused(name, reason):
    """A net that contradicts its own record must not load."""
    with pytest.raises(NetConnectivityError, match=reason) as error:
        Topology.from_net(rcsr_nets()[name])
    assert f"net {name} (" in str(error.value)


@pytest.mark.parametrize(
    "name, copies", [("qaa", (1, 3)), ("qyc", ()), ("qca", ())]
)
def test_an_error_lists_the_numbers_of_copies_to_choose_from(name, copies):
    """A program that offers the choice need not parse the message."""
    with pytest.raises(NetConnectivityError) as error:
        Topology.from_net(rcsr_nets()[name])
    assert error.value.copies == copies
    assert pickle.loads(pickle.dumps(error.value)).copies == copies


@pytest.mark.parametrize("copies", [1, 3])
def test_the_user_can_settle_the_number_of_copies(copies):
    """RCSR does not tell whether ``qaa`` is one strand or three."""
    topology = Topology.from_net(rcsr_nets()["qaa"], copies=copies)
    assert topology.net.copies == copies


def test_a_wrong_number_of_copies_is_refused():
    """The option settles a doubt; it does not overrule the edges."""
    with pytest.raises(NetConnectivityError, match=r"separate net.* not 2"):
        Topology.from_net(rcsr_nets()["hcb"], copies=2)


@pytest.mark.parametrize("copies", [0, -1, 1.5, True])
def test_the_number_of_copies_must_be_a_count(copies):
    """Anything else is a mistake of the caller."""
    with pytest.raises(ValueError, match="positive integer"):
        Topology.from_net(rcsr_nets()["hcb"], copies=copies)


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
    """Where no other net has edges of similar length, they are taken."""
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


def test_the_search_for_edges_ends():
    """The number of sets of edges grows exponentially with the nodes."""
    umt = pcu(
        space_group="P63/m",
        cell=(3.56422, 3.56422, 4.26416, 90.0, 90.0, 120.0),
        nodes=(
            NetNode("V1", 6, (0.36731, 0.40471, 0.06275)),
            NetNode("V2", 6, (0.17315, 0.32371, 0.25)),
            NetNode("V3", 3, (0.33333, 0.66667, 0.06796)),
            NetNode("V4", 3, (0.28077, 0.10199, 0.12634)),
            NetNode("V5", 3, (0.47065, 0.03021, 0.25)),
        ),
        edges=(),
    )
    start = time.perf_counter()
    with pytest.raises(NetConnectivityError, match="too many ways"):
        expand(umt)
    assert time.perf_counter() - start < 20


def edges_as_set(net):
    """Return the edges, however they are ordered and whichever way round."""
    found = set()
    for (i, j), image in zip(
        net.ends.tolist(), net.images.tolist(), strict=True
    ):
        found.add(min((i, j, *image), (j, i, *(-k for k in image))))
    return found


@pytest.mark.parametrize(
    "name",
    [
        "tbo",
        "sig",  # so many nodes that no search for edges would end
        "fne",  # next to it, there is a net with edges of similar length
        "nbo-a",
    ],
)
def test_nearest_neighbors_are_joined_if_the_file_means_that(database, name):
    """Systre joins them when a file lists no edges."""
    net = database.get_topology(name).net
    joined = expand(dataclasses.replace(net, edges=(), nearest_neighbors=True))
    assert edges_as_set(joined) == edges_as_set(expand(net))
    # Equivalent edges have the same number, and no number is left out.
    assert set(joined.edge_types) == set(range(len(net.edges)))
    by_type = joined.edge_lengths[np.argsort(joined.edge_types)]
    assert (np.diff(by_type) > -1e-3).all()


@pytest.mark.parametrize(
    "name, reason",
    [
        # Two of its four neighbors have four rivals at the same distance.
        ("cds", "neighbors 4 and 5 of node 1 are 1 and 1 away"),
        # Six nodes have the same one among their three nearest.
        ("rht", "6 edges meet at node 2, which should have 3, if every node"),
    ],
)
def test_nearest_neighbors_are_not_guessed(database, name, reason):
    net = database.get_topology(name).net
    bare = dataclasses.replace(net, edges=(), nearest_neighbors=True)
    with pytest.raises(NetConnectivityError, match=reason) as error:
        expand(bare)
    assert str(error.value).endswith("list the edges")


@pytest.mark.parametrize("name, logged", [("pcu", False), ("bcu", True)])
def test_a_near_rival_of_the_nearest_neighbors_is_logged(
    database, caplog, monkeypatch, name, logged
):
    monkeypatch.setattr(logger, "propagate", True)
    net = database.get_topology(name).net
    expand(dataclasses.replace(net, edges=(), nearest_neighbors=True))
    assert ("node 1 is only 1.15 times as far" in caplog.text) == logged


def test_layers_far_wider_than_their_spacing_stay_apart():
    """The spacing between layers is no distance between neighbors."""
    text = """CRYSTAL
      NAME hcb
      GROUP p6mm
      CELL 42.6 42.6 120
      NODE 1 3 1/3 2/3
    END"""
    (net,) = parse_cgd(text)
    assert expand(net).edge_lengths == pytest.approx([24.6] * 3, abs=0.01)


def test_an_oblique_cell_does_not_hide_the_nearest_neighbors():
    """A square lattice, with a cell vector that leans over ten squares.

    Two neighbors are ten cells away; nearby, there is only a chain.
    """
    net = pcu(
        space_group="P1",
        cell=(1.0, 101**0.5, 3.0, 90.0, 90.0, np.degrees(np.arctan(0.1))),
        nodes=(NetNode("V1", 4, (0.0, 0.0, 0.0)),),
        edges=(),
        nearest_neighbors=True,
    )
    with pytest.raises(NetConnectivityError, match="cell is too oblique"):
        expand(net)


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
        (
            {"edges": (NetEdge((0, 0, 5e307), ((0, 0, 0), (0, 0, 1e308))),)},
            "no node lies at the end point",
        ),
        (
            {"edges": (NetEdge((0, 0, 0), ((0, 0, 0), (0, 0, 0))),)},
            "an edge joins node V1 to itself",
        ),
        ({"edges": (NetEdge((0, 0, 0)),)}, "no two nodes lie opposite"),
        (
            {
                "nodes": (
                    NetNode("V1", 6, (0.0, 0.0, 0.0)),
                    NetNode("V2", 6, (1.0, 0.0, 0.0)),
                )
            },
            "nodes V1 and V2 are equivalent in Pm-3m; list only one",
        ),
        ({"cell": (1.0, 1.0, 1.2, 90.0, 90.0, 90.0)}, "is no cell of Pm-3m"),
        ({"cell": (0.0, 0.0, 0.0, 90.0, 90.0, 90.0)}, "is no cell"),
        ({"cell": (1.0, 1.0, 1.0, 90.0, 0.0, 90.0)}, "is no cell"),
        ({"cell": (1.0, 1.0, float("nan"), 90, 90, 90)}, "is no cell"),
        ({"cell": None, "edges": ()}, "without a cell"),
        ({"edges": (NetEdge((0.1, 0.2, 0.3)),)}, "no two nodes lie opposite"),
        ({"periodicity": 2}, "repeats along more than 2 axes"),
        (
            {
                "nodes": (NetNode("V1", 0, (0.0, 0.0, 0.0)),),
                "edges": (),
                "nearest_neighbors": True,
            },
            "none of its nodes has a neighbor",
        ),
        ({"copies": 2}, r"the edges form 1 separate net\(s\), not 2"),
    ],
)
def test_inconsistent_descriptions_are_refused(changes, reason):
    """The reason names what is wrong in terms of the source."""
    with pytest.raises(NetConnectivityError, match=reason):
        expand(pcu(**changes))


@pytest.mark.parametrize("angles", [(90.0, 90.0, 200.0), (60.0, 60.0, 130.0)])
def test_impossible_angles_are_refused_unless_the_group_fixes_them(angles):
    """RCSR prints 1200.0 for 120.0 in some records."""
    cell = (1.0, 1.0, 1.0, *angles)
    np.testing.assert_allclose(
        expand(pcu(cell=cell)).cell, np.eye(3), atol=1e-9
    )
    with pytest.raises(NetConnectivityError, match="is no cell of P1"):
        expand(pcu(cell=cell, space_group="P1"))


def test_nets_in_unusual_settings_load_without_warnings():
    """This one is no standard setting, which is no reason to complain."""
    x = np.array([0.03, 0.05, 0.08])
    pair = pcu(
        space_group="C12/n1",
        nodes=(NetNode("V1", 1, tuple(x)),),
        edges=(NetEdge((0, 0, 0), (tuple(x), tuple(-x))),),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(expand(pair).ends) == 4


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


def test_copies_within_one_cell_are_counted():
    """Pieces may also lie side by side instead of a lattice vector apart."""
    double = pcu(space_group="Im-3m")
    assert len(expand(double).positions) == 2
    assert count_copies(expand(double)) == 2
