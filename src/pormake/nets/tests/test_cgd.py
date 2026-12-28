"""The .cgd reader: syntax in, NetDescription or a located error out.

What Systre accepts was taken from its parser and its table of space groups
(https://github.com/odf/gavrog, ``NetParser.java`` and ``sgtable.data``).
"""

import dataclasses
import logging
import time

import numpy as np
import pytest

from pormake.nets.cgd import format_cgd, parse_cgd, read_cgd_nets
from pormake.nets.connectivity import expand
from pormake.nets.net import (
    SPACING,
    NetConnectivityError,
    NetEdge,
    NetFormatError,
    plain_net,
)

PCU = """\
CRYSTAL
  NAME pcu
  GROUP Pm-3m
  CELL 1.00000 1.00000 1.00000 90.0000 90.0000 90.0000
  NODE 1 6  0.00000 0.00000 0.00000
  EDGE  0.00000 0.00000 0.00000   0.00000 0.00000 1.00000
# EDGE_CENTER  0.00000 0.00000 0.50000
END
"""

TWO_ORIGINS = """
Pnnn Pban Pncb Pcna Pmmn Pnmm Pmnm Ccca Cccb Abaa Acaa Bbcb Bbab Fddd P4/n
P42/n I41/a P4/nbm P4/nnc P4/nmm P4/ncc P42/nbc P42/nnm P42/nmc P42/ncm
I41/amd I41/acd Pn-3 Fd-3 Pn-3n Pn-3m Fd-3m Fd-3c
"""


def record(*lines):
    """Wrap lines in a CRYSTAL block."""
    return "\n".join(["CRYSTAL", *lines, "END", ""])


def test_reads_every_field_of_a_net():
    """Values, comments and derived midpoints of the common dialect."""
    (net,) = parse_cgd(PCU, source="pcu.cgd")
    assert net.name == "pcu"
    assert net.space_group == "Pm-3m"
    assert net.cell == (1.0, 1.0, 1.0, 90.0, 90.0, 90.0)
    assert net.periodicity == 3
    (node,) = net.nodes
    assert (node.label, node.coordination_number) == ("1", 6)
    assert net.edges == (
        NetEdge((0.0, 0.0, 0.5), ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))),
    )
    assert net.source == "pcu.cgd:1"


def test_reads_several_records_in_order(tmp_path):
    """A bulk file yields one net per record."""
    path = tmp_path / "two.cgd"
    path.write_text(PCU + "\n" + PCU.replace("NAME pcu", 'NAME "p q"'))
    assert [net.name for net in read_cgd_nets(path)] == ["pcu", "p q"]


def test_reads_the_hand_written_dialect():
    """Lower case, ATOM lists on their own lines, and labeled end points."""
    text = record(
        "name x",
        "group P1",
        "atom",
        "1 2 0.1 0.2 0.3",
        '"b" 2 0.5 0.5 0.5',
        "edge b 1.1 0.2 0.3",
    )
    (net,) = parse_cgd(text)
    assert [node.label for node in net.nodes] == ["1", "b"]
    assert net.edges[0].endpoints == ((0.5, 0.5, 0.5), (1.1, 0.2, 0.3))
    assert net.cell is None


def test_reads_the_syntax_that_systre_documents():
    """Synonyms, names of several words, fractions and pairs of labels."""
    text = record(
        "ID real CdSO4",
        "SPACEGROUP P1",
        "VERTICES",
        "1 2 1/8 -5/8 +0.5",
        "2 2 0 0 1/2",
        "BONDS",
        "1 2",
        "2 1.125 -5/8 1/2",
    )
    (net,) = parse_cgd(text)
    assert net.name == "real CdSO4"
    first, second = (0.125, -0.625, 0.5), (0.0, 0.0, 0.5)
    assert [node.position for node in net.nodes] == [first, second]
    assert [edge.endpoints for edge in net.edges] == [
        (first, second),
        (second, (1.125, -0.625, 0.5)),
    ]


SYSTRE_LON = """
CRYSTAL
NAME lon
GROUP P63/mmc
CELL 1.6331 1.6331 2.6667 90.0 90.0 120.0
VERTICES
  "V1" 4 0.3333 0.6667 0.0625
COORDINATION_SEQUENCES
  4 12 25 44 67 96 130 170 214 264
VERTEX_SYMBOLS
  6(2).6(2).6(2).6(2).6(2).6(2)
EDGE_CENTERS
  "E1" 2 0.3333 0.6667 0.25
  "E2" 2 0.5 0.0 0.0
END
"""


def test_reads_a_net_with_coordination_sequences():
    """The record is one of the tests of Systre itself."""
    (net,) = parse_cgd(SYSTRE_LON)
    sequence = (4, 12, 25, 44, 67, 96, 130, 170, 214, 264)
    assert net.nodes[0].coordination_sequence == sequence
    assert len(expand(net).ends) == 8


def test_a_net_is_checked_against_its_coordination_sequences():
    """Systre, too, refuses a file that contradicts itself."""
    (net,) = parse_cgd(SYSTRE_LON.replace("4 12 25 44", "4 12 24 42"))
    with pytest.raises(NetConnectivityError, match="sequences do not match"):
        expand(net)


@pytest.mark.parametrize("sequence", ["6", "6 18", "6 18 38 66"])
def test_a_short_coordination_sequence_is_enough(sequence):
    (net,) = parse_cgd(PCU.replace("END", f"CS {sequence}\nEND"))
    assert len(expand(net).ends) == 3


def test_ten_shells_of_a_coordination_sequence_are_compared():
    """As in Systre; the time for more grows with their cube."""
    sequence = "CS 6 18 38 66 102 146 198 258 326 402"
    right = PCU.replace("END", f"{sequence} {90 * '1 '}\nEND")
    start = time.perf_counter()
    expand(parse_cgd(right)[0])
    assert time.perf_counter() - start < 1

    with pytest.raises(NetConnectivityError, match="sequences do not match"):
        expand(parse_cgd(right.replace(" 402 ", " 401 "))[0])


def test_coordination_sequences_belong_to_the_nodes_in_order():
    text = record(
        "NAME x",
        "GROUP P1",
        "NODE a 1 0 0 0",
        "CS 1 1",
        "NODE b 2 0.5 0 0",
        "CS 2 0",
    )
    (net,) = parse_cgd(text)
    sequences = [node.coordination_sequence for node in net.nodes]
    assert sequences == [(1, 1), (2, 0)]


def test_a_file_without_edges_means_the_nearest_neighbors():
    """So does Systre read it, unless edges or their centers are listed."""
    lines = PCU.splitlines(keepends=True)
    [edge] = [line for line in lines if line.startswith("  EDGE")]
    (net,) = parse_cgd(PCU.replace(edge, ""))
    assert net.nearest_neighbors
    assert len(expand(net).ends) == 3
    for listed in PCU, PCU.replace(edge, "EDGE_CENTER 0 0 0.5\n"):
        assert not parse_cgd(listed)[0].nearest_neighbors


def test_edge_centers_may_be_given_like_nodes():
    """Systre wants a label and the number of neighbors, which is two."""
    lines = ["NAME x", "GROUP P1", "NODE 1 2 0 0 0"]
    bare = parse_cgd(record(*lines, "EDGE_CENTER 0.5 0 0"))
    labeled = parse_cgd(record(*lines, "EDGE_CENTER 2 2 0.5 0 0"))
    assert bare == labeled


def test_two_numbers_are_the_ends_of_an_edge_in_a_rod():
    """There, a coordinate can look like the label of a node."""
    text = record(
        "NAME rod", "GROUP op1", "NODE 1 2 0.5", "NODE V 2 0", "EDGE 1 1.5"
    )
    (net,) = parse_cgd(text)
    assert net.edges[0].endpoints == ((0.0, 0.0, 1.0), (0.0, 0.0, 1.5))
    (net,) = parse_cgd(text.replace("EDGE 1 1.5", "EDGE V 1"))
    assert net.edges[0].endpoints == ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def test_edge_centers_follow_edges_and_have_no_end_points():
    """Edge tags depend on this order."""
    text = record(
        "NAME x",
        "GROUP P1",
        "NODE 1 4 0 0 0",
        "EDGE_CENTER 0.5 0 0",
        "EDGE 0 0 0 0 1 0",
    )
    (net,) = parse_cgd(text)
    assert [edge.endpoints is None for edge in net.edges] == [False, True]


def test_layer_is_embedded_in_the_ab_plane():
    """A plane group gives z = 0, spacing along c and periodicity 2."""
    text = record(
        "NAME hcb",
        "GROUP p6mm",
        "CELL 1.73205 1.73205 120.0",
        "NODE 1 3  0.33333 0.66667",
        "EDGE  0.33333 0.66667   0.66667 0.33333",
    )
    (net,) = parse_cgd(text)
    assert net.periodicity == 2
    assert net.space_group == "P6mm"
    assert net.cell == (1.73205, 1.73205, SPACING, 90.0, 90.0, 120.0)
    assert net.nodes[0].position == (0.33333, 0.66667, 0.0)
    assert net.edges[0].center == pytest.approx((0.5, 0.5, 0.0))


def test_rod_is_embedded_along_c():
    """A line group gives x = y = 0 and periodicity 1."""
    text = record(
        "NAME rod", "GROUP opm", "NODE V1 2 0.0", "EDGE 0.0 1.0", "EDGE V1 1.0"
    )
    (net,) = parse_cgd(text)
    assert net.periodicity == 1
    assert net.space_group == "P11m"
    assert net.cell is None
    ends = ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    assert [edge.endpoints for edge in net.edges] == [ends, ends]


@pytest.mark.parametrize(
    "symbol, expected",
    [
        ("Fd-3m", "Fd-3m:2"),  # Systre reads the second origin choice
        ("Fd-3m:1", "Fd-3m:1"),
        ("R-3m", "R-3m"),
        ("Cmca", "Cmce"),
        ("P21/c", "P121/c1"),
        ("P21", "P1211"),
        ("I2/a", "I12/a1"),
        ("P112/m", "P112/m"),
        ("Fm3m", "Fm-3m"),
        ("P432", "P432"),
    ],
)
def test_space_group_settings(symbol, expected):
    """Bare symbols get the setting the format implies."""
    text = record("NAME x", f"GROUP {symbol}", "NODE 1 4 0 0 0")
    assert parse_cgd(text)[0].space_group == expected


@pytest.mark.parametrize(
    "symbol",
    TWO_ORIGINS.split(),
)
def test_groups_with_two_origins_have_an_inversion_center_at_zero(symbol):
    """Systre lists this choice first; the other has no node at -x."""
    text = record(
        "NAME x",
        f"GROUP {symbol}",
        "CELL 9 9 9 90 90 90",
        "NODE 1 1 0.03 0.05 0.08",
        "EDGE 1 -0.03 -0.05 -0.08",
    )
    net = expand(parse_cgd(text)[0])
    assert 2 * len(net.ends) == len(net.positions)


def test_layers_and_rods_may_have_three_coordinates():
    """PERIODICITY tells how many of the directions of a 3D cell repeat."""
    lines = [
        "NAME x",
        "GROUP P1",
        "CELL 1 1 10 90 90 90",
        "NODE 1 4 0 0 0.25",
        "EDGE 0 0 0.25 1 0 0.25",
        "EDGE 0 0 0.25 0 1 0.25",
    ]
    (net,) = parse_cgd(record(*lines, "PERIODICITY 2"))
    assert net.periodicity == 2
    assert net.cell[2] == 10
    assert net.nodes[0].position == (0, 0, 0.25)
    (net,) = parse_cgd(record(*lines))
    assert net.periodicity == 3


def test_written_nets_can_be_read():
    """A net without symmetry has the same nodes and edges afterwards."""
    net = plain_net(
        'a "new" #net',
        (5.0, 6.0, 7.0, 90.0, 100.0, 90.0),
        np.array([[0.1, 0.2, 0.3], [0.5, 0.5, 2 / 3]]),
        [(0, 1), (1, 1)],
        [(0, 0, 0), (-1, 0, 1)],
        periodicity=2,
    )
    text = format_cgd(net)
    (again,) = parse_cgd(text)
    assert again.name == "a 'new' #net"
    assert again.space_group == "P1"
    assert again.cell == net.cell
    assert again.periodicity == 2
    assert [node.coordination_number for node in again.nodes] == [1, 3]
    for node, expected in zip(again.nodes, net.nodes, strict=True):
        assert node.position == pytest.approx(expected.position, abs=1e-6)
    for edge, expected in zip(again.edges, net.edges, strict=True):
        np.testing.assert_allclose(
            edge.endpoints, expected.endpoints, atol=1e-6
        )
    np.testing.assert_allclose(
        again.edges[1].endpoints,
        [(0.5, 0.5, 2 / 3), (-0.5, 0.5, 5 / 3)],
        atol=1e-6,
    )


@pytest.mark.parametrize("missing", ["cell", "end points"])
def test_a_net_that_cannot_be_written_is_named(missing):
    """Nets of RCSR may have no cell and only the centers of their edges."""
    net = plain_net(
        "dia", (1, 1, 1, 90, 90, 90), [[0, 0, 0]], [(0, 0)], [(1, 0, 0)], 3
    )
    if missing == "cell":
        net = dataclasses.replace(net, cell=None)
    else:
        edge = dataclasses.replace(net.edges[0], endpoints=None)
        net = dataclasses.replace(net, edges=(edge,))
    with pytest.raises(TypeError, match=f"net dia has .*{missing}"):
        format_cgd(net)


@pytest.mark.parametrize(
    "lines, line, message",
    [
        (["NAME x", "GROUP P1", "NODE 1 q 0 0 0"], 4, "coordination number"),
        (["NAME x", "GROUP P1", "NODE 1 2 0 0"], 4, "3 coordinates"),
        (["NAME x", "GROUP P1", "NODE 1 2 0 0 z"], 4, "numbers"),
        (["NAME x", "GROUP p7", "NODE 1 2 0 0"], 3, "group 'p7'"),
        (["NAME x", 'GROUP ""', "NODE 1 2 0 0"], 3, "group ''"),
        (["NAME x", "GROUP P1", "CELL 1 1 1", "NODE 1 2 0 0 0"], 4, "cell"),
        (["NAME x", "GROUP P1"], 1, "no NODE"),
        (["NAME x", "NODE 1 2 0 0 0"], 1, "no GROUP"),
        (["NAME x", "NAME y", "GROUP P1"], 3, "twice"),
        (["NAME x", "COLOR red"], 3, "'COLOR'"),
        (
            ["NAME x", "GROUP P1", "NODE 1 2 0 0 0", "PERIODICITY 4"],
            5,
            "1, 2 or 3",
        ),
        (
            ["NAME x", "GROUP p1", "NODE 1 2 0 0", "PERIODICITY 1"],
            5,
            "repeats in 2",
        ),
        (["NAME x", "12 3"], 3, "expected a keyword, got '12'"),
        (["12 3"], 2, "expected a keyword, got '12'"),
        (["NAME", "GROUP P1", "NODE 1 2 0 0 0"], 1, "no NAME"),
        # A keyword that is unknown must not be taken for a label.
        (["NAME x", "NODE 1 2 0 0 0", "RADIUS 4"], 4, "keyword 'RADIUS'"),
        (
            ["NAME x", "GROUP P1", "NODE 1 2 0 0 0", "CS 2 2", "2 2"],
            6,
            "one coordination sequence per node, got 2 for 1",
        ),
        (
            ["NAME x", "GROUP P1", "NODE 1 2 0 0 0", "CS 2 2.5"],
            5,
            "numbers of neighbors",
        ),
        (["NAME x", "GROUP P1", "NODE 1 \u00b2 0 0 0"], 4, "coordination"),
        (["NAME x", "GROUP P1", "NODE 1 2 0 0 1/0"], 4, "numbers"),
        (["NAME x", "GROUP P1", "NODE 1 2 0 0 nan"], 4, "numbers"),
        (
            ["NAME x", "GROUP P1", "NODE 1 2 0 0 0", "EDGE 1 2"],
            5,
            "labeled '2'",
        ),
        (
            ["NAME x", "GROUP P1", "NODE 1 2 0 0 0", "EDGE_CENTER 1 3 0 0 0"],
            5,
            "two neighbors",
        ),
        (
            ["NAME x", "GROUP P1", "NODE 1 2 0 0 0", "NODE 1 2 0 0 1"],
            5,
            "twice",
        ),
        (
            ["NAME x", "GROUP P1", "NODE 1 2 0 0 0", "EDGE 9 0 0 1"],
            5,
            "labeled '9'",
        ),
        (
            ["NAME x", "GROUP P1", "NODE 1 2 0 0 0", "EDGE 0 0 0 1 1"],
            5,
            "end points",
        ),
    ],
)
def test_errors_name_the_file_and_line(lines, line, message):
    """Malformed records are rejected where they are malformed."""
    with pytest.raises(NetFormatError) as error:
        parse_cgd(record(*lines), source="bad.cgd")
    assert str(error.value).startswith(f"bad.cgd:{line}: ")
    assert message in str(error.value)


@pytest.mark.parametrize("text", ["", "# only a comment\n", "NAME x\n"])
def test_text_without_a_record_is_rejected(text):
    """An empty result would look like an empty database."""
    with pytest.raises(NetFormatError):
        parse_cgd(text)


@pytest.mark.parametrize(
    "data",
    [
        b"\xef\xbb\xbf" + PCU.encode(),
        PCU.replace("\n", "\r\n").encode(),
        PCU.replace("# EDGE", "# 1 \u00c5 \u0085 EDGE").encode("latin-1"),
    ],
    ids=["byte-order mark", "Windows newlines", "Latin-1"],
)
def test_text_files_of_any_origin(data, tmp_path):
    """Editors on other systems save the same text in other bytes."""
    path = tmp_path / "pcu.cgd"
    path.write_bytes(data)
    assert read_cgd_nets(path) == parse_cgd(PCU)


def test_text_after_the_last_record_is_ignored(caplog, monkeypatch):
    """Published files end with stray numbers."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    assert parse_cgd(PCU + "12399\n\n1 2 3\n", "acs.cgd") == parse_cgd(PCU)
    (message,) = caplog.messages
    assert "acs.cgd:9: expected CRYSTAL, got '12399'; ignored" in message


def test_text_between_records_is_rejected():
    """It may be a net whose first line has a typing error."""
    with pytest.raises(NetFormatError, match=r":9: expected CRYSTAL, got 'x'"):
        parse_cgd(PCU + "x\n" + PCU)


def test_unterminated_record_is_rejected():
    """A truncated file must not yield its half-read last net."""
    with pytest.raises(NetFormatError, match="no END"):
        parse_cgd(PCU.replace("END\n", ""))


def test_any_truncation_or_mangling_gives_a_net_or_a_format_error():
    """No input makes the reader fail in any other way."""
    for cut in range(len(PCU)):
        for text in (PCU[:cut], PCU[:cut] + "?" + PCU[cut + 1 :], PCU[cut:]):
            try:
                nets = parse_cgd(text)
            except NetFormatError:
                continue
            assert nets


@pytest.mark.parametrize("period", [1.0, 3.57, 15.0])
def test_a_rod_with_a_given_period_has_an_orthogonal_cell(period):
    """The line runs along c and the other two directions are empty."""
    source = record(
        "NAME rod", "GROUP op1", f"CELL {period}", "NODE V1 2 0", "EDGE 0 1"
    )
    (rod,) = parse_cgd(source)
    assert rod.cell == (SPACING, SPACING, period, 90, 90, 90)
    (again,) = parse_cgd(format_cgd(rod))
    assert again.cell == rod.cell
