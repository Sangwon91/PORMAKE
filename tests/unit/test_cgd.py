"""The .cgd reader: syntax in, NetDescription or a located error out."""

import pytest

from pormake.cgd import parse_cgd, read_cgd_nets
from pormake.net import SPACING, NetEdge, NetFormatError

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
        "a 2 0.1 0.2 0.3",
        "b 2 0.5 0.5 0.5",
        "edge b 1.1 0.2 0.3",
    )
    (net,) = parse_cgd(text)
    assert [node.label for node in net.nodes] == ["a", "b"]
    assert net.edges[0].endpoints == ((0.5, 0.5, 0.5), (1.1, 0.2, 0.3))
    assert net.cell is None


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
    ],
)
def test_space_group_settings(symbol, expected):
    """Bare symbols get the setting the format implies."""
    text = record("NAME x", f"GROUP {symbol}", "NODE 1 4 0 0 0")
    assert parse_cgd(text)[0].space_group == expected


@pytest.mark.parametrize(
    "lines, line, message",
    [
        (["NAME x", "GROUP P1", "NODE 1 q 0 0 0"], 4, "coordination number"),
        (["NAME x", "GROUP P1", "NODE 1 2 0 0"], 4, "3 coordinates"),
        (["NAME x", "GROUP P1", "NODE 1 2 0 0 z"], 4, "numbers"),
        (["NAME x", "GROUP p7", "NODE 1 2 0 0"], 3, "group 'p7'"),
        (["NAME x", "GROUP P1", "CELL 1 1 1", "NODE 1 2 0 0 0"], 4, "cell"),
        (["NAME x", "GROUP P1"], 1, "no NODE"),
        (["NAME x", "NODE 1 2 0 0 0"], 1, "no GROUP"),
        (["NAME x", "NAME y", "GROUP P1"], 3, "twice"),
        (["NAME x", "COLOR red"], 3, "'COLOR'"),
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
