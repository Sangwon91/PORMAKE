"""The reader of RCSR's data files: records in, net descriptions out.

The files are typed by hand and full of slips. One bad record must never
cost the other thousands, and a slip must never become a wrong net.
"""

import logging
import random

import pytest
from net_tools import DATA, rcsr_nets

from pormake.nets.net import NetEdge, NetNode
from pormake.nets.rcsr_format import (
    normalize_space_group,
    parse_layers,
    parse_nets,
    parse_rods,
)


@pytest.fixture
def log_records():
    """Collect what the package logs, which does not reach the root logger."""
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger = logging.getLogger("pormake")
    logger.addHandler(handler)
    yield records
    logger.removeHandler(handler)


def raw(file, symbol):
    """Return one record of a kept data file, without its padding."""
    text = (DATA / "rcsr" / file).read_text()
    lines = [" ".join(line.split()) for line in text.splitlines()]
    start = lines.index(symbol) - 2
    return "\n".join(lines[start : lines.index("start", start + 1)]) + "\n"


def test_net_record():
    """Every field of a 3-periodic record that the package uses."""
    (net,) = parse_nets(raw("3dall.txt", "pcu"), "file")
    assert (net.name, net.space_group) == ("pcu", "Pm-3m")
    assert net.cell == (1.0, 1.0, 1.0, 90.0, 90.0, 90.0)
    assert net.periodicity == 3
    assert net.source == "file"
    assert net.nodes == (
        NetNode(
            "V1",
            6,
            (0.0, 0.0, 0.0),
            (6, 18, 38, 66, 102, 146, 198, 258, 326, 402),
            1,
        ),
    )
    assert net.edges == (NetEdge((0.5, 0.0, 0.0)),)


def test_layer_record():
    """Layers have sequences but neither edges nor multiplicities."""
    (net,) = parse_layers(raw("2dall.txt", "hcb"))
    assert (net.name, net.space_group) == ("hcb", "P6/mmm")
    assert net.periodicity == 2
    assert net.edges == ()
    (node,) = net.nodes
    assert node.coordination_number == 3
    assert node.coordination_sequence[:4] == (3, 6, 9, 12)
    assert node.multiplicity is None


def test_rod_record():
    """Rods have edge centers but no sequences."""
    (net,) = parse_rods(raw("1dall.txt", "qbb"))
    # The group is printed as P-6m2, whose mirrors miss both centers.
    assert (net.name, net.space_group) == ("qbb", "P-62m")
    assert net.periodicity == 1
    assert net.nodes == (NetNode("V1", 4, (0.4, 0.0, 0.0)),)
    # The second center is printed as "0..2 0.2 0.0".
    assert net.edges == (NetEdge((0.4, 0.0, 0.5)), NetEdge((0.2, 0.2, 0.0)))


@pytest.mark.parametrize(
    "name, copies",
    [
        ("pcu", 1),
        ("ced", 1),
        ("hcb", 1),
        ("qbb", 1),
        ("dia-c5", 5),
        ("pcu-c21*", 21),
        ("qaf", 5),  # 5-strand braid
        ("qca", 4),  # 4 thread weave
        ("qaa", None),  # just a braid
    ],
)
def test_the_number_of_interpenetrating_nets(name, copies):
    """Weavings tell it in their symbol or name; all others are one net."""
    assert rcsr_nets()[name].copies == copies


@pytest.mark.parametrize(
    "printed, expected",
    [
        ("P6(3)/mmc", "P63/mmc"),
        ("Fd-3m", "Fd-3m:2"),
        ("R-3m", "R-3m:H"),
        ("C2/c", "C12/c1"),
        ("P2(1)", "P1211"),
        ("Pm", "P1m1"),
        ("Cmca", "Cmce"),
        ("P-1", "P-1"),
        ("P4/nnc:1", "P4/nnc:1"),
    ],
)
def test_space_group_notation(printed, expected):
    """RCSR's symbols are rewritten to those that every reader returns."""
    assert normalize_space_group(printed) == expected


def replaced(record, line, new):
    """Return a record with one of its lines, given by content, replaced."""
    lines = record.splitlines()
    lines[lines.index(line)] = new
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "parse, file, symbol, line, new, reason",
    [
        (parse_nets, "3dall.txt", "pcu", "Pm-3m 221", "", "space group"),
        (parse_layers, "2dall.txt", "hcb", "P6/mmm", "", "space group"),
        (parse_rods, "1dall.txt", "qbb", "P-6m2", "", "space group"),
        (parse_nets, "3dall.txt", "pcu", "V1 6", "V1", "coordination number"),
        (parse_nets, "3dall.txt", "pcu", "1 a", "a", "Wyckoff position"),
        (parse_rods, "1dall.txt", "qbb", "V1 4 0.4 0.0 0.0", "", "label"),
        (
            parse_rods,
            "1dall.txt",
            "qbb",
            "V1 4 0.4 0.0 0.0",
            "V1 x 0.4 0.0 0.0",
            "coordination number",
        ),
        (parse_rods, "1dall.txt", "qbb", "E1 0.4 0.0 0.5", "", "coordinates"),
    ],
)
def test_a_malformed_record_is_skipped_and_reported(
    parse, file, symbol, line, new, reason, log_records
):
    """The other records of the file stay usable."""
    good = raw(file, symbol)
    broken = replaced(good, line, new).replace(f"\n{symbol}\n", "\nbad\n")
    nets = parse(good + broken + good, "file")
    assert [net.name for net in nets] == [symbol, symbol]
    (message,) = log_records
    assert "record bad: file:" in message
    assert reason in message


@pytest.mark.parametrize(
    "parse, file",
    [
        (parse_nets, "3dall.txt"),
        (parse_layers, "2dall.txt"),
        (parse_rods, "1dall.txt"),
    ],
)
def test_damage_never_escapes_as_another_error(parse, file):
    """Any lost, blanked or garbled line at worst loses its record."""
    rng = random.Random(0)
    text = (DATA / "rcsr" / file).read_text()
    n_records = text.count("start\n") - 1
    for _ in range(300):
        lines = text.splitlines()
        k = rng.randrange(len(lines))
        lines[k : k + 1] = rng.choice([[], [""], ["x"], ["-1 2"], ["9 9 9"]])
        nets = parse("\n".join(lines))
        # A lost "start" line hides the record that follows it.
        assert n_records - 1 <= len(nets) <= n_records


def test_stray_bytes_and_comments_are_ignored():
    """The published files hold NUL bytes in odd places."""
    text = raw("3dall.txt", "pcu").replace("V1 6", "V1\0 6 ! comment")
    assert parse_nets(text) == parse_nets(raw("3dall.txt", "pcu"))


def test_known_misprints_are_corrected():
    """The vertex of shb is printed at the origin instead of (0 0 1/2)."""
    assert "0.0000 0.0000 0.5000" not in raw("3dall.txt", "shb")
    assert rcsr_nets()["shb"].nodes[-1].position == (0.0, 0.0, 0.5)


def test_corrections_stop_once_the_record_is_repaired():
    """An erratum with one of its misprints gone is not applied at all."""
    # krn lists its two vertices in the wrong order. A record that has only
    # one of these lines is not the one the erratum was written for.
    record = replaced(raw("2dall.txt", "hcb"), "hcb", "krn")
    record = replaced(record, "0.3333 0.6667 0.0000", "0.0000 0.2680 0.0000")
    assert parse_layers(record)[0].nodes[0].position == (0.0, 0.268, 0.0)

    # The group of nip is misprinted. Any other must be left alone.
    printed = raw("3dall.txt", "nip")
    assert parse_nets(printed)[0].space_group == "C12/c1"
    repaired = replaced(printed, "I2/a 15", "P2/c 13")
    assert parse_nets(repaired)[0].space_group == "P12/c1"


def test_sequences_are_matched_to_the_vertices_they_describe():
    """The first shell of a vertex is its coordination number."""
    for node in rcsr_nets()["xxv"].nodes:
        assert node.coordination_sequence[0] == node.coordination_number
    printed = raw("3dall.txt", "xxv")
    assert printed.index("V1 12") < printed.index("V2 3")
    assert printed.index("\n3 14 ") < printed.index("\n12 24 ")
