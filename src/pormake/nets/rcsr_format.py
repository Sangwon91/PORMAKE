"""Read the data files published by the RCSR database.

RCSR (http://rcsr.net) serves its whole database as three line-oriented text
files, one per periodicity: ``3dall.txt`` (nets), ``2dall.txt`` (layers) and
``1dall.txt`` (rods). Each file is a series of records introduced by a line
holding the word ``start``; within a record the meaning of a line follows
from its position, and variable-length lists are preceded by their length.
Text after ``!`` is a comment.

The files list edge *midpoints*, never endpoints, and layers list no edges at
all, so the descriptions returned here leave the connectivity to be inferred
by :class:`~pormake.nets.topology.Topology`. They do carry coordination sequences,
and tell which nets interpenetrate, which makes that inference verifiable.

A few dozen records contain misprints that no reader could make sense of.
``_ERRATA`` lists their corrections.
"""

import contextlib
import dataclasses
import itertools
import re
from collections.abc import Callable, Iterator

from ..platform.log import logger
from .net import (
    Cell,
    NetDescription,
    NetEdge,
    NetFormatError,
    NetNode,
    Vector,
    with_default_setting,
)

# Misprinted lines and what they must read, by net symbol. A record is only
# corrected while it still holds all of its misprints, so an entry stops
# having an effect once RCSR repairs the record.
#
# With its corrections, a net or layer has the published coordination
# sequences, the number of copies that its symbol tells, and edges of nearly
# equal length. This confirms the graph, but not every detail: sequences do
# not see how the parts of a weaving are entangled, and equivalent embeddings
# have the same. RCSR publishes no sequences for rods; there, the corrections
# only make every edge center lie halfway between two vertices and give every
# vertex its coordination number.
_ERRATA: dict[str, list[tuple[str, str]]] = {
    # 3dall.txt: vertex positions that differ from the symbolic position on
    # the next line.
    "cao": [("0.5000 0.0000 0.0000", "0.0000 0.0000 0.0000")],
    "zim": [("0.5000 0.0000 0.2500", "0.5000 0.0000 0.0000")],
    "tsj": [("0.0000 0.5000 0.2321", "0.0000 0.0000 0.2321")],
    "urv": [
        ("0.0000 0.0000 0.5000", "0.0000 0.0000 0.0000"),
        ("0452 0.0452 0.1337", "0.0452 0.0452 0.1337"),
    ],
    "urw": [("0.2500 0.2500 0.5000", "0.2500 0.2500 0.2500")],
    "epu": [
        ("0.0000 0.0000 0.6000", "0.0000 0.0000 0.5000"),
        ("0333 0.8666 0.9167", "0.0333 0.8666 0.9167"),
    ],
    "qnf": [("0.0000 0.2500 0.6000", "0.0000 0.2500 0.5000")],
    "kna": [
        ("0.9000 0.2369 0.0000", "0.0000 0.2369 0.0000"),
        ("0.0000 0.0000 0.0005", "0.0000 0.0000 0.5000"),
    ],
    "bcu-c6": [("0.375 0.7500 0.25", "0.375 0.0000 0.25")],
    "pcu-w*3": [("0.75 0.3818 0.1382", "0.75 0.3618 0.1382")],
    "ced": [("0.0000 0.0000 0.0000", "0.0000 0.0000 0.5000")],
    "gea": [("0.2132 0.4264 0.0706", "0.2132 0.4264 0.1088")],
    "lcy-w": [("0.5615 0.625 0.3165", "0.5665 0.625 0.3165")],
    # An edge center copied from qtz, whose c axis is twice as long. It gives
    # one distorted net instead of two regular ones.
    "qtz-c": [("0.2500 0.5000 0.5000", "0.2500 0.5000 0.0000")],
    # Edge centers that fit by accident. In dmp-c, it differs from the symbolic
    # position, which gives two nets with unit edges instead of four with
    # edges of two lengths. There is no other such record: some 330 positions
    # still differ from their symbolic ones, but most of the latter fit no net
    # at all, and none a clearly better one.
    "dmp-c": [("0.0000 0.5000 0.0000", "0.5000 0.0000 0.0000")],
    # Here, the honeycombs get sides of 5.7, 5.7 and 11.0.
    "hcb-c**": [("0.75 0.25 0.25", "0.5 0.5 0.5")],
    # Vertex positions where the symbolic position is wrong as well.
    "shb": [("0.0000 0.0000 0.0000", "0.0000 0.0000 0.5000")],
    "alc": [("0.0000 0.0000 0.0000", "0.0000 0.0000 0.5000")],
    "buh": [
        ("0.0000 0.5000 0.5000", "0.0000 0.2500 0.5000"),
        ("12500 0.40625 0.07813", "0.12500 0.40625 0.07813"),
    ],
    "lvz": [("0.25 0. 0.9134", "0.0 0.25 0.9134")],
    "dia-b3**": [("0.5 0.5 0.25", "0.5 0.0 0.25")],
    # Space groups: another group of the same class, or origin choice 1
    # where all other records use choice 2.
    "nip": [("I2/a 15", "C2/c 15")],
    "dia-c6*": [("I-43d 220", "Ia-3d 230")],
    "bor-c*": [("Pn-3m 224", "Pn-3m:1 224")],
    "dia-c4**": [("P4/nnc 126", "P4/nnc:1 126")],
    "dia-c12": [("Pn-3n 222", "Pn-3n:1 222")],
    # Multiplicities that belong to R-3, where the net would be another one.
    "pcu-c21*": [("3 b", "1 b"), ("9 e", "3 e")],
    # Given in the setting of est, whose fourfold axis lies elsewhere.
    "est-c": [
        ("0.7500 0.7500 0.1036", "0.2500 0.7500 0.1036"),
        ("0.7500 0.7500 0.2500", "0.2500 0.7500 0.2500"),
        ("0.0000 0.0000 0.0000", "0.5000 0.0000 0.0000"),
        ("0.2500 0.7500 0.1036", "0.7500 0.7500 0.1036"),
    ],
    "gwg-a": [
        (
            "663 4.5098 5.4258 90.000 105.681 90.000",
            "4.663 4.5098 5.4258 90.000 105.681 90.000",
        )
    ],
    "keb": [
        (
            "1.0000 1.0000 1.4142 90.000 90.000 90.000",
            "1.0000 1.0000 3.4142 90.000 90.000 90.000",
        )
    ],
    # Coordination sequences that contradict the sequence of the other
    # vertex of the same finite ribbon or cage.
    "pth-y": [("2 6 2 4 2 4 2 4 2 4 33", "2 5 2 4 2 4 2 4 2 4 32")],
    "pts-y": [
        ("0.0 0.0 0.35", "0.0 0.5 0.35"),
        ("2 6 2 4 2 4 2 4 2 4 33", "2 5 2 4 2 4 2 4 2 4 32"),
    ],
    "bor-y": [
        ("3 6 0 0 0 0 0 0 0 0 10", "3 3 3 0 0 0 0 0 0 0 10"),
        ("2 4 3 0 0 0 0 0 0 0 10", "2 4 2 1 0 0 0 0 0 0 10"),
    ],
    # 2dall.txt: symbols that name no space group.
    "bex": [("Pmmmm", "Pmmm")],
    "bey": [("Cmmmm", "Cmmm")],
    "car": [
        ("Cmmmm", "Cmmm"),
        ("0.0716 0.0000 0.0000", "0.0766 0.0000 0.0000"),
    ],
    "dhf": [("Pbamm", "Pbam")],
    "dhh": [("Pmbm", "Pmam")],
    "cqi": [("Pmbm", "Pmam")],
    "hcb-w": [("P-321", "P321")],
    "sql-ww*": [("P4b2", "P-4b2")],
    # The glide plane is normal to a, not to the layer.
    "tdx": [("Pmc2(1)", "Pcm2(1)")],
    # Cells. The published ones give edges of very different length.
    "cpc": [
        ("Pmbm", "P4/mbm"),
        (
            "23461 3.3461 10.0000 90.0000 90.0000 90.0000",
            "3.3461 3.3461 10.0000 90.0000 90.0000 90.0000",
        ),
    ],
    "cpg": [
        (
            "46411 4.46411 10.0000 90.0000 90.00 120.0000",
            "4.46411 4.46411 10.0000 90.0000 90.00 120.0000",
        )
    ],
    "cpl": [
        (
            "3.58912 4.67850 10.0000 90.0000 90.00 120.0000",
            "2.73206 2.73206 10.0000 90.0000 90.00 120.0000",
        )
    ],
    "cqe": [
        (
            "1.83994 2 10.0 2.51486 90.0 71.4898 90.0",
            "1.83994 10.0 2.51486 90.0 71.4898 90.0",
        )
    ],
    "dhg": [
        (
            "4.3097 3.43097 10.0000 90.0000 90.0000 120.0000",
            "3.43097 3.43097 10.0000 90.0000 90.0000 120.0000",
        )
    ],
    "bex-d": [
        (
            "1.0 4.732 10.0 90.0 90.0 90.0",
            "1.0 1.732 10.0 90.0 90.0 90.0",
        )
    ],
    "cpf": [
        (
            "46409 2.0000 10.0000 90.0000 90.00 90.0000",
            "5.46409 2.0000 10.0000 90.0000 90.00 90.0000",
        )
    ],
    "cpi": [
        (
            "3.7321 3.7321 10.0000 90.0000 90.00 90.0000",
            "2.36915 4.88141 10.0000 90.0000 90.00 90.0000",
        )
    ],
    "cpm": [
        (
            "3.4641 3.4641 10.0000 90.0000 90.00 120.0000",
            "5.4641 5.4641 10.0000 90.0000 90.00 120.0000",
        )
    ],
    "cqz": [
        (
            "3.70726 4.28316 10.0 90.0 90.0 90.0",
            "2.39673 4.37603 10.0 90.0 90.0 90.0",
        )
    ],
    "crz": [
        (
            "4.95578 4.95578 10.0 90.0 90.0 120.0",
            "3.46412 3.46412 10.0 90.0 90.0 120.0",
        )
    ],
    "krs": [
        (
            "2.000 2.7321 10.0000 90.0000 90.0000 90.0000",
            "2.000 5.4641 10.0000 90.0000 90.0000 90.0000",
        )
    ],
    "sdc": [
        (
            "1.0000 10.0000 2.7321 90.0000 90.0000 90.0000",
            "1.0000 10.0000 3.7321 90.0000 90.0000 90.0000",
        )
    ],
    "sdd": [
        (
            "10.0000 1.0000 2.7321 90.0000 90.0000 90.0000",
            "10.0000 1.0000 3.7321 90.0000 90.0000 90.0000",
        )
    ],
    "sdi": [
        (
            "10.0000 1.0000 12.7321 90.0000 90.0000 90.0000",
            "10.0000 1.0000 2.7321 90.0000 90.0000 90.0000",
        )
    ],
    "sdn": [
        (
            "2.0000 4.7487 10.000 90.0000 90.0000 90.0000",
            "2.0000 2.7487 10.000 90.0000 90.0000 90.0000",
        )
    ],
    "tdv": [
        (
            "10.0000 1.7321 1.0000 90.0000 90.0000 90.0000",
            "10.0000 1.7321 3.0000 90.0000 90.0000 90.0000",
        )
    ],
    # Vertex positions.
    "cqx": [("0.0 0.8709 0.30234", "0.0 0.08709 0.30234")],
    "krd": [("0.0000 0.3170 0.0000", "0.5000 0.3170 0.0000")],
    "krn": [
        ("0.0000 0.2680 0.0000", "0.1547 0.5774 0.0000"),
        ("0.1547 0.5774 0.0000", "0.0000 0.2680 0.0000"),
    ],
    "tth": [("0.6667 0.1334 0.0000", "0.6667 0.8334 0.0000")],
    "sdv": [("0.10000 0.25000 0.0000", "0.00000 0.25000 0.0000")],
    "sdh": [
        ("0.0000 0.0323 0.3323", "0.0000 0.2946 0.0000"),
        ("0.0000 0.2946 0.000", "0.0000 0.0323 0.3323"),
    ],
    # The label of the last vertex was overwritten by its vertex symbol.
    "mtd-a": [("3.6^2", "V4 3")],
    "mtg-a": [("3.8^2", "V6 3")],
    # 1dall.txt: space groups whose twofold axes and mirror planes do not
    # contain the listed edge centers.
    "qab": [("P-4m2", "P-42m")],
    "qbb": [("P-6m2", "P-62m")],
    "qbe": [("P63/mcm", "P63/mmc")],
    "qbd": [
        ("P42/mcm", "P42/mmc"),
        ("V1 4 0.0 0.0 0.25", "V1 4 0.0 0.25 0.0"),
    ],
    # Vertices and edges that changed places.
    "qac-z": [
        ("V2 2 0.0 0.1 0.8125", "V2 2 0.8 0.0 0.5"),
        ("E1 0.8 0.0 0.5", "E1 0.0 0.1 0.8125"),
    ],
    # Coordination numbers of tilings by hexagons, three at a vertex.
    "qbk": [("V1 6 0.4 0.4 0.75", "V1 3 0.4 0.14 0.75")],
    "qbl": [("V1 6 0.0 0.29 0.417", "V1 3 0.0 0.29 0.417")],
    "qbj": [
        ("P42/mcm", "P42/mmc"),
        ("V1 6 0.17 0.3 0.0", "V1 3 0.17 0.3 0.0"),
    ],
    "qbe-z*": [("V1 2 0.1 0.3 0.1", "V1 3 0.1 0.3 0.1")],
    # Coordinates.
    "qae": [("E2 0.025 0.0125 0.875", "E2 0.0125 0.025 0.875")],
    "qai": [("V1 2 0.0470 0.0255 -0.2213", "V1 2 0.0470 0.0235 -0.2213")],
    "qav": [("E1 0.0 0.0177 0.25", "E1 0.0 0.0177 0.5")],
    "qbh": [("E2 0.9333 0.2667 .5", "E2 0.8 0.2 0.5")],
    "qka": [
        ("E2 -0.0318 -0.0011 0.6655", "E2 -0.0318 -0.0031 0.6655"),
        ("E3 0.0049 -0.0311 0.0", "E3 0.0 -0.0311 0.0"),
    ],
    "qqr": [("E1 -0.0864 -0.0388 0.0", "E1 -0.1864 -0.0388 0.0")],
}


def normalize_space_group(symbol: str) -> str:
    """Convert an RCSR space group symbol to that of a :class:`NetDescription`.

    Parameters
    ----------
    symbol : str
        Symbol as RCSR writes it, e.g. ``"P6(3)/mmc"`` or ``"C2/c"``.

    Returns
    -------
    str
        Symbol with screw axes inlined, monoclinic groups in full notation
        with unique axis b, and the setting appended where one is needed,
        e.g. ``"P63/mmc"``, ``"C12/c1"``, ``"Fd-3m:2"``, ``"R-3m:H"``.
    """
    symbol = symbol.replace("(", "").replace(")", "")
    if symbol.startswith("R"):
        return f"{symbol}:H"
    return with_default_setting(symbol)


class _Lines:
    """Cursor over the lines of one record that knows where it is."""

    def __init__(self, lines: list[str], source: str, offset: int):
        self._lines = lines
        self._next = 0
        self.source = source
        self._offset = offset

    def take(self) -> str:
        if self._next >= len(self._lines):
            raise self.error("unexpected end of record")
        self._next += 1
        return self._lines[self._next - 1]

    def take_count(self) -> int:
        tokens = self.take().split()
        if not tokens or not tokens[0].isdecimal():
            raise self.error("expected a count")
        return int(tokens[0])

    def take_list(self) -> list[str]:
        return [self.take() for _ in range(self.take_count())]

    def take_floats(self, n: int) -> tuple[float, ...]:
        tokens = self.take().split()
        try:
            values = tuple(float(token) for token in tokens[:n])
        except ValueError:
            raise self.error("expected numbers") from None
        if len(values) != n:
            raise self.error(f"expected {n} numbers")
        return values

    def take_point(self) -> Vector:
        x, y, z = self.take_floats(3)
        return x, y, z

    def take_cell(self) -> Cell:
        a, b, c, alpha, beta, gamma = self.take_floats(6)
        return a, b, c, alpha, beta, gamma

    def error(self, message: str) -> NetFormatError:
        line = self._lines[self._next - 1] if self._next else ""
        return NetFormatError(
            f"{self.source}:{self._offset + self._next}: {message}, "
            f"got {line!r}"
        )


def _records(text: str, source: str) -> Iterator[_Lines]:
    """Split a file at its ``start`` lines, dropping the end marker."""
    # The published files contain stray NUL bytes.
    lines = [
        line.split("!")[0].strip()
        for line in text.replace("\0", "").splitlines()
    ]
    starts = [i for i, line in enumerate(lines) if line == "start"]
    for begin, end in itertools.pairwise([*starts, len(lines)]):
        record = lines[begin + 1 : end]
        if record and record[0] != "-1":
            yield _Lines(_corrected(record), source, begin + 1)


def _corrected(record: list[str]) -> list[str]:
    """Apply the errata of a record, if it still contains the misprints."""
    errata = _ERRATA.get(record[1], []) if len(record) > 1 else []
    lines = [" ".join(line.split()) for line in record]
    corrected = list(record)
    k = 0
    for misprint, correction in errata:
        if misprint not in lines[k:]:
            return record
        k = lines.index(misprint, k)
        corrected[k] = correction
        k += 1
    return corrected


def _parse(
    text: str,
    source: str,
    parse_record: Callable[[_Lines, str], NetDescription],
) -> list[NetDescription]:
    """Parse every record, reporting and skipping the malformed ones."""
    nets = []
    for lines in _records(text, source):
        symbol = "without a symbol"
        try:
            lines.take()  # serial number
            symbol = lines.take()
            nets.append(parse_record(lines, symbol))
        except NetFormatError as error:
            logger.warning(
                "Skipping malformed RCSR record %s: %s", symbol, error
            )
    return nets


def _space_group(lines: _Lines) -> str:
    tokens = lines.take().split()  # may be followed by the group's number
    if not tokens:
        raise lines.error("expected a space group")
    return normalize_space_group(tokens[0])


def _copies(
    symbol: str, keywords: list[str], names: list[str] | None = None
) -> int | None:
    """Return how many separate nets a record describes, if it tells.

    RCSR marks every entangled structure as a weaving. Interpenetrating nets
    have the symbol of the single net with the number of copies appended, as
    in ``dia-c5`` or ``pcu-c7*``. The names of some rods say it in words, as
    in "8-thread weave" or "5-strand braid".
    """
    if "weaving" not in (keyword.lower() for keyword in keywords):
        return 1
    if match := re.search(r"-c(\d+)\**$", symbol):
        return int(match[1])
    for name in names or []:
        if match := re.match(r"(\d+)\b.*\b(?:thread|strand)\b", name):
            return int(match[1])
    return None


def _split_label(lines: _Lines) -> tuple[str, int, list[str]]:
    """Read a label, a coordination number and whatever follows them."""
    tokens = lines.take().split()
    if len(tokens) < 2 or not tokens[1].isdecimal():
        raise lines.error("expected a label and a coordination number")
    return tokens[0], int(tokens[1]), tokens[2:]


def _multiplicity(lines: _Lines) -> int:
    """Read a Wyckoff position such as ``24 h`` or ``24h``."""
    match = re.match(r"\d+", lines.take())
    if match is None:
        raise lines.error("expected a Wyckoff position")
    return int(match[0])


def _coordination_sequence(lines: _Lines) -> tuple[int, ...]:
    # The last number is the cumulative count, not a shell.
    shells = lines.take().split()[:-1]
    if not shells or not all(shell.isdecimal() for shell in shells):
        raise lines.error("expected a coordination sequence")
    return tuple(map(int, shells))


def _reconcile(nodes: list[NetNode]) -> tuple[NetNode, ...]:
    """Make coordination numbers agree with the coordination sequences.

    The first shell of a vertex is its coordination number. A few records
    list the sequences in another order than the vertices; a few others give
    a wrong coordination number next to the right sequence.
    """
    numbers = [node.coordination_number for node in nodes]
    sequences = [node.coordination_sequence for node in nodes]
    if [sequence[0] for sequence in sequences] == numbers:
        return tuple(nodes)
    if sorted(sequence[0] for sequence in sequences) == sorted(numbers):
        by_shell = sorted(sequences, key=lambda sequence: sequence[0])
        ranks = sorted(range(len(nodes)), key=lambda k: numbers[k])
        for k, sequence in zip(ranks, by_shell, strict=True):
            sequences[k] = sequence
    return tuple(
        dataclasses.replace(
            node,
            coordination_number=sequence[0],
            coordination_sequence=sequence,
        )
        for node, sequence in zip(nodes, sequences, strict=True)
    )


def find_periodicity(text: str) -> int | None:
    """Tell which of the three files a text is, whatever its name.

    The records of one file cannot be read as those of another, so the first
    one that can be read decides.

    Returns
    -------
    int or None
        3 for nets, 2 for layers, 1 for rods, and ``None`` if the text holds
        no readable record.
    """
    for periodicity, parse_record in ((3, _net), (2, _layer), (1, _rod)):
        for lines in _records(text, ""):
            with contextlib.suppress(NetFormatError):
                lines.take()  # serial number
                parse_record(lines, lines.take())
                return periodicity
    return None


def parse_nets(text: str, source: str = "3dall.txt") -> list[NetDescription]:
    """Parse ``3dall.txt``, the nets."""
    return _parse(text, source, _net)


def _net(lines: _Lines, symbol: str) -> NetDescription:
    lines.take()  # embed type
    for _ in range(3):  # other symbols, names, other names
        lines.take_list()
    copies = _copies(symbol, lines.take_list())
    lines.take_list()  # references
    space_group = _space_group(lines)
    cell = lines.take_cell()
    sites = []
    for _ in range(lines.take_count()):
        label, coordination, _ = _split_label(lines)
        position = lines.take_point()
        lines.take()  # symbolic position
        multiplicity = _multiplicity(lines)
        sites.append((label, coordination, position, multiplicity))
        lines.take()  # site symmetry
        lines.take()  # its order
    centers: list[Vector] = []
    for _ in range(lines.take_count()):
        _split_label(lines)
        centers.append(lines.take_point())
        for _ in range(3):  # symbolic position, Wyckoff, symmetry
            lines.take()
    for _ in range(5):  # faces, tiles, D-symbol size, tiling, dual
        lines.take()
    sequences = [_coordination_sequence(lines) for _ in sites]
    nodes = [
        NetNode(label, coordination, position, sequence, multiplicity)
        for (label, coordination, position, multiplicity), sequence in zip(
            sites, sequences, strict=True
        )
    ]
    return NetDescription(
        name=symbol,
        space_group=space_group,
        cell=cell,
        nodes=_reconcile(nodes),
        edges=tuple(NetEdge(center) for center in centers),
        copies=copies,
        source=lines.source,
    )


def parse_layers(text: str, source: str = "2dall.txt") -> list[NetDescription]:
    """Parse ``2dall.txt``, the layers."""
    return _parse(text, source, _layer)


def _layer(lines: _Lines, symbol: str) -> NetDescription:
    for _ in range(3):  # other symbols, names, other names
        lines.take_list()
    copies = _copies(symbol, lines.take_list())
    lines.take()  # plane group; the 3D group of the embedding follows
    space_group = _space_group(lines)
    cell = lines.take_cell()
    nodes = []
    for _ in range(lines.take_count()):
        label, coordination, _ = _split_label(lines)
        position = lines.take_point()
        lines.take()  # symbolic position
        sequence = _coordination_sequence(lines)
        lines.take()  # vertex symbol
        nodes.append(NetNode(label, coordination, position, sequence))
    return NetDescription(
        name=symbol,
        space_group=space_group,
        cell=cell,
        nodes=_reconcile(nodes),
        edges=(),
        periodicity=2,
        copies=copies,
        source=lines.source,
    )


def parse_rods(text: str, source: str = "1dall.txt") -> list[NetDescription]:
    """Parse ``1dall.txt``, the rods."""
    return _parse(text, source, _rod)


def _rod(lines: _Lines, symbol: str) -> NetDescription:
    names = lines.take_list()
    copies = _copies(symbol, lines.take_list(), names)
    lines.take()  # rod group; the 3D group of the embedding follows
    space_group = _space_group(lines)
    cell = lines.take_cell()
    nodes = []
    for _ in range(lines.take_count()):
        label, coordination, position = _split_label(lines)
        nodes.append(NetNode(label, coordination, _vector(lines, position)))
    edges = []
    for _ in range(lines.take_count()):
        center = lines.take().split()[1:]  # follows the label
        edges.append(NetEdge(_vector(lines, center)))
    return NetDescription(
        name=symbol,
        space_group=space_group,
        cell=cell,
        nodes=tuple(nodes),
        edges=tuple(edges),
        periodicity=1,
        copies=copies,
        source=lines.source,
    )


def _vector(lines: _Lines, tokens: list[str]) -> Vector:
    try:
        # RCSR contains typos such as "0..2".
        x, y, z = (float(token.replace("..", ".")) for token in tokens[:3])
    except ValueError:
        raise lines.error("expected three coordinates") from None
    return x, y, z
