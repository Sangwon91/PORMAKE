"""Read and write crystallographic net descriptions in the ``.cgd`` format of Systre.

A ``.cgd`` file holds any number of ``CRYSTAL ... END`` records. Within a
record, a line that starts with a letter starts with a keyword (in any case);
any other line continues the previous list, such as that of the nodes.
Numbers may be fractions. ``#`` starts a comment.

::

    CRYSTAL
      NAME pcu
      GROUP Pm-3m
      CELL 1.00000 1.00000 1.00000 90.0000 90.0000 90.0000
      NODE 1 6  0.00000 0.00000 0.00000
      EDGE  0.00000 0.00000 0.00000   0.00000 0.00000 1.00000
    END

The label of a node may stand for its coordinates at either end of an edge.
Without any ``EDGE`` or ``EDGE_CENTER``, every node is joined to its nearest
neighbors, as many as the coordination number says.
``COORDINATION_SEQUENCE`` lines, one per node and in the order of the nodes,
are used to verify the edges.

Layers use one of the 17 plane groups with two coordinates per point, and
rods one of the two line groups ``op1`` and ``opm`` with one coordinate. Both
are embedded in three dimensions here: layers in the plane of the cell
vectors ``a`` and ``b``, rods along ``c``.

A layer whose vertices do not lie in a plane needs three coordinates. It uses a
space group, and the line ``PERIODICITY 2`` tells that it does not repeat along
the third direction; rods have ``PERIODICITY 1``. This keyword belongs to
PORMAKE. Systre warns that it does not know it.

This module knows syntax only. Connectivity is worked out by
:mod:`~pormake.nets.connectivity`.
"""

import contextlib
import dataclasses
import io
import math
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ..platform.log import logger
from .net import (
    SPACING,
    Cell,
    NetDescription,
    NetEdge,
    NetFormatError,
    NetNode,
    Vector,
    with_default_setting,
)

# In how many directions a net repeats, which is how many coordinates a point has.
type _Periodicity = Literal[1, 2, 3]
_PERIODICITIES: dict[str, _Periodicity] = {"1": 1, "2": 2, "3": 3}
_N_CELL_PARAMETERS: dict[_Periodicity, int] = {3: 6, 2: 3, 1: 1}

# The space group with the same action on the plane z = 0. All of them leave z
# unchanged, so the embedding adds no symmetry that the file does not mention.
_PLANE_GROUPS = {
    "p1": "P1",
    "p2": "P112",
    "pm": "Pm11",
    "pg": "Pb11",
    "cm": "Cm11",
    "p2mm": "Pmm2",
    "p2mg": "Pma2",
    "p2gg": "Pba2",
    "c2mm": "Cmm2",
    "p4": "P4",
    "p4mm": "P4mm",
    "p4gm": "P4bm",
    "p3": "P3",
    "p3m1": "P3m1",
    "p31m": "P31m",
    "p6": "P6",
    "p6mm": "P6mm",
}
_LINE_GROUPS = {"op1": "P1", "opm": "P11m"}

# The words that Systre accepts for each keyword.
_SYNONYMS = {
    "NAME": "NAME ID",
    "GROUP": "GROUP SPACEGROUP SPACE_GROUP",
    "CELL": "CELL",
    "NODE": "NODE NODES VERTEX VERTICES VERTEXES ATOM ATOMS",
    "EDGE": "EDGE EDGES BOND BONDS",
    "EDGE_CENTER": "EDGE_CENTER EDGE_CENTERS EDGE_CENTRE EDGE_CENTRES "
    "EDGECENTER EDGECENTERS EDGECENTRE EDGECENTRES",
    "COORDINATION_SEQUENCE": "COORDINATION_SEQUENCE COORDINATION_SEQUENCES "
    "COORDINATIONSEQUENCE COORDINATIONSEQUENCES CS",
    "PERIODICITY": "PERIODICITY",
    # Systre skips these. They often follow the sequences.
    "VERTEX_SYMBOL": "VERTEX_SYMBOL VERTEX_SYMBOLS",
}
_KEYWORDS = {
    word: keyword
    for keyword, words in _SYNONYMS.items()
    for word in words.split()
}
_LIST_KEYWORDS = frozenset(_SYNONYMS) - {
    "NAME",
    "GROUP",
    "CELL",
    "PERIODICITY",
}
_END_KEYWORDS = frozenset({"END", "ENDCRYSTAL"})


@dataclass(frozen=True, slots=True)
class _Line:
    """The values of one keyword line and where they were found."""

    values: tuple[str, ...]
    source: str
    number: int

    def error(self, message: str) -> NetFormatError:
        """Return an error that names this line."""
        return NetFormatError(f"{self.source}:{self.number}: {message}")

    def floats(
        self, start: int = 0, stop: int | None = None
    ) -> tuple[float, ...]:
        """Return the values from ``start`` to ``stop`` as numbers."""
        values = self.values[start:stop]
        try:
            return tuple(map(_number, values))
        except (ValueError, ZeroDivisionError):
            raise self.error(
                f"expected numbers, got {' '.join(values)!r}"
            ) from None

    def single(self) -> str:
        """Return the only value of the line."""
        if len(self.values) != 1:
            raise self.error(f"expected one value, got {len(self.values)}")
        return self.values[0]


@dataclass(slots=True)
class _Record:
    """The keyword lines of one ``CRYSTAL`` block, grouped by keyword."""

    start: _Line
    lines: dict[str, list[_Line]] = field(default_factory=dict)

    def add(self, keyword: str, line: _Line) -> None:
        """Append a line under its keyword."""
        self.lines.setdefault(keyword, []).append(line)

    def all(self, keyword: str) -> list[_Line]:
        """Return every line with this keyword, in file order."""
        return self.lines.get(keyword, [])

    def optional(self, keyword: str) -> _Line | None:
        """Return the line of a keyword that may occur at most once."""
        lines = self.all(keyword)
        if len(lines) > 1:
            raise lines[1].error(f"{keyword} is given twice")
        return lines[0] if lines else None

    def required(self, keyword: str) -> _Line:
        """Return the line of a keyword that must occur exactly once."""
        line = self.optional(keyword)
        if line is None:
            raise self.start.error(f"the record has no {keyword}")
        return line


def _number(text: str) -> float:
    """Read a decimal number or a fraction such as ``5/8``."""
    numerator, slash, denominator = text.partition("/")
    value = float(numerator)
    if slash:
        value /= float(denominator)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def read_cgd_nets(path: str | Path) -> list[NetDescription]:
    """Read every net in a ``.cgd`` file.

    Parameters
    ----------
    path : str or pathlib.Path
        File to read.

    Returns
    -------
    list of NetDescription
        The nets in file order.

    Raises
    ------
    NetFormatError
        If the file is malformed; the message names the file and line.
    """
    data = Path(path).read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")  # defined for all bytes
    return parse_cgd(text, source=str(path))


def parse_cgd(text: str, source: str = "") -> list[NetDescription]:
    """Parse the text of a ``.cgd`` file.

    Parameters
    ----------
    text : str
        Contents of the file.
    source : str, optional
        Name of the file, used in error messages and stored in
        ``NetDescription.source``.

    Returns
    -------
    list of NetDescription
        The nets in file order.

    Raises
    ------
    NetFormatError
        If the text is malformed; the message names the source and line.
    """
    nets = [_net(record) for record in _records(text, source or "<cgd text>")]
    if not nets:
        raise NetFormatError(f"{source or '<cgd text>'}: no CRYSTAL record")
    return nets


def format_cgd(net: NetDescription) -> str:
    """Write a net as the text of a ``.cgd`` file.

    Parameters
    ----------
    net : NetDescription
        A net with a cell and with the end points of all edges, as
        :func:`~pormake.nets.net.plain_net` returns it.

    Returns
    -------
    str
        One ``CRYSTAL`` record. Lengths and coordinates have six decimals.

    Raises
    ------
    TypeError
        If the cell or an end point is None, as in the nets of RCSR.
    """

    def numbers(values: Iterable[float]) -> str:
        # Adding 0 turns -0 into 0.
        return " ".join(f"{round(value, 6) + 0.0:.6f}" for value in values)

    if net.cell is None:
        raise TypeError(f"net {net.name} has no cell to write")
    name = net.name
    if not re.fullmatch(r'[^\s"#]+', name):
        name = '"' + " ".join(name.replace('"', "'").split()) + '"'
    lines = [
        "CRYSTAL",
        f"  NAME {name}",
        f"  GROUP {net.space_group}",
        f"  CELL {numbers(net.cell)}",
    ]
    if net.slot_types:
        lines.append("  # PORMAKE_TYPES " + " ".join(map(str, net.slot_types)))
    if net.linker_counts:
        lines.append(
            "  # PORMAKE_LINKERS " + " ".join(map(str, net.linker_counts))
        )
    if net.periodicity < 3:
        lines.append(f"  PERIODICITY {net.periodicity}")
    lines += [
        f"  NODE {node.label} {node.coordination_number}  "
        f"{numbers(node.position)}"
        for node in net.nodes
    ]
    for edge in net.edges:
        if edge.endpoints is None:
            raise TypeError(
                f"net {net.name} has an edge whose end points are not known"
            )
        start, stop = edge.endpoints
        lines.append(f"  EDGE  {numbers(start)}   {numbers(stop)}")
    return "\n".join([*lines, "END", ""])


def _records(text: str, source: str) -> Iterator[_Record]:
    """Split the text into records, resolving keywords and continuations."""
    record: _Record | None = None
    current = ""
    stray: NetFormatError | None = None
    complete = 0
    lines = io.StringIO(text, newline=None)  # breaks lines like an editor
    for number, raw in enumerate(lines, start=1):
        _read_types(record, raw, source, number)
        tokens = _tokenize(raw)
        if not tokens:
            continue
        line = _Line(tuple(tokens[1:]), source, number)
        word = tokens[0].upper()
        if record is None:
            if word != "CRYSTAL":
                stray = stray or line.error(
                    f"expected CRYSTAL, got {tokens[0]!r}"
                )
                continue
            if stray:
                raise stray
            record, current = _Record(line), ""
        elif word in _END_KEYWORDS:
            yield record
            record = None
            complete += 1
        elif raw.lstrip()[0].isalpha():
            current = _keyword(record, tokens[0], line)
        elif current in _LIST_KEYWORDS:
            record.add(current, _Line(tuple(tokens), source, number))
        else:
            raise line.error(f"expected a keyword, got {tokens[0]!r}")
    if record is not None:
        raise record.start.error("the record has no END")
    if stray:
        if not complete:
            raise stray
        logger.warning("%s; ignored the text after the last record", stray)


def _keyword(record: _Record, word: str, line: _Line) -> str:
    """A keyword alone on its line introduces a list."""
    if word.upper() not in _KEYWORDS:
        raise line.error(
            f"unknown keyword {word!r} (the label of a node may "
            "only start a line if it is quoted)"
        )
    current = _KEYWORDS[word.upper()]
    if line.values:
        record.add(current, line)
    return current


def _read_types(
    record: _Record | None, raw: str, source: str, number: int
) -> None:
    """Read only our own full-line comment, within its CRYSTAL record."""
    if record is None or not raw.lstrip().startswith("# PORMAKE_"):
        return
    _, key, *values = raw.split()
    match key:
        case "PORMAKE_TYPES" | "PORMAKE_LINKERS":
            if not values:
                raise _Line((), source, number).error(f"empty {key}")
            record.add(key, _Line(tuple(values), source, number))


def _numbers(record: _Record, key: str) -> tuple[int, ...]:
    """Read a list of integers from an optional PORMAKE comment."""
    line = record.optional(key)
    if line is None:
        return ()
    try:
        return tuple(map(int, line.values))
    except ValueError as error:
        raise line.error(f"expected integers in {key}") from error


def _tokenize(line: str) -> list[str]:
    """Split a line at blanks, honoring double quotes and comments."""
    tokens = re.findall(r'"[^"]*"|#.*|[^\s"#]+', line)
    return [token.strip('"') for token in tokens if not token.startswith("#")]


def _net(record: _Record) -> NetDescription:
    """Turn the lines of one record into a description."""
    name = record.required("NAME")
    group = record.required("GROUP")
    space_group, periodicity = _space_group(group)
    nodes = [_node(line, periodicity) for line in record.all("NODE")]
    if not nodes:
        raise record.start.error("the record has no NODE")
    positions: dict[str, Vector] = {}
    for node, line in zip(nodes, record.all("NODE"), strict=True):
        if node.label in positions:
            raise line.error(f"node {node.label!r} is given twice")
        positions[node.label] = node.position
    nodes = _with_sequences(nodes, record.all("COORDINATION_SEQUENCE"))
    edges = [_edge(line, periodicity, positions) for line in record.all("EDGE")]
    edges += [
        _edge_center(line, periodicity) for line in record.all("EDGE_CENTER")
    ]
    cell = record.optional("CELL")
    repeats = record.optional("PERIODICITY")
    return NetDescription(
        name=" ".join(name.values),
        space_group=space_group,
        cell=None if cell is None else _cell(cell, periodicity),
        nodes=tuple(nodes),
        edges=tuple(edges),
        periodicity=(
            periodicity
            if repeats is None
            else _periodicity(repeats, periodicity)
        ),
        nearest_neighbors=not edges,
        source=f"{record.start.source}:{record.start.number}",
        slot_types=_numbers(record, "PORMAKE_TYPES"),
        linker_counts=_numbers(record, "PORMAKE_LINKERS"),
    )


def _space_group(line: _Line) -> tuple[str, _Periodicity]:
    """Return the 3D space group and the periodicity a symbol stands for."""
    symbol = line.single()
    if symbol in _PLANE_GROUPS:
        return _PLANE_GROUPS[symbol], 2
    if symbol in _LINE_GROUPS:
        return _LINE_GROUPS[symbol], 1
    if not symbol[:1].isupper():
        raise line.error(f"unknown plane or line group {symbol!r}")
    return with_default_setting(symbol), 3


def _periodicity(line: _Line, coordinates: _Periodicity) -> _Periodicity:
    """Return the periodicity of a net that has so many coordinates."""
    value = line.single()
    periodicity = _PERIODICITIES.get(value)
    if periodicity is None:
        raise line.error(f"expected 1, 2 or 3, got {value!r}")
    if coordinates < 3 and periodicity != coordinates:
        raise line.error(f"the group repeats in {coordinates} direction(s)")
    return periodicity


def _embed(
    line: _Line, values: Sequence[float], periodicity: _Periodicity
) -> Vector:
    """Place a point with ``periodicity`` coordinates in 3D."""
    if len(values) != periodicity:
        raise line.error(f"expected {periodicity} coordinates per point")
    match periodicity:
        case 1:
            (z,) = values
            return (0.0, 0.0, z)
        case 2:
            x, y = values
            return (x, y, 0.0)
        case 3:
            x, y, z = values
            return (x, y, z)


def _cell(line: _Line, periodicity: _Periodicity) -> Cell:
    """Return the 3D cell, adding spacing where the net does not repeat."""
    values = line.floats()
    if len(values) != _N_CELL_PARAMETERS[periodicity]:
        raise line.error(f"wrong number of cell parameters: {len(values)}")
    match periodicity:
        case 1:
            (c,) = values
            return (SPACING, SPACING, c, 90.0, 90.0, 90.0)
        case 2:
            a, b, gamma = values
            return (a, b, SPACING, 90.0, 90.0, gamma)
        case 3:
            a, b, c, alpha, beta, gamma = values
            return (a, b, c, alpha, beta, gamma)


def _node(line: _Line, periodicity: _Periodicity) -> NetNode:
    """Parse ``label coordination_number coordinates``."""
    if len(line.values) < 2 or not line.values[1].isdecimal():
        raise line.error("expected a label and a coordination number")
    return NetNode(
        label=line.values[0],
        coordination_number=int(line.values[1]),
        position=_embed(line, line.floats(2), periodicity),
    )


def _with_sequences(nodes: list[NetNode], lines: list[_Line]) -> list[NetNode]:
    """Give the nodes their coordination sequences, if there are any."""
    if not lines:
        return nodes
    if len(lines) != len(nodes):
        raise lines[-1].error(
            "expected one coordination sequence per node, got "
            f"{len(lines)} for {len(nodes)}"
        )
    for line in lines:
        if not all(value.isdecimal() for value in line.values):
            raise line.error("expected numbers of neighbors")
    return [
        dataclasses.replace(
            node, coordination_sequence=tuple(map(int, line.values))
        )
        for node, line in zip(nodes, lines, strict=True)
    ]


def _edge(
    line: _Line, periodicity: _Periodicity, nodes: dict[str, Vector]
) -> NetEdge:
    """Parse two points, each given by coordinates or as a node label."""
    # The number of values tells which ends are labels.
    first_end = {2 * periodicity: periodicity, periodicity + 1: 1, 2: 1}
    split = first_end.get(len(line.values))
    if split is None:
        raise line.error("expected two end points")
    start = _end_point(line, 0, split, periodicity, nodes)
    end = _end_point(line, split, None, periodicity, nodes)
    x, y, z = (0.5 * (p + q) for p, q in zip(start, end, strict=True))
    return NetEdge((x, y, z), (start, end))


def _end_point(
    line: _Line,
    start: int,
    stop: int | None,
    periodicity: _Periodicity,
    nodes: dict[str, Vector],
) -> Vector:
    """Return the point that some values of an ``EDGE`` line stand for."""
    label, *others = line.values[start:stop]
    if others:
        return _embed(line, line.floats(start, stop), periodicity)
    if periodicity == 1:
        # One value may be either; Systre reads numbers as coordinates.
        with contextlib.suppress(NetFormatError):
            return _embed(line, line.floats(start, stop), periodicity)
    if label not in nodes:
        raise line.error(f"no node is labeled {label!r}")
    return nodes[label]


def _edge_center(line: _Line, periodicity: _Periodicity) -> NetEdge:
    """Parse the coordinates of a midpoint.

    Systre wants a label and a coordination number ahead of them.
    """
    if len(line.values) != periodicity + 2:
        return NetEdge(_embed(line, line.floats(), periodicity))
    center = _node(line, periodicity)
    if center.coordination_number != 2:
        raise line.error("an edge center must have two neighbors")
    return NetEdge(center.position)
