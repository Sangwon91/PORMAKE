"""Read crystallographic net descriptions in the ``.cgd`` format of Systre.

A ``.cgd`` file holds any number of ``CRYSTAL ... END`` records. Within a
record every line starts with a keyword (in any case) followed by values; a
line that does not start with a keyword continues the previous ``NODE`` or
``EDGE`` list. ``#`` starts a comment.

::

    CRYSTAL
      NAME pcu
      GROUP Pm-3m
      CELL 1.00000 1.00000 1.00000 90.0000 90.0000 90.0000
      NODE 1 6  0.00000 0.00000 0.00000
      EDGE  0.00000 0.00000 0.00000   0.00000 0.00000 1.00000
    END

Layers use one of the 17 plane groups with two coordinates per point, and
rods one of the two line groups ``op1`` and ``opm`` with one coordinate. Both
are embedded in three dimensions here: layers in the plane of the cell
vectors ``a`` and ``b``, rods along ``c``.

This module knows syntax only. Connectivity is worked out by
:mod:`~pormake.connectivity`.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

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
_RENAMED_GROUPS = {"Cmca": "Cmce"}  # pymatgen only knows the current name

_KEYWORDS = {
    "NAME": "NAME",
    "GROUP": "GROUP",
    "CELL": "CELL",
    "NODE": "NODE",
    "ATOM": "NODE",
    "EDGE": "EDGE",
    "EDGE_CENTER": "EDGE_CENTER",
}
_LIST_KEYWORDS = frozenset({"NODE", "EDGE", "EDGE_CENTER"})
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

    def floats(self, start: int = 0) -> tuple[float, ...]:
        """Return the values from ``start`` on as numbers."""
        try:
            return tuple(float(value) for value in self.values[start:])
        except ValueError:
            raise self.error(
                f"expected numbers, got {' '.join(self.values[start:])!r}"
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
    path = Path(path)
    return parse_cgd(path.read_text(encoding="utf-8"), source=str(path))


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


def _records(text: str, source: str) -> Iterator[_Record]:
    """Split the text into records, resolving keywords and continuations."""
    record: _Record | None = None
    current = ""
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _tokenize(raw)
        if not tokens:
            continue
        line = _Line(tuple(tokens[1:]), source, number)
        word = tokens[0].upper()
        if record is None:
            if word != "CRYSTAL":
                raise line.error(f"expected CRYSTAL, got {tokens[0]!r}")
            record, current = _Record(line), ""
        elif word in _END_KEYWORDS:
            yield record
            record = None
        elif word in _KEYWORDS:
            current = _KEYWORDS[word]
            # A keyword alone on its line introduces a list.
            if line.values or current not in _LIST_KEYWORDS:
                record.add(current, line)
        elif current in _LIST_KEYWORDS:
            record.add(current, _Line(tuple(tokens), source, number))
        else:
            raise line.error(f"unknown keyword {tokens[0]!r}")
    if record is not None:
        raise record.start.error("the record has no END")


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
    edges = [_edge(line, periodicity, positions) for line in record.all("EDGE")]
    edges += [
        NetEdge(_embed(line, line.floats(), periodicity))
        for line in record.all("EDGE_CENTER")
    ]
    cell = record.optional("CELL")
    return NetDescription(
        name=name.single(),
        space_group=space_group,
        cell=None if cell is None else _cell(cell, periodicity),
        nodes=tuple(nodes),
        edges=tuple(edges),
        periodicity=periodicity,
        source=f"{record.start.source}:{record.start.number}",
    )


def _space_group(line: _Line) -> tuple[str, int]:
    """Return the 3D space group and the periodicity a symbol stands for."""
    symbol = line.single()
    if symbol in _PLANE_GROUPS:
        return _PLANE_GROUPS[symbol], 2
    if symbol in _LINE_GROUPS:
        return _LINE_GROUPS[symbol], 1
    if not symbol[0].isupper():
        raise line.error(f"unknown plane or line group {symbol!r}")
    symbol = _RENAMED_GROUPS.get(symbol, symbol)
    return with_default_setting(symbol), 3


def _embed(line: _Line, values: Sequence[float], periodicity: int) -> Vector:
    """Place a point with ``periodicity`` coordinates in 3D."""
    if len(values) != periodicity:
        raise line.error(f"expected {periodicity} coordinates per point")
    match values:
        case (z,):
            return (0.0, 0.0, z)
        case (x, y):
            return (x, y, 0.0)
        case (x, y, z):
            return (x, y, z)
    raise line.error("a point needs one to three coordinates")


def _cell(line: _Line, periodicity: int) -> Cell:
    """Return the 3D cell, adding spacing where the net does not repeat."""
    values = line.floats()
    match periodicity, values:
        case 3, (a, b, c, alpha, beta, gamma):
            return (a, b, c, alpha, beta, gamma)
        case 2, (a, b, gamma):
            return (a, b, SPACING, 90.0, 90.0, gamma)
        case 1, (c,):
            return (SPACING, SPACING, c, 90.0, 90.0, 90.0)
    raise line.error(f"wrong number of cell parameters: {len(values)}")


def _node(line: _Line, periodicity: int) -> NetNode:
    """Parse ``label coordination_number coordinates``."""
    if len(line.values) < 2 or not line.values[1].isdigit():
        raise line.error("expected a label and a coordination number")
    return NetNode(
        label=line.values[0],
        coordination_number=int(line.values[1]),
        position=_embed(line, line.floats(2), periodicity),
    )


def _edge(line: _Line, periodicity: int, nodes: dict[str, Vector]) -> NetEdge:
    """Parse two points, the first of which may be given as a node label."""
    values = line.values
    if len(values) == periodicity + 1 and values[0] in nodes:
        start = nodes[values[0]]
        end = _embed(line, line.floats(1), periodicity)
    elif len(values) == 2 * periodicity:
        numbers = line.floats()
        start = _embed(line, numbers[:periodicity], periodicity)
        end = _embed(line, numbers[periodicity:], periodicity)
    elif len(values) == periodicity + 1:
        raise line.error(f"no node is labeled {values[0]!r}")
    else:
        raise line.error("expected two end points")
    center = tuple(0.5 * (p + q) for p, q in zip(start, end, strict=True))
    return NetEdge(center, (start, end))
