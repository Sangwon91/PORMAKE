"""Read the data files published by the RCSR database.

RCSR (http://rcsr.net) serves its whole database as three line-oriented text
files, one per periodicity: ``3dall.txt`` (nets), ``2dall.txt`` (layers) and
``1dall.txt`` (rods). Each file is a series of records introduced by a line
holding the word ``start``; within a record the meaning of a line follows
from its position, and variable-length lists are preceded by their length.
Text after ``!`` is a comment.

The files list edge *midpoints*, never endpoints, and layers list no edges at
all, so the descriptions returned here leave the connectivity to be inferred
by :class:`~pormake.topology.Topology`. They do carry coordination sequences,
which make that inference verifiable.
"""

import dataclasses
import itertools
import re
from collections.abc import Callable, Iterator

from .log import logger
from .net import (
    NetDescription,
    NetEdge,
    NetFormatError,
    NetNode,
    Vector,
    with_default_setting,
)

_MONOCLINIC = re.compile(r"^([PABCI])(21?(?:/[mcna])?|[mcna])$")


def normalize_space_group(symbol: str) -> str:
    """Convert an RCSR space group symbol to the notation of ``pymatgen``.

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
    if match := _MONOCLINIC.match(symbol):
        return f"{match[1]}1{match[2]}1"
    if symbol == "Cmca":  # pymatgen only knows the current name
        return "Cmce"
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
        if not tokens or not tokens[0].isdigit():
            raise self.error("expected a count")
        return int(tokens[0])

    def skip_list(self) -> None:
        for _ in range(self.take_count()):
            self.take()

    def take_floats(self, n: int) -> tuple[float, ...]:
        tokens = self.take().split()
        try:
            values = tuple(float(token) for token in tokens[:n])
        except ValueError:
            raise self.error("expected numbers") from None
        if len(values) != n:
            raise self.error(f"expected {n} numbers")
        return values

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
        if lines[begin + 1] != "-1":
            yield _Lines(lines[begin + 1 : end], source, begin + 1)


def _parse(
    text: str,
    source: str,
    parse_record: Callable[[_Lines, str], NetDescription],
) -> list[NetDescription]:
    """Parse every record, reporting and skipping the malformed ones."""
    nets = []
    for lines in _records(text, source):
        lines.take()  # serial number
        symbol = lines.take()
        try:
            nets.append(parse_record(lines, symbol))
        except NetFormatError as error:
            logger.warning(
                "Skipping malformed RCSR record %s: %s", symbol, error
            )
    return nets


def _split_label(lines: _Lines) -> tuple[str, int]:
    tokens = lines.take().split()
    if len(tokens) < 2 or not tokens[1].isdigit():
        raise lines.error("expected a label and a coordination number")
    return tokens[0], int(tokens[1])


def _multiplicity(lines: _Lines) -> int:
    """Read a Wyckoff position such as ``24 h`` or ``24h``."""
    match = re.match(r"\d+", lines.take())
    if match is None:
        raise lines.error("expected a Wyckoff position")
    return int(match[0])


def _coordination_sequence(line: str) -> tuple[int, ...]:
    # The last number is the cumulative count, not a shell.
    return tuple(int(token) for token in line.split()[:-1])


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


def parse_nets(text: str, source: str = "3dall.txt") -> list[NetDescription]:
    """Parse ``3dall.txt``, the 3-periodic nets."""
    return _parse(text, source, _net)


def _net(lines: _Lines, symbol: str) -> NetDescription:
    lines.take()  # embed type
    for _ in range(5):  # symbols, names, other names, keywords, references
        lines.skip_list()
    space_group = lines.take().split()[0]
    cell = lines.take_floats(6)
    sites = []
    for _ in range(lines.take_count()):
        label, coordination = _split_label(lines)
        position = lines.take_floats(3)
        lines.take()  # symbolic position
        multiplicity = _multiplicity(lines)
        sites.append((label, coordination, position, multiplicity))
        lines.take()  # site symmetry
        lines.take()  # its order
    centers: list[Vector] = []
    for _ in range(lines.take_count()):
        _split_label(lines)
        centers.append(lines.take_floats(3))
        for _ in range(3):  # symbolic position, Wyckoff, symmetry
            lines.take()
    for _ in range(5):  # faces, tiles, D-symbol size, tiling, dual
        lines.take()
    sequences = [_coordination_sequence(lines.take()) for _ in sites]
    nodes = [
        NetNode(label, coordination, position, sequence, multiplicity)
        for (label, coordination, position, multiplicity), sequence in zip(
            sites, sequences, strict=True
        )
    ]
    return NetDescription(
        name=symbol,
        space_group=normalize_space_group(space_group),
        cell=cell,
        nodes=_reconcile(nodes),
        edges=tuple(NetEdge(center) for center in centers),
        source=lines.source,
    )


def parse_layers(text: str, source: str = "2dall.txt") -> list[NetDescription]:
    """Parse ``2dall.txt``, the 2-periodic nets (layers normal to c)."""
    return _parse(text, source, _layer)


def _layer(lines: _Lines, symbol: str) -> NetDescription:
    for _ in range(4):  # symbols, names, other names, keywords
        lines.skip_list()
    lines.take()  # plane group; the 3D group of the embedding follows
    space_group = lines.take().split()[0]
    cell = lines.take_floats(6)
    nodes = []
    for _ in range(lines.take_count()):
        label, coordination = _split_label(lines)
        position = lines.take_floats(3)
        lines.take()  # symbolic position
        sequence = _coordination_sequence(lines.take())
        lines.take()  # vertex symbol
        nodes.append(NetNode(label, coordination, position, sequence))
    return NetDescription(
        name=symbol,
        space_group=normalize_space_group(space_group),
        cell=cell,
        nodes=_reconcile(nodes),
        edges=(),
        periodicity=2,
        source=lines.source,
    )


def parse_rods(text: str, source: str = "1dall.txt") -> list[NetDescription]:
    """Parse ``1dall.txt``, the 1-periodic nets (rods along c)."""
    return _parse(text, source, _rod)


def _rod(lines: _Lines, symbol: str) -> NetDescription:
    lines.skip_list()  # names
    lines.skip_list()  # keywords
    lines.take()  # rod group; the 3D group of the embedding follows
    space_group = lines.take().split()[0]
    cell = lines.take_floats(6)
    nodes = []
    for _ in range(lines.take_count()):
        label, coordination, *position = lines.take().split()
        nodes.append(
            NetNode(label, int(coordination), _vector(lines, position))
        )
    edges = []
    for _ in range(lines.take_count()):
        _, *center = lines.take().split()
        edges.append(NetEdge(_vector(lines, center)))
    return NetDescription(
        name=symbol,
        space_group=normalize_space_group(space_group),
        cell=cell,
        nodes=tuple(nodes),
        edges=tuple(edges),
        periodicity=1,
        source=lines.source,
    )


def _vector(lines: _Lines, tokens: list[str]) -> Vector:
    try:
        # RCSR contains typos such as "0..2".
        x, y, z = (float(token.replace("..", ".")) for token in tokens[:3])
    except ValueError:
        raise lines.error("expected three coordinates") from None
    return x, y, z
