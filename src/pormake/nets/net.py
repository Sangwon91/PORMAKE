"""Describe a periodic net independently of the file it came from.

Every topology source (a Systre ``.cgd`` file, an RCSR record) is read into
a :class:`NetDescription`. Turning that description into slots and
connectivity is the job of :class:`~pormake.nets.topology.Topology`, so readers
never deal with symmetry expansion and ``Topology`` never deals with syntax.

All coordinates are fractional and three-dimensional. Nets that repeat in
fewer than three directions are described by the 3D space group and cell of
their embedding; ``periodicity`` records how many directions really repeat.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field, fields

import numpy as np
from numpy.typing import ArrayLike

Vector = tuple[float, float, float]
Cell = tuple[float, float, float, float, float, float]

# Length given to the cell vectors along which a layer or rod does not
# repeat when its source leaves them out. RCSR uses the same for its layers.
SPACING = 10.0

# Groups for which the International Tables list two origin choices.
# fmt: off
_TWO_ORIGIN_GROUPS = frozenset({
    "Pnnn", "Pban", "Pncb", "Pcna", "Pmmn", "Pnmm", "Pmnm", "Ccca", "Fddd",
    "P4/n", "P42/n", "I41/a", "P4/nbm", "P4/nnc", "P4/nmm", "P4/ncc",
    "P42/nbc", "P42/nnm", "P42/nmc", "P42/ncm", "I41/amd", "I41/acd", "Pn-3",
    "Fd-3", "Pn-3n", "Pn-3m", "Fd-3m", "Fd-3c",
})
# fmt: on

# Monoclinic symbols without the axis, e.g. "P21/c".
_SHORT_MONOCLINIC = re.compile(r"([PABCI])(21?(?:/[mcna])?|[mcna])")
# Symbols that space_groups.txt has under their current name.
_RENAMED_GROUPS = {"Cmca": "Cmce"}
# Cubic symbols from before 1983, e.g. "Fm3m".
_OLD_CUBIC = re.compile(r"([PFI][mnda])3([mncd]?)")


@dataclass(frozen=True, slots=True)
class NetNode:
    """One symmetry-distinct vertex of a net.

    Attributes
    ----------
    label : str
        Name of the vertex in the source, unique within the net.
    coordination_number : int
        Number of edges that must meet at the vertex.
    position : tuple of float
        Fractional coordinates.
    coordination_sequence : tuple of int
        Sizes of the first topological neighbor shells, or empty when the
        source does not provide them. Used to verify the connectivity.
    multiplicity : int or None
        Number of equivalent vertices in the unit cell, or ``None`` when
        the source does not provide it. Used to verify the space group
        setting.
    """

    label: str
    coordination_number: int
    position: Vector
    coordination_sequence: tuple[int, ...] = ()
    multiplicity: int | None = None


@dataclass(frozen=True, slots=True)
class NetEdge:
    """One symmetry-distinct edge of a net.

    Attributes
    ----------
    center : tuple of float
        Fractional coordinates of the edge midpoint.
    endpoints : tuple of (tuple, tuple) or None
        Fractional coordinates of both ends, not reduced to one unit cell.
        ``None`` when the source only lists midpoints, in which case the
        ends have to be inferred.
    """

    center: Vector
    endpoints: tuple[Vector, Vector] | None = None


@dataclass(frozen=True, slots=True)
class NetDescription:
    """A complete, source-independent description of a periodic net.

    Attributes
    ----------
    name : str
        RCSR symbol or file-given name.
    space_group : str
        Hermann-Mauguin symbol of the 3D space group, with the setting
        suffix (``:1``, ``:2``, ``:H``, ``:R``) where one applies.
    cell : tuple of float or None
        ``(a, b, c, alpha, beta, gamma)`` in net units and degrees, or
        ``None`` when the source gives no cell. ``Topology`` then derives
        the cell in which the edges come closest to unit length, so
        ``Topology.atoms.cell`` is always defined even if this is not.
    nodes, edges : tuple
        Symmetry-distinct vertices and edges. Their order defines the node
        types ``0, 1, ...`` and the edge tags ``-1, -2, ...``. ``edges``
        is empty when the source leaves out the edges altogether.
    nearest_neighbors : bool
        What it means that the source leaves out the edges. If ``True``, every
        node is joined to its nearest neighbors, as many as its coordination
        number, as in Systre files. If ``False``, the edges are unknown and have
        to be found.
    periodicity : int
        3 for nets, 2 for layers, 1 for rods. A description keeps the axes of
        its source, which may stack layers along any of them; ``Topology``
        reorients them so that layers repeat along ``a`` and ``b`` and rods
        along ``c``. The lengths of the other cell vectors have no meaning.
    copies : int or None
        Number of separate, interpenetrating nets in one unit cell: 1 for an
        ordinary net, ``None`` if the source does not specify it. Used to verify
        the connectivity, because coordination sequences are the same for any
        number of copies.
    source : str
        Where the description came from, for error messages.
    slot_types : tuple of int
        Optional node types and negative edge classes of a full cell.
    linker_counts : tuple of int
        Optional number of linkers on each edge per period of parallel blocks.
    """

    name: str
    space_group: str
    cell: Cell | None
    nodes: tuple[NetNode, ...]
    edges: tuple[NetEdge, ...]
    periodicity: int = 3
    copies: int | None = None
    nearest_neighbors: bool = False
    source: str = field(default="", compare=False)
    slot_types: tuple[int, ...] = ()
    linker_counts: tuple[int, ...] = ()

    def __setstate__(self, state: list[object]) -> None:
        """Older databases lack one or both optional lists after the source."""
        attributes = fields(self)
        missing = len(attributes) - len(state)
        if missing in (1, 2):
            state = state + [()] * missing
        for attribute, value in zip(attributes, state, strict=True):
            object.__setattr__(self, attribute.name, value)


def plain_net(
    name: str,
    cell: Iterable[float],
    positions: ArrayLike,
    ends: ArrayLike,
    images: ArrayLike,
    periodicity: int,
) -> NetDescription:
    """Describe a net without symmetry, listing all vertices and edges.

    Parameters
    ----------
    name : str
        Name of the net.
    cell : iterable of float
        ``(a, b, c, alpha, beta, gamma)``.
    positions : array_like of shape (n, 3)
        Fractional coordinates of the vertices.
    ends : array_like of int, shape (m, 2)
        The two vertices each edge joins.
    images : array_like of int, shape (m, 3)
        Unit cell of the second end relative to that of the first.
    periodicity : int
        In how many directions the net repeats.

    Returns
    -------
    NetDescription
        The net in the space group P1. Vertices and edges keep their order
        and are labeled 1, 2, ...
    """
    points = np.asarray(positions, dtype=float)
    pairs = np.asarray(ends, dtype=int).reshape(-1, 2)
    degrees = np.bincount(pairs.ravel(), minlength=len(points))
    starts = points[pairs[:, 0]]
    stops = points[pairs[:, 1]] + np.asarray(images)
    a, b, c, alpha, beta, gamma = map(float, cell)
    return NetDescription(
        name=name,
        space_group="P1",
        cell=(a, b, c, alpha, beta, gamma),
        nodes=tuple(
            NetNode(str(k), degree, tuple(position))
            for k, (degree, position) in enumerate(
                zip(degrees.tolist(), points.tolist(), strict=True), start=1
            )
        ),
        edges=tuple(
            NetEdge(tuple(center), (tuple(start), tuple(stop)))
            for center, start, stop in zip(
                ((starts + stops) / 2).tolist(),
                starts.tolist(),
                stops.tolist(),
                strict=True,
            )
        ),
        periodicity=periodicity,
    )


def with_default_setting(space_group: str) -> str:
    """Name the setting that net files mean when they leave it out.

    Both RCSR and Systre use the second origin choice (inversion center at
    the origin), hexagonal axes, and b as the unique axis of monoclinic
    groups. :mod:`~pormake.nets.space_groups` reads a bare symbol of a two-origin
    group as the first choice, and knows few monoclinic groups by their short
    symbol.

    Parameters
    ----------
    space_group : str
        Hermann-Mauguin symbol with or without a setting suffix.

    Returns
    -------
    str
        The symbol with ``:2`` appended where the origin was ambiguous and
        with all three axes of a monoclinic group (``"P121/c1"`` for
        ``"P21/c"``). Bare rhombohedral symbols already mean hexagonal axes
        and are returned unchanged.
    """
    if match := _SHORT_MONOCLINIC.fullmatch(space_group):
        return f"{match[1]}1{match[2]}1"
    if match := _OLD_CUBIC.fullmatch(space_group):
        space_group = f"{match[1]}-3{match[2]}"
    if space_group in _RENAMED_GROUPS:
        return _RENAMED_GROUPS[space_group]
    if space_group in _TWO_ORIGIN_GROUPS:
        return f"{space_group}:2"
    return space_group


class NetFormatError(ValueError):
    """The source text of a net is malformed or uses unknown syntax."""


class NetConnectivityError(ValueError):
    """The edges of a net do not reproduce its declared coordination.

    Attributes
    ----------
    copies : tuple of int
        The numbers of interpenetrating nets to choose from, if passing one of
        them as ``copies`` settles the matter, and otherwise empty.
    """

    copies: tuple[int, ...] = ()


class AmbiguousNetError(NetConnectivityError):
    """The description fits several nets, e.g. two or four copies of one."""

    def __init__(self, message: str, copies: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.copies = copies
