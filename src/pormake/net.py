"""Describe a periodic net independently of the file it came from.

Every topology source (a Systre ``.cgd`` file, an RCSR record) is read into
a :class:`NetDescription`. Turning that description into slots and
connectivity is the job of :class:`~pormake.topology.Topology`, so readers
never deal with symmetry expansion and ``Topology`` never deals with syntax.

All coordinates are fractional and three-dimensional. Nets that repeat in
fewer than three directions are described by the 3D space group and cell of
their embedding; ``periodicity`` records how many directions really repeat.
"""

from dataclasses import dataclass, field

Vector = tuple[float, float, float]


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
    """

    label: str
    coordination_number: int
    position: Vector
    coordination_sequence: tuple[int, ...] = ()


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
    cell : tuple of float
        ``(a, b, c, alpha, beta, gamma)`` in net units and degrees.
    nodes, edges : tuple
        Symmetry-distinct vertices and edges. Their order defines the node
        types ``0, 1, ...`` and the edge tags ``-1, -2, ...``.
    periodicity : int
        3 for nets, 2 for layers, 1 for rods.
    source : str
        Where the description came from, for error messages.
    """

    name: str
    space_group: str
    cell: tuple[float, float, float, float, float, float]
    nodes: tuple[NetNode, ...]
    edges: tuple[NetEdge, ...]
    periodicity: int = 3
    source: str = field(default="", compare=False)


class NetFormatError(ValueError):
    """The source text of a net is malformed or uses unknown syntax."""


class NetConnectivityError(ValueError):
    """The edges of a net do not reproduce its declared coordination."""
