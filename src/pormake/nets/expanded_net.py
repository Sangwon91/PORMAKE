"""All vertices and edges in one unit cell of a net, and what they add up to.

The numbers that a source publishes with a net are counted here: neighbors of
a vertex, coordination sequences, interpenetrating copies. :func:`find_mismatch`
compares them.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .net import NetDescription
from .periodic_graph import PeriodicGraph, components, walk

# Shells of a coordination sequence that are verified. RCSR publishes ten, and
# Systre compares as many.
_MAX_SHELLS = 10


@dataclass(frozen=True, slots=True, eq=False)
class ExpandedNet:
    """All vertices and edges in one unit cell of a net.

    Vertices are ordered by type, and within a type by the first symmetry
    operation (in the order of ``space_groups.txt``) that generates them; edges
    likewise. This order is the order of the slots of a topology.

    Attributes
    ----------
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors, one per row. Layers repeat along the first two and
        rods along the third, whatever axes their source uses.
    positions : numpy.ndarray of shape (n, 3)
        Fractional coordinates of the vertices, in ``[0, 1)``.
    node_types : numpy.ndarray of shape (n,)
        Index of each vertex in ``NetDescription.nodes``.
    coordination_numbers : numpy.ndarray of shape (n,)
        Number of edges that meet at each vertex.
    ends : numpy.ndarray of shape (m, 2)
        The two vertices each edge joins.
    images : numpy.ndarray of shape (m, 3)
        Lattice vector from the cell of the first vertex of an edge to the
        cell of its second.
    edge_types : numpy.ndarray of shape (m,)
        Index of each edge in ``NetDescription.edges``.
    """

    cell: NDArray[np.float64]
    positions: NDArray[np.float64]
    node_types: NDArray[np.int64]
    coordination_numbers: NDArray[np.int64]
    ends: NDArray[np.int64]
    images: NDArray[np.int64]
    edge_types: NDArray[np.int64]

    @property
    def edge_vectors(self) -> NDArray[np.float64]:
        """Fractional vectors from the first to the second end of edges."""
        return (
            self.positions[self.ends[:, 1]]
            + self.images
            - self.positions[self.ends[:, 0]]
        )

    @property
    def edge_lengths(self) -> NDArray[np.float64]:
        """Lengths of the edges."""
        return np.linalg.norm(self.edge_vectors @ self.cell, axis=1)


def coordination_sequences(net: ExpandedNet, shells: int) -> NDArray[np.int64]:
    """Count the vertices at each graph distance from every node type.

    Parameters
    ----------
    net : ExpandedNet
        Net to analyze.
    shells : int
        Number of neighbor shells to count.

    Returns
    -------
    numpy.ndarray of shape (number of node types, shells)
        Sizes of the shells around the first vertex of each type.
    """
    origins = np.unique(net.node_types, return_index=True)[1]
    return _graph(net).shell_sizes(shells, origins)


def count_copies(net: ExpandedNet) -> int:
    """Count the separate nets that interpenetrate in a unit cell.

    Coordination sequences are the same however many copies there are, and
    whether they lie in one cell or are related by a lattice vector.

    Parameters
    ----------
    net : ExpandedNet
        Net to analyze.

    Returns
    -------
    int
        1 for an ordinary, connected net. Pieces that repeat along fewer
        axes than the cell, such as threads, are counted per unit cell.
    """
    return sum(piece.copies for piece in components(_graph(net)))


def _graph(net: ExpandedNet) -> PeriodicGraph:
    """Forget the coordinates of a net."""
    return PeriodicGraph(len(net.positions), net.ends, net.images)


def repeating_axes(net: ExpandedNet) -> NDArray[np.bool_]:
    """Tell along which axes a walk over the edges leads to the next cell."""
    return walk(_graph(net))[2].any(axis=0)


def find_mismatch(net: NetDescription, expanded: ExpandedNet) -> str | None:
    """Tell how the edges contradict what the description declares."""
    degrees = np.bincount(
        expanded.ends.ravel(), minlength=len(expanded.positions)
    )
    wrong = np.flatnonzero(degrees != expanded.coordination_numbers)
    if len(wrong):
        i = wrong[0]
        node = net.nodes[expanded.node_types[i]]
        return (
            f"{degrees[i]} edges meet at node {node.label}, which should "
            f"have {node.coordination_number}"
        )
    if net.periodicity < 3 and (
        repeating_axes(expanded).sum() > net.periodicity
    ):
        return f"the net repeats along more than {net.periodicity} axes"
    if net.copies is not None and (copies := count_copies(expanded)) != (
        net.copies
    ):
        return f"the edges form {copies} separate net(s), not {net.copies}"
    declared = [node.coordination_sequence for node in net.nodes]
    if all(declared):
        # Most wrong nets differ within the first shells, which are cheap.
        last = min(_MAX_SHELLS, *map(len, declared))
        for shells in (min(3, last), last):
            found = coordination_sequences(expanded, shells).tolist()
            if sorted(found) != sorted([*s[:shells]] for s in declared):
                return "the coordination sequences do not match"
    return None
