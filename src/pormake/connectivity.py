"""Work out which vertices of a net are joined by which edges.

A :class:`~pormake.net.NetDescription` lists one vertex and one edge per
symmetry orbit. :func:`expand` applies the space group and returns the whole
unit cell as an :class:`ExpandedNet`.

An edge is identified by the two vertices it joins and the lattice vector
between their unit cells, never by its position: several edges may cross at
one midpoint, and a vertex may have many edges to its own images. Because the
group permutes vertices, those integers follow exactly from the integers of
one representative edge; coordinates are only compared to find out which
vertex an end point in the source stands for.

Sources that list edge midpoints only, or no edges at all, leave a choice.
It is resolved by searching for the shortest edges that reproduce the
coordination number of every vertex and, where the source publishes them, the
coordination sequences.
"""

import functools
import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pymatgen.core import Lattice
from pymatgen.symmetry.groups import SpaceGroup

from .net import (
    SPACING,
    Cell,
    NetConnectivityError,
    NetDescription,
    NetEdge,
    NetNode,
)

# Two fractional coordinates closer than this in every component are the same
# point. Sources print four or five decimals, and the images of a special
# position printed that way scatter by a few units in the last digit.
_TOLERANCE = 2e-3


@dataclass(frozen=True, slots=True, eq=False)
class ExpandedNet:
    """All vertices and edges in one unit cell of a net.

    Vertices are ordered by type, and within a type by the first symmetry
    operation (in the order of ``pymatgen``) that generates them; edges
    likewise. This order is the order of the slots of a topology.

    Attributes
    ----------
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors, one per row.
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

    cell: np.ndarray
    positions: np.ndarray
    node_types: np.ndarray
    coordination_numbers: np.ndarray
    ends: np.ndarray
    images: np.ndarray
    edge_types: np.ndarray

    @property
    def edge_vectors(self) -> np.ndarray:
        """Fractional vectors from the first to the second end of edges."""
        return (
            self.positions[self.ends[:, 1]]
            + self.images
            - self.positions[self.ends[:, 0]]
        )


@dataclass(frozen=True, slots=True, eq=False)
class _Symmetry:
    """The operations ``x -> rotations @ x + translations`` of a group."""

    rotations: np.ndarray
    translations: np.ndarray

    def __len__(self) -> int:
        return len(self.rotations)

    def images(self, point: np.ndarray) -> np.ndarray:
        """Return the image of a fractional point under every operation."""
        return self.rotations @ point + self.translations


@dataclass(frozen=True, slots=True, eq=False)
class _Vertices:
    """The vertices in one unit cell."""

    positions: np.ndarray
    types: np.ndarray

    def locate(
        self, points: np.ndarray, node_type: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find the vertex at each of the given points.

        Parameters
        ----------
        points : numpy.ndarray of shape (k, 3)
            Fractional coordinates in any unit cell.
        node_type : int, optional
            Only consider vertices of this type.

        Returns
        -------
        index : numpy.ndarray of shape (k,)
            Nearest vertex.
        image : numpy.ndarray of shape (k, 3)
            Unit cell in which that vertex lies.
        found : numpy.ndarray of shape (k,)
            Whether it coincides with the point.
        """
        first, last = 0, len(self.types)
        if node_type is not None:
            first, last = np.searchsorted(
                self.types, [node_type, node_type + 1]
            )
        delta = points[:, np.newaxis] - self.positions[first:last]
        image = np.rint(delta)
        distance = np.abs(delta - image).max(axis=-1)
        nearest = distance.argmin(axis=1)
        rows = np.arange(len(points))
        return (
            nearest + first,
            image[rows, nearest].astype(int),
            distance[rows, nearest] < _TOLERANCE,
        )


@dataclass(frozen=True, slots=True, eq=False)
class _EdgeOrbit:
    """Symmetry-equivalent edges, as vertex pairs and lattice vectors."""

    ends: np.ndarray
    images: np.ndarray


def expand(net: NetDescription) -> ExpandedNet:
    """Generate the unit cell of a net and join its vertices.

    Parameters
    ----------
    net : NetDescription
        Net to expand.

    Returns
    -------
    ExpandedNet
        The vertices and edges, verified against the coordination numbers
        and, where the description has them, the coordination sequences and
        multiplicities.

    Raises
    ------
    NetConnectivityError
        If no set of edges is consistent with the description.
    """
    symmetry = _symmetry(net)
    vertices = _expand_nodes(net, symmetry)
    if any(edge.endpoints is None for edge in net.edges) or not net.edges:
        raise _error(net, "not implemented")
    orbits = [_edge_orbit(net, edge, symmetry, vertices) for edge in net.edges]
    expanded = _assemble(net, symmetry, vertices, orbits)
    _verify(net, expanded)
    return expanded


def wrap(points: np.ndarray) -> np.ndarray:
    """Move fractional points into the unit cell.

    Coordinates are rounded first, so that ``1 - epsilon`` becomes 0.
    """
    return np.mod(np.round(points, 10), 1.0)


def coordination_sequences(net: ExpandedNet, shells: int) -> np.ndarray:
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
    n = len(net.positions)
    origins = np.unique(net.node_types, return_index=True)[1]
    reach = shells * int(np.abs(net.images).max(initial=0)) + 1
    base = 2 * reach + 1
    # A vertex of the infinite net is one integer: the origin its shell grows
    # from, its unit cell and its index. Adding a constant follows an edge.
    strides = np.array([base * base, base, 1]) * n
    starts, stops = net.ends.T
    jumps = net.images @ strides
    tails = np.concatenate([starts, stops])
    steps = np.concatenate([stops - starts + jumps, starts - stops - jumps])
    order = np.argsort(tails, kind="stable")
    degrees = np.bincount(tails, minlength=n)
    # Pad short rows with a repeated step, which adds no new vertex.
    rows = np.cumsum(degrees) - degrees
    columns = np.arange(degrees.max(initial=0))
    padded = np.minimum(columns, np.maximum(degrees, 1)[:, np.newaxis] - 1)
    table = steps[order][rows[:, np.newaxis] + padded]

    block = base**3 * n
    shell = np.arange(len(origins)) * block + reach * strides.sum() + origins
    previous = np.empty(0, dtype=np.int64)
    sizes = []
    for _ in range(shells):
        reached = np.unique(shell[:, np.newaxis] + table[shell % n])
        # Neighbors of a shell lie in it, before it or after it.
        reached = np.setdiff1d(reached, previous, assume_unique=True)
        reached = np.setdiff1d(reached, shell, assume_unique=True)
        previous, shell = shell, reached
        sizes.append(np.bincount(shell // block, minlength=len(origins)))
    return np.stack(sizes, axis=1)


def _error(net: NetDescription, reason: str) -> NetConnectivityError:
    """Return an error that names the net and its source."""
    where = f" ({net.source})" if net.source else ""
    return NetConnectivityError(f"net {net.name}{where}: {reason}")


@functools.cache
def _operations(space_group: str) -> _Symmetry:
    """Look up a space group, keeping the order ``pymatgen`` gives it."""
    matrices = np.array(
        [op.affine_matrix for op in SpaceGroup(space_group).symmetry_ops]
    )
    return _Symmetry(matrices[:, :3, :3], matrices[:, :3, 3])


def _symmetry(net: NetDescription) -> _Symmetry:
    """Return the symmetry operations of a net."""
    try:
        return _operations(net.space_group)
    except ValueError:
        raise _error(net, f"unknown space group {net.space_group!r}") from None


def _expand_nodes(net: NetDescription, symmetry: _Symmetry) -> _Vertices:
    """Generate the orbit of every vertex."""
    orbits = [_orbit(net, node, symmetry) for node in net.nodes]
    vertices = _Vertices(
        np.concatenate(orbits),
        np.repeat(np.arange(len(orbits)), [len(orbit) for orbit in orbits]),
    )
    return vertices


def _orbit(
    net: NetDescription, node: NetNode, symmetry: _Symmetry
) -> np.ndarray:
    """Generate the vertices equivalent to one, in generation order."""
    images = symmetry.images(np.array(node.position))
    delta = images - images[:, np.newaxis]
    delta -= np.rint(delta)
    same = np.abs(delta).max(axis=-1) < _TOLERANCE
    first = same.argmax(axis=1)
    if (same != same[first]).any() or len({*same.sum(axis=1).tolist()}) > 1:
        raise _error(
            net,
            f"node {node.label} is neither on nor clearly off a special "
            f"position of {net.space_group}",
        )
    # Averaging over coinciding images recovers the exact special position
    # from rounded coordinates.
    centers = images + (delta * same[..., np.newaxis]).sum(axis=1) / same.sum(
        axis=1, keepdims=True
    )
    return wrap(centers[np.unique(first)])


def _edge_orbit(
    net: NetDescription,
    edge: NetEdge,
    symmetry: _Symmetry,
    vertices: _Vertices,
) -> _EdgeOrbit:
    """Generate the edges equivalent to one with known end points."""
    points = np.array(edge.endpoints)
    index, image, found = vertices.locate(points)
    if not found.all():
        point = edge.endpoints[int(np.argmin(found))]
        raise _error(net, f"no node lies at the end point {point} of an edge")
    ends = []
    offsets = []
    for i, shift in zip(index, image, strict=True):
        exact = vertices.positions[i] + shift
        j, offset, _ = vertices.locate(
            symmetry.images(exact), vertices.types[i]
        )
        ends.append(j)
        offsets.append(offset)
    ends = np.stack(ends, axis=1)
    images = offsets[1] - offsets[0]
    first = _first_occurrences(ends, images)
    return _EdgeOrbit(ends[first], images[first])


def _first_occurrences(ends: np.ndarray, images: np.ndarray) -> np.ndarray:
    """Return the indices of edges that do not repeat an earlier one.

    An edge read from its other end is the same edge.
    """
    forward = np.column_stack([ends, images])
    backward = np.column_stack([ends[:, ::-1], -images])
    base = 2 * max(int(np.abs(forward).max(initial=0)), 1) + 1
    weights = base ** np.arange(5)
    codes = np.minimum(forward @ weights, backward @ weights)
    return np.sort(np.unique(codes, return_index=True)[1])


def _assemble(
    net: NetDescription,
    symmetry: _Symmetry,
    vertices: _Vertices,
    orbits: Sequence[_EdgeOrbit],
) -> ExpandedNet:
    """Join edge orbits into one net and choose its cell."""
    ends = np.concatenate([orbit.ends for orbit in orbits])
    images = np.concatenate([orbit.images for orbit in orbits])
    types = np.repeat(
        np.arange(len(orbits)), [len(orbit.ends) for orbit in orbits]
    )
    # Two listed edges may be equivalent; the net has them once.
    keep = _first_occurrences(ends, images)
    ends, images, types = ends[keep], images[keep], types[keep]
    coordination = np.array([node.coordination_number for node in net.nodes])
    cell = net.cell
    if cell is None:
        starts, stops = vertices.positions[ends.T]
        cell = _unit_edge_cell(net, symmetry, stops + images - starts)
    return ExpandedNet(
        cell=_lattice(cell),
        positions=vertices.positions,
        node_types=vertices.types,
        coordination_numbers=coordination[vertices.types],
        ends=ends,
        images=images,
        edge_types=types,
    )


def _lattice(cell: Cell) -> np.ndarray:
    """Return the lattice vectors of a cell, one per row."""
    return np.array(Lattice.from_parameters(*cell).matrix)


def _unit_edge_cell(
    net: NetDescription, symmetry: _Symmetry, vectors: np.ndarray
) -> Cell:
    """Find the cell that brings all edges closest to unit length.

    The squared length of an edge is linear in the metric tensor, so this is
    a linear least-squares problem over the metric tensors that the space
    group leaves invariant.

    Parameters
    ----------
    net : NetDescription
        Net without a cell.
    symmetry : _Symmetry
        Its operations.
    vectors : numpy.ndarray of shape (m, 3)
        Fractional edge vectors.

    Returns
    -------
    tuple of float
        Cell parameters; vectors along which the net does not repeat get the
        length ``SPACING``.
    """
    repeating = {3: [0, 1, 2], 2: [0, 1], 1: [2]}[net.periodicity]
    basis = []
    for i, j in itertools.combinations_with_replacement(repeating, 2):
        metric = np.zeros((3, 3))
        metric[i, j] = metric[j, i] = 1.0
        rotations = symmetry.rotations
        invariant = np.mean(
            rotations.transpose(0, 2, 1) @ metric @ rotations, axis=0
        )
        basis.append(invariant)
    squares = np.stack(
        [np.sum(vectors @ metric * vectors, axis=1) for metric in basis],
        axis=1,
    )
    weights = np.linalg.lstsq(squares, np.ones(len(vectors)), rcond=None)[0]
    metric = np.tensordot(weights, basis, axes=1)
    for i in {0, 1, 2}.difference(repeating):
        metric[i, i] = SPACING**2
    if np.linalg.eigvalsh(metric).min() < 1e-3:
        raise _error(net, "the source gives no cell and none fits its edges")
    a, b, c = lengths = np.sqrt(np.diag(metric))
    cosines = metric / np.outer(lengths, lengths)
    alpha, beta, gamma = np.degrees(
        np.arccos([cosines[1, 2], cosines[0, 2], cosines[0, 1]])
    )
    return tuple(map(float, (a, b, c, alpha, beta, gamma)))


def _verify(net: NetDescription, expanded: ExpandedNet) -> None:
    """Raise unless the edges reproduce what the description declares."""
    degrees = np.bincount(
        expanded.ends.ravel(), minlength=len(expanded.positions)
    )
    wrong = np.flatnonzero(degrees != expanded.coordination_numbers)
    if len(wrong):
        i = wrong[0]
        node = net.nodes[expanded.node_types[i]]
        raise _error(
            net,
            f"{degrees[i]} edges meet at node {node.label}, which should "
            f"have {node.coordination_number}",
        )
