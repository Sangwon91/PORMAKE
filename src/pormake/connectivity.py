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

A Systre file without edges means that every node is joined to its nearest
neighbors. Other sources that list no edges, or edge midpoints only, leave a
choice. It is resolved by searching for the shortest edges that reproduce the
coordination number of every vertex and, where the source publishes them, the
coordination sequences and the number of interpenetrating nets. Sequences are
blind to interpenetration, so neither alone is enough: without both, a result
only counts if no different net comes close to it.

Even both together do not see how nets or threads are entangled, or which of
several equivalent embeddings of the same net the source shows. There, the
result rests on the shorter edges.
"""

import dataclasses
import functools
import heapq
import itertools
import operator
import warnings
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from pymatgen.core import Lattice
from pymatgen.symmetry.groups import SpaceGroup

from .log import logger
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

# Coordinates beyond this many unit cells are typing errors. Edges that long
# would overflow the integers by which vertices and edges are numbered.
_FAR = 100

# Unit cells around a point, in every direction, in which neighbors are sought.
_REACH = 2

# Bounds of the search for edges that a source leaves out.
_MAX_NEIGHBORS = 200
_MAX_OPTIONS = 12
_MAX_OPTIONS_BY_DISTANCE = 60
_MAX_PICKS = 20_000
_MAX_STEPS = 100_000
_MAX_CHOICES = 100

# How much longer the longest edge of a rival net must be before the net with
# the shortest edges is accepted, if its source does not tell both the
# coordination sequences and the number of copies.
_RIVAL_MARGIN = 1.2

# Allowance for rounding when lengths are compared.
_LENGTH_TOLERANCE = 1.02

# Largest deviation from 1 of the length of an edge that has unit length.
_UNIT_TOLERANCE = 2e-3

# Shells of a coordination sequence that are verified. RCSR publishes ten, and
# Systre compares as many.
_MAX_SHELLS = 10

# A pair of vertices: its length, their indices and their unit cells.
_Pair = tuple[float, np.ndarray, np.ndarray]


@dataclass(frozen=True, slots=True, eq=False)
class ExpandedNet:
    """All vertices and edges in one unit cell of a net.

    Vertices are ordered by type, and within a type by the first symmetry
    operation (in the order of ``pymatgen``) that generates them; edges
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

    @property
    def edge_lengths(self) -> np.ndarray:
        """Lengths of the edges."""
        return np.linalg.norm(self.edge_vectors @ self.cell, axis=1)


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
        self,
        points: np.ndarray,
        node_type: int | None = None,
        tolerance: float = _TOLERANCE,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find the vertex at each of the given points.

        Parameters
        ----------
        points : numpy.ndarray of shape (k, 3)
            Fractional coordinates in any unit cell.
        node_type : int, optional
            Only consider vertices of this type.
        tolerance : float, optional
            Largest difference in a coordinate that counts as coinciding.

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
            distance[rows, nearest] < tolerance,
        )


@dataclass(frozen=True, slots=True, eq=False)
class _EdgeOrbit:
    """Symmetry-equivalent edges, as vertex pairs and lattice vectors."""

    ends: np.ndarray
    images: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class _Option:
    """An edge orbit that the source may have meant.

    ``degrees`` holds the number of its edges at one vertex of each type.
    """

    length: float
    orbit: _EdgeOrbit
    degrees: np.ndarray

    @property
    def cost(self) -> float:
        """Measure how unlikely the edge is: the longer, the less likely.

        RCSR scales nets to unit edges where their symmetry allows it. An
        edge of length 1 is therefore meant even if a shorter one has the
        same center.
        """
        if abs(self.length - 1.0) < _UNIT_TOLERANCE:
            return 0.0
        return self.length**2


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
    if not net.nodes:
        raise _error(net, "it has no nodes")
    symmetry = _symmetry(net)
    if net.cell is not None:
        net = dataclasses.replace(net, cell=_checked_cell(net, symmetry))
    vertices = _expand_nodes(net, symmetry)
    if net.edges and all(edge.endpoints for edge in net.edges):
        orbits = [
            _given_orbit(net, edge, symmetry, vertices) for edge in net.edges
        ]
        expanded = _assemble(net, symmetry, vertices, orbits)
        if reason := _mismatch(net, expanded):
            raise _error(net, reason)
    elif net.cell is None:
        raise _error(net, "edges cannot be inferred without a cell")
    elif net.nearest_neighbors and not net.edges:
        expanded = _join_nearest(net, symmetry, vertices)
    else:
        expanded = _infer_edges(net, symmetry, vertices)
    return _with_standard_axes(net, expanded)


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
    components, cycles = _cycles(net)
    of_edges = components[net.ends[:, 0]]
    return sum(
        _count_cosets(cycles[of_edges == component])
        for component in range(components.max() + 1)
    )


def _count_cosets(vectors: np.ndarray) -> int:
    """Count the lattice points per point of a sublattice.

    Only points in the span of the sublattice count. Their number is the
    greatest common divisor of all minors of its basis.
    """
    basis = _basis(vectors)
    match len(basis):
        case 0:
            return 1
        case 1:
            minors = basis[0]
        case 2:
            minors = np.cross(*basis)
        case _:  # the determinant of a triangular matrix
            return abs(int(basis.diagonal().prod()))
    return int(np.gcd.reduce(minors))


def _basis(vectors: np.ndarray) -> np.ndarray:
    """Reduce lattice vectors to a triangular basis of what they span."""
    left = np.unique(vectors, axis=0)
    basis = []
    for axis in range(3):
        # Euclid's algorithm on one coordinate of all vectors at once.
        while len(left := left[left.any(axis=1)]):
            size = np.abs(left[:, axis])
            size[size == 0] = np.iinfo(size.dtype).max
            pivot = left[size.argmin()].copy()
            if pivot[axis] == 0:
                break
            left = left - left[:, axis, np.newaxis] // pivot[axis] * pivot
            if not left[:, axis].any():
                basis.append(pivot)
                break
            left = np.vstack([left, pivot])
    return np.array(basis, dtype=int).reshape(-1, 3)


def _error(net: NetDescription, reason: str) -> NetConnectivityError:
    """Return an error that names the net and its source."""
    where = f" ({net.source})" if net.source else ""
    return NetConnectivityError(f"net {net.name}{where}: {reason}")


@functools.cache
def _operations(space_group: str) -> _Symmetry:
    """Look up a space group, keeping the order ``pymatgen`` gives it."""
    with warnings.catch_warnings():
        # pymatgen has no full symbol for some settings, which is not used.
        warnings.filterwarnings("ignore", "Full symbol not available")
        operations = SpaceGroup(space_group).symmetry_ops
    matrices = np.array([op.affine_matrix for op in operations])
    return _Symmetry(matrices[:, :3, :3], matrices[:, :3, 3])


def _symmetry(net: NetDescription) -> _Symmetry:
    """Return the symmetry operations of a net."""
    try:
        return _operations(net.space_group)
    except ValueError:
        raise _error(net, f"unknown space group {net.space_group!r}") from None


def _checked_cell(net: NetDescription, symmetry: _Symmetry) -> Cell:
    """Return the cell of a net after comparing it with its space group.

    Where the group fixes all angles, wrong ones are corrected; a length that
    contradicts the group cannot be.
    """
    impossible = _error(net, f"{net.cell} is no cell of {net.space_group}")
    if not np.isfinite(net.cell).all() or min(net.cell) <= 0:
        raise impossible
    lattice = _lattice(net.cell)
    metric = lattice @ lattice.T
    squares = np.diag(metric)
    scale = np.sqrt(np.outer(squares, squares))
    if _encloses_volume(net.cell) and np.allclose(
        _invariant(metric, symmetry) / scale, metric / scale, 0, 0.01
    ):
        return net.cell
    basis = np.stack(
        [
            _invariant(_elementary_metric(i, j), symmetry)
            for i, j in itertools.combinations_with_replacement(range(3), 2)
        ]
    )
    diagonals = basis.diagonal(axis1=1, axis2=2).T
    weights = np.linalg.lstsq(diagonals, squares, rcond=None)[0]
    metric = np.tensordot(weights, basis, axes=1)
    # With more than three free parameters the lengths leave an angle open.
    if np.linalg.matrix_rank(basis.reshape(6, 9)) > 3 or not np.allclose(
        np.diag(metric), squares, rtol=0.02
    ):
        raise impossible
    cell = _parameters(metric)
    logger.info(
        "Net %s: replaced the cell angles %s, which contradict %s, by %s",
        net.name,
        net.cell[3:],
        net.space_group,
        tuple(round(angle, 4) for angle in cell[3:]),
    )
    return cell


def _encloses_volume(cell: Cell) -> bool:
    """Tell whether three vectors can have the angles of a cell."""
    cosines = np.cos(np.radians(cell[3:]))
    return max(cell[3:]) < 180 and bool(
        1 + 2 * cosines.prod() > (cosines**2).sum()
    )


def _elementary_metric(i: int, j: int) -> np.ndarray:
    """Return the symmetric matrix with ones at ``(i, j)`` and ``(j, i)``."""
    metric = np.zeros((3, 3))
    metric[i, j] = metric[j, i] = 1.0
    return metric


def _invariant(metric: np.ndarray, symmetry: _Symmetry) -> np.ndarray:
    """Average a metric tensor over a space group."""
    rotations = symmetry.rotations
    return np.mean(rotations.transpose(0, 2, 1) @ metric @ rotations, axis=0)


def _parameters(metric: np.ndarray) -> Cell:
    """Return the cell parameters that belong to a metric tensor."""
    a, b, c = lengths = np.sqrt(np.diag(metric))
    cosines = metric / np.outer(lengths, lengths)
    alpha, beta, gamma = np.degrees(
        np.arccos([cosines[1, 2], cosines[0, 2], cosines[0, 1]])
    )
    return tuple(map(float, (a, b, c, alpha, beta, gamma)))


def _expand_nodes(net: NetDescription, symmetry: _Symmetry) -> _Vertices:
    """Generate the orbit of every vertex."""
    orbits = [_orbit(net, node, symmetry) for node in net.nodes]
    for node, orbit in zip(net.nodes, orbits, strict=True):
        if node.multiplicity not in (None, len(orbit)):
            raise _error(
                net,
                f"{net.space_group} generates {len(orbit)} nodes from "
                f"{node.label} at {node.position}, which should give "
                f"{node.multiplicity}",
            )
    vertices = _Vertices(
        np.concatenate(orbits),
        np.repeat(np.arange(len(orbits)), [len(orbit) for orbit in orbits]),
    )
    # Of a node that is listed twice, only one copy would get edges.
    starts = np.unique(vertices.types, return_index=True)[1]
    for k, start in enumerate(starts[1:], start=1):
        earlier = _Vertices(vertices.positions[:start], vertices.types[:start])
        (i,), _, (found,) = earlier.locate(vertices.positions[[start]])
        if found:
            first = net.nodes[vertices.types[i]].label
            raise _error(
                net,
                f"nodes {first} and {net.nodes[k].label} are equivalent in "
                f"{net.space_group}; list only one of them",
            )
    return vertices


def _snap(point: np.ndarray, symmetry: _Symmetry) -> np.ndarray:
    """Move a point given in decimals to the special position it is near."""
    delta = symmetry.images(point) - point
    delta -= np.rint(delta)
    same = np.abs(delta).max(axis=-1) < _TOLERANCE
    return point + delta[same].mean(axis=0)


def _orbit(
    net: NetDescription, node: NetNode, symmetry: _Symmetry
) -> np.ndarray:
    """Generate the vertices equivalent to one, in generation order."""
    images = symmetry.images(_snap(np.array(node.position), symmetry))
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
    return wrap(images[np.unique(first)])


def _given_orbit(
    net: NetDescription,
    edge: NetEdge,
    symmetry: _Symmetry,
    vertices: _Vertices,
) -> _EdgeOrbit:
    """Generate the edges equivalent to one with known end points."""
    points = np.array(edge.endpoints)
    index, image, found = vertices.locate(np.clip(points, -_FAR, _FAR))
    found &= np.abs(points).max(axis=1) < _FAR
    if not found.all():
        point = edge.endpoints[int(np.argmin(found))]
        raise _error(net, f"no node lies at the end point {point} of an edge")
    if index[0] == index[1] and (image[0] == image[1]).all():
        label = net.nodes[vertices.types[index[0]]].label
        raise _error(net, f"an edge joins node {label} to itself")
    return _edge_orbit(symmetry, vertices, index, image)


def _edge_orbit(
    symmetry: _Symmetry,
    vertices: _Vertices,
    index: np.ndarray,
    image: np.ndarray,
) -> _EdgeOrbit:
    """Generate the edges equivalent to one between two vertices.

    Parameters
    ----------
    symmetry : _Symmetry
        Operations to apply.
    vertices : _Vertices
        Vertices of the net.
    index : numpy.ndarray of shape (2,)
        The two vertices.
    image : numpy.ndarray of shape (2, 3)
        The unit cells in which they lie.
    """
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
    basis = [
        _invariant(_elementary_metric(i, j), symmetry)
        for i, j in itertools.combinations_with_replacement(repeating, 2)
    ]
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
    return _parameters(metric)


def _with_standard_axes(
    net: NetDescription, expanded: ExpandedNet
) -> ExpandedNet:
    """Turn the axes so that layers repeat along a and b and rods along c.

    Sources leave it to the setting of the space group which axis a layer is
    normal to.
    """
    if net.periodicity == 3:
        return expanded
    repeats = _repeating_axes(expanded)
    # The axis that must become c is the one unlike the other two.
    unlike = repeats if net.periodicity == 1 else ~repeats
    if unlike[2] or not repeats.any():
        return expanded
    axes = np.roll([0, 1, 2], -(int(unlike.argmax()) + 1))
    metric = expanded.cell @ expanded.cell.T
    return dataclasses.replace(
        expanded,
        cell=_lattice(_parameters(metric[np.ix_(axes, axes)])),
        positions=expanded.positions[:, axes],
        images=expanded.images[:, axes],
    )


def _repeating_axes(net: ExpandedNet) -> np.ndarray:
    """Tell along which axes a walk over the edges leads to the next cell."""
    return _cycles(net)[1].any(axis=0)


def _cycles(net: ExpandedNet) -> tuple[np.ndarray, np.ndarray]:
    """Find what is connected and how it repeats.

    Returns
    -------
    components : numpy.ndarray of shape (n,)
        Number of the connected piece each vertex of the cell belongs to.
    vectors : numpy.ndarray of shape (m, 3)
        Lattice vector between the ends of the cycle that each edge closes
        with a spanning tree. Those of one piece generate all lattice
        vectors along which it repeats.
    """
    neighbors: list[list[tuple[int, np.ndarray]]] = [[] for _ in net.positions]
    for (i, j), image in zip(net.ends.tolist(), net.images, strict=True):
        neighbors[i].append((j, image))
        neighbors[j].append((i, -image))
    # Place every vertex in the cell a walk reaches it in. The edges the
    # walks did not use close cycles, which end where they began or in
    # another cell.
    cells: dict[int, np.ndarray] = {}
    components = np.empty(len(neighbors), dtype=int)
    n_components = 0
    for origin in range(len(neighbors)):
        if origin in cells:
            continue
        cells[origin] = np.zeros(3, dtype=int)
        reached = [origin]
        for i in reached:
            for j, image in neighbors[i]:
                if j not in cells:
                    cells[j] = cells[i] + image
                    reached.append(j)
        components[reached] = n_components
        n_components += 1
    placed = np.stack([cells[i] for i in range(len(neighbors))])
    starts, stops = net.ends.T
    return components, placed[starts] + net.images - placed[stops]


def _join_nearest(
    net: NetDescription, symmetry: _Symmetry, vertices: _Vertices
) -> ExpandedNet:
    """Join every vertex to its nearest neighbors, as Systre does.

    A vertex takes as many as its coordination number says. It is an error,
    in Systre as well, if others that count it among their nearest neighbors
    give it more edges than that.
    """
    first_of_type = np.unique(vertices.types, return_index=True)[1]
    pairs = [
        pair
        for node, vertex in zip(net.nodes, first_of_type, strict=True)
        for pair in _nearest_pairs(net, node, vertex, vertices)
    ]
    # The edges are numbered from the shortest to the longest.
    orbits = [
        _edge_orbit(symmetry, vertices, index, image)
        for _, index, image in sorted(pairs, key=lambda pair: pair[0])
    ]
    if not orbits:
        raise _error(net, "none of its nodes has a neighbor")
    expanded = _assemble(net, symmetry, vertices, orbits)
    if reason := _mismatch(net, expanded):
        raise _error(
            net,
            f"{reason}, if every node is joined to its nearest neighbors; "
            "list the edges",
        )
    # Most edges were found from both ends, and are only numbered once.
    numbers = np.unique(expanded.edge_types, return_inverse=True)[1]
    return dataclasses.replace(expanded, edge_types=numbers)


def _nearest_pairs(
    net: NetDescription, node: NetNode, vertex: int, vertices: _Vertices
) -> list[_Pair]:
    """Return the pairs of a vertex and its nearest neighbors.

    Systre leaves it to chance which of several neighbors at the same
    distance is taken. Here, that is an error.
    """
    cell = _lattice(net.cell)
    # Layers and rods have no neighbors across the spacing between them.
    axes = {3: [0, 1, 2], 2: [0, 1], 1: [2]}[net.periodicity]
    spacing = [axis for axis in range(3) if axis not in axes]
    number = node.coordination_number
    pairs = [
        pair
        for pair in _pairs_from(vertex, vertices, cell)
        if not pair[2][1, spacing].any()
    ][: number + 1]
    # Beyond this distance, neighbors may be missing.
    height = 1 / np.linalg.norm(np.linalg.inv(cell)[:, axes], axis=0).max()
    if len(pairs) <= number or pairs[-1][0] > (_REACH + 0.5) * height:
        raise _error(
            net,
            f"its cell is too oblique to tell the {number} nearest neighbors "
            f"of node {node.label}; list the edges",
        )
    last, following = [0.0, *(length for length, _, _ in pairs)][-2:]
    if following < _LENGTH_TOLERANCE * last:
        raise _error(
            net,
            f"neighbors {number} and {number + 1} of node {node.label} are "
            f"{last:.4g} and {following:.4g} away, which does not tell the "
            "nearest ones; list the edges",
        )
    if following < _RIVAL_MARGIN * last:
        logger.info(
            "Net %s lists no edges, so its nodes are joined to their nearest "
            "neighbors. Another neighbor of node %s is only %.2f times as far "
            "away as the last of them.",
            net.name,
            node.label,
            following / last,
        )
    return pairs[:number]


def _infer_edges(
    net: NetDescription, symmetry: _Symmetry, vertices: _Vertices
) -> ExpandedNet:
    """Find the edges of a net whose source does not say what they join.

    A listed edge center is trusted first. Where it bisects no pair of
    vertices, or where the centers lead to no consistent net, the source has
    a misprint. The edge is then replaced by the shortest one that completes
    the net, but only if coordination sequences agree with the result.
    """
    options = [
        _options_of_edge(net, edge, symmetry, vertices) for edge in net.edges
    ]
    misprinted = [k for k, row in enumerate(options) if not row]
    every = list(range(len(options)))

    if misprinted and not _has_sequences(net):
        center = net.edges[misprinted[0]].center
        raise _error(net, f"no two nodes lie opposite each other at {center}")
    if options and not misprinted:
        result, reason = _first_consistent(
            net, symmetry, vertices, _choices_through_centers(net, options)
        )
        if result is not None:
            if _has_sequences(net):
                return _with_doubts(net, symmetry, vertices, options, result)
            return result
        if not _has_sequences(net):
            raise _error(net, reason)

    by_distance = _options_by_distance(net, symmetry, vertices, np.inf)
    # Doubt each of the other centers in turn before giving up on all.
    for doubt in [], *([k] for k in every if options[k]), every:
        suspects = sorted({*misprinted, *doubt})
        result, reason = _first_consistent(
            net,
            symmetry,
            vertices,
            _choices_by_distance(net, options, suspects, by_distance),
        )
        if result is not None:
            _log_replaced(net, suspects)
            return result
    raise _error(net, reason)


def _with_doubts(
    net: NetDescription,
    symmetry: _Symmetry,
    vertices: _Vertices,
    options: list[list[_Option]],
    result: ExpandedNet,
) -> ExpandedNet:
    """Return the net that the listed centers give, unless one is wrong.

    A misprinted center may bisect two distant vertices by accident and still
    give a consistent net. If it bisects no pair at half the distance or less,
    whereas other centers do, it is replaced, provided that shorter edges give
    a consistent net.

    That is only safe if the source tells enough to recognize the net. If it
    does not, any center is doubted, but none is replaced: a net with clearly
    shorter edges is an error if it has another number of copies, and else
    only logged.
    """
    settled = _is_settled(net)
    longest = result.edge_lengths.max()
    limit = longest * (_LENGTH_TOLERANCE / 2 if settled else 1 / _RIVAL_MARGIN)
    every = range(len(options))
    far = [
        k for k in every if min(option.length for option in options[k]) > limit
    ]
    if len(far) == len(options) or (settled and not far):
        return result
    by_distance = _options_by_distance(net, symmetry, vertices, limit)
    for suspects in [far] if far else [[k] for k in every]:
        rival, _ = _first_consistent(
            net,
            symmetry,
            vertices,
            _choices_by_distance(net, options, suspects, by_distance),
            limit,
        )
        if rival is None:
            continue
        if settled:
            _log_replaced(net, suspects)
            return rival
        if difference := _difference(result, rival):
            raise _error(net, f"its edges are ambiguous: {difference}")
        logger.warning(
            "Net %s: the edge center %s may be misprinted. It gives edges of "
            "length %.4g, while none is longer than %.4g in another net with "
            "the same coordination sequences.",
            net.name,
            net.edges[suspects[0]].center,
            longest,
            rival.edge_lengths.max(),
        )
        break
    return result


def _log_replaced(net: NetDescription, suspects: list[int]) -> None:
    """Tell which edge centers of a source were not used, if any."""
    if suspects:
        logger.info(
            "Net %s: replaced the edges centered at %s, which do not "
            "agree with the published coordination sequences",
            net.name,
            [net.edges[k].center for k in suspects],
        )


def _has_sequences(net: NetDescription) -> bool:
    """Tell whether every node comes with its coordination sequence."""
    return all(node.coordination_sequence for node in net.nodes)


def _is_settled(net: NetDescription) -> bool:
    """Tell whether the source says enough to recognize the net.

    Sequences alone do not: they are the same for one net and for several
    copies of it that interpenetrate.
    """
    return _has_sequences(net) and net.copies is not None


def _first_consistent(
    net: NetDescription,
    symmetry: _Symmetry,
    vertices: _Vertices,
    choices: Iterator[list[_Option]],
    limit: float = np.inf,
) -> tuple[ExpandedNet | None, str]:
    """Return the first choice of edges that passes verification.

    Choices with an edge as long as ``limit`` or longer do not count.

    Unless the source tells both the coordination sequences and the number
    of copies, all choices with edges of similar length must give the same
    net, and the one whose longest edge is shortest is returned. If there is
    no result, the second value tells what is wrong with the first choice.

    Raises
    ------
    NetConnectivityError
        If the choices give different nets.
    """
    reason = ""
    result = None
    shortest = np.inf
    for options in itertools.islice(choices, _MAX_CHOICES):
        longest = max(option.length for option in options)
        if longest >= min(limit, _RIVAL_MARGIN * shortest):
            continue
        orbits = [option.orbit for option in options]
        expanded = _assemble(net, symmetry, vertices, orbits)
        if mismatch := _mismatch(net, expanded):
            reason = reason or mismatch
            continue
        if _is_settled(net):
            return expanded, ""
        if result and (difference := _difference(result, expanded)):
            raise _error(net, f"its edges are ambiguous: {difference}")
        if longest * _LENGTH_TOLERANCE < shortest:
            result, shortest = expanded, longest
    return result, reason or (
        "found no edges that give every node its coordination number"
    )


def _difference(first: ExpandedNet, second: ExpandedNet) -> str | None:
    """Tell how two nets that fit the same description differ."""
    fewer, more = sorted([count_copies(first), count_copies(second)])
    if fewer != more:
        return (
            f"they fit {fewer} or {more} interpenetrating nets; "
            f"choose with copies={fewer} or copies={more}"
        )
    shells = (
        sorted(coordination_sequences(net, 6).tolist())
        for net in (first, second)
    )
    if operator.ne(*shells):
        return "they fit nets with different coordination sequences"
    return None


def _options_of_edge(
    net: NetDescription,
    edge: NetEdge,
    symmetry: _Symmetry,
    vertices: _Vertices,
) -> list[_Option]:
    """Return what a listed edge may join, most likely first.

    An edge center on a special position is the midpoint of several vertex
    pairs, and equivalent edges may cross there, so the shortest pair is
    not always the right one.
    """
    if edge.endpoints is not None:
        orbit = _given_orbit(net, edge, symmetry, vertices)
        return [_Option(0.0, orbit, _degrees(vertices, orbit))]
    center = _snap(np.array(edge.center), symmetry)
    pairs = _pairs_through(center, vertices, _lattice(net.cell))
    options = _options(net, symmetry, vertices, pairs)
    options = list(itertools.islice(options, _MAX_OPTIONS))
    return sorted(options, key=lambda option: option.cost)


def _options_by_distance(
    net: NetDescription,
    symmetry: _Symmetry,
    vertices: _Vertices,
    longest: float,
) -> list[_Option]:
    """Return the shortest possible edges up to a length."""
    cell = _lattice(net.cell)
    first_of_type = np.unique(vertices.types, return_index=True)[1]
    pairs = heapq.merge(
        *(_pairs_from(vertex, vertices, cell) for vertex in first_of_type),
        key=lambda pair: pair[0],
    )
    pairs = itertools.takewhile(lambda pair: pair[0] <= longest, pairs)
    options = _options(net, symmetry, vertices, pairs)
    return list(itertools.islice(options, _MAX_OPTIONS_BY_DISTANCE))


def _choices_through_centers(
    net: NetDescription, options: list[list[_Option]]
) -> Iterator[list[_Option]]:
    """Yield ways to pick one option per edge that complete every vertex."""
    target = np.array([node.coordination_number for node in net.nodes])
    for picked in _cheapest_picks(options):
        if (sum(option.degrees for option in picked) == target).all():
            yield [*picked]


def _choices_by_distance(
    net: NetDescription,
    options: list[list[_Option]],
    suspects: list[int],
    by_distance: list[_Option],
) -> Iterator[list[_Option]]:
    """Yield ways to replace the suspect edges that complete every vertex.

    If the source lists no edges, any number of them is tried. A misprinted
    center does not tell which edge it stands for, so if several are
    replaced, the order among them is by length, not that of the source.
    """
    target = np.array([node.coordination_number for node in net.nodes])
    degrees = np.array([option.degrees for option in by_distance]).reshape(
        -1, len(target)
    )
    trusted = [k for k in range(len(options)) if k not in suspects]
    steps = _limited_steps(net)
    picks = _cheapest_picks([options[k] for k in trusted])
    for picked in itertools.islice(picks, _MAX_CHOICES):
        missing = target - sum(option.degrees for option in picked)
        if (missing < 0).any():
            continue
        for subset in _exact_subsets(
            degrees, missing, len(suspects) or None, steps
        ):
            chosen = dict(zip(trusted, picked, strict=True))
            slots = suspects or range(len(subset))
            chosen.update(
                (slot, by_distance[k])
                for slot, k in zip(slots, subset, strict=True)
            )
            yield [chosen[k] for k in sorted(chosen)]


def _options(
    net: NetDescription,
    symmetry: _Symmetry,
    vertices: _Vertices,
    pairs: Iterable[_Pair],
) -> Iterator[_Option]:
    """Yield the distinct edge orbits that some vertex pairs generate.

    Orbits that alone exceed a coordination number are left out.
    """
    target = np.array([node.coordination_number for node in net.nodes])
    seen: set[tuple[int, ...]] = set()
    for length, index, image in pairs:
        i, j = index
        offset = image[1] - image[0]
        if (i, j, *offset) in seen:
            continue
        orbit = _edge_orbit(symmetry, vertices, index, image)
        ends, images = orbit.ends.tolist(), orbit.images
        seen.update(
            (a, b, *image)
            for (a, b), image in zip(ends, images.tolist(), strict=True)
        )
        seen.update(
            (b, a, *image)
            for (a, b), image in zip(ends, (-images).tolist(), strict=True)
        )
        degrees = _degrees(vertices, orbit)
        if (degrees <= target).all():
            yield _Option(length, orbit, degrees)


def _degrees(vertices: _Vertices, orbit: _EdgeOrbit) -> np.ndarray:
    """Count the edges of an orbit at one vertex of each type."""
    ends = np.bincount(
        vertices.types[orbit.ends.ravel()], minlength=vertices.types[-1] + 1
    )
    return ends // np.bincount(vertices.types)


def _cheapest_picks(
    options: list[list[_Option]],
) -> Iterator[tuple[_Option, ...]]:
    """Pick one option from every row, by increasing total cost.

    The options of a row must be sorted by cost.
    """
    queue = [(0.0, (0,) * len(options))]
    for _ in range(_MAX_PICKS):
        if not queue:
            return
        cost, choice = heapq.heappop(queue)
        yield tuple(row[c] for row, c in zip(options, choice, strict=True))
        # Raising only the last non-zero position or a later one reaches
        # every choice exactly once.
        last = max((k for k, c in enumerate(choice) if c), default=0)
        for k in range(last, len(options)):
            row, c = options[k], choice[k]
            if c + 1 < len(row):
                raised = (*choice[:k], c + 1, *choice[k + 1 :])
                step = row[c + 1].cost - row[c].cost
                heapq.heappush(queue, (cost + step, raised))


def _limited_steps(net: NetDescription) -> Iterator[int]:
    """Yield numbers until a search, which may grow exponentially, must end.

    Raises
    ------
    NetConnectivityError
        At the end. What was found until then may have a rival.
    """
    yield from range(_MAX_STEPS)
    raise _error(net, "there are too many ways to join its nodes")


def _exact_subsets(
    degrees: np.ndarray,
    target: np.ndarray,
    size: int | None,
    steps: Iterator[int],
) -> Iterator[list[int]]:
    """Yield the sets of rows that sum to ``target``.

    Sets whose last row comes earlier are yielded first. ``size`` limits the
    number of rows in a set, if given. Every step of the search takes one
    item from ``steps``.
    """
    for last in range(len(degrees)):
        left = target - degrees[last]
        if (left < 0).any():
            continue
        # What the rows from k up to the last can still contribute.
        rest = np.zeros((last + 1, len(target)), dtype=int)
        rest[:-1] = np.cumsum(degrees[:last][::-1], axis=0)[::-1]
        stack: list[tuple[int, np.ndarray, list[int]]] = [(0, left, [])]
        while stack:
            next(steps)
            k, missing, chosen = stack.pop()
            if not missing.any():
                if size is None or len(chosen) + 1 == size:
                    yield [*chosen, last]
                continue
            if (missing > rest[k]).any() or len(chosen) + 1 == size:
                continue
            stack.append((k + 1, missing, chosen))
            left = missing - degrees[k]
            if (left >= 0).all():
                stack.append((k + 1, left, [*chosen, k]))


def _pairs_through(
    center: np.ndarray, vertices: _Vertices, cell: np.ndarray
) -> Iterator[_Pair]:
    """Yield the vertex pairs that a point bisects, closest pairs first.

    There are none if a vertex lies at the point itself, because an edge does
    not pass through a third vertex.
    """
    index, image, distance = _surroundings(center, vertices, cell)
    points = vertices.positions[index] + image
    # Mirroring a point doubles the rounding error of the center.
    other, other_image, found = vertices.locate(
        2 * center - points, tolerance=2 * _TOLERANCE
    )
    same = (index == other) & (image == other_image).all(axis=1)
    if (found & same).any():
        return
    for k in np.flatnonzero(found):
        yield (
            2 * float(distance[k]),
            np.array([index[k], other[k]]),
            np.stack([image[k], other_image[k]]),
        )


def _pairs_from(
    vertex: int, vertices: _Vertices, cell: np.ndarray
) -> Iterator[_Pair]:
    """Yield the pairs of a vertex and any other, closest pairs first."""
    index, image, distance = _surroundings(
        vertices.positions[vertex], vertices, cell
    )
    # The first entry is the vertex itself.
    for k in range(1, len(index)):
        yield (
            float(distance[k]),
            np.array([vertex, index[k]]),
            np.stack([np.zeros(3, dtype=int), image[k]]),
        )


def _surroundings(
    center: np.ndarray, vertices: _Vertices, cell: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the vertices around a point, their cells and distances."""
    reach = np.arange(-_REACH, _REACH + 1)
    shifts = np.stack(np.meshgrid(reach, reach, reach), axis=-1).reshape(-1, 3)
    images = np.rint(center - vertices.positions)[:, np.newaxis] + shifts
    vectors = vertices.positions[:, np.newaxis] + images - center
    distances = np.linalg.norm(vectors @ cell, axis=-1).ravel()
    # Sorting only what can be kept is much faster than sorting everything.
    kept = min(_MAX_NEIGHBORS, len(distances)) - 1
    near = np.flatnonzero(distances <= np.partition(distances, kept)[kept])
    order = near[np.argsort(distances[near], kind="stable")][:_MAX_NEIGHBORS]
    return (
        order // len(shifts),
        images.reshape(-1, 3)[order].astype(int),
        distances[order],
    )


def _mismatch(net: NetDescription, expanded: ExpandedNet) -> str | None:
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
        _repeating_axes(expanded).sum() > net.periodicity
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
