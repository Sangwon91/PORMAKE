"""Fill the unit cell of a net with the images of its nodes and edges.

A description lists one vertex and one edge per symmetry orbit. This module
applies the space group to them, corrects the cell where the group determines
it, and puts everything together as an
:class:`~pormake.nets.expanded_net.ExpandedNet`.
"""

import dataclasses
import functools
import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..platform.log import logger
from .expanded_net import ExpandedNet, repeating_axes
from .net import (
    SPACING,
    Cell,
    NetConnectivityError,
    NetDescription,
    NetNode,
    Vector,
)
from .space_groups import symmetry_operations

# Two fractional coordinates closer than this in every component are the same
# point. Sources print four or five decimals, and the images of a special
# position printed that way scatter by a few units in the last digit.
SAME_POINT = 2e-3

# Coordinates beyond this many unit cells are typing errors. Edges that long
# would overflow the integers by which vertices and edges are numbered.
_FAR = 100


@dataclass(frozen=True, slots=True, eq=False)
class Symmetry:
    """The operations ``x -> rotations @ x + translations`` of a group."""

    rotations: NDArray[np.float64]
    translations: NDArray[np.float64]

    def __len__(self) -> int:
        return len(self.rotations)

    def images(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the image of a fractional point under every operation."""
        return self.rotations @ point + self.translations


@dataclass(frozen=True, slots=True, eq=False)
class Vertices:
    """The vertices in one unit cell."""

    positions: NDArray[np.float64]
    types: NDArray[np.int64]

    def locate(
        self,
        points: NDArray[np.float64],
        node_type: np.int64 | None = None,
        tolerance: float = SAME_POINT,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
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
class EdgeOrbit:
    """Symmetry-equivalent edges, as vertex pairs and lattice vectors."""

    ends: NDArray[np.int64]
    images: NDArray[np.int64]


def wrap(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Move fractional points into the unit cell.

    Coordinates are rounded first, so that ``1 - epsilon`` becomes 0.
    """
    return np.mod(np.round(points, 10), 1.0)


def net_error(net: NetDescription, reason: str) -> NetConnectivityError:
    """Return an error that names the net and its source."""
    where = f" ({net.source})" if net.source else ""
    return NetConnectivityError(f"net {net.name}{where}: {reason}")


@functools.cache
def _operations(space_group: str) -> Symmetry:
    """Look up a space group and keep it for the next net."""
    return Symmetry(*symmetry_operations(space_group))


def symmetry_of(net: NetDescription) -> Symmetry:
    """Return the symmetry operations of a net."""
    try:
        return _operations(net.space_group)
    except ValueError:
        raise net_error(
            net, f"unknown space group {net.space_group!r}"
        ) from None


def checked_cell(net: NetDescription, cell: Cell, symmetry: Symmetry) -> Cell:
    """Return the cell of a net after comparing it with its space group.

    Where the group fixes all angles, wrong ones are corrected; a length that
    contradicts the group cannot be.
    """
    impossible = net_error(
        net, f"{cell} is not a valid cell for {net.space_group}"
    )
    if not np.isfinite(cell).all() or min(cell) <= 0:
        raise impossible
    lattice = _lattice(cell)
    metric = lattice @ lattice.T
    squares = np.diag(metric)
    scale = np.sqrt(np.outer(squares, squares))
    if _encloses_volume(cell) and np.allclose(
        _invariant(metric, symmetry) / scale, metric / scale, 0, 0.01
    ):
        return cell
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
    corrected = _parameters(metric)
    logger.info(
        "Net %s: replaced the cell angles %s, which contradict %s, by %s",
        net.name,
        cell[3:],
        net.space_group,
        tuple(round(angle, 4) for angle in corrected[3:]),
    )
    return corrected


def _encloses_volume(cell: Cell) -> bool:
    """Tell whether three vectors can have the angles of a cell."""
    cosines = np.cos(np.radians(cell[3:]))
    return max(cell[3:]) < 180 and bool(
        1 + 2 * cosines.prod() > (cosines**2).sum()
    )


def _elementary_metric(i: int, j: int) -> NDArray[np.float64]:
    """Return the symmetric matrix with ones at ``(i, j)`` and ``(j, i)``."""
    metric = np.zeros((3, 3))
    metric[i, j] = metric[j, i] = 1.0
    return metric


def _invariant(
    metric: NDArray[np.float64], symmetry: Symmetry
) -> NDArray[np.float64]:
    """Average a metric tensor over a space group."""
    rotations = symmetry.rotations
    return np.mean(rotations.transpose(0, 2, 1) @ metric @ rotations, axis=0)


def _parameters(metric: NDArray[np.float64]) -> Cell:
    """Return the cell parameters that belong to a metric tensor."""
    a, b, c = lengths = np.sqrt(np.diag(metric))
    cosines = metric / np.outer(lengths, lengths)
    alpha, beta, gamma = np.degrees(
        np.arccos([cosines[1, 2], cosines[0, 2], cosines[0, 1]])
    )
    return (
        float(a),
        float(b),
        float(c),
        float(alpha),
        float(beta),
        float(gamma),
    )


def expand_nodes(net: NetDescription, symmetry: Symmetry) -> Vertices:
    """Generate the orbit of every vertex."""
    orbits = [_orbit(net, node, symmetry) for node in net.nodes]
    for node, orbit in zip(net.nodes, orbits, strict=True):
        if node.multiplicity not in (None, len(orbit)):
            raise net_error(
                net,
                f"{net.space_group} generates {len(orbit)} nodes from "
                f"{node.label} at {node.position}, which should give "
                f"{node.multiplicity}",
            )
    vertices = Vertices(
        np.concatenate(orbits),
        np.repeat(np.arange(len(orbits)), [len(orbit) for orbit in orbits]),
    )
    # Of a node that is listed twice, only one copy would get edges.
    starts = np.unique(vertices.types, return_index=True)[1]
    for k, start in enumerate(starts[1:], start=1):
        earlier = Vertices(vertices.positions[:start], vertices.types[:start])
        (i,), _, (found,) = earlier.locate(vertices.positions[[start]])
        if found:
            first = net.nodes[vertices.types[i]].label
            raise net_error(
                net,
                f"nodes {first} and {net.nodes[k].label} are equivalent in "
                f"{net.space_group}; list only one of them",
            )
    return vertices


def snap(point: NDArray[np.float64], symmetry: Symmetry) -> NDArray[np.float64]:
    """Move a point given in decimals to the special position it is near."""
    delta = symmetry.images(point) - point
    delta -= np.rint(delta)
    same = np.abs(delta).max(axis=-1) < SAME_POINT
    return point + delta[same].mean(axis=0)


def _orbit(
    net: NetDescription, node: NetNode, symmetry: Symmetry
) -> NDArray[np.float64]:
    """Generate the vertices equivalent to one, in generation order."""
    images = symmetry.images(snap(np.array(node.position), symmetry))
    delta = images - images[:, np.newaxis]
    delta -= np.rint(delta)
    same = np.abs(delta).max(axis=-1) < SAME_POINT
    first = same.argmax(axis=1)
    if (same != same[first]).any() or len({*same.sum(axis=1).tolist()}) > 1:
        raise net_error(
            net,
            f"node {node.label} is neither on nor clearly off a special "
            f"position of {net.space_group}",
        )
    return wrap(images[np.unique(first)])


def given_orbit(
    net: NetDescription,
    endpoints: tuple[Vector, Vector],
    symmetry: Symmetry,
    vertices: Vertices,
) -> EdgeOrbit:
    """Generate the edges equivalent to one with known end points."""
    points = np.array(endpoints)
    index, image, found = vertices.locate(np.clip(points, -_FAR, _FAR))
    found &= np.abs(points).max(axis=1) < _FAR
    if not found.all():
        point = endpoints[int(np.argmin(found))]
        raise net_error(
            net, f"no node lies at the end point {point} of an edge"
        )
    if index[0] == index[1] and (image[0] == image[1]).all():
        label = net.nodes[vertices.types[index[0]]].label
        raise net_error(net, f"an edge joins node {label} to itself")
    return edge_orbit(symmetry, vertices, index, image)


def edge_orbit(
    symmetry: Symmetry,
    vertices: Vertices,
    index: NDArray[np.int64],
    image: NDArray[np.int64],
) -> EdgeOrbit:
    """Generate the edges equivalent to one between two vertices.

    Parameters
    ----------
    symmetry : Symmetry
        Operations to apply.
    vertices : Vertices
        Vertices of the net.
    index : numpy.ndarray of shape (2,)
        The two vertices.
    image : numpy.ndarray of shape (2, 3)
        The unit cells in which they lie.
    """
    vertex_images = []
    offsets = []
    for exact, node_type in zip(
        vertices.positions[index] + image, vertices.types[index], strict=True
    ):
        j, offset, _ = vertices.locate(symmetry.images(exact), node_type)
        vertex_images.append(j)
        offsets.append(offset)
    ends = np.stack(vertex_images, axis=1)
    images = offsets[1] - offsets[0]
    first = _first_occurrences(ends, images)
    return EdgeOrbit(ends[first], images[first])


def _first_occurrences(
    ends: NDArray[np.int64], images: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Return the indices of edges that do not repeat an earlier one.

    An edge read from its other end is the same edge.
    """
    forward = np.column_stack([ends, images])
    backward = np.column_stack([ends[:, ::-1], -images])
    base = 2 * max(int(np.abs(forward).max(initial=0)), 1) + 1
    weights = base ** np.arange(5, dtype=np.int64)
    codes = np.minimum(forward @ weights, backward @ weights)
    return np.sort(np.unique(codes, return_index=True)[1])


def assemble(
    net: NetDescription,
    symmetry: Symmetry,
    vertices: Vertices,
    orbits: Sequence[EdgeOrbit],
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


def _lattice(cell: Cell) -> NDArray[np.float64]:
    """Return the lattice vectors of a cell, one per row.

    The third lies along z and the first in the xz plane. Every topology has
    this orientation since the first release, so ASE's, which puts the first
    along x, would turn all of them.
    """
    a, b, c = cell[:3]
    angles = np.radians(cell[3:])
    cos_alpha, cos_beta, cos_gamma = np.cos(angles)
    sin_alpha, sin_beta, _ = np.sin(angles)
    cos_star = (cos_alpha * cos_beta - cos_gamma) / (sin_alpha * sin_beta)
    # Rounding can lead slightly beyond 1.
    gamma_star = np.arccos(np.clip(cos_star, -1, 1))
    return np.array(
        [
            [a * sin_beta, 0.0, a * cos_beta],
            [
                -b * sin_alpha * np.cos(gamma_star),
                b * sin_alpha * np.sin(gamma_star),
                b * cos_alpha,
            ],
            [0.0, 0.0, c],
        ]
    )


def known_lattice(net: NetDescription) -> NDArray[np.float64]:
    """Return the lattice vectors of a net whose edges are searched for.

    :func:`expand` has refused it if it has no cell.
    """
    assert net.cell is not None
    return _lattice(net.cell)


def _unit_edge_cell(
    net: NetDescription, symmetry: Symmetry, vectors: NDArray[np.float64]
) -> Cell:
    """Find the cell that brings all edges closest to unit length.

    The squared length of an edge is linear in the metric tensor, so this is
    a linear least-squares problem over the metric tensors that the space
    group leaves invariant.

    Parameters
    ----------
    net : NetDescription
        Net without a cell.
    symmetry : Symmetry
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
        raise net_error(net, "the source gives no cell and none fits its edges")
    return _parameters(metric)


def with_standard_axes(
    net: NetDescription, expanded: ExpandedNet
) -> ExpandedNet:
    """Turn the axes so that layers repeat along a and b and rods along c.

    Sources leave it to the setting of the space group which axis a layer is
    normal to.
    """
    if net.periodicity == 3:
        return expanded
    repeats = repeating_axes(expanded)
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
