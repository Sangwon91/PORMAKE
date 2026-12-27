"""Find the layer that a two-dimensional framework consists of, and ways to move it."""

import dataclasses
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Voronoi, cKDTree

from ..assembly.contacts import CLASH_FRACTION
from ..assembly.framework import Framework, bond_images_of
from ..assembly.owners import (
    Owners,
    blocks_of,
    find_owners,
    find_translations,
    images_around,
)
from ..database.net_identity import graph_from_topology
from ..nets.periodic_graph import Component, components
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from .copying import NetPart, Unit
from .pieces import DIRECTIONS, SAME_LAYER, find_pieces
from .surroundings import SAME_CONTACT, Surroundings, centered, simplest

# Directions of a slip that are compared, first in steps of this (degrees) and
# then, around the best one, in steps of 1.
DIRECTION_STEP = 5


@dataclass(frozen=True)
class Layer:
    """One layer, or several that are stacked together.

    Attributes
    ----------
    unit : Unit
        What belongs to it.
    around : Surroundings
        Its atoms, repeated in the plane.
    plane : numpy.ndarray of shape (2, 3)
        The two repeating vectors.
    normal : numpy.ndarray of shape (3,)
        Unit vector at right angles to them, towards the next layer.
    spacing : float
        Distance to the next layer in the given framework.
    nodes : numpy.ndarray of shape (n, 3)
        Positions of the nodes with the most connections.
    """

    unit: Unit
    around: Surroundings
    plane: NDArray[np.float64]
    normal: NDArray[np.float64]
    spacing: float
    nodes: NDArray[np.float64]

    @cached_property
    def heights(self) -> NDArray[np.float64]:
        """Heights of the atoms."""
        return self.around.positions @ self.normal

    @property
    def bottom(self) -> float:
        """Height of the lowest atom."""
        return float(self.heights.min())

    @property
    def top(self) -> float:
        """Height of the highest atom."""
        return float(self.heights.max())

    def slipped(self, slip: float, direction: float) -> NDArray[np.float64]:
        """Return a slip in fractions of the repeating vectors."""
        first = self.plane[0] / np.linalg.norm(self.plane[0])
        second = np.cross(np.cross(*self.plane), first)
        second /= np.linalg.norm(second)
        angle = math.radians(direction)
        vector = math.cos(angle) * first + math.sin(angle) * second
        fractions: NDArray[np.float64] = (
            slip * vector @ np.linalg.pinv(self.plane)
        )
        return fractions

    def contact(self, steps: NDArray[np.float64], spacing: float) -> float:
        """Return the contact of neighboring layers, summed over the steps."""
        return sum(
            self.around.contact(step @ self.plane + spacing * self.normal)
            for step in steps
        )

    def room(self, steps: NDArray[np.float64], spacing: float) -> float:
        """Return the room between all layers of a stack."""
        best = np.inf
        largest = 2 * self.around.radii.max()
        m = 1
        # Layers farther away than this cannot be closer.
        while m * spacing - (self.top - self.bottom) <= best * largest:
            shifts = [
                sum(steps[(k + i) % len(steps)] for i in range(m)) @ self.plane
                + m * spacing * self.normal
                for k in range(len(steps))
            ]
            best = min(best, float(self.around.room(np.array(shifts)).min()))
            m += 1
        return best


class _Standing(NamedTuple):
    """How high a piece stands in the period of the layers.

    Those of a list are sorted by their mean height.
    """

    mean: float
    low: float
    high: float
    piece: Component


def find_layer(framework: Framework) -> Layer:
    """Find the layer that repeats in a two-dimensional framework.

    Raises
    ------
    ValueError
        If there is none.
    """
    owners = find_owners(framework)
    pieces = find_pieces(framework, owners)
    periodicity = max((piece.periodicity for piece in pieces), default=0)
    if periodicity != 2 or any(piece.periodicity == 1 for piece in pieces):
        advice = {
            3: "Use interpenetrate() to make interpenetrating copies of it.",
            2: "It contains rods in addition to its layers.",
        }.get(periodicity, "")
        raise ValueError(
            "only frameworks that repeat in two directions have layers to stack, "
            f"but this one repeats {DIRECTIONS[periodicity]}. {advice}".strip()
        )
    normals = {
        _primitive(np.cross(*piece.lattice))
        for piece in pieces
        if piece.periodicity == 2
    }
    if len(normals) > 1:
        raise ValueError(
            "the layers of this framework lie in different planes and pass "
            "through each other, so they cannot be stacked"
        )

    given = cell_of(framework.atoms)
    basis = _layer_basis(normals.pop(), given)
    cell = basis @ given
    plane = cell[:2]
    normal = np.cross(*plane)
    normal /= np.linalg.norm(normal) * np.sign(normal @ cell[2])
    period = cell[2] @ normal

    # Put every piece together, and all of them into one period.
    cells = np.empty((len(framework.atoms), 3), dtype=int)
    for piece in pieces:
        cells[piece.vertices] = piece.cells
    if owners is not None:
        # The bonds lead to an atom on several ways, and to several images.
        cells = owners.joined(framework, cells)
    fractional = framework.atoms.get_scaled_positions(wrap=False)
    standing = []
    for piece in pieces:
        own = piece.vertices
        heights = (fractional[own] + cells[own]) @ given
        heights = heights @ normal
        down = math.floor(heights.mean() / period + 1e-6)
        cells[own] -= down * basis[2]
        heights -= down * period
        standing.append(
            _Standing(heights.mean(), heights.min(), heights.max(), piece)
        )
    standing.sort(key=lambda entry: entry[:3])
    standing = _cut_between(standing, period, cells, basis[2])

    positions = (fractional + cells) @ given
    layers = [entry.piece for entry in standing]
    net: Topology | None = framework.info.get("topology")
    if net is None or owners is not None:
        spacing = _spacing_of_equal(
            framework, layers, cells, positions, basis, plane, normal, period
        )
        if spacing is not None:
            layers, period = layers[:1], spacing
    atoms = np.sort(np.concatenate([piece.vertices for piece in layers]))

    unit = _with_slots(framework, atoms, cells, basis, owners, len(pieces))
    return Layer(
        unit=unit,
        around=Surroundings(
            framework.atoms.numbers[atoms], positions[atoms], plane
        ),
        plane=plane,
        normal=normal,
        spacing=float(period),
        nodes=_node_positions(framework, unit, positions),
    )


def _primitive(vector: NDArray[np.int64]) -> tuple[int, ...]:
    """Return the shortest integer vector along a line, one of the two."""
    vector = vector // np.gcd.reduce(vector)
    first = vector[np.flatnonzero(vector)[0]]
    return tuple((vector * np.sign(first)).tolist())


def _layer_basis(
    normal: tuple[int, ...], cell: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Choose cell vectors, two of which lie in the layers.

    Parameters
    ----------
    normal : tuple of int
        Miller indices of the plane of the layers.
    cell : numpy.ndarray of shape (3, 3)
        The given cell, which is kept if it is suitable.

    Returns
    -------
    numpy.ndarray of int, shape (3, 3)
        The new vectors in terms of the old ones.
    """
    if normal == (0, 0, 1):
        return np.eye(3, dtype=int)
    reach = max(2, *map(abs, normal))
    vectors = np.array(
        list(itertools.product(range(-reach, reach + 1), repeat=3))
    )
    lengths = np.linalg.norm(vectors @ cell, axis=1).round(3)
    # Of equally short ones, those with positive components come first.
    order = np.lexsort([*-vectors.T[::-1], lengths])
    vectors = vectors[order]
    levels = vectors @ normal
    flat = vectors[(levels == 0) & vectors.any(axis=1)]
    first = flat[0]
    second = next(v for v in flat if _primitive_pair(first, v, normal))
    # An angle above 90 degrees is the custom, and puts the middle of hexagonal
    # pores at (1/3, 2/3).
    if (first @ cell) @ (second @ cell) > 1e-3:
        second = -second
    third = vectors[levels == 1][0]
    if np.linalg.det([first, second, third]) < 0:
        third = -third
    return np.array([first, second, third])


def _primitive_pair(
    first: NDArray[np.int64], second: NDArray[np.int64], normal: tuple[int, ...]
) -> bool:
    """Return whether two vectors generate all lattice points of a plane."""
    product = np.cross(first, second)
    return bool((np.abs(product) == np.abs(normal)).all() and product.any())


def _cut_between(
    entries: list[_Standing],
    period: float,
    cells: NDArray[np.int64],
    up: NDArray[np.int64],
) -> list[_Standing]:
    """Begin the period above the widest gap between two pieces.

    ``cells`` is changed when pieces move up by a period.
    """
    n = len(entries)
    if n == 1:
        return entries
    gaps = [
        entries[(k + 1) % n].low + period * (k + 1 == n) - entries[k].high
        for k in range(n)
    ]
    # Cut at the end of the period unless another gap is clearly wider.
    widest = max(range(n), key=lambda k: (gaps[k] > max(gaps) - 0.01, k))
    moved = entries[: widest + 1] if widest < n - 1 else []
    for entry in moved:
        cells[entry.piece.vertices] += up
    return entries[len(moved) :] + [
        _Standing(mean + period, low + period, high + period, piece)
        for mean, low, high, piece in moved
    ]


def _spacing_of_equal(
    framework: Framework,
    layers: list[Component],
    cells: NDArray[np.int64],
    positions: NDArray[np.float64],
    basis: NDArray[np.int64],
    plane: NDArray[np.float64],
    normal: NDArray[np.float64],
    period: float,
) -> float | None:
    """Return the spacing of layers that differ by translations only.

    Returns
    -------
    float or None
        ``None`` if there is only one layer, if they differ or are not equally far
        apart, or if they reach into each other. Those may be interlocked.
    """
    n = len(layers)
    if n == 1 or any(p.periodicity != 2 or p.copies > 1 for p in layers):
        return None
    spacing = period / n
    first = layers[0].vertices
    heights = positions[first] @ normal
    if np.ptp(heights) > spacing:
        return None
    numbers = framework.atoms.numbers
    known = _bond_rows(framework, layers[0], cells, basis)
    for k, layer in enumerate(layers[1:], start=1):
        own = layer.vertices
        if len(own) != len(first):
            return None
        for shift, partners, images in find_translations(
            numbers[first],
            positions[first],
            numbers[own],
            positions[own],
            plane,
            SAME_LAYER,
        ):
            if abs(shift @ normal - k * spacing) > SAME_LAYER:
                continue
            if _moved_rows(known, partners, images) == {
                *map(tuple, _bond_rows(framework, layer, cells, basis).tolist())
            }:
                break
        else:
            return None
    return spacing


def _bond_rows(
    framework: Framework,
    layer: Component,
    cells: NDArray[np.int64],
    basis: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Return the bonds of a layer: two atoms, numbered in it, and an image."""
    bonds = np.reshape(framework.bonds, (-1, 2)).astype(int)
    inside = np.isin(bonds[:, 0], layer.vertices)
    images = bond_images_of(framework)[inside]
    bonds = bonds[inside]
    i, j = bonds.T
    images = images + cells[i] - cells[j]
    images = np.rint(images @ np.linalg.inv(basis)).astype(int)
    ends = np.searchsorted(layer.vertices, bonds)
    return _sorted_ends(np.hstack([ends, images]))


def _sorted_ends(rows: NDArray[np.int64]) -> NDArray[np.int64]:
    """Read every bond from the end that comes first."""
    backward = np.hstack([rows[:, 1::-1], -rows[:, 2:]])
    swap = [
        tuple(b) < tuple(a)
        for a, b in zip(rows.tolist(), backward.tolist(), strict=True)
    ]
    return np.where(np.reshape(swap, (-1, 1)), backward, rows)


def _moved_rows(
    rows: NDArray[np.int64],
    partners: NDArray[np.int64],
    images: NDArray[np.int64],
) -> set[tuple[int, ...]]:
    """Return the bonds between the partners of bonded atoms.

    ``images`` are cells along the two repeating vectors, and those of the bonds
    of a layer that is in one piece have no component along the third.
    """
    i, j, across = rows[:, 0], rows[:, 1], rows[:, 2:].copy()
    across[:, :2] += images[j] - images[i]
    moved = np.column_stack([partners[i], partners[j], across])
    return {*map(tuple, _sorted_ends(moved).tolist())}


def _with_slots(
    framework: Framework,
    atoms: NDArray[np.int64],
    cells: NDArray[np.int64],
    basis: NDArray[np.int64],
    owners: Owners | None,
    n_pieces: int,
) -> Unit:
    """Find the slots of a layer, and the cells that put them together."""
    info = framework.info
    net: Topology | None = info.get("topology")
    unit = Unit(atoms, cells, basis, owners, None)
    if net is None or (owners is None and n_pieces > 1):
        return unit
    cell = net.atoms.cell.array
    inverse = np.linalg.inv(cell)

    # Put each part of the net together.
    parts, slot_cells = [], np.zeros((net.n_slots, 3), dtype=int)
    fractional = net.atoms.positions @ inverse
    for piece in components(graph_from_topology(net)):
        nodes = net.node_indices[piece.vertices]
        edges = net.edge_indices[piece.edges]
        slot_cells[nodes] = piece.cells
        for edge in edges:
            end = net.neighbor_list[edge][0]
            place = fractional[end.index] + slot_cells[end.index]
            place = place - end.distance_vector @ inverse
            slot_cells[edge] = np.rint(place - fractional[edge])
        parts.append(np.concatenate([nodes, edges]))

    # Then follow the atoms with the blocks, and the blocks with the net.
    placed = info.get("located_bbs") or [None] * net.n_slots
    centers = np.full((net.n_slots, 3), np.nan)
    for slot, entry in enumerate(placed):
        if blocks := blocks_of(entry):
            centers[slot] = np.mean(
                [block.connection_points.mean(axis=0) for block in blocks],
                axis=0,
            )
    centers = centers @ inverse
    block_cells = np.zeros((net.n_slots, 3), dtype=int)
    kept = []
    for part in parts:
        if owners is None:
            kept.append(part)
            offsets = fractional[part] + slot_cells[part] - centers[part]
            known = ~np.isnan(offsets[:, 0])
            block_cells[part[known]] = np.rint(offsets[known])
            continue
        own = atoms[np.isin(owners.slots[atoms], part)]
        if not len(own):
            continue
        kept.append(part)
        moves = framework.atoms.get_scaled_positions(wrap=False)[own]
        moves = moves + cells[own] - owners.places[own]
        # All atoms of the part moved by about the same, apart from whole cells.
        offset = np.rint(moves[0]) + np.rint(moves - moves[0])
        block_cells[owners.slots[own]] = offset
        node = owners.slots[own][
            np.argmax(np.isin(owners.slots[own], net.node_indices))
        ]
        slot_cells[part] += np.rint(
            centers[node]
            + block_cells[node]
            - fractional[node]
            - slot_cells[node]
        ).astype(int)
    slots = np.sort(np.concatenate(kept))
    return dataclasses.replace(
        unit, part=NetPart(net, slots, slot_cells, block_cells)
    )


def _node_positions(
    framework: Framework, unit: Unit, positions: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return where the nodes with the most connections are in a layer."""
    part, owners = unit.part, unit.owners
    if owners is None or part is None:
        return np.empty((0, 3))
    net = part.net
    degrees = {
        int(slot): len(net.neighbor_list[slot])
        for slot in part.slots
        if slot in net.node_indices
    }
    most = max(degrees.values())
    inverse = np.linalg.inv(net.atoms.cell.array)
    cell = framework.atoms.cell.array
    outward = np.linalg.inv(cell)
    nodes = []
    for slot, degree in degrees.items():
        own = unit.atoms[owners.slots[unit.atoms] == slot]
        if degree < most or not len(own):
            continue
        (block,) = blocks_of(framework.info["located_bbs"][slot])
        center = block.connection_points.mean(axis=0) @ inverse
        # Atoms may have been moved since the block was placed, and each by whole
        # cells besides.
        moves = positions[own] @ outward - owners.places[own]
        moves -= np.rint(moves - moves[0])
        nodes.append((center + moves.mean(axis=0)) @ cell)
    return np.array(nodes).reshape(-1, 3)


def best_direction(
    layer: Layer, slip: float, signs: list[int], spacing: float
) -> int:
    """Return the direction of a slip with the least contact, in degrees."""

    def best(angles: Sequence[int]) -> int:
        contacts = np.array(
            [
                layer.contact(
                    np.outer(signs, layer.slipped(slip, angle)), spacing
                )
                for angle in angles
            ]
        )
        limit = contacts.min() * (1 + SAME_CONTACT)
        return angles[int(np.argmax(contacts <= limit))]

    coarse = best(range(0, 360, DIRECTION_STEP))
    # The coarse angle comes first, so that it is kept unless another is better.
    near = sorted(range(1 - DIRECTION_STEP, DIRECTION_STEP), key=abs)
    return best([coarse + step for step in near]) % 360


def pore_offset(
    layer: Layer, signs: list[int], spacing: float
) -> NDArray[np.float64]:
    """Return the offset that puts a node above the middle of a pore."""
    if not len(layer.nodes):
        raise ValueError(
            "it is not known where the nodes of this framework are, because "
            "its atoms were not placed by a builder or were changed too much "
            "since. Pass the offsets of the layers instead of a name, for "
            "example [(1/3, 2/3), (-1/3, -2/3)] for hexagonal layers"
        )
    inverse = np.linalg.pinv(layer.plane)
    offsets = [
        centered((pore - node) @ inverse)
        for pore in _pore_centers(layer)
        for node in layer.nodes
    ]
    contacts = np.array(
        [layer.contact(np.outer(signs, offset), spacing) for offset in offsets]
    )
    limit = contacts.min() * (1 + SAME_CONTACT)
    best = np.array(offsets)[contacts <= limit]
    offset: NDArray[np.float64] = best[simplest(best)]
    # Fractions from 0 to 1 are what papers use. Noise must not turn 0 into 1.
    return offset - np.floor(offset + 1e-3)


def _pore_centers(layer: Layer) -> NDArray[np.float64]:
    """Return the points of the plane that are farthest from all atoms."""
    first: NDArray[np.float64] = layer.plane[0] / np.linalg.norm(layer.plane[0])
    axes = np.array([first, np.cross(layer.normal, first)])
    plane = layer.plane @ axes.T
    points = layer.around.home @ axes.T
    # Atoms right above each other are one point.
    points = np.unique(points.round(4), axis=0)
    diagonal = np.diagonal(np.linalg.qr(plane.T)[1])
    indices, cells = images_around(points, plane, np.linalg.norm(diagonal))
    crowd = points[indices] + cells @ plane
    vertices = Voronoi(crowd).vertices
    fractional = vertices @ np.linalg.inv(plane)
    inside = np.all((fractional > -0.01) & (fractional < 1.01), axis=1)
    vertices = vertices[inside]
    distances, _ = cKDTree(crowd).query(vertices)
    centers: NDArray[np.float64] = (
        vertices[distances > distances.max() - 0.02] @ axes
    )
    return centers


def explain_overlap(
    layer: Layer, steps: NDArray[np.float64], spacing: float, room: float
) -> str:
    """Say that layers overlap and what would give them room."""
    text = (
        "The layers overlap: atoms in different layers come as close as "
        f"{100 * room:.0f}% of their van der Waals distance, and less than "
        f"{100 * CLASH_FRACTION:.0f}% is too close."
    )
    enough = layer.top - layer.bottom + 2 * layer.around.radii.max()
    for wider in np.arange(math.floor(10 * spacing) + 1, 10 * enough + 2) / 10:
        if layer.room(steps, wider) >= CLASH_FRACTION:
            return f"{text} They have room with spacing={wider:.1f}."
    return text
