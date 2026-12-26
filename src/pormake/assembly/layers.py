"""Arrange nets that repeat in fewer than three directions.

The cell of a layer or a rod has vectors along which nothing repeats. Their
length says nothing about the net, and the net may lie on both sides of a
cell face. So the net is first put in one piece, and once its atoms are known,
the cell is made just large enough for them.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from .edge_ends import Blocks

# Heights closer than this (angstrom) are equal, so that rounding errors do not
# pull interlaced flat layers apart.
SAME_HEIGHT = 1e-3


class _Step(NamedTuple):
    """One step of a walk through a connected part of a net.

    Attributes
    ----------
    slot, before : int
        The slot, and the one from which the walk gets there.
    vector : numpy.ndarray of shape (3,)
        The way between them, zero for the first slot, which is its own start.
    """

    slot: int
    before: int
    vector: NDArray[np.float64]


def gather(topology: Topology) -> Topology:
    """Put a net in one piece along the axes that do not repeat.

    Parameters
    ----------
    topology : Topology
        Any net. It is not modified.

    Returns
    -------
    Topology
        A copy whose edges do not leave the cell along these axes, or the net
        itself if it repeats along all.
    """
    axes = finite_axes(topology)
    if not axes:
        return topology
    cell = cell_of(topology.atoms)
    inverse = np.linalg.inv(cell)

    def whole_cells(vector: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the closest lattice vector along the axes in question."""
        # Halfway between two it is always the upper one.
        steps = np.floor(vector @ inverse + 0.5 + 1e-6)[axes]
        whole: NDArray[np.float64] = steps @ cell[axes]
        return whole

    gathered = topology.copy()
    positions = gathered.atoms.positions
    parts = _connected_parts(topology)
    for part in parts:
        for slot, start, vector in part[1:]:
            positions[slot] += whole_cells(
                positions[start] + vector - positions[slot]
            )

    # Separate parts may be interlocked, so they belong close together.
    slots = [[slot for slot, *_ in part] for part in parts]
    centers = [positions[part].mean(axis=0) for part in slots]
    for members, center in zip(slots, centers, strict=True):
        positions[members] += whole_cells(centers[0] - center)
    return gathered


def pack(
    net: Topology, bbs: Blocks, gap: float, regular_cell: NDArray[np.float64]
) -> None:
    """Fit the cell to the atoms along the axes that do not repeat.

    Afterwards the atoms start half a gap above the face of the cell. Several
    layers or rods in one cell are moved to the same distance from each other,
    unless they interlock.

    Parameters
    ----------
    net : Topology
        Scaled net in one piece, see :func:`gather`. Its cell and positions
        are changed.
    bbs : list of BuildingBlock or None
        Placed building blocks by slot. They are moved.
    gap : float
        Distance between the outermost atoms of neighbors in angstrom.
    regular_cell : numpy.ndarray of shape (3, 3)
        Cell of the net before scaling. It tells in which directions
        neighbors lie, which no edge of the scaled net does.
    """
    axes = finite_axes(net)
    if not axes:
        return
    cell = cell_of(net.atoms)
    repeating = np.delete(cell, axes, axis=0)
    # Layers and rods stand at right angles to the vectors that do not repeat.
    across = regular_cell[axes]
    across = across - across @ np.linalg.pinv(repeating) @ repeating
    normals = np.linalg.pinv(across).T
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    parts = [[slot for slot, *_ in part] for part in _connected_parts(net)]
    atoms = [
        np.concatenate(
            [_extent(bb) for slot in part if (bb := bbs[slot]) is not None]
        )
        for part in parts
    ]
    shifts = np.zeros((len(parts), 3))
    for axis, vector, normal in zip(axes, across, normals, strict=True):
        # Following this vector changes no height along the other normals.
        step = vector / (vector @ normal)
        heights = [positions @ normal for positions in atoms]
        spans = [(h.min(), h.max()) for h in heights]

        top = min(spans)[0]
        shift = gap / 2 - top
        for n in sorted(range(len(parts)), key=spans.__getitem__):
            bottom, end = spans[n]
            if bottom > top + SAME_HEIGHT:
                shift += gap - (bottom - top)
            top = max(top, end)
            shifts[n] += shift * step
        cell[axis] = (top + shift + gap / 2) * step

    net.atoms.set_cell(cell)
    for part, shift in zip(parts, shifts, strict=True):
        net.atoms.positions[part] += shift
        for slot in part:
            if (bb := bbs[slot]) is not None:
                bb.set_centroid(bb.centroid + shift)


def _extent(bb: BuildingBlock) -> NDArray[np.float64]:
    """Return the positions of the atoms that need room.

    Connection points are not atoms, and they do not stay. Only a vacancy keeps
    their place.
    """
    is_real = bb.atoms.numbers > 0
    extent: NDArray[np.float64] = bb.atoms.positions[
        is_real if is_real.any() else ~is_real
    ]
    return extent


def finite_axes(topology: Topology) -> list[int]:
    """Return the numbers of the cell vectors along which nothing repeats."""
    return {3: [], 2: [2], 1: [0, 1]}[topology.periodicity]


def _connected_parts(topology: Topology) -> list[list[_Step]]:
    """List the slots of every connected part of a net.

    Returns
    -------
    list of list of _Step
        A walk through every part that comes to each slot once.
    """
    parts = []
    seen: set[int] = set()
    for first in range(topology.n_slots):
        if first in seen:
            continue
        seen.add(first)
        part = [_Step(first, first, np.zeros(3))]
        # The list grows while it is walked through.
        for slot, *_ in part:
            for neighbor in topology.neighbor_list[slot]:
                if neighbor.index not in seen:
                    seen.add(neighbor.index)
                    part.append(
                        _Step(neighbor.index, slot, neighbor.distance_vector)
                    )
        parts.append(part)
    return parts
