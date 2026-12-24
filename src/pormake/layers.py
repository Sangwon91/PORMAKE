"""Arrange nets that repeat in fewer than three directions.

The cell of a layer or a rod has vectors along which nothing repeats. Their
length says nothing about the net, and the net may lie on both sides of a
cell face. So the net is first put in one piece, and once its atoms are known,
the cell is made just large enough for them.
"""

import numpy as np


def gather(topology):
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
    axes = _finite_axes(topology)
    if not axes:
        return topology
    cell = topology.atoms.cell[:]
    inverse = np.linalg.inv(cell)

    def whole_cells(vector):
        """Return the closest lattice vector along the axes in question."""
        return np.rint(vector @ inverse)[axes] @ cell[axes]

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
    for part, center in zip(slots, centers, strict=True):
        positions[part] += whole_cells(centers[0] - center)
    return gathered


def pack(net, bbs, gap):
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
    """
    axes = _finite_axes(net)
    if not axes:
        return
    cell = net.atoms.cell[:]
    repeating = np.delete(cell, axes, axis=0)
    # Layers and rods stand at right angles to the vectors that do not repeat.
    across = cell[axes] - cell[axes] @ np.linalg.pinv(repeating) @ repeating
    normals = np.linalg.pinv(across).T
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    parts = [[slot for slot, *_ in part] for part in _connected_parts(net)]
    shifts = np.zeros((len(parts), 3))
    for axis, vector, normal in zip(axes, across, normals, strict=True):
        # Following this vector changes no height along the other normals.
        step = vector / (vector @ normal)
        spans = []
        for part in parts:
            heights = np.concatenate(
                [
                    bbs[slot].atoms.positions @ normal
                    for slot in part
                    if bbs[slot] is not None
                ]
            )
            spans.append((heights.min(), heights.max()))

        top = min(spans)[0]
        shift = gap / 2 - top
        for n in sorted(range(len(parts)), key=spans.__getitem__):
            bottom, end = spans[n]
            if bottom > top:
                shift += gap - (bottom - top)
            top = max(top, end)
            shifts[n] += shift * step
        cell[axis] = (top + shift + gap / 2) * step

    net.atoms.set_cell(cell)
    for part, shift in zip(parts, shifts, strict=True):
        net.atoms.positions[part] += shift
        for slot in part:
            if bbs[slot] is not None:
                bbs[slot].set_centroid(bbs[slot].centroid + shift)


def _finite_axes(topology):
    """Return the indices of the cell vectors along which nothing repeats."""
    return {3: [], 2: [2], 1: [0, 1]}[topology.periodicity]


def _connected_parts(topology):
    """List the slots of every connected part of a net.

    Returns
    -------
    list of list of tuple
        Slot, the slot before it on a walk through the part, and the vector
        between them. The first slot of a part has none before it.
    """
    parts = []
    seen = set()
    for first in range(topology.n_slots):
        if first in seen:
            continue
        seen.add(first)
        part = [(first, None, None)]
        # The list grows while it is walked through.
        for slot, *_ in part:
            for neighbor in topology.neighbor_list[slot]:
                if neighbor.index not in seen:
                    seen.add(neighbor.index)
                    part.append(
                        (neighbor.index, slot, neighbor.distance_vector)
                    )
        parts.append(part)
    return parts
