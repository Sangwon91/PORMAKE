"""Aromatic rings that a linker joins, for the tests of its twist."""

from dataclasses import replace

import numpy as np

import pormake
from pormake.assembly.edge_ends import EdgeEnds
from pormake.assembly.laying_linkers import (
    lay_linkers,
)
from pormake.assembly.twist import (
    connection_normals,
)


def make_block(tmp_path, name, atoms, bonds):
    lines = [f"{s} {x} {y} {z}" for s, x, y, z in atoms]
    lines += [f"{i} {j} S" for i, j in bonds]
    path = tmp_path / f"{name}.xyz"
    path.write_text("\n".join([str(len(atoms)), name, *lines]) + "\n")
    return pormake.BuildingBlock(path)


def ring(tmp_path, name, others="CH CH CH CH", nitrogen=()):
    """Return a phenylene with other groups next to its connection points.

    ``others`` lists what is attached to the carbon atoms beside the first
    and the second connection point, and ``nitrogen`` which of them are
    nitrogen atoms without anything attached.
    """
    lengths = {"H": 1.08, "Cl": 1.74, "Br": 1.90}
    angles = np.radians([0, 60, -60, 180, 120, -120])
    out = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(6)])
    atoms = [("C", *(1.39 * v)) for v in out]
    bonds = [(0, 1), (0, 2), (1, 4), (2, 5), (3, 4), (3, 5)]
    for k in (0, 3):
        bonds.append((k, len(atoms)))
        atoms.append(("X", *(2.14 * out[k])))
    for k, group in zip((1, 2, 4, 5), others.split(), strict=True):
        symbol = group.removeprefix("C")
        if k in nitrogen:
            atoms[k] = ("N", *atoms[k][1:])
            continue
        bonds.append((k, len(atoms)))
        atoms.append((symbol, *((1.39 + lengths[symbol]) * out[k])))
    return make_block(tmp_path, name, atoms, bonds)


class TwoRings:
    """Two phenylene nodes with a third one as the linker between them."""

    def __init__(self, tmp_path, twist=0.0):
        phenylene = ring(tmp_path, "phenylene")
        self.cell = 40 * np.eye(3)
        x = phenylene.connection_points[0, 0]
        first, second = phenylene.copy(), phenylene.copy()
        # The linker reaches from -x to x.
        first.atoms.positions += [10 - 2 * x, 10, 10]
        c, s = np.cos(twist), np.sin(twist)
        second.atoms.positions = second.atoms.positions @ np.array(
            [[1, 0, 0], [0, c, s], [0, -s, c]]
        ) + [10 + 2 * x, 10, 10]
        self.bbs = [first, second, phenylene]
        # The first connection point of a ring lies towards +x.
        self.edge = EdgeEnds(2, (0, 1), (0, 0), (0, 0, 0))
        self.permutations = [[0], [1], [1, 0]]

    def reversed(self):
        """Return the same edge, but listed from its other end."""
        other = replace(self.edge, nodes=self.edge.nodes[::-1])
        return other, [*self.permutations[:2], self.permutations[2][::-1]]

    def lay(self, edge, permutations):
        (linker,) = lay_linkers(
            [edge], self.cell, self.bbs, permutations
        ).values()
        return linker

    def angle(self, linker, node):
        """Return the signed angle from the plane of a node to the linker."""
        planes = []
        for bb in (self.bbs[node], linker):
            normal = connection_normals(bb)[0]
            planes.append((normal[1] + 1j * normal[2]) ** 2)
        return np.degrees(np.angle(planes[1] / planes[0])) / 2
