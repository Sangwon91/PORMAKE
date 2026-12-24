"""The net behind a framework: which units are joined through which linkers.

The vertices are the nodes of a framework, and every way from one node to another
through linkers only is an edge. Images count unit cells of the framework itself,
which can be larger than that of the crystal: two interpenetrating copies that are
related by a translation of the crystal are each one framework in a cell of twice
the size.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .graph import HOME, add, subtract

try:
    from ..cgd import format_cgd
    from ..net_identity import PeriodicGraph, identify, topology_from_graph
except ImportError:  # until that module is merged
    from ._net_identity_stand_in import (
        PeriodicGraph,
        format_cgd,
        identify,
        topology_from_graph,
    )

__all__ = [
    "NetEdge",
    "Network",
    "PeriodicGraph",
    "Step",
    "complete_basis",
    "find_network",
    "format_cgd",
    "identify",
    "topology_from_graph",
]


@dataclass(frozen=True, eq=False)
class Step:
    """A linker on the way from one node to the next.

    Attributes
    ----------
    fragment : int
        Number of the linker in its part.
    cell : (int, int, int)
        Unit cell of the crystal in which it lies, seen from the first node.
    """

    fragment: int
    cell: tuple


@dataclass(frozen=True, eq=False)
class NetEdge:
    """A connection between two nodes.

    Attributes
    ----------
    ends : (int, int)
        Numbers of the two vertices.
    cell : (int, int, int)
        Cell of the second vertex relative to the first, in the crystal.
    steps : tuple of Step
        The linkers in between, none if the nodes are bonded directly.
    bonds : tuple of tuple of (int, int)
        For every joint on the way its bonds, as pairs of connection points
        of the fragments before and after it.
    """

    ends: tuple
    cell: tuple
    steps: tuple
    bonds: tuple


@dataclass(frozen=True, eq=False)
class Network:
    """The net of one framework.

    Attributes
    ----------
    part : Part
        The framework.
    vertices : list of int
        Numbers of the fragments that are nodes.
    edges : list of NetEdge
        All connections, once each.
    basis : numpy.ndarray of int, shape (3, 3)
        Unit cell of the framework in that of the crystal. For chains and
        layers only the first one or two rows are translations of it.
    """

    part: object
    vertices: list
    edges: list
    basis: np.ndarray

    @property
    def rank(self):
        """int: Number of directions in which the framework repeats."""
        return self.part.piece.rank

    @cached_property
    def images(self):
        """numpy.ndarray of int: Cells of the edges in units of ``basis``."""
        cells = np.array([edge.cell for edge in self.edges]).reshape(-1, 3)
        images = cells @ np.linalg.inv(self.basis)
        return np.rint(images).astype(int)

    @property
    def graph(self):
        """PeriodicGraph: Vertices and edges without coordinates."""
        ends = np.array([edge.ends for edge in self.edges]).reshape(-1, 2)
        return PeriodicGraph(len(self.vertices), ends, self.images)


def find_network(part, is_node):
    """Return the net of a framework.

    Parameters
    ----------
    part : Part
        A framework in fragments.
    is_node : sequence of bool
        For every fragment whether it is a vertex. All others have to join
        exactly two fragments.

    Returns
    -------
    Network
        Vertices and edges.
    """
    vertices = [f for f in range(len(part.fragments)) if is_node[f]]
    number = {f: v for v, f in enumerate(vertices)}
    around = [[] for _ in part.fragments]
    for k, joint in enumerate(part.joints):
        a, b = joint.fragments
        around[a].append((k, b, joint.image, joint.bonds))
        around[b].append(
            (
                k,
                a,
                subtract(HOME, joint.image),
                tuple(pair[::-1] for pair in joint.bonds),
            )
        )

    edges, done = [], set()
    for start in vertices:
        for first in around[start]:
            if first[0] in done:
                continue
            here, cell, steps, bonds = start, HOME, [], []
            leaving = first
            while True:
                k, there, image, pairs = leaving
                done.add(k)
                bonds.append(pairs)
                cell = add(cell, image)
                here = there
                if is_node[here]:
                    break
                steps.append(Step(here, cell))
                (leaving,) = [
                    other
                    for other in around[here]
                    # The way back is the same joint seen from its other end.
                    if other[0] != k or other[2] != subtract(HOME, image)
                ]
            edges.append(
                NetEdge(
                    (number[start], number[here]),
                    cell,
                    tuple(steps),
                    tuple(bonds),
                )
            )
    return Network(part, vertices, edges, complete_basis(part.piece.lattice))


def complete_basis(lattice):
    """Add vectors to one or two independent ones until there are three.

    Parameters
    ----------
    lattice : sequence of (int, int, int)
        Up to three independent vectors.

    Returns
    -------
    numpy.ndarray of int, shape (3, 3)
        The given vectors, followed by unit vectors, in a right-handed order
        if the unit cell is right-handed.
    """
    basis = [list(v) for v in lattice]
    for unit in np.eye(3, dtype=int).tolist():
        if len(basis) < 3 and np.linalg.matrix_rank([*basis, unit]) > len(
            basis
        ):
            basis.append(unit)
    basis = np.array(basis, dtype=int)
    if np.linalg.det(basis) < 0:
        basis[2] *= -1
    return basis
