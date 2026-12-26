"""Work out which vertices of a net are joined by which edges.

A :class:`~pormake.nets.net.NetDescription` lists one vertex and one edge per
symmetry orbit. :func:`expand` applies the space group and returns the whole
unit cell as an :class:`~pormake.nets.expanded_net.ExpandedNet`.

An edge is identified by the two vertices it joins and the lattice vector
between their unit cells, never by its position: several edges may cross at
one midpoint, and a vertex may have many edges to its own images. Because the
group permutes vertices, those integers follow exactly from the integers of
one representative edge; coordinates are only compared to find out which
vertex an end point in the source stands for.

Not every source lists the ends of all edges.
:mod:`~pormake.nets.missing_edges` finds the others.
"""

import dataclasses

from .expanded_net import ExpandedNet, find_mismatch
from .missing_edges import infer_edges, join_nearest
from .net import NetDescription
from .unit_cell import (
    assemble,
    checked_cell,
    expand_nodes,
    given_orbit,
    net_error,
    symmetry_of,
    with_standard_axes,
)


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
        raise net_error(net, "it has no nodes")
    symmetry = symmetry_of(net)
    if net.cell is not None:
        cell = checked_cell(net, net.cell, symmetry)
        net = dataclasses.replace(net, cell=cell)
    vertices = expand_nodes(net, symmetry)
    known = [edge.endpoints for edge in net.edges if edge.endpoints is not None]
    if net.edges and len(known) == len(net.edges):
        orbits = [
            given_orbit(net, endpoints, symmetry, vertices)
            for endpoints in known
        ]
        expanded = assemble(net, symmetry, vertices, orbits)
        if reason := find_mismatch(net, expanded):
            raise net_error(net, reason)
    elif net.cell is None:
        raise net_error(net, "edges cannot be inferred without a cell")
    elif net.nearest_neighbors and not net.edges:
        expanded = join_nearest(net, symmetry, vertices)
    else:
        expanded = infer_edges(net, symmetry, vertices)
    return with_standard_axes(net, expanded)
