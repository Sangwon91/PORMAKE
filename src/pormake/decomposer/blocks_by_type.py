"""Choose what to put on a net to build a framework like that of a crystal.

A net has types of nodes and edges, and :meth:`Builder.build_by_type` takes one block for
each type. A crystal has units on the vertices and edges of its own net. This module finds
the units for the types of a known net, or for the slots of the own net, and says why if
they cannot be given that way.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

from .errors import DecompositionError


@dataclass(frozen=True, eq=False)
class BlocksByType:
    """A net and the units of a crystal for its types of slots.

    Attributes
    ----------
    topology : Topology
        The net, as the database has it.
    nodes : dict of int to Unit
        The unit for every type of node.
    edges : dict of (int, int) to Unit
        The unit for every type of edge, without those that have no linker.
    replaced : tuple of Unit
        Units that are on the same types as others of the same atoms and bonds with
        another shape. The more frequent ones are in `nodes` and `edges`.

    Examples
    --------
    >>> choice = pm.decompose("HKUST-1.cif").net.blocks_by_type
    >>> pm.Builder().build_by_type(
    ...     choice.topology, choice.node_bbs, choice.edge_bbs
    ... )
    """

    topology: object
    nodes: dict
    edges: dict
    replaced: tuple = ()

    @property
    def node_bbs(self):
        """dict of int to BuildingBlock: The block for every type of node."""
        return {t: unit.block for t, unit in self.nodes.items()}

    @property
    def edge_bbs(self):
        """dict of (int, int) to BuildingBlock: Those for the types of edges.

        ``None`` stands for nodes that are joined without a linker.
        """
        kinds = [tuple(t) for t in self.topology.unique_edge_types.tolist()]
        return dict.fromkeys(kinds) | {
            t: unit.block for t, unit in self.edges.items()
        }


def units_on_net(
    network, units, bundles, ends, *, with_rods, has_parallel_edges
):
    """Find the unit on every vertex and every edge of the net of a crystal.

    Parameters
    ----------
    network : Network
        How the parts of the crystal are joined.
    units : list of (Unit, Member)
        The unit of every fragment.
    bundles : list of list of Edge
        The edges of the network that make up each edge of the net.
    ends : list of (int, int)
        The vertices that each edge of the net joins.
    with_rods : bool
        Whether some units are rods or sheets, which may have several connection
        points for each neighbor.
    has_parallel_edges : bool
        Whether several edges join the same vertices.

    Returns
    -------
    vertices : list of Unit
    edges : list of (Unit or None)
        ``None`` where the vertices are joined without a linker.

    Raises
    ------
    DecompositionError
        If a vertex or an edge holds more than one unit, or if several edges join the
        same vertices.
    """
    vertices = [units[f][0] for f in network.vertices]
    edges = [_linker_of(bundle, units) for bundle in bundles]
    if has_parallel_edges:
        raise DecompositionError(
            "Several linkers join the same two units, and an edge of a net takes one."
        )
    degrees = Counter(v for pair in ends for v in pair)
    for v, unit in enumerate(vertices):
        points = unit.n_connection_points
        if not with_rods and points != degrees[v]:
            raise DecompositionError(
                f"{unit.name} has {points} connection points for {degrees[v]} "
                "neighbors, and an edge of a net takes one."
            )
    return vertices, edges


def _linker_of(bundle, units):
    """Return the linker on an edge, ``None`` if there is none."""
    if any(len(edge.steps) > 1 for edge in bundle):
        raise DecompositionError(
            "Several linkers follow each other between two units, and an edge of a net "
            "takes one."
        )
    steps = [[units[s.fragment][0] for s in edge.steps] for edge in bundle]
    linkers = {id(unit): unit for each in steps for unit in each}
    if len(linkers) > 1 or (linkers and not all(steps)):
        raise DecompositionError(
            "Different linkers join the same two units, and an edge of a net takes one "
            "kind."
        )
    return next(iter(linkers.values()), None)


def most_frequent(units):
    """Return the unit with the highest count, the first name among equal ones."""
    return min(units, key=lambda unit: (-units[unit], unit.name))


def choose_by_type(topology, correspondence, vertices, edges):
    """Choose one unit for every type of slot of a known net.

    Parameters
    ----------
    topology : Topology
        The net.
    correspondence : Correspondence
        How the net of the crystal lies on it.
    vertices, edges : list of (Unit or None)
        See :func:`units_on_net`.

    Returns
    -------
    BlocksByType
        The net and the units.

    Raises
    ------
    DecompositionError
        If slots of one type hold units that differ by more than their shape.
    """
    nodes, linkers = defaultdict(Counter), defaultdict(Counter)
    places = correspondence.by_vertex
    for v, slot in zip(places.elements, places.slots, strict=True):
        nodes[int(topology.node_types[slot])][vertices[v]] += 1
    places = correspondence.by_edge
    for e, slot in zip(places.elements, places.slots, strict=True):
        kind = tuple(int(t) for t in topology.edge_types[slot])
        linkers[kind][edges[e]] += 1
    for what, found in (("nodes", nodes), ("edges", linkers)):
        for kind, units in found.items():
            if len({unit and unit.family for unit in units}) > 1:
                names = sorted(
                    unit.name if unit else "no linker" for unit in units
                )
                raise DecompositionError(
                    f"{topology.name} has different units on {what} of the type "
                    f"{kind}: {', '.join(names)}."
                )
    chosen = [
        {
            kind: most_frequent(units)
            for kind, units in sorted(found.items())
            if set(units) != {None}
        }
        for found in (nodes, linkers)
    ]
    kept = {id(unit) for group in chosen for unit in group.values()}
    replaced = {
        unit.name: unit
        for found in (nodes, linkers)
        for units in found.values()
        for unit in units
        if unit and id(unit) not in kept
    }
    return BlocksByType(
        topology, *chosen, tuple(replaced[k] for k in sorted(replaced))
    )
