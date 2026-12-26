"""Choose what to put on a net to build a framework like that of a crystal.

A net has types of nodes and edges, and :meth:`Builder.build_by_type` takes one block for
each type. A crystal has units on the vertices and edges of its own net. This module finds
the units for the types of a known net, or for the slots of the own net, and says why if
they cannot be given that way.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import PeriodicBlock
from ..database.net_identity import Correspondence
from ..nets.topology import Topology
from .errors import DecompositionError
from .network import NetEdge, Network
from .units import Unit, UnitCopy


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

    topology: Topology
    nodes: dict[int, Unit]
    edges: dict[tuple[int, int], Unit]
    replaced: tuple[Unit, ...] = ()

    @property
    def node_bbs(self) -> dict[int, BuildingBlock | PeriodicBlock]:
        """dict of int to BuildingBlock: The block for every type of node."""
        return {t: unit.block for t, unit in self.nodes.items()}

    @property
    def edge_bbs(
        self,
    ) -> dict[tuple[int, int], BuildingBlock | PeriodicBlock | None]:
        """dict of (int, int) to BuildingBlock: Those for the types of edges.

        ``None`` stands for nodes that are joined without a linker.
        """
        types = self.topology.unique_edge_types.tolist()
        kinds = [(a, b) for a, b in types]
        blocks: dict[tuple[int, int], BuildingBlock | PeriodicBlock | None] = (
            dict.fromkeys(kinds)
        )
        blocks.update({t: unit.block for t, unit in self.edges.items()})
        return blocks


def units_on_net(
    network: Network,
    units: Sequence[UnitCopy],
    bundles: Sequence[Sequence[NetEdge]],
    ends: Sequence[tuple[int, int]],
    *,
    with_rods: bool,
    has_parallel_edges: bool,
) -> tuple[list[Unit], list[Unit | None]]:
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


def _linker_of(
    bundle: Sequence[NetEdge], units: Sequence[UnitCopy]
) -> Unit | None:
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


def most_frequent(units: Mapping[Unit, int]) -> Unit:
    """Return the unit with the highest count, the first name among equal ones."""
    return min(units, key=lambda unit: (-units[unit], unit.name))


def choose_by_type(
    topology: Topology,
    correspondence: Correspondence,
    vertices: Sequence[Unit | None],
    edges: Sequence[Unit | None],
) -> BlocksByType:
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
    nodes: dict[int, Counter[Unit | None]] = defaultdict(Counter)
    linkers: dict[tuple[int, int], Counter[Unit | None]] = defaultdict(Counter)
    places = correspondence.by_vertex
    for v, slot in zip(places.elements, places.slots, strict=True):
        nodes[int(topology.node_types[slot])][vertices[v]] += 1
    places = correspondence.by_edge
    for e, slot in zip(places.elements, places.slots, strict=True):
        a, b = (int(t) for t in topology.edge_types[slot])
        linkers[a, b][edges[e]] += 1
    on_nodes = _choose(topology, "nodes", nodes)
    on_edges = _choose(topology, "edges", linkers)
    kept = {id(unit) for unit in [*on_nodes.values(), *on_edges.values()]}
    replaced = {
        unit.name: unit
        for units in [*nodes.values(), *linkers.values()]
        for unit in units
        if unit and id(unit) not in kept
    }
    return BlocksByType(
        topology,
        on_nodes,
        on_edges,
        tuple(replaced[k] for k in sorted(replaced)),
    )


def _choose[Kind: (int, tuple[int, int])](
    topology: Topology, what: str, found: Mapping[Kind, Counter[Unit | None]]
) -> dict[Kind, Unit]:
    """Choose the most frequent unit on the slots of every type.

    Types whose slots have no unit are left out.
    """
    for kind, units in found.items():
        if len({unit and unit.family for unit in units}) > 1:
            names = sorted(unit.name if unit else "no linker" for unit in units)
            raise DecompositionError(
                f"{topology.name} has different units on {what} of the type "
                f"{kind}: {', '.join(names)}."
            )
    chosen = {}
    for kind in sorted(found):
        there = {unit: n for unit, n in found[kind].items() if unit}
        if there:
            chosen[kind] = most_frequent(there)
    return chosen
