"""Choose what to put on a net to build a framework like that of a crystal.

A net has types of nodes and edges, and :meth:`Builder.build_by_type` takes one block for
each type. A crystal has units on the vertices and edges of its own net. This module finds
the units for the types of a known net, or for the slots of the own net, and says why if
they cannot be given that way.
"""

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from ..assembly.draws import LinkerType
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import PeriodicBlock
from ..database.net_identity import Correspondence, SlotMap, identify_as
from ..nets.periodic_graph import PeriodicGraph
from ..nets.topology import Topology
from ..rods_sheets.periodic_builder import stack
from .errors import DecompositionError
from .network import NetEdge
from .units import Unit, UnitCopy


@dataclass(frozen=True, eq=False)
class BlocksByType:
    """A net and the crystal units assigned to each slot type.

    Attributes
    ----------
    topology : Topology
        The known net or the net in the geometry of the crystal.
    nodes : dict of int to Unit
        The unit for every type of node.
    edges : dict of (int, int) or int to Unit
        The unit for each edge type, except for those without a linker.
    replaced : tuple of Unit
        Units assigned to the same slot type as another unit with the same atoms
        and bonds, but in a different conformation. The more frequent ones are
        in `nodes` and `edges`.
    is_own : bool
        Whether the net and its types come from the crystal itself.

    Examples
    --------
    >>> import pormake as pm
    >>> choice = pm.decompose("HKUST-1.cif").net.blocks_by_type
    >>> framework = pm.Builder().build_by_type(
    ...     choice.topology, choice.node_bbs, choice.edge_bbs
    ... )
    """

    topology: Topology
    nodes: dict[int, Unit]
    edges: dict[LinkerType, Unit]
    replaced: tuple[Unit, ...] = ()
    is_own: bool = False

    @property
    def node_bbs(self) -> dict[int, BuildingBlock | PeriodicBlock]:
        """dict: The finite or periodic block for every type of node."""
        return {t: unit.block for t, unit in self.nodes.items()}

    @property
    def edge_bbs(
        self,
    ) -> dict[LinkerType, BuildingBlock | PeriodicBlock | None]:
        """dict: Linkers by node-type pair or negative edge class.

        ``None`` means that the nodes are bonded directly, without a linker.
        """
        types = self.topology.unique_edge_types.tolist()
        kinds = [(a, b) for a, b in types]
        blocks: dict[LinkerType, BuildingBlock | PeriodicBlock | None] = (
            dict.fromkeys(kinds)
        )
        blocks.update({t: unit.block for t, unit in self.edges.items()})
        return blocks


def units_on_net(
    fragments: Sequence[int],
    units: Sequence[UnitCopy],
    bundles: Sequence[Sequence[NetEdge]],
    ends: Sequence[tuple[int, int]],
    *,
    with_rods: bool,
) -> tuple[list[Unit], list[Unit | None]]:
    """Find the unit on every vertex and every edge of the net of a crystal.

    Parameters
    ----------
    fragments : sequence of int
        The fragment on each vertex.
    units : list of (Unit, Member)
        The unit of every fragment.
    bundles : list of list of Edge
        The edges of the network that make up each edge of the net.
    ends : list of (int, int)
        The vertices that each edge of the net joins.
    with_rods : bool
        Whether some units are rods or sheets, which may have several connection
        points for each neighbor.

    Returns
    -------
    vertices : list of Unit
    edges : list of (Unit or None)
        ``None`` where the vertices are joined without a linker.

    Raises
    ------
    DecompositionError
        If a vertex or edge cannot take its units.
    """
    vertices = [units[f][0] for f in fragments]
    edges = [_linker_of(bundle, units) for bundle in bundles]
    degrees = Counter(v for pair in ends for v in pair)
    for v, unit in enumerate(vertices):
        points = unit.n_connection_points
        if not with_rods and points != degrees[v]:
            raise DecompositionError(
                f"{unit.name} has {points} connection points for {degrees[v]} "
                "neighbors, but an edge of a net takes only one."
            )
    return vertices, edges


def _linker_of(
    bundle: Sequence[NetEdge], units: Sequence[UnitCopy]
) -> Unit | None:
    """Return the linker on an edge, ``None`` if there is none."""
    if any(len(edge.steps) > 1 for edge in bundle):
        raise DecompositionError(
            "Several linkers are connected in series between two units, and "
            "an edge of a net takes only one."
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
    for v, slot in _on_all_slots(
        correspondence.by_vertex, correspondence.by_node_slot
    ):
        nodes[int(topology.node_types[slot])][vertices[v]] += 1
    for e, slot in _on_all_slots(
        correspondence.by_edge, correspondence.by_edge_slot
    ):
        a, b = (int(t) for t in topology.edge_types[slot])
        linkers[a, b][edges[e]] += 1
    on_nodes = _choose(topology, "nodes", nodes)
    on_edges: dict[LinkerType, Unit] = {**_choose(topology, "edges", linkers)}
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


def choose_on_crystal(
    topology: Topology,
    vertices: Sequence[Unit],
    edges: Sequence[Unit | None],
) -> BlocksByType:
    """Give a fresh crystal topology types without moving any slot.

    The same block may have different numbers of neighbours after projection.
    A node type must have a single coordination number. Edges of one pair of
    types need separate classes only where the linker varies.
    """
    types: dict[tuple[Unit, int], int] = {}
    tags = [
        types.setdefault((unit, topology.cn[i]), len(types))
        for i, unit in enumerate(vertices)
    ]
    nodes = {t: unit for (unit, _), t in types.items()}
    classes: dict[tuple[tuple[int, int], Unit | None], int] = {}
    counts: Counter[tuple[int, int]] = Counter()
    for slot, unit in zip(topology.edge_indices, edges, strict=True):
        i, j, _ = topology.get_edge_ends(slot)
        a, b = sorted((tags[i], tags[j]))
        pair = (a, b)
        if (pair, unit) not in classes:
            classes[pair, unit] = -1 - len(classes)
            counts[pair] += 1
        tags.append(classes[pair, unit])
    topology.atoms.set_tags(tags)
    topology.update_properties()
    linkers: dict[LinkerType, Unit] = {
        (pair if counts[pair] == 1 else tag): unit
        for (pair, unit), tag in classes.items()
        if unit is not None
    }
    return BlocksByType(topology, nodes, linkers, is_own=True)


def choose_for_stack(
    graph: PeriodicGraph,
    vertices: Sequence[Unit | None],
    edges: Sequence[Unit | None],
) -> BlocksByType:
    """Choose the units for a stack of sheets.

    The net can have as many types of sheets as necessary, so that no unit is replaced
    by another one.

    Parameters
    ----------
    graph : PeriodicGraph
        The net of the crystal, a chain.
    vertices, edges : list of (Unit or None)
        See :func:`units_on_net`.

    Returns
    -------
    BlocksByType
        The net from :func:`pormake.stack` with the shortest period, and the units.
    """
    n = len(vertices)
    for n_sheets in range(1, n):
        if n % n_sheets == 0:
            try:
                choice = _choose_on_stack(n_sheets, graph, vertices, edges)
            except DecompositionError:
                continue
            if not choice.replaced:
                return choice
    return _choose_on_stack(n, graph, vertices, edges)


def _choose_on_stack(
    n_sheets: int,
    graph: PeriodicGraph,
    vertices: Sequence[Unit | None],
    edges: Sequence[Unit | None],
) -> BlocksByType:
    """Choose the units for a stack with this number of types of sheets."""
    topology = stack(n_sheets)
    found = identify_as(graph, topology).correspondences[topology.name]
    return choose_by_type(topology, found, vertices, edges)


def _on_all_slots(
    by_element: SlotMap, by_slot: SlotMap
) -> Iterator[tuple[int, int]]:
    """Yield what lies on which slot: all elements, and something for each slot.

    The cell of the net can be larger than that of the crystal. Then the elements
    of one cell of the crystal do not reach all slots.
    """
    yield from zip(
        by_element.elements.tolist(), by_element.slots.tolist(), strict=True
    )
    reached = set(by_element.slots.tolist())
    for element, slot in zip(
        by_slot.elements.tolist(), by_slot.slots.tolist(), strict=True
    ):
        if slot not in reached:
            yield element, slot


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
                f"{topology.name} has different units on {what} of type "
                f"{kind}: {', '.join(names)}."
            )
    chosen = {}
    for kind in sorted(found):
        there = {unit: n for unit, n in found[kind].items() if unit}
        if there:
            chosen[kind] = most_frequent(there)
    return chosen
