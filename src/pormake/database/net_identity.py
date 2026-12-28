"""Say exactly which net a periodic graph is.

A crystal that was taken apart into nodes and linkers is a periodic graph: so
many vertices per cell, and edges between them. This module finds its name and
puts it on the topology of that name:

>>> from pormake.database.net_identity import PeriodicGraph, identify
>>> graph = PeriodicGraph(1, [[0, 0]] * 3, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
>>> net = identify(graph)
>>> net.name, net.certainty
('pcu', <Certainty.PROVEN: 'proven'>)
>>> net.correspondences["pcu"].by_node_slot.elements  # vertex of each slot
array([0])

:func:`topology_from_graph` makes a topology of a graph that has no name, or
whose shape in the crystal matters.

A crystal may hold several nets, which :func:`components` separates. Each is
compared with the bundled nets and with those of RCSR. A name is only given to
a net that is the same as the named one, vertex by vertex and edge by edge. The
coordination sequences, which other programs rely on, just tell which nets are
worth comparing; :mod:`~pormake.database.graph_isomorphism` does the rest.

Names are not unique. RCSR gives the same net another name if its vertices are
colored (``pcu-b`` is ``pcu`` with two kinds of vertices) or drawn differently
(``gan-z``). All of them are returned, the common one first.
"""

import enum
import functools
import hashlib
import itertools
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import ase.cell
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..nets.net import (
    AmbiguousNetError,
    NetConnectivityError,
    NetDescription,
    plain_net,
)
from ..nets.periodic_graph import (
    Component,
    PeriodicGraph,
    components,
    coordinates,
    lattice_basis,
    reduce_modulo,
    walk,
)
from ..nets.rcsr import RcsrError
from ..nets.topology import Topology
from ..platform.log import only_warnings
from . import Database
from .edge_matching import Isomorphism, edge_rows, match_edges
from .equilibrium import SearchLimitError
from .graph_isomorphism import isomorphisms
from .graph_placement import in_cell, place, standard_cell
from .net_search import RCSR_NAMES

__all__ = [
    "Certainty",
    "Component",
    "Correspondence",
    "NetIdentity",
    "PeriodicGraph",
    "SlotMap",
    "components",
    "graph_from_topology",
    "identify",
    "identify_as",
    "topology_from_graph",
]

# Length of the coordination sequences that are compared. RCSR publishes ten
# shells.
_SHELLS = 10

# Fingerprints of the bundled nets. .github/scripts/index_nets.py writes it.
_INDEX = Path(__file__).with_name("net_index.txt")

# How many ways to put a graph on a topology are compared at most. A net whose
# embedding is as symmetric as the net itself has at most 192.
_MAX_FITS = 400

# Vertices are at the same place if no fractional coordinate differs by more.
# This is the tolerance with which Topology finds the ends of edges.
_SAME_PLACE = 2e-3


class Certainty(enum.StrEnum):
    """What a :class:`NetIdentity` is worth."""

    PROVEN = "proven"
    """The net is the named one: a one-to-one correspondence between all vertices
    and edges was found and checked."""

    NOT_KNOWN = "no known net"
    """The net differs from all nets it was compared with."""

    UNDECIDED = "undecided"
    """There are known nets that the search could not rule out."""


@dataclass(frozen=True, eq=False)
class SlotMap:
    """Which elements of a graph lie on which slots of a topology.

    In row ``k``, element ``elements[k]`` of the graph in the cell
    ``cells[k]`` lies on slot ``slots[k]`` in the cell ``slot_cells[k]``. The
    elements are either vertices or edges. An edge belongs to the cell of its
    first end: ``PeriodicGraph.ends[k, 0]`` in the graph, the first node that
    ``Topology.get_edge_ends`` returns in the topology.

    Attributes
    ----------
    elements, slots : numpy.ndarray of int, shape (n,)
        Vertices or edges of the graph, and slots of the topology.
    cells, slot_cells : numpy.ndarray of int, shape (n, 3)
        Their unit cells, 0 where possible.
    flipped : numpy.ndarray of bool, shape (n,), or None
        For edges, whether the first end in the graph is the second one in the
        topology.
    """

    elements: NDArray[np.int64]
    cells: NDArray[np.int64]
    slots: NDArray[np.int64]
    slot_cells: NDArray[np.int64]
    flipped: NDArray[np.bool_] | None = None


@dataclass(frozen=True, eq=False)
class Correspondence:
    """How a graph lies on a topology.

    Attributes
    ----------
    by_vertex, by_edge : SlotMap
        One row for each vertex or edge of the graph, in order. Several of
        them share a slot if the cell of the graph is the larger one.
    by_node_slot, by_edge_slot : SlotMap
        One row for each node or edge slot of the topology, in order. To put
        the parts of a crystal on the topology, read what belongs into each
        slot here.
    periods, slot_periods : numpy.ndarray of int, shape (periodicity, 3)
        Moving by ``periods[k]`` cells in the graph corresponds to moving by
        ``slot_periods[k]`` cells in the topology. These translations are a
        basis of all that lead from cell to cell in both, so the maps above
        apply to all other cells after adding multiples of them.
    misfit : float or None
        How much the shape of the graph differs from that of the topology, if
        positions were given: root mean square difference of corresponding
        edge vectors over the root mean square edge length, after turning and
        scaling one onto the other. 0 is a perfect fit, 1 none at all.
    mirrored : bool or None
        Whether the graph fits the mirror image of the topology better than
        the topology itself, if positions were given. ``misfit`` refers to the
        better one. Always false for a topology that is its own mirror image.
    """

    by_vertex: SlotMap
    by_edge: SlotMap
    by_node_slot: SlotMap
    by_edge_slot: SlotMap
    periods: NDArray[np.int64]
    slot_periods: NDArray[np.int64]
    misfit: float | None = None
    mirrored: bool | None = None


@dataclass(frozen=True, eq=False)
class NetIdentity:
    """Which net a graph is, and how certain that is.

    Attributes
    ----------
    names : tuple of str
        All names under which ``Database.get_topology`` has the net, the most
        common one first. Empty if there is none.
    certainty : Certainty
        Whether the names are proven or, if there are none, whether there is
        no such net among the known ones or it could not be decided.
    periodicity : int
        3 for a net, 2 for a layer, 1 for a rod, 0 for a finite graph.
    coordination_sequences : numpy.ndarray of int, shape (n_vertices, 10)
        Number of neighbors, second neighbors, ... of each vertex.
    correspondences : mapping of str to Correspondence
        For each name, how the graph lies on that topology.
    undecided : tuple of str
        Known nets that might be the same, but could not be compared within
        the limits, or cannot be loaded.
    notes : tuple of str
        Sentences about what the answer does not cover, e.g. that the nets of
        RCSR are not available. If some vertices are joined by several edges,
        which no known net has, :meth:`PeriodicGraph.without_parallel_edges`
        gives a graph that can have a name.
    """

    names: tuple[str, ...]
    certainty: Certainty
    periodicity: int
    coordination_sequences: NDArray[np.int64]
    correspondences: Mapping[str, Correspondence] = field(repr=False)
    undecided: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def name(self) -> str | None:
        """The most common name, or ``None`` if there is none."""
        return self.names[0] if self.names else None


def identify(
    graph: PeriodicGraph,
    nets: Database | None = None,
    *,
    cell: ArrayLike | None = None,
    positions: ArrayLike | None = None,
) -> NetIdentity:
    """Find all known nets that are the same as a graph.

    The answer does not depend on the unit cell, on the origin or on how
    vertices and edges are numbered.

    Parameters
    ----------
    graph : PeriodicGraph
        A connected graph. Take others apart with :func:`components`.
    nets : Database, optional
        Where the known nets come from: the topologies in its directory and,
        unless its ``download`` is false, those of RCSR. By default, the
        bundled nets and RCSR. If RCSR is not available, there is a note.
    cell : array_like of shape (3, 3), optional
        Cell vectors of the crystal the graph comes from, one per row.
    positions : array_like of shape (n_vertices, 3), optional
        Fractional coordinates of the vertices to which the images of the
        edges refer; they need not lie in ``[0, 1)``. A symmetric net can be
        put on its topology in many ways. With ``cell`` and ``positions``, the
        correspondences are those that change the shape the least. They have no
        influence on the names.

    Returns
    -------
    NetIdentity
        The names and what goes with them.

    Raises
    ------
    ValueError
        If the graph is not connected, or only one of ``cell`` and
        ``positions`` is given.
    """
    pieces = components(graph)
    if len(pieces) != 1:
        raise ValueError(
            f"the graph has {len(pieces)} separate pieces; identify each "
            "component returned by components()"
        )
    geometry = _geometry(graph, cell, positions)
    vectors = None if geometry is None else _edge_vectors(graph, *geometry)
    (piece,) = pieces
    sequences = piece.shell_sizes(_SHELLS)
    if piece.periodicity == 0:
        return NetIdentity(
            names=(),
            certainty=Certainty.NOT_KNOWN,
            periodicity=0,
            coordination_sequences=sequences,
            correspondences={},
            notes=("The graph is finite.",),
        )
    database = default_database() if nets is None else nets
    candidates, notes = _candidates(database, piece.periodicity, sequences)
    found: dict[str, Correspondence] = {}
    undecided = []
    for name in candidates:
        try:
            with only_warnings():
                topology, certain = _load(database, name)
            correspondence = _correspondence(piece, topology, vectors)
        except (ValueError, SearchLimitError) as error:
            undecided.append(name)
            notes.append(f"{name} could not be compared: {error}")
            continue
        if correspondence is None:
            continue
        if certain:
            found[name] = correspondence
        else:
            undecided.append(name)
            notes.append(
                f"The source of {name} does not tell how many separate nets it "
                "consists of. If it is one, this is the net."
            )
    if graph.without_parallel_edges().n_edges < graph.n_edges:
        notes.append(
            "Some vertices are joined by several edges, and no known net has such "
            "edges."
        )
    if found:
        certainty = Certainty.PROVEN
    elif undecided:
        certainty = Certainty.UNDECIDED
    else:
        certainty = Certainty.NOT_KNOWN
    return NetIdentity(
        names=tuple(found),
        certainty=certainty,
        periodicity=piece.periodicity,
        coordination_sequences=sequences,
        correspondences=found,
        undecided=tuple(undecided),
        notes=tuple(notes),
    )


def identify_as(graph: PeriodicGraph, topology: Topology) -> NetIdentity:
    """Compare a graph with one net, which no database has to know.

    Parameters
    ----------
    graph : PeriodicGraph
        A connected graph.
    topology : Topology
        The net.

    Returns
    -------
    NetIdentity
        With the name of the topology if both are the same net, and without a name
        otherwise.

    Raises
    ------
    ValueError
        If the graph is not connected.
    SearchLimitError
        If it cannot be decided.
    """
    (piece,) = components(graph)
    found = _correspondence(piece, topology, None)
    return NetIdentity(
        names=() if found is None else (topology.name,),
        certainty=Certainty.NOT_KNOWN if found is None else Certainty.PROVEN,
        periodicity=piece.periodicity,
        coordination_sequences=piece.shell_sizes(_SHELLS),
        correspondences={} if found is None else {topology.name: found},
    )


def is_net(
    graph: PeriodicGraph, name: str, nets: Database | None = None
) -> bool:
    """Check whether a graph is the net of this name.

    Parameters
    ----------
    graph : PeriodicGraph
        A connected graph.
    name : str
        Name of a known net.
    nets : Database, optional
        Where the known nets come from, see :func:`identify`.

    Returns
    -------
    bool
        Whether there is a map between all vertices and edges of both. If the
        search for it ends without an answer, this is false.
    """
    pieces = components(graph)
    if len(pieces) != 1:
        return False
    database = default_database() if nets is None else nets
    try:
        with only_warnings():
            topology, _ = _load(database, name)
        return _correspondence(pieces[0], topology, None) is not None
    except (KeyError, ValueError, SearchLimitError):
        return False


def graph_from_topology(topology: Topology) -> PeriodicGraph:
    """Return the nodes and edges of a topology as a graph.

    Parameters
    ----------
    topology : Topology
        Any topology, supercells included.

    Returns
    -------
    PeriodicGraph
        Vertex ``k`` is the slot ``topology.node_indices[k]`` and edge ``k``
        the slot ``topology.edge_indices[k]``, read in the direction of
        ``topology.get_edge_ends``.
    """
    numbers = np.empty(topology.n_slots, dtype=int)
    numbers[topology.node_indices] = np.arange(topology.n_nodes)
    edges = [topology.get_edge_ends(e) for e in topology.edge_indices]
    return PeriodicGraph(
        topology.n_nodes,
        numbers[np.array([(i, j) for i, j, _ in edges], dtype=int)],
        [image for *_, image in edges],
    )


def topology_from_graph(
    graph: PeriodicGraph,
    cell: ArrayLike | None = None,
    positions: ArrayLike | None = None,
    name: str = "unnamed",
) -> Topology:
    """Make a topology of any graph that repeats.

    Vertex ``k`` becomes slot ``k``, a node type of its own, and edge ``k``
    becomes slot ``graph.n_vertices + k``, which ``Topology.get_edge_ends``
    reads in the same direction.

    Parameters
    ----------
    graph : PeriodicGraph
        The graph. It may have several pieces.
    cell : array_like of shape (3, 3), optional
        Cell vectors of the crystal the graph comes from, one per row.
    positions : array_like of shape (n_vertices, 3), optional
        Fractional coordinates of the vertices to which the images of the
        edges refer; they need not lie in ``[0, 1)``. Without ``cell`` and
        ``positions``, the net is drawn as evenly as possible, with edges
        about as long as 1.
    name : str, optional
        Name of the topology.

    Returns
    -------
    Topology
        The net. It has the cell of the crystal, turned to the standard
        orientation, if this is right-handed and layers repeat along ``a`` and
        ``b`` and rods along ``c``. Otherwise the cell vectors are others of
        the same lattice.

    Raises
    ------
    ValueError
        If there is no topology: the graph is finite, has a vertex without
        edges or several edges between the same two vertices, or two vertices
        are at the same place. Also if the cell and the positions do not
        belong to the graph. To keep several edges, make the linkers vertices of
        their own; :meth:`PeriodicGraph.without_parallel_edges` leaves one.
    """
    if graph.without_parallel_edges().n_edges < graph.n_edges:
        raise ValueError(
            "some vertices are joined by several edges, for which a topology "
            "has only one slot"
        )
    alone = np.setdiff1d(np.arange(graph.n_vertices), graph.ends)
    if len(alone):
        raise ValueError(f"vertex {alone[0]} has no edges")
    if (geometry := _geometry(graph, cell, positions)) is None:
        basis, cell, positions = place(graph)
    else:
        cell, positions = geometry
        basis = standard_cell(graph, cell)
        cell = basis @ cell
        positions = positions @ np.linalg.inv(basis)
    graph = in_cell(graph, basis)
    # Coordinates are rounded so that -1e-17 stays in the cell.
    wrapped = np.mod(np.round(positions, 10), 1.0)
    moves = np.rint(positions - wrapped).astype(int)
    pairs = cKDTree(wrapped, boxsize=1).query_pairs(_SAME_PLACE, p=np.inf)
    if pairs:
        i, j = min(pairs)
        raise ValueError(f"vertices {i} and {j} are at the same position")
    starts, stops = graph.ends.T
    return Topology.from_net(
        plain_net(
            name,
            ase.cell.Cell(cell).cellpar(),
            wrapped,
            graph.ends,
            graph.images + moves[stops] - moves[starts],
            periodicity=len(lattice_basis(walk(graph)[2])),
        )
    )


def _load(database: Database, name: str) -> tuple[Topology | None, bool]:
    """Load a known net.

    Returns
    -------
    topology : Topology or None
        The net; ``None`` if it certainly consists of several pieces.
    certain : bool
        False if the source fits several numbers of pieces. Then the topology
        is the one with one piece.
    """
    try:
        return database.get_topology(name), True
    except AmbiguousNetError:
        pass
    try:
        return database.get_topology(name, copies=1), False
    except NetConnectivityError:
        return None, True


def _geometry(
    graph: PeriodicGraph,
    cell: ArrayLike | None,
    positions: ArrayLike | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return the cell and the positions of a crystal, if they are given."""
    if cell is None and positions is None:
        return None
    if cell is None or positions is None:
        raise ValueError("cell and positions must be given together")
    cell, positions = (np.asarray(x, dtype=float) for x in (cell, positions))
    if cell.shape != (3, 3) or positions.shape != (graph.n_vertices, 3):
        raise ValueError(
            f"expected a cell of shape (3, 3) and positions of shape "
            f"({graph.n_vertices}, 3), got {cell.shape} and {positions.shape}"
        )
    if not (np.isfinite(cell).all() and np.isfinite(positions).all()):
        raise ValueError("the cell and the positions must be finite numbers")
    if abs(np.linalg.det(cell)) <= 1e-9 * np.linalg.norm(cell) ** 3:
        raise ValueError("the cell has no volume")
    return cell, positions


def _edge_vectors(
    graph: PeriodicGraph,
    cell: NDArray[np.float64],
    positions: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the vector along each edge of a crystal."""
    starts, stops = graph.ends.T
    steps = positions[stops] + graph.images - positions[starts]
    vectors: NDArray[np.float64] = steps @ cell
    return vectors


def _correspondence(
    piece: Component,
    topology: Topology | None,
    vectors: NDArray[np.float64] | None,
) -> Correspondence | None:
    """Put a connected graph on a topology.

    Parameters
    ----------
    piece : Component
        The graph.
    topology : Topology or None
        A known net, if there is one.
    vectors : numpy.ndarray of shape (m, 3), optional
        Vector along each edge of the graph.

    Returns
    -------
    Correspondence or None
        ``None`` if they are different nets.

    Raises
    ------
    SearchLimitError
        If that cannot be decided.
    """
    if topology is None:
        return None
    target = graph_from_topology(topology)
    others = components(target)
    if len(others) != 1 or others[0].copies != 1:
        return None
    found = isomorphisms(piece, others[0])
    if vectors is None:
        best, misfit, mirrored = next(found, None), None, None
    else:
        best, misfit, mirrored = _best_fit(piece, topology, vectors, found)
    if best is None:
        return None
    # This is the proof: it raises an error if anything does not match.
    edges = match_edges(piece.graph, target, best)
    table = (
        _Side(best.first, best.first_cells, best.first_periods),
        _Side(
            topology.node_indices[best.second],
            best.second_cells,
            best.second_periods,
        ),
    )
    edge_table = (
        _Side(edges.first, edges.first_cells, best.first_periods),
        _Side(
            topology.edge_indices[edges.second],
            edges.second_cells,
            best.second_periods,
        ),
    )
    return Correspondence(
        by_vertex=_by_element(*table),
        by_edge=_by_element(*edge_table, edges.flipped),
        by_node_slot=_by_slot(*table),
        by_edge_slot=_by_slot(*edge_table, edges.flipped),
        periods=best.first_periods,
        slot_periods=best.second_periods,
        misfit=misfit,
        mirrored=mirrored,
    )


class _Side(NamedTuple):
    """The graph or the topology in the rows of an isomorphism."""

    numbers: NDArray[np.int64]
    cells: NDArray[np.int64]
    periods: NDArray[np.int64]


def _by_element(
    elements: _Side, slots: _Side, flipped: NDArray[np.bool_] | None = None
) -> SlotMap:
    """Sort corresponding elements and slots by the elements.

    Parameters
    ----------
    elements, slots : _Side
        Both sides, row by row.
    flipped : numpy.ndarray of bool, optional
        See ``SlotMap``.
    """
    chosen, cells, slot_cells = _one_row_each(elements, slots)
    return SlotMap(
        elements=elements.numbers[chosen],
        cells=cells,
        slots=slots.numbers[chosen],
        slot_cells=slot_cells,
        flipped=None if flipped is None else flipped[chosen],
    )


def _by_slot(
    elements: _Side, slots: _Side, flipped: NDArray[np.bool_] | None = None
) -> SlotMap:
    """Sort corresponding elements and slots by the slots."""
    chosen, slot_cells, cells = _one_row_each(slots, elements)
    return SlotMap(
        elements=elements.numbers[chosen],
        cells=cells,
        slots=slots.numbers[chosen],
        slot_cells=slot_cells,
        flipped=None if flipped is None else flipped[chosen],
    )


def _one_row_each(
    one_side: _Side, other_side: _Side
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Choose one row for each number that occurs on one side.

    The row is moved by periods so that its cell on this side is 0, if there
    is such a row, and otherwise small.

    Returns
    -------
    chosen : numpy.ndarray of int
        The rows, sorted by the number.
    cells, other_cells : numpy.ndarray of int, shape (n, 3)
        Their cells after moving them.
    """
    numbers, cells, periods = one_side
    _, other_cells, other_periods = other_side
    rest, _ = reduce_modulo(cells, lattice_basis(periods))
    moves = coordinates(rest - cells, periods)
    order = np.lexsort((np.abs(rest).sum(axis=1), numbers))
    chosen = order[np.unique(numbers[order], return_index=True)[1]]
    return chosen, rest[chosen], (other_cells + moves @ other_periods)[chosen]


def _best_fit(
    piece: Component,
    topology: Topology,
    vectors: NDArray[np.float64],
    found: Iterable[Isomorphism],
) -> tuple[Isomorphism | None, float, bool]:
    """Choose the isomorphism that changes the shape of a crystal the least.

    Returns
    -------
    best : Isomorphism or None
        ``None`` if ``found`` is empty.
    misfit : float
        See ``Correspondence``.
    mirrored : bool
        See ``Correspondence``.
    """
    cell = topology.atoms.cell.array
    nodes = topology.atoms.get_scaled_positions(wrap=False)
    nodes = nodes[topology.node_indices]
    known_rows = {}
    best: list[tuple[float, Isomorphism | None]] = [(-1.0, None), (-1.0, None)]
    for isomorphism in itertools.islice(found, _MAX_FITS):
        key = isomorphism.first_periods.tobytes()
        if key not in known_rows:
            known_rows[key] = edge_rows(piece.graph, isomorphism)
        edges, tails, heads, moves = known_rows[key]
        ends = nodes[isomorphism.second] + isomorphism.second_cells
        steps = moves @ isomorphism.second_periods
        others = (ends[heads] + steps - ends[tails]) @ cell
        for k, overlap in enumerate(_overlaps(vectors[edges], others)):
            if overlap > best[k][0]:
                best[k] = overlap, isomorphism
    # Both are equal for a topology that is its own mirror image.
    mirrored = bool(best[1][0] > best[0][0] + 1e-6)
    overlap, chosen = best[mirrored]
    return chosen, float(np.sqrt(max(0.0, 1 - overlap**2))), mirrored


def _overlaps(
    vectors: NDArray[np.float64], others: NDArray[np.float64]
) -> tuple[float, float]:
    """Turn vectors onto others as well as possible.

    Returns
    -------
    turned, mirrored : float
        Sum of the products of corresponding vectors, relative to that of
        equal ones, without and with a reflection.
    """
    left, values, right = np.linalg.svd(vectors.T @ others)
    values = values / (np.linalg.norm(vectors) * np.linalg.norm(others))
    sign = np.sign(np.linalg.det(left) * np.linalg.det(right))
    *rest, last = values
    return sum(rest) + sign * last, sum(rest) - sign * last


def default_database() -> Database:
    """Return the same database for all calls, as reading RCSR takes time."""
    settings = map(os.environ.get, ("PORMAKE_CACHE_DIR", "PORMAKE_OFFLINE"))
    return _database_for(*settings)


@functools.cache
def _database_for(*_settings: str | None) -> Database:
    """Return one database for each choice of the settings that it reads."""
    return Database()


def _candidates(
    database: Database, periodicity: int, sequences: NDArray[np.int64]
) -> tuple[list[str], list[str]]:
    """Find the known nets with given coordination sequences.

    Returns
    -------
    names : list of str
        The nets, those with the most common names first.
    notes : list of str
        What could not be taken into account.
    """
    wanted = _fingerprint(sequences)
    notes = []
    own = {}
    for path in database.topo_dir.glob("*.cgd"):
        status = path.stat()
        own[path.stem] = _of_file(path, status.st_mtime_ns, status.st_size)
    names = [
        name for name, found in own.items() if found == (periodicity, wanted)
    ]
    if unusable := sorted(name for name, found in own.items() if found is None):
        notes.append(_unusable(unusable))
    if database.download:
        try:
            others, unusable = _rcsr_candidates(
                database, periodicity, sequences
            )
        except RcsrError as error:
            reason = str(error).splitlines()[0]
            notes.append(f"RCSR was not searched: {reason}")
        else:
            names += [name for name in others if name not in own]
            if unusable := sorted(set(unusable) - own.keys()):
                notes.append(_unusable(unusable))
    names.sort(
        key=lambda name: (
            name in RCSR_NAMES,
            name not in own,
            len(name),
            name,
        )
    )
    return names, notes


def _unusable(names: list[str]) -> str:
    """Return a note about nets that are left out."""
    return f"Not compared, because they cannot be loaded: {', '.join(names)}."


def _rcsr_candidates(
    database: Database, periodicity: int, sequences: NDArray[np.int64]
) -> tuple[list[str], list[str]]:
    """Find the RCSR nets with given sequences, and those that are unusable."""
    client = database.rcsr
    wanted = set(map(tuple, sequences.tolist()))
    names, unusable = [], []
    for name in client.names(periodicity):
        net = client.get(name)
        if net.copies not in (None, 1):
            continue
        published = {node.coordination_sequence[:_SHELLS] for node in net.nodes}
        if min(map(len, published)) == _SHELLS:
            equal = published == wanted
        elif found := _of_net(net):
            equal = found == (periodicity, _fingerprint(wanted))
        else:
            unusable.append(name)
            continue
        if equal:
            names.append(name)
    return names, unusable


def _fingerprint(
    sequences: NDArray[np.int64] | Iterable[Iterable[int]],
) -> str:
    """Return a short text that is equal for equal sets of sequences."""
    rows = sorted({tuple(map(int, sequence)) for sequence in sequences})
    return hashlib.blake2b(repr(rows).encode(), digest_size=8).hexdigest()


# Periodicity and fingerprint of a connected net.
_Fingerprint = tuple[int, str]
_SEVERAL_PIECES = (-1, "-")


@functools.cache
def _of_file(path: Path, modified: int, size: int) -> _Fingerprint | None:
    """Return the fingerprint of a file; the rest tells when it changes."""
    del modified, size
    key = file_key(path)
    if key in _index():
        return _index()[key]
    try:
        with only_warnings():
            return fingerprint(Topology(path))
    except (OSError, ValueError):
        return None


@functools.cache
def _of_net(net: NetDescription) -> _Fingerprint | None:
    """Return the fingerprint of a net that has no published sequences."""
    try:
        with only_warnings():
            return fingerprint(Topology.from_net(net))
    except AmbiguousNetError:
        pass
    except ValueError:
        return None
    try:
        with only_warnings():
            return fingerprint(Topology.from_net(net, copies=1))
    except ValueError:
        return _SEVERAL_PIECES


def file_key(path: Path) -> str:
    """Return the key of a topology file in the index of the bundled nets.

    It depends on nothing but the contents, so an entry cannot be outdated,
    and copies of the files are found as well.
    """
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.blake2b(data, digest_size=8).hexdigest()


def fingerprint(topology: Topology) -> _Fingerprint:
    """Return what a graph must have in common with a topology.

    Returns
    -------
    periodicity : int
        In how many directions the net repeats, or -1 if it consists of
        several pieces. No connected graph is such a net.
    sequences : str
        Hash of the set of the coordination sequences of all nodes.
    """
    pieces = components(graph_from_topology(topology))
    if len(pieces) != 1 or pieces[0].copies != 1:
        return _SEVERAL_PIECES
    (piece,) = pieces
    return piece.periodicity, _fingerprint(piece.shell_sizes(_SHELLS))


@functools.cache
def _index() -> dict[str, _Fingerprint]:
    """Read the fingerprints of the bundled nets by the keys of their files."""
    rows = (line.split() for line in _INDEX.read_text("utf-8").splitlines())
    return {
        key: (int(periodicity), sequences)
        for _, key, periodicity, sequences in rows
    }
