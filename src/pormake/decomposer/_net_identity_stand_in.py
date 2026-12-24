"""STAND-IN for ``pormake.net_identity``, to be deleted when that is merged.

It has the part of the interface that the decomposer uses, with the smallest content
that its tests need:

* :func:`identify` compares coordination sequences with a short list of nets. It
  proves nothing, and says so in ``certainty``. Its correspondences put onto every
  slot some vertex or edge with the same sequences.
* :func:`topology_from_graph` takes the graph over as it is.
* :func:`format_cgd` belongs to ``pormake.cgd`` and writes nets without symmetry.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import ase
import numpy as np

from ..database import Database
from ..edge_ends import resolve_edge_ends
from ..neighbor_list import NeighborList
from ..net import NetDescription, NetEdge, NetNode
from ..topology import Topology

STAND_IN_NETS = {
    *("acs", "bcu", "csq", "dia", "fcu", "fof", "ftw", "kgm", "nbo", "pcu"),
    *("pto", "pts", "pyr", "qtz", "reo", "rht", "rtl", "sod", "spn", "srs"),
    *("tbo", "the"),
}
N_SHELLS = 8


@dataclass(frozen=True, eq=False)
class PeriodicGraph:
    """Vertices joined by edges that carry the image of their second end."""

    n_vertices: int
    ends: np.ndarray
    images: np.ndarray


@dataclass(frozen=True, eq=False)
class SlotMap:
    """The element of the graph that belongs into each slot."""

    elements: np.ndarray
    slots: np.ndarray


@dataclass(frozen=True, eq=False)
class Correspondence:
    """A likely way to put the graph on a topology."""

    by_node_slot: SlotMap
    by_edge_slot: SlotMap


@dataclass(frozen=True, eq=False)
class NetIdentity:
    """The names of a net, without a proof."""

    names: tuple
    certainty: str
    periodicity: int
    coordination_sequences: np.ndarray
    correspondences: dict
    undecided: tuple = ()
    notes: tuple = ()

    @property
    def name(self):
        """str or None: The most common name."""
        return self.names[0] if self.names else None


def _sequences(graph):
    """Return the coordination sequence of every vertex."""
    near = [[] for _ in range(graph.n_vertices)]
    for (i, j), image in zip(
        np.asarray(graph.ends).tolist(),
        np.asarray(graph.images).tolist(),
        strict=True,
    ):
        near[i].append((j, tuple(image)))
        near[j].append((i, tuple(-x for x in image)))
    result = []
    for start in range(graph.n_vertices):
        seen = {(start, (0, 0, 0))}
        shell, counts = list(seen), []
        for _ in range(N_SHELLS):
            reached = set()
            for i, cell in shell:
                for j, image in near[i]:
                    there = (
                        j,
                        tuple(a + b for a, b in zip(cell, image, strict=True)),
                    )
                    if there not in seen:
                        seen.add(there)
                        reached.add(there)
            shell = sorted(reached)
            counts.append(len(shell))
        result.append(tuple(counts))
    return tuple(result)


def _shares(sequences):
    """Return the share of the vertices with each sequence."""
    counts = Counter(sequences)
    return tuple(
        sorted((s, round(n / len(sequences), 6)) for s, n in counts.items())
    )


@lru_cache(maxsize=1)
def _known():
    """Return the names of some nets by their coordination sequences."""
    database = Database(download=False)
    # The regular layers have k times as many vertices in shell k.
    known = {
        (2, _shares([tuple(n * k for k in range(1, N_SHELLS + 1))])): [name]
        for n, name in ((3, "hcb"), (4, "sql"), (6, "hxl"))
    }
    for name in sorted(STAND_IN_NETS):
        try:
            topology = database.get_topology(name)
        except KeyError:
            continue
        graph = _graph_of(topology)
        key = topology.periodicity, _shares(_sequences(graph))
        known.setdefault(key, []).append(name)
    return known


def _graph_of(topology):
    """Return the nodes and edges of a topology."""
    ends = resolve_edge_ends(topology)
    return PeriodicGraph(
        topology.n_nodes,
        np.array([end.nodes for end in ends]),
        np.array([end.image for end in ends]),
    )


def _next(turns):
    """Return the first element and put it at the end."""
    turns.append(turns.pop(0))
    return turns[-1]


def _correspondence(graph, sequences, name):
    """Return elements with the right sequences for every slot of a net."""
    if name in ("hcb", "sql", "hxl"):
        return None
    topology = Database(download=False).get_topology(name)
    net = _graph_of(topology)
    # Vertices and edges with the same sequences take turns.
    vertices, edges = defaultdict(list), defaultdict(list)
    for v, s in enumerate(sequences):
        vertices[s].append(v)
    for e, pair in enumerate(np.asarray(graph.ends).tolist()):
        edges[tuple(sorted(sequences[v] for v in pair))].append(e)
    theirs = _sequences(net)
    try:
        of_nodes = [_next(vertices[s]) for s in theirs]
        of_edges = [
            _next(edges[tuple(sorted(theirs[v] for v in pair))])
            for pair in net.ends.tolist()
        ]
    except IndexError:
        return None
    return Correspondence(
        SlotMap(np.array(of_nodes), np.asarray(topology.node_indices)),
        SlotMap(np.array(of_edges), np.asarray(topology.edge_indices)),
    )


def identify(graph, nets=None, *, cell=None, positions=None):
    """Return nets with the same coordination sequences.

    Parameters
    ----------
    graph : PeriodicGraph
        A connected graph.
    nets, cell, positions : ignored
        Part of the interface.

    Returns
    -------
    NetIdentity
        Names that are likely but not proven.
    """
    from .graph import BondGraph

    (whole,) = BondGraph(graph.n_vertices, graph.ends, graph.images).whole
    sequences = _sequences(graph)
    names = _known().get((whole.rank, _shares(sequences)), [])
    found = {name: _correspondence(graph, sequences, name) for name in names}
    return NetIdentity(
        tuple(names),
        "not proven (stand-in)",
        whole.rank,
        np.array(sequences),
        {name: way for name, way in found.items() if way is not None},
    )


def topology_from_graph(graph, cell, positions, name="unnamed"):
    """Return a topology with the vertices and edges of a graph as slots.

    Parameters
    ----------
    graph : PeriodicGraph
        The graph. Vertex ``i`` becomes slot ``i``, edge ``k`` becomes slot
        ``n_vertices + k``.
    cell : array_like of shape (3, 3)
        Lattice vectors as rows.
    positions : array_like of shape (n, 3)
        Fractional coordinates of the vertices, to which the images refer.
    name : str
        Name of the topology.

    Returns
    -------
    Topology
        The net in the given geometry, without symmetry.
    """
    from .graph import BondGraph

    ends = np.asarray(graph.ends, dtype=int).reshape(-1, 2)
    images = np.asarray(graph.images, dtype=int).reshape(-1, 3)
    directed = {
        (*e, *i) for e, i in zip(ends.tolist(), images.tolist(), strict=True)
    }
    directed |= {
        (*e[::-1], *(-i)) for e, i in zip(ends.tolist(), images, strict=True)
    }
    if len(directed) < 2 * len(ends):
        raise ValueError("some vertices are joined by several edges")
    pieces = BondGraph(graph.n_vertices, ends, images).whole
    cell = np.asarray(cell, dtype=float)
    positions = np.asarray(positions, dtype=float) @ cell
    n, m = len(positions), len(ends)
    half = 0.5 * (positions[ends[:, 1]] + images @ cell - positions[ends[:, 0]])
    records = [[] for _ in range(n + m)]
    for k, ((i, j), d) in enumerate(zip(ends.tolist(), half, strict=True)):
        records[n + k] = [(i, -d), (j, d)]
        records[i].append((n + k, d))
        records[j].append((n + k, -d))
    degrees = [len(record) for record in records]

    topology = Topology.__new__(Topology)
    fractional = positions @ np.linalg.inv(cell)
    centers = (positions[ends[:, 0]] + half) @ np.linalg.inv(cell)
    topology.net = NetDescription(
        name=name,
        space_group="P1",
        cell=tuple(ase.cell.Cell(cell).cellpar().tolist()),
        nodes=tuple(
            NetNode(f"V{i}", degrees[i], tuple(fractional[i].tolist()))
            for i in range(n)
        ),
        edges=tuple(
            NetEdge(
                tuple(centers[k].tolist()),
                (
                    tuple(fractional[i].tolist()),
                    tuple((fractional[j] + images[k]).tolist()),
                ),
            )
            for k, (i, j) in enumerate(ends.tolist())
        ),
        periodicity=max(piece.rank for piece in pieces),
    )
    topology.local_structure_func = None
    topology.atoms = ase.Atoms(
        symbols=["C"] * n + ["O"] * m,
        positions=np.vstack([positions, centers @ cell]),
        cell=cell,
        pbc=True,
        tags=[*range(n), *(-1 - k for k in range(m))],
        info={"spacegroup": "P1", "name": name, "cn": degrees},
    )
    topology.neighbor_list = NeighborList(records)
    topology.update_properties()
    return topology


def format_cgd(net):
    """Return a net without symmetry as the text of a ``.cgd`` file."""

    def numbers(values):
        return " ".join(f"{x:.6f}" for x in values)

    lines = ["CRYSTAL", f'  NAME "{net.name}"', "  GROUP P1"]
    lines.append(f"  CELL {numbers(net.cell)}")
    if net.periodicity < 3:
        lines.append(f"  PERIODICITY {net.periodicity}")
    lines += [
        f"  NODE {node.label} {node.coordination_number} "
        + numbers(node.position)
        for node in net.nodes
    ]
    lines += [
        f"  EDGE {numbers(start)} {numbers(stop)}"
        for start, stop in (edge.endpoints for edge in net.edges)
    ]
    return "\n".join([*lines, "END", ""])
