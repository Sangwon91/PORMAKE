"""What the tests of nets share: recorded data and an independent walk."""

import functools
from pathlib import Path

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

import pormake
from pormake.nets.net import NetDescription, NetNode
from pormake.nets.periodic_graph import PeriodicGraph
from pormake.nets.rcsr_format import parse_layers, parse_nets, parse_rods

DATA = Path(__file__).parent / "data"

HEXAGONAL = (120.0, "P6/mmm")
TETRAGONAL = (90.0, "P4/mmm")


def layer_net(name, lattice, a, coordination, position):
    """Return a layer net with one kind of node and edges of unit length."""
    angle, group = lattice
    return pormake.Topology.from_net(
        NetDescription(
            name=name,
            space_group=group,
            cell=(a, a, 10.0, 90.0, 90.0, angle),
            nodes=(NetNode("V1", coordination, position),),
            edges=(),
            periodicity=2,
        )
    )


@functools.cache
def rcsr_nets():
    """Return the RCSR records kept for tests, by symbol.

    They are copies of what RCSR published in December 2026, misprints
    included. Each stands for something that makes a net hard to load.
    """
    readers = {
        "3dall.txt": parse_nets,
        "2dall.txt": parse_layers,
        "1dall.txt": parse_rods,
    }
    return {
        net.name: net
        for name, read in readers.items()
        for net in read((DATA / "rcsr" / name).read_text(), name)
    }


def shell_sizes(topology, start, n_shells):
    """Count the nodes at every graph distance from one node.

    This walks through space from slot to slot along the vectors of the
    neighbor list, and fails if a vector does not end at the slot it names.
    """
    positions = topology.atoms.positions
    inverse = np.linalg.inv(topology.atoms.cell.array)

    def cell_of(slot, point):
        cell = (point - positions[slot]) @ inverse
        assert np.allclose(cell, np.rint(cell), atol=1e-3)
        return tuple(np.rint(cell).astype(int).tolist())

    def neighbors(slot, cell):
        origin = positions[slot] + cell @ topology.atoms.cell.array
        for edge in topology.neighbor_list[slot]:
            half = edge.distance_vector
            cell_of(edge.index, origin + half)
            (far,) = (
                end.index
                for end in topology.neighbor_list[edge.index]
                if np.allclose(end.distance_vector, half, atol=1e-3)
            )
            yield far, cell_of(far, origin + 2 * half)

    shell = {(start, (0, 0, 0))}
    seen = set(shell)
    sizes = []
    for _ in range(n_shells):
        shell = {n for slot in shell for n in neighbors(*slot)} - seen
        seen |= shell
        sizes.append(len(shell))
    return sizes


def count_pieces(net, n):
    """Count the connected pieces of a block of cells with periodic faces.

    Pieces that repeat every ``n`` cells or more often keep their number, so
    this counts interpenetrating nets if ``n`` is a multiple of theirs. A
    layer or rod counts again for every cell across which it does not repeat.
    """
    cells = np.indices((n, n, n)).reshape(3, -1).T
    size = len(net.positions)

    def number(vertex, cell):
        return np.ravel_multi_index((cell % n).T, (n, n, n)) * size + vertex

    starts = [number(i, cells) for i in net.ends[:, 0]]
    stops = [
        number(j, cells + image)
        for j, image in zip(net.ends[:, 1], net.images, strict=True)
    ]
    # Older versions of SciPy accept only 32-bit indices here.
    pairs = tuple(np.concatenate(p).astype(np.int32) for p in (starts, stops))
    shape = (size * n**3,) * 2
    graph = coo_array((np.ones(len(pairs[0])), pairs), shape)
    return connected_components(graph, directed=False)[0]


def edge_lengths(topology):
    """Return the lengths of all edges."""
    return np.array(
        [topology.get_edge_length(e) for e in topology.edge_indices]
    )


def graph_of(net):
    """Return the periodic graph of an ``ExpandedNet``."""
    return PeriodicGraph(len(net.positions), net.ends, net.images)


def in_cell(graph, basis):
    """Describe a graph in the cell with the given integer vectors."""
    basis = np.array(basis)
    inverse = np.linalg.inv(basis)
    size = round(abs(np.linalg.det(basis)))

    def split(cells):
        whole = np.floor(cells @ inverse + 1e-6).astype(int)
        return cells - whole @ basis, whole

    reach = int(np.abs(basis).sum())
    box = np.indices((min(size, reach) + 1,) * 3).reshape(3, -1).T
    cosets = np.unique(split(box)[0], axis=0)
    assert len(cosets) == size
    numbers = {tuple(cell): k for k, cell in enumerate(cosets.tolist())}
    ends, images = [], []
    for (i, j), image in zip(graph.ends.tolist(), graph.images, strict=True):
        rest, whole = split(cosets + image)
        ends += [
            (i * size + k, j * size + numbers[tuple(cell)])
            for k, cell in enumerate(rest.tolist())
        ]
        images += whole.tolist()
    return PeriodicGraph(graph.n_vertices * size, ends, images)


def skewed(rng, size=3):
    """Return a random change of cell that keeps the lattice."""
    lower, upper = (
        np.tril(rng.integers(-size, size + 1, (3, 3)), -1)
        + np.eye(3, dtype=int)
        for _ in range(2)
    )
    return lower @ upper.T


def disguised(graph, rng, basis=((1, 0, 0), (0, 1, 0), (0, 0, 1))):
    """Return the same graph, described as differently as possible.

    The cell is the given supercell, skewed. Vertices and edges are numbered
    at random, every vertex is taken from another cell, and half of the edges
    are read from the other end.
    """
    graph = in_cell(graph, skewed(rng) @ basis)
    order = rng.permutation(graph.n_vertices)
    shifts = rng.integers(-2, 3, (graph.n_vertices, 3))
    starts, stops = graph.ends.T
    images = graph.images + shifts[stops] - shifts[starts]
    ends = order[graph.ends]
    back = rng.random(graph.n_edges) < 0.5
    ends[back] = ends[back, ::-1]
    images[back] *= -1
    edges = rng.permutation(graph.n_edges)
    return PeriodicGraph(graph.n_vertices, ends[edges], images[edges])
