"""Find the nets that suit the shapes of building blocks.

Hundreds of nets have nodes with, say, three and four neighbors. Which of them suit
a triangle and a square cannot be read off the nets as they are drawn: a net can be
stretched, and its angles change with the sizes of the blocks and the linker. So the
nets are tried, in three steps of which each looks closer at fewer nets:

1. The nodes of each net are compared with the blocks as RCSR draws the net. This takes
   some milliseconds, and decides which block goes on which type of node.
2. The best nets are stretched to the sizes of the blocks and compared again.
3. On the best of these, the structure is built and settles, and its strain is compared.
   Only this tells whether neighbors can face each other, and what a bent linker does.

Different blocks alternate: each has neighbors of another kind only, with or without a
linker between them. Otherwise, nets would come first in which metal clusters are bonded to
each other through the carbon atoms of their carboxylates.

A bent linker, such as an imidazolate, leaves the nodes of a net some freedom: its bonds do
not point along the edge. The first two steps count only what is wrong beyond that.

Nets whose edges are all equivalent pass the first two steps in any case. There are few of
them for given blocks, and many materials are built on one. Settling can turn blocks until
they suit a net that looked wrong: the net of soc-MOF is only the 11th of 88 after step 2,
and the best after step 3.

The numbers count nets and not seconds, so that every computer gives the same answer.
"""

import itertools
import logging
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from ..assembly.builder import Builder
from ..assembly.contacts import CLASH_FRACTION
from ..assembly.locator import Locator
from ..blocks.building_block import BuildingBlock, refuse_defects
from ..database import Database
from ..database.net_identity import graph_from_topology
from ..nets.net import NetConnectivityError
from ..nets.periodic_graph import components
from ..nets.topology import Topology
from ..platform.log import only_messages_from

# Differences below these decide nothing: the simpler net comes first then. A strain of
# 0.1 is a gap of 0.03 angstrom at every bond.
_SAME_RMSD = 0.01
_SAME_STRAIN = 0.1
_SAME_CONTACT = 0.1
# Three or more blocks can alternate in many ways. No more than these are compared.
_MAX_CHOICES = 1000


@dataclass(frozen=True)
class NetFit:
    """How well building blocks suit a net.

    ``Builder().build_by_type(fit.topology, fit.nodes, fit.edges)`` builds the structure.

    Attributes
    ----------
    name : str
        Name of the net.
    topology : Topology
        The net itself.
    nodes : dict of int to BuildingBlock
        Which block suits which type of node best.
    edges : dict of (int, int) to BuildingBlock or None
        The linker, or ``None``, for every type of edge.
    rmsd : float
        By how much the connection points miss the directions of the edges, once the net
        has the size of the blocks. That of the node where it is largest.
    strain, contact : float or None
        ``info["strain"]`` and ``info["min_contact"]`` of the structure, see
        :meth:`Builder.build <pormake.assembly.builder.Builder.build>`: what is wrong
        with an average bond between two blocks, and how close the closest atoms are.
        They are ``None`` for nets that were not built, because others have a smaller
        RMSD.
    """

    name: str
    topology: Topology = field(repr=False)
    nodes: dict[int, BuildingBlock] = field(repr=False)
    edges: Mapping[tuple[int, int] | int, BuildingBlock | None] = field(
        repr=False
    )
    rmsd: float
    strain: float | None = None
    contact: float | None = None


def rank_nets(
    blocks: BuildingBlock | Iterable[BuildingBlock],
    linker: BuildingBlock | None = None,
    *,
    database: Database | None = None,
    periodicity: int | None = None,
    max_slots: int = 200,
    n_stretched: int = 100,
    n_built: int = 20,
) -> list[NetFit]:
    """Find the nets that suit building blocks, the best first.

    A net has to have nodes with as many neighbors as each block has connection points,
    and no others. :meth:`Database.find_topologies
    <pormake.database.Database.find_topologies>` finds all of these at once. This
    function compares their shapes, too, which takes seconds to five minutes.

    If there are several blocks, no edge joins two of the same kind. Nets that consist of
    several, such as ``dia-c``, are left out: :func:`interpenetrate
    <pormake.packing.packing.interpenetrate>` puts copies of a structure into each other.

    A net at the top can be built. It need not be the one that forms: that depends on the
    synthesis as well, and often several nets suit the same blocks.

    Parameters
    ----------
    blocks : BuildingBlock or iterable of BuildingBlock
        One block for every kind of node.
    linker : BuildingBlock, optional
        The block on the edges. Without it, the blocks are bonded to each other.
    database : Database, optional
        Where to look for nets. By default those of the package and of RCSR.
    periodicity : int, optional
        3 for nets, 2 for layers, 1 for rods. All of them by default.
    max_slots : int, optional
        Nets with more nodes and edges in a cell are left out, because each takes seconds.
    n_stretched, n_built : int, optional
        How many nets are compared after they were stretched, and how many of them are
        built. The others are not in the answer, or have no ``strain``. Nets whose edges
        are all equivalent are stretched and built as well.

    Returns
    -------
    list of NetFit
        Those that were built come first: by their strain, and where it is the same, by
        the room that the atoms have. Structures whose atoms overlap are the last of
        them. The other nets follow by their RMSD. Among equal ones, nets with few types
        of nodes and edges come first.

    Raises
    ------
    ValueError
        If there is no block, a block is itself a linker, or ``linker`` is none.

    Examples
    --------
    >>> database = Database()
    >>> best = rank_nets([database.get_bb("N10"), database.get_bb("N409")])[0]
    >>> framework = Builder().build_by_type(best.topology, best.nodes, best.edges)
    """
    match blocks:
        case BuildingBlock():
            blocks = [blocks]
        case Iterable():
            blocks = list(blocks)
    check_blocks(blocks, linker)
    nets = _load(database or Database(), blocks, periodicity, max_slots)
    # The faults of the structures are what they are compared by.
    with only_messages_from(logging.ERROR):
        freedom = _freedom(linker)
        fits = _sort_by_rmsd(_compare_as_drawn(nets, blocks, linker), freedom)
        chosen, _ = _choose(fits, n_stretched)
        fits = _sort_by_rmsd(map(_stretch, chosen), freedom)
        chosen, others = _choose(fits, n_built)
        built = sorted(map(_build, chosen), key=_faults)
    return built + others


def check_blocks(
    blocks: Sequence[BuildingBlock], linker: BuildingBlock | None
) -> None:
    """Raise an error if there can be no net for some blocks.

    Parameters
    ----------
    blocks : sequence of BuildingBlock
        Those on the nodes.
    linker : BuildingBlock or None
        The one on the edges.

    Raises
    ------
    ValueError
        If there is no block, a block is itself a linker, ``linker`` is none, or
        nothing can be built with one of them.
    """
    if not blocks:
        raise ValueError("there is no building block to find nets for")
    for block in blocks:
        if block.is_edge:
            raise ValueError(
                f"{block.name} is a linker, with two connection points. It "
                "goes on the edges of a net, not on the nodes"
            )
    if linker is not None and not linker.is_edge:
        raise ValueError(
            f"{linker.name} is no linker: it has "
            f"{linker.n_connection_points} connection points"
        )
    refuse_defects([*blocks, linker])


def _load(
    database: Database,
    blocks: Sequence[BuildingBlock],
    periodicity: int | None,
    max_slots: int,
) -> list[Topology]:
    """Return the nets with the right numbers of neighbors, the simplest first.

    Nets of RCSR that contradict themselves are left out, and so are those that consist of
    several nets or do not say of how many. A name such as ``tbo-b`` stands for ``tbo``
    where nodes with other neighbors count as another kind. It is left out if ``tbo`` has
    enough kinds of nodes for the blocks.
    """
    found = database.find_topologies(
        [block.n_connection_points for block in blocks], periodicity=periodicity
    )
    names = {net.name for net in found}
    topologies = []
    for net in found:
        if re.sub(r"-b\d*$", "", net.name) in names - {net.name}:
            continue
        try:
            topology = database.get_topology(net.name)
        except NetConnectivityError:
            continue
        if topology.n_slots <= max_slots and _is_single(topology):
            topologies.append(topology)
    return topologies


def _is_single(topology: Topology) -> bool:
    """Tell whether all nodes of a net are joined."""
    pieces = components(graph_from_topology(topology))
    return sum(piece.copies for piece in pieces) == 1


def _choose(
    fits: Sequence[NetFit], number: int
) -> tuple[list[NetFit], list[NetFit]]:
    """Return the nets that are worth a closer look, and the others.

    These are the first ones, and those whose edges are all equivalent.
    """
    chosen = list(fits[:number])
    others: list[NetFit] = []
    for fit in fits[number:]:
        net = fit.topology
        is_simple = len(np.unique(net.node_types[net.edge_indices])) == 1
        (chosen if is_simple else others).append(fit)
    return chosen, others


def _compare_as_drawn(
    topologies: Sequence[Topology],
    blocks: Sequence[BuildingBlock],
    linker: BuildingBlock | None,
) -> list[NetFit]:
    """Choose the block for each type of node of each net where they can alternate."""
    types = [(net, int(t)) for net in topologies for t in net.unique_node_types]
    if not types:
        return []
    table = Locator().calculate_rmsds(
        [net.unique_local_structures[t] for net, t in types], blocks
    )
    fits = []
    start = 0
    for net in topologies:
        n_types = len(net.unique_node_types)
        rmsds = table[start : start + n_types]
        start += n_types
        edges = [(int(i), int(j)) for i, j in net.unique_edge_types]
        chosen = _alternate(rmsds, edges) if len(blocks) > 1 else [0] * n_types
        if chosen is None:
            continue
        fits.append(
            NetFit(
                name=net.name,
                topology=net,
                nodes={t: blocks[k] for t, k in enumerate(chosen)},
                edges=dict.fromkeys(edges, linker),
                rmsd=float(rmsds[np.arange(n_types), chosen].max()),
            )
        )
    return fits


def _alternate(
    rmsds: NDArray[np.float64], edges: Sequence[tuple[int, int]]
) -> list[int] | None:
    """Choose a block for every type of node, so that neighbors have different ones.

    Parameters
    ----------
    rmsds : numpy.ndarray of shape (n_types, n_blocks)
        ``nan`` where a block has another number of connection points.
    edges : sequence of tuple of int
        The types of nodes that are neighbors.

    Returns
    -------
    list of int or None
        The blocks with the smallest sum, or ``None`` if one would be left over or be
        next to itself.
    """
    n_types, n_blocks = rmsds.shape
    neighbors: list[set[int]] = [set() for _ in range(n_types)]
    for i, j in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    # Along the edges, two blocks leave no choice after the first one.
    order = [0]
    for i in order:
        order += sorted(neighbors[i].difference(order))

    def place(chosen: dict[int, int]) -> Iterator[dict[int, int]]:
        if len(chosen) == n_types:
            yield chosen
            return
        i = order[len(chosen)]
        used = {chosen.get(j) for j in neighbors[i]}
        for k in np.argsort(rmsds[i]).tolist():
            if i not in neighbors[i] and k not in used and rmsds[i, k] >= 0:
                yield from place({**chosen, i: k})

    found = [
        [chosen[i] for i in range(n_types)]
        for chosen in itertools.islice(place({}), _MAX_CHOICES)
        if len(set(chosen.values())) == n_blocks
    ]
    return min(
        found,
        key=lambda chosen: rmsds[np.arange(n_types), chosen].sum(),
        default=None,
    )


def _freedom(linker: BuildingBlock | None) -> float:
    """Return the RMSD that a bent linker makes up for, 0 for a straight one.

    The bond of a node to the linker is turned by some angle from the line between the
    connection points of the linker. If each arm of a node is off by that angle, the RMSD
    is the distance between two points on the unit sphere that are this angle apart.
    """
    if linker is None or (linker.anchors < 0).any():
        return 0.0
    ends = linker.connection_points
    bonds = ends - linker.atoms.positions[linker.attached_atoms]
    line = ends[1] - ends[0]
    cosines = (
        bonds
        @ line
        / (np.linalg.norm(bonds, axis=1) * np.linalg.norm(line))
        * [-1, 1]
    )
    # The distance follows from the cosine: 2 sin(a / 2) = sqrt(2 - 2 cos(a)).
    return float(np.sqrt(np.maximum(2 - 2 * cosines, 0)).max())


def _stretch(fit: NetFit) -> NetFit:
    """Compare the blocks with the net after it was stretched to their sizes."""
    framework = Builder().build_by_type(
        fit.topology,
        fit.nodes,
        fit.edges,
        optimize_orientation=False,
        settle=False,
    )
    return replace(fit, rmsd=framework.info["max_rmsd"])


def _build(fit: NetFit) -> NetFit:
    """Build the structure for its faults."""
    info = Builder().build_by_type(fit.topology, fit.nodes, fit.edges).info
    return replace(fit, strain=info["strain"], contact=info["min_contact"])


def _sort_by_rmsd(fits: Iterable[NetFit], freedom: float) -> list[NetFit]:
    """Return the best first, and equal ones in the order in which they were."""

    def excess(fit: NetFit) -> int:
        return round(max(fit.rmsd - freedom, 0) / _SAME_RMSD)

    return sorted(fits, key=excess)


def _faults(fit: NetFit) -> tuple[bool, float, float]:
    """Return what to sort the nets by that were built, the least first."""
    assert fit.strain is not None and fit.contact is not None
    # Atoms on top of each other are worse than any strain, which may be small
    # there. If a block has no room at all, the strain is no number.
    if not np.isfinite(fit.strain):
        return True, np.inf, 0.0
    return (
        fit.contact < CLASH_FRACTION,
        round(fit.strain / _SAME_STRAIN),
        -round(fit.contact / _SAME_CONTACT),
    )
