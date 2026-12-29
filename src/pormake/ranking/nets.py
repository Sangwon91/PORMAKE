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

For one rod or sheet, each neighbor may take several connection points per period.
Compare the directions across the rod or sheet and build on the best layers or chain.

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
from ..assembly.twist import STRETCH_WEIGHT
from ..blocks.block_defects import refuse_defects
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock, check_block
from ..database import Database, check_database
from ..database.net_identity import graph_from_topology
from ..nets.net import NetConnectivityError
from ..nets.periodic_graph import components
from ..nets.topology import Topology
from ..platform.log import only_messages_from
from ..rods_sheets.block_net import outward
from ..rods_sheets.periodic_builder import (
    PeriodicBuilder,
    PeriodicBuildError,
    stack,
)
from ..rods_sheets.poses import ROD_ROTATION_STEP

# Differences below these decide nothing: the simpler net comes first then. A strain of
# 0.1 is a gap of 0.03 angstrom at every bond.
_SAME_RMSD = 0.01
_SAME_STRAIN = 0.1
_SAME_CONTACT = 0.1
# Three or more blocks can alternate in many ways. No more than these are compared.
_MAX_CHOICES = 1000
_FINITE_BUILDS = 20
_PERIODIC_BUILDS = 3
# A cell with one or two rods may be too small for neighbors to take turns.
_ENLARGE_UP_TO = 2
# As in find_orientations, a bond along the axis has no direction across it.
_MIN_PROJECTION = 1e-3


@dataclass(frozen=True)
class NetFit:
    """How well building blocks fit a net.

    ``Builder().build_by_type(fit.topology, fit.nodes, fit.edges)`` builds the structure.
    For a rod or sheet use ``PeriodicBuilder()`` in the same way.

    Attributes
    ----------
    name : str
        Name of the net.
    topology : Topology
        The net itself.
    nodes : dict of int to BuildingBlock or PeriodicBlock
        The block that fits each node type best.
    edges : dict of (int, int) to BuildingBlock or None
        The linker, or ``None``, for every type of edge.
    rmsd : float
        Largest RMSD of all nodes between the directions of the connection
        points and those of the edges, after the net was scaled to the blocks.
        For rods and sheets, the RMSD of the bond directions projected across
        the block against the edges as drawn.
    strain, contact : float or None
        ``info["strain"]`` and ``info["min_contact"]`` of the built structure
        (see :meth:`Builder.build <pormake.assembly.builder.Builder.build>`):
        the average distortion of the bonds between blocks, and how close the
        closest atoms are. For rods and sheets, strain measures gaps and bends
        per junction, from ``info["relax_obj"]``. Both values are ``None`` for
        nets that were not built.
    """

    name: str
    topology: Topology = field(repr=False)
    nodes: dict[int, Block] = field(repr=False)
    edges: Mapping[tuple[int, int] | int, BuildingBlock | None] = field(
        repr=False
    )
    rmsd: float
    strain: float | None = None
    contact: float | None = None


def rank_nets(
    blocks: Block | Iterable[Block],
    linker: Block | None = None,
    *,
    database: Database | None = None,
    periodicity: int | None = None,
    max_slots: int = 200,
    n_stretched: int = 100,
    n_built: int | None = None,
) -> list[NetFit]:
    """Find the nets that suit building blocks, the best first.

    For finite blocks, the nodes of a net must have as many neighbors as the
    blocks have connection points, and no other numbers may occur.
    :meth:`Database.find_topologies <pormake.database.Database.find_topologies>`
    finds all of these at once. This function compares their shapes, too, which
    takes seconds to five minutes.

    When multiple node blocks are given, nets with edges joining two nodes of
    the same type are excluded. Interpenetrating nets such as ``dia-c`` are also
    excluded; use
    :func:`interpenetrate <pormake.packing.packing.interpenetrate>` to generate
    interpenetrating frameworks.

    For a single rod, RCSR layers with one node type are searched; for a single
    sheet, ``stack()`` is used. A linker may use several connection points on
    each side. The search leaves out mixed nodes and rods on strands. Build
    those directly with ``PeriodicBuilder`` when the net is known.

    A net at the top can be built. It need not be the one that forms: that depends on the
    synthesis as well, and often several nets suit the same blocks.

    Parameters
    ----------
    blocks : BuildingBlock, iterable of BuildingBlock or PeriodicBlock
        One finite block for every kind of node, or one rod or sheet.
    linker : BuildingBlock, optional
        The block on the edges. Without it, the blocks are bonded to each other.
    database : Database, optional
        Where to look for nets. By default those of the package and of RCSR.
    periodicity : int, optional
        3 for nets, 2 for layers, 1 for rods. All of them by default.
    max_slots : int, optional
        Nets with more nodes and edges in a cell are left out, because each takes seconds.
    n_stretched, n_built : int, optional
        Number of top nets (by initial RMSD) to scale with ``Scaler`` (default
        100), and how many of those scaled nets to build (default 20). Nets
        beyond ``n_stretched`` are omitted unless all their edges are
        equivalent; nets scaled but not built are returned without ``strain``.
        Rods and sheets skip scaling and try at most ``n_built`` nets (default
        3). For nets with more than two rods per cell, only fits without doubts
        in one cell of the net are kept.

    Returns
    -------
    list of NetFit
        Built nets come first, sorted by strain and then by interatomic
        clearance (``min_contact``), with overlapping structures placed last
        among the built nets. Unbuilt scaled nets follow by RMSD, with fewer
        node and edge types breaking ties. For rods and sheets, only built nets
        are returned, and fewer doubts break strain ties before interatomic
        clearance.

    Raises
    ------
    ValueError
        If the blocks cannot be used together, or a rod needs missing RCSR data.

    Examples
    --------
    >>> import pormake as pm
    >>> database = pm.Database()
    >>> blocks = [database.get_bb("N10"), database.get_bb("N409")]
    >>> best = pm.rank_nets(blocks, n_built=3)[0]
    >>> best.topology.name
    'tbo'
    >>> mof = pm.Builder().build_by_type(best.topology, best.nodes, best.edges)
    """
    match blocks:
        case BuildingBlock() | PeriodicBlock():
            blocks = [blocks]
        case Iterable():
            blocks = list(blocks)
    match linker:
        case PeriodicBlock():
            raise ValueError("a rod or sheet does not go on an edge")
        case BuildingBlock() | None:
            pass
    if min(n_stretched, n_built or 0) < 0:
        raise ValueError(
            "n_stretched and n_built must not be negative: "
            f"{n_stretched}, {n_built}"
        )
    database = database if database is not None else Database()
    check_database(database)
    checked = check_blocks(blocks, linker)
    match checked:
        case PeriodicBlock():
            return _periodic(
                checked,
                linker,
                database,
                periodicity,
                max_slots,
                _PERIODIC_BUILDS if n_built is None else n_built,
            )
        case list():
            blocks = checked
    if n_built is None:
        n_built = _FINITE_BUILDS
    nets = _load(database, blocks, periodicity, max_slots)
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
    blocks: Sequence[Block], linker: BuildingBlock | None
) -> list[BuildingBlock] | PeriodicBlock:
    """Return the finite nodes or the single periodic block after checking them.

    Parameters
    ----------
    blocks : sequence of BuildingBlock or PeriodicBlock
        Those on the nodes.
    linker : BuildingBlock or None
        The one on the edges.

    Raises
    ------
    ValueError
        If a node or the linker cannot be used for the search.
    """
    if not blocks:
        raise ValueError("there is no building block to find nets for")
    for each in [*blocks, linker] if linker is not None else blocks:
        check_block(each)
    finite = []
    for block in blocks:
        match block:
            case PeriodicBlock():
                if len(blocks) != 1:
                    raise ValueError("pass only one rod or sheet for the nodes")
                if linker is not None and (
                    not linker.n_connection_points
                    or linker.n_connection_points % 2
                ):
                    raise ValueError(
                        f"{linker.name} needs an even number of connection "
                        "points to join rods or sheets"
                    )
                refuse_defects([linker])
                return block
            case BuildingBlock():
                finite.append(block)
        if block.is_edge:
            raise ValueError(
                f"{block.name} is a linker, with two connection points. It "
                "goes on the edges of a net, not on the nodes"
            )
        if block.n_connection_points < 2:
            raise ValueError(
                f"{block.name} is not a node: its number of connection points "
                f"is {block.n_connection_points}, and every node of a net has "
                "more neighbors"
            )
    if linker is not None and not linker.is_edge:
        raise ValueError(
            f"{linker.name} is not a linker: it has "
            f"{linker.n_connection_points} connection points"
        )
    refuse_defects([*finite, linker])
    return finite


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


def _periodic(
    block: PeriodicBlock,
    linker: BuildingBlock | None,
    database: Database,
    periodicity: int | None,
    max_slots: int,
    n_built: int,
) -> list[NetFit]:
    """Try one kind of rod on layers, or one kind of sheet on a chain."""
    if periodicity not in (None, 1, 2, 3):
        raise ValueError(f"periodicity must be 1, 2, or 3: {periodicity!r}")
    if periodicity not in (None, 3 - block.periodicity) or n_built <= 0:
        return []
    width = linker.n_connection_points // 2 if linker else 1
    if block.n_connection_points % width:
        return []
    nets = (
        [stack()]
        if block.periodicity == 2
        else _layers(database, block.n_connection_points // width)
    )
    arms = outward(block)
    trials = []
    for net in nets:
        if net.n_slots > max_slots:
            continue
        rmsd = _directions(net, arms, width)
        if np.isfinite(rmsd):
            trials.append(
                NetFit(net.name, net, {0: block}, {(0, 0): linker}, rmsd)
            )
    trials.sort(
        key=lambda fit: (
            len(np.unique(fit.topology.node_types[fit.topology.edge_indices])),
            round(fit.rmsd / np.radians(2 * ROD_ROTATION_STEP)),
            fit.topology.n_slots,
            fit.rmsd,
        )
    )
    return _build_periodic(trials[:n_built])


def _build_periodic(trials: Sequence[NetFit]) -> list[NetFit]:
    """Keep only finished structures, in order of the faults of their joints."""
    builder = PeriodicBuilder()
    built: list[tuple[tuple[bool, float, int, float], NetFit]] = []
    with only_messages_from(logging.ERROR):
        for fit in trials:
            try:
                if len(fit.topology.node_indices) > _ENLARGE_UP_TO:
                    # Trying four cells here can take minutes. Keep only
                    # results for which a normal build also stops at one.
                    info = builder.build_by_type(
                        fit.topology, fit.nodes, fit.edges, max_enlarged_atoms=0
                    ).info
                    if info["doubts"] or info["min_contact"] < CLASH_FRACTION:
                        continue
                else:
                    info = builder.build_by_type(
                        fit.topology, fit.nodes, fit.edges
                    ).info
            except PeriodicBuildError:
                continue
            # The parallel builder reports the sum for the whole cell.
            strain = STRETCH_WEIGHT * info["relax_obj"] / len(info["junctions"])
            answer = replace(fit, strain=strain, contact=info["min_contact"])
            clash, cost, room = _faults(answer)
            built.append(((clash, cost, len(info["doubts"]), room), answer))
    return [fit for _, fit in sorted(built, key=lambda pair: pair[0])]


def _layers(database: Database, neighbors: int) -> list[Topology]:
    """Return single layers with one node type and enough arms to reach every neighbor."""
    if not database.download:
        raise ValueError(
            "Rods need the layers of RCSR (2dall.txt). "
            "Enable downloads or supply rcsr_files."
        )
    descriptions, errors = database.rcsr.descriptions(2)
    if not descriptions or errors:
        reason = str(errors[0]) if errors else "No layers found."
        raise ValueError(f"Rods need the layers of RCSR (2dall.txt). {reason}")
    nets = []
    for name, desc in descriptions.items():
        if (
            len(desc.nodes) != 1
            or desc.copies not in (1, None)
            or not 3 <= desc.nodes[0].coordination_number <= neighbors
        ):
            continue
        try:
            net = database.get_topology(name)
        except NetConnectivityError:
            continue
        if (
            net.periodicity == 2
            and len(net.unique_node_types) == 1
            and _is_single(net)
        ):
            nets.append(net)
    return nets


def _directions(net: Topology, arms: NDArray[np.float64], width: int) -> float:
    """Return the least RMSD of the projected arms, or infinity if a neighbor goes bare."""
    if net.periodicity == 1:
        # Flipping every second sheet lets two unlike faces meet their own kind.
        if np.any(np.abs(arms[:, 2]) < _MIN_PROJECTION):
            return np.inf
        for sign in (-1, 1):
            count = np.count_nonzero(arms[:, 2] * sign > 0)
            if not count or count % width:
                return np.inf
        return 0.0
    if np.any(np.linalg.norm(arms[:, :2], axis=1) < _MIN_PROJECTION):
        return np.inf
    edges = np.array(
        [n.distance_vector for n in net.neighbor_list[net.node_indices[0]]]
    )
    # As in find_orientations, turn the rod over as well as about its axis.
    angles = np.arctan2(arms[:, 1], arms[:, 0])
    turns = np.radians(np.arange(0, 360, ROD_ROTATION_STEP))
    rotated = np.vstack((angles, -angles))[:, None, :] + turns[None, :, None]
    delta = rotated.reshape(-1, len(arms))[:, :, None] - np.arctan2(
        edges[:, 1], edges[:, 0]
    )
    cosines = np.cos(delta)
    nearest = cosines.round(6).argmax(axis=2)
    usable = np.ones(len(nearest), dtype=bool)
    for i in range(len(edges)):
        counts = np.count_nonzero(nearest == i, axis=1)
        usable &= (counts > 0) & (counts % width == 0)
    if not usable.any():
        return np.inf
    # A square can become a narrow rhombus. The angle to an edge as
    # drawn tells which layer to try first, not how far a bond must bend.
    squared = 2 - 2 * cosines[usable].max(axis=2)
    return float(np.sqrt(squared.mean(axis=1).min()))
