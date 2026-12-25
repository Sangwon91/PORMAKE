"""Frameworks of rods or sheets as a net of points, and how to build them.

A rod is infinite, and all linkers between the same two rods lead in the same
direction of the net. Shrinking every rod to a point leaves a layer, and shrinking
every sheet leaves a chain. This is the net that
:class:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder` starts from.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..database.net_identity import topology_from_graph
from ..nets.periodic_graph import PeriodicGraph
from ..rods_sheets.periodic_builder import PeriodicBuilder, PeriodicBuildError
from .errors import DecompositionError
from .graph import unimodular_basis
from .units import shape_of

# Cell vectors (angstrom) along which the net of a stack of sheets is given room.
_SPACING = 10.0


@dataclass(frozen=True, eq=False)
class RodNet:
    """The net between parallel rods or sheets.

    Attributes
    ----------
    network : Network
        The framework with all its linkers.
    rank : int
        Number of directions in which the blocks repeat, 1 or 2.
    ends : list of (int, int)
        Vertices that each edge joins.
    images : list of tuple of int
        Cell of the second one, in units of the last rows of ``basis``.
    bundles : list of list of NetEdge
        The linkers that make up each edge, those of one period.
    basis : numpy.ndarray of int, shape (3, 3)
        Cell of the framework in units of ``network.basis``. The first ``rank``
        rows are the period of the blocks.
    """

    network: object
    rank: int
    ends: list
    images: list
    bundles: list
    basis: np.ndarray

    @property
    def graph(self):
        """PeriodicGraph: Vertices and edges without coordinates."""
        images = np.zeros((len(self.images), 3), dtype=int)
        free = 3 - self.rank
        images[:, :free] = np.array(self.images).reshape(-1, free)
        ends = np.array(self.ends).reshape(-1, 2)
        return PeriodicGraph(len(self.network.vertices), ends, images)


def shrink(network):
    """Return the net between the rods or sheets of a framework.

    Parameters
    ----------
    network : Network
        The net of a framework with rods or sheets among its vertices.

    Returns
    -------
    RodNet
        One edge for every two blocks next to each other.

    Raises
    ------
    DecompositionError
        If the blocks do not repeat in the same directions, with the reason.
    """
    fragments = [network.part.fragments[f] for f in network.vertices]
    ranks = {fragment.rank for fragment in fragments}
    if len(ranks) > 1:
        what = " and ".join(
            ("units that do not repeat", "rods", "sheets")[rank]
            for rank in sorted(ranks, reverse=True)
        )
        raise DecompositionError(
            f"it joins {what}, and PORMAKE builds frameworks of one kind only"
        )
    (rank,) = ranks
    kind = {1: "rods", 2: "sheets"}[rank]
    if network.rank != 3:
        raise DecompositionError(
            f"its {kind} are joined to a structure that repeats in "
            f"{network.rank} directions only"
        )
    inverse = np.linalg.inv(network.basis)
    lattices = [
        np.rint(np.array(fragment.lattice) @ inverse).astype(int)
        for fragment in fragments
    ]
    first = lattices[0]
    for lattice in lattices:
        together = np.vstack([first, lattice])
        if np.linalg.matrix_rank(together) > rank:
            raise DecompositionError(
                f"its {kind} run in different directions, and PORMAKE builds "
                "frameworks of parallel ones only"
            )
    # A framework repeats along its rods as often as the rods themselves,
    # unless several are wound around each other.
    basis = unimodular_basis(first)
    if basis is None or any(
        unimodular_basis(lattice) is None for lattice in lattices
    ):
        raise DecompositionError(
            f"its {kind} are interwoven with copies of themselves"
        )

    bundles = defaultdict(list)
    to_net = np.linalg.inv(basis @ network.basis)
    for edge in network.edges:
        image = np.rint(np.array(edge.cell) @ to_net).astype(int)[rank:]
        key = (*edge.ends, *image.tolist())
        back = (*edge.ends[::-1], *(-image).tolist())
        bundles[min(key, back)].append(edge)
    keys = sorted(bundles)
    return RodNet(
        network,
        rank,
        [key[:2] for key in keys],
        [key[2:] for key in keys],
        [bundles[key] for key in keys],
        basis,
    )


def blocks_of_rods(net, units, replacements=None):
    """Return the blocks for the net between rods or sheets.

    Parameters
    ----------
    net : RodNet
        The net between the blocks.
    units : list of (Unit, Member)
        The unit of every fragment.
    replacements : dict, optional
        Other blocks by the name of the unit whose place they take.

    Returns
    -------
    list
        The rods or sheets, then a linker or ``None`` for every edge.

    Raises
    ------
    DecompositionError
        If PORMAKE has no place for all linkers, with the reason.
    """
    chosen = replacements or {}
    vertices = [units[f][0] for f in net.network.vertices]
    blocks = [chosen.get(unit.name, unit.block) for unit in vertices]
    for bundle in net.bundles:
        linkers = {}
        for edge in bundle:
            if len(edge.steps) > 1:
                raise DecompositionError(
                    "several linkers follow each other between two of its "
                    "rods or sheets"
                )
            for step in edge.steps:
                unit = units[step.fragment][0]
                linkers[unit.name] = chosen.get(unit.name, unit.block)
        if len(linkers) > 1 or (
            linkers and not all(edge.steps for edge in bundle)
        ):
            raise DecompositionError(
                "different linkers join the same two rods or sheets, and "
                "PORMAKE places one kind only"
            )
        blocks += linkers.values() if linkers else [None]
    return blocks


def build_rods(crystal, net, units, seconds=None):
    """Build a framework of rods or sheets again.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    net : RodNet
        The net between the blocks.
    units : list of (Unit, Member)
        The unit of every fragment.
    seconds : float, optional
        Longest time for the search, unlimited by default.

    Returns
    -------
    list of Framework
        All arrangements in which the blocks fit together. Rods and sheets do
        not say which one the crystal has.

    Raises
    ------
    DecompositionError
        If they cannot be built, with the reason.
    """
    topology = net_between_rods(crystal, net, crystal.name)
    blocks = blocks_of_rods(net, units)
    try:
        return PeriodicBuilder().build_all(
            topology, blocks, wrap=False, seconds=seconds
        )
    except PeriodicBuildError as error:
        raise DecompositionError(f"PORMAKE cannot build it: {error}") from error


def net_between_rods(crystal, net, name):
    """Return the net between rods or sheets in the geometry of the crystal.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    net : RodNet
        The net between the blocks.
    name : str
        Name for messages.

    Returns
    -------
    Topology
        A layer in the plane of its first two cell vectors for rods, a chain
        along the third one for sheets.
    """
    return topology_from_graph(*place_rods(crystal, net), name)


def place_rods(crystal, net):
    """Return the net between rods or sheets with coordinates.

    Parameters
    ----------
    crystal, net
        See :func:`net_between_rods`.

    Returns
    -------
    graph : PeriodicGraph
        The net, repeating along ``a`` and ``b`` or along ``c``.
    cell : numpy.ndarray of shape (3, 3)
        Its cell, right-handed.
    positions : numpy.ndarray of shape (n, 3)
        Fractional coordinates of the rods or sheets.
    """
    network, rank = net.network, net.rank
    vectors = net.basis @ network.basis @ crystal.atoms.cell.array
    # A frame whose last axis runs along the rods, or across the sheets.
    if rank == 1:
        axis = vectors[0] / np.linalg.norm(vectors[0])
        side = vectors[1] - (vectors[1] @ axis) * axis
    else:
        axis = np.cross(vectors[0], vectors[1])
        axis /= np.linalg.norm(axis)
        side = vectors[0]
    side = side / np.linalg.norm(side)
    frame = np.array([side, np.cross(axis, side), axis])

    centers = []
    for f in network.vertices:
        shape = shape_of(crystal, network.part.fragments[f])
        center = shape.positions[shape.numbers == 0].mean(axis=0)
        centers.append(frame @ center)
    centers, vectors = np.array(centers), vectors @ frame.T
    if rank == 1:
        centers[:, 2] = 0.0
        cell = np.zeros((3, 3))
        cell[:2, :2] = vectors[1:, :2]
        cell[2, 2] = np.linalg.norm(vectors[0])
        if np.linalg.det(cell) < 0:
            # Look at the layer from the other side.
            cell[:2, 1] *= -1
            centers[:, 1] *= -1
        images = net.images
    else:
        centers[:, :2] = 0.0
        height = vectors[2, 2]
        cell = np.diag([_SPACING, _SPACING, abs(height)])
        images = [(int(np.sign(height)) * n,) for (n,) in net.images]
    full = np.zeros((len(images), 3), dtype=int)
    full[:, slice(0, 2) if rank == 1 else slice(2, 3)] = images
    graph = PeriodicGraph(len(centers), np.array(net.ends).reshape(-1, 2), full)
    return graph, cell, centers @ np.linalg.inv(cell)
