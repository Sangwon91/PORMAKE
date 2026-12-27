"""Frameworks of rods or sheets as a net of points, and how to build them.

A rod is infinite, and all linkers between the same two rods lead in the same
direction of the net. Shrinking every rod to a point leaves a layer, and shrinking
every sheet leaves a chain. This is the net that
:class:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder` starts from, and the one
that a framework of rods is named after. For frameworks without it see
:mod:`~pormake.decomposer.any_directions`.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..assembly.framework import Framework
from ..blocks.periodic_block import Block
from ..database.net_identity import topology_from_graph
from ..nets.periodic_graph import PeriodicGraph, lattice_basis, walk
from ..nets.topology import Topology
from ..rods_sheets.periodic_builder import PeriodicBuilder, PeriodicBuildError
from .crystal import Crystal
from .errors import DecompositionError
from .graph import unimodular_basis
from .network import NetEdge, Network
from .units import UnitCopy, shape_of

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
    groups : list of list of (int, array)
        Fragments at each projected vertex and their shifts in the free axes.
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

    network: Network
    rank: int
    groups: list[list[tuple[int, NDArray[np.int64]]]]
    ends: list[tuple[int, int]]
    images: list[tuple[int, ...]]
    bundles: list[list[NetEdge]]
    basis: NDArray[np.int64]

    @property
    def vertices(self) -> list[int]:
        """One representative fragment for each projected vertex."""
        return [group[0][0] for group in self.groups]

    @property
    def graph(self) -> PeriodicGraph:
        """PeriodicGraph: Vertices and edges without coordinates."""
        images = np.zeros((len(self.images), 3), dtype=int)
        free = 3 - self.rank
        images[:, :free] = np.array(self.images).reshape(-1, free)
        ends = np.array(self.ends).reshape(-1, 2)
        return PeriodicGraph(len(self.groups), ends, images)


def shrink(network: Network, units: Sequence[UnitCopy] = ()) -> RodNet:
    """Return the net between the rods or sheets of a framework.

    Parameters
    ----------
    network : Network
        The net of a framework with rods or sheets among its vertices.
    units : sequence, optional
        Which fragments are copies of one unit, for mixed nets.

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
    # Only the endless blocks constrain the directions to project out.
    ranks = {fragment.rank for fragment in fragments if fragment.rank}
    if len(ranks) > 1:
        what = " and ".join(
            ("units that do not repeat", "rods", "sheets")[rank]
            for rank in sorted(ranks, reverse=True)
        )
        raise DecompositionError(
            f"it joins {what}, which leave no net of points"
        )
    (rank,) = ranks
    kind = {1: "rods", 2: "sheets"}[rank]
    if network.rank != 3:
        raise DecompositionError(
            f"its {kind} are joined into a structure that repeats in only "
            f"{network.rank} directions"
        )
    inverse = np.linalg.inv(network.basis)
    lattices = [
        np.rint(np.array(fragment.lattice) @ inverse).astype(int)
        for fragment in fragments
        if fragment.rank
    ]
    first = lattices[0]
    for lattice in lattices:
        together = np.vstack([first, lattice])
        if np.linalg.matrix_rank(together) > rank:
            raise DecompositionError(
                f"its {kind} run in different directions, so that they leave no "
                "net of points"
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

    to_net = np.linalg.inv(basis @ network.basis)
    cells = np.array([edge.cell for edge in network.edges])
    images = np.rint(cells @ to_net).astype(np.int64)[:, rank:]
    mixed = any(not f.rank for f in fragments)
    net = _project(network, rank, basis, images, units if mixed else ())
    if mixed and len(lattice_basis(walk(net.graph)[2])) != 3 - rank:
        raise DecompositionError(
            f"the net between the {kind} repeats in too few directions"
        )
    return net


def _copies(
    network: Network, images: NDArray[np.int64], units: Sequence[UnitCopy]
) -> tuple[list[int], NDArray[np.int64]]:
    """Group copies of a finite unit held by the same periodic neighbours.

    Give each list of neighbours a common origin, the first neighbour's
    image. Keep the shifts so the centres and edges use the same images.
    """
    vertices = network.vertices
    shifts = np.zeros((len(vertices), images.shape[1]), dtype=np.int64)
    first = list(range(len(vertices)))
    if not units:
        return first, shifts
    around = defaultdict(list)
    for edge, image in zip(network.edges, images, strict=True):
        i, j = edge.ends
        linkers = tuple(units[s.fragment][0].name for s in edge.steps)
        widths = tuple(map(len, edge.bonds))
        around[i].append((j, tuple(image), linkers, widths))
        around[j].append((i, tuple(-image), linkers[::-1], widths[::-1]))
    seen = {}
    for i, f in enumerate(vertices):
        unit = units[f][0]
        if (
            unit.is_periodic
            or not around[i]
            or any(not units[vertices[j]][0].is_periodic for j, *_ in around[i])
        ):
            continue
        neighbours = sorted(around[i])
        shifts[i] = neighbours[0][1]
        key = tuple(
            (j, tuple(image - shifts[i]), linkers, widths)
            for j, image, linkers, widths in neighbours
        )
        first[i] = seen.setdefault((unit, key), i)
    return first, shifts[first] - shifts


def _project(
    network: Network,
    rank: int,
    basis: NDArray[np.int64],
    images: NDArray[np.int64],
    units: Sequence[UnitCopy],
) -> RodNet:
    """Forget translations along the blocks, retaining every distinct pair."""
    bundles = defaultdict(list)
    first, shifts = _copies(network, images, units)
    indices: dict[int, int] = {}
    numbers = [indices.setdefault(i, len(indices)) for i in first]
    groups: list[list[tuple[int, NDArray[np.int64]]]] = [[] for _ in indices]
    for k, f in enumerate(network.vertices):
        groups[numbers[k]].append((f, shifts[k]))
    for edge, translation in zip(network.edges, images, strict=True):
        i, j = edge.ends
        image = translation + shifts[i] - shifts[j]
        a, b = numbers[i], numbers[j]
        if a == b and not image.any():
            raise DecompositionError(
                "a unit joins its own copy along the period of a block, so "
                "that the projected edge has zero length"
            )
        key = (a, b, *image.tolist())
        back = (b, a, *(-image).tolist())
        bundles[min(key, back)].append(edge)
    keys = sorted(bundles)
    return RodNet(
        network,
        rank,
        groups,
        [(key[0], key[1]) for key in keys],
        [key[2:] for key in keys],
        [bundles[key] for key in keys],
        basis,
    )


def blocks_of_rods(
    net: RodNet, units: Sequence[UnitCopy]
) -> list[Block | None]:
    """Return the blocks for the net between rods or sheets.

    Parameters
    ----------
    net : RodNet
        The net between the blocks.
    units : list of (Unit, Member)
        The unit of every fragment.

    Returns
    -------
    list
        The rods or sheets, then a linker or ``None`` for every edge.

    Raises
    ------
    DecompositionError
        If PORMAKE has no place for all linkers, with the reason.
    """
    blocks: list[Block | None] = [units[f][0].block for f in net.vertices]
    for bundle in net.bundles:
        linkers = {}
        for edge in bundle:
            if len(edge.steps) > 1:
                raise DecompositionError(
                    "several linkers are connected in series between two of "
                    "its rods or sheets"
                )
            for step in edge.steps:
                unit = units[step.fragment][0]
                linkers[unit.name] = unit.block
        if len(linkers) > 1 or (
            linkers and not all(edge.steps for edge in bundle)
        ):
            raise DecompositionError(
                "different linkers join the same two rods or sheets, and "
                "PORMAKE places one kind only"
            )
        blocks += linkers.values() if linkers else [None]
    return blocks


def build_rods(
    crystal: Crystal,
    net: RodNet,
    units: Sequence[UnitCopy],
    seconds: float | None = None,
) -> list[Framework]:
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
            topology,
            blocks,
            wrap=False,
            seconds=seconds,
            # The cell is that of the crystal.
            max_enlarged_atoms=0,
        )
    except PeriodicBuildError as error:
        raise DecompositionError(f"PORMAKE cannot build it: {error}") from error


def net_between_rods(crystal: Crystal, net: RodNet, name: str) -> Topology:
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


def place_rods(
    crystal: Crystal, net: RodNet
) -> tuple[PeriodicGraph, NDArray[np.float64], NDArray[np.float64]]:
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

    places = []
    for group in net.groups:
        copies = []
        for f, shift in group:
            shape = shape_of(crystal, network.part.fragments[f])
            center = shape.positions[shape.numbers == 0].mean(axis=0)
            copies.append(frame @ (center + shift @ vectors[rank:]))
        places.append(np.mean(copies, axis=0))
    centers, vectors = np.array(places), vectors @ frame.T
    images = net.images
    if rank == 1:
        centers[:, 2] = 0.0
        cell = np.zeros((3, 3))
        cell[:2, :2] = vectors[1:, :2]
        cell[2, 2] = np.linalg.norm(vectors[0])
        if np.linalg.det(cell) < 0:
            # Look at the layer from the other side.
            cell[:2, 1] *= -1
            centers[:, 1] *= -1
    else:
        centers[:, :2] = 0.0
        height = vectors[2, 2]
        cell = np.diag([_SPACING, _SPACING, abs(height)])
        images = [(int(np.sign(height)) * n,) for (n,) in net.images]
    full = np.zeros((len(images), 3), dtype=int)
    full[:, slice(0, 2) if rank == 1 else slice(2, 3)] = images
    graph = PeriodicGraph(len(centers), np.array(net.ends).reshape(-1, 2), full)
    return graph, cell, centers @ np.linalg.inv(cell)
