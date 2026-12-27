"""Build a framework again from the parts that were found in it.

The blocks are the representative copies of the units, so the result differs from
the crystal by what these copies and the net do not say. It is built by
:class:`~pormake.assembly.builder.Builder` and
:class:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder` as any other framework.
"""

import logging
from collections import defaultdict
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import ase
import numpy as np
from numpy.typing import NDArray

from ..assembly.builder import Builder
from ..assembly.framework import Framework
from ..assembly.scaler import Scaler
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block
from ..database.graph_placement import place
from ..database.net_identity import Correspondence, topology_from_graph
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from ..platform.log import logger
from .comparison import Periodic
from .crystal import Crystal
from .crystal_scaler import CrystalScaler
from .errors import DecompositionError
from .graph import HOME, add, subtract
from .matching import Colors
from .network import NetEdge, Network
from .units import (
    Fragment,
    Member,
    Unit,
    UnitCopy,
    block_of,
    finite,
    shape_of,
    sort_by_shape,
)

# Length (angstrom) of the cell vectors along which a layer does not repeat.
_SPACING = 20.0


@contextmanager
def without_messages() -> Generator[None]:
    """Hold back what PORMAKE prints about a build that somebody else judges."""

    def stop(_record: logging.LogRecord) -> bool:
        return False

    logger.addFilter(stop)
    try:
        yield
    finally:
        logger.removeFilter(stop)


@dataclass(frozen=True, eq=False)
class Slot:
    """A block at its place in a net.

    Attributes
    ----------
    block : BuildingBlock or None
        The block, mirrored if the copy in the crystal is. ``None`` for edges
        without a linker.
    permutation : numpy.ndarray of int or None
        Connection point for every neighbor of the slot, ``None`` to leave the
        choice to the builder.
    atoms : numpy.ndarray of int
        Atoms of the crystal in the order of the atoms of the block.
    """

    block: BuildingBlock | None
    permutation: NDArray[np.int64] | None
    atoms: NDArray[np.int64]


_EMPTY = Slot(None, None, np.zeros(0, dtype=int))


def fill_slots(
    crystal: Crystal,
    network: Network,
    units: Sequence[UnitCopy],
    replacements: Mapping[str, Block] | None = None,
) -> list[Slot]:
    """Return the block for every slot of a net without rods and sheets.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    network : Network
        The net of one framework.
    units : list of (Unit, Member)
        The unit of every fragment.
    replacements : dict, optional
        Other blocks by the name of the unit whose place they take.

    Returns
    -------
    list of Slot
        First the vertices, then the edges.

    Raises
    ------
    DecompositionError
        If a new block cannot take the place of a unit, with the reason.
    """
    chosen = replacements or {}
    neighbors: list[list[int]] = [[] for _ in network.vertices]
    for edge in network.edges:
        for v, end in zip(
            edge.ends, (edge.bonds[0][0][0], edge.bonds[-1][0][1]), strict=True
        ):
            fragment = network.part.fragments[network.vertices[v]]
            neighbors[v].append(fragment.point_of[end])
    slots = []
    for number, points in zip(network.vertices, neighbors, strict=True):
        slots.append(_slot(*units[number], points, chosen))
    chains = _chains(crystal, network)
    for number, edge in enumerate(network.edges):
        if not edge.steps:
            slots.append(_EMPTY)
        elif len(edge.steps) == 1:
            f = edge.steps[0].fragment
            point = network.part.fragments[f].point_of
            points = [point[edge.bonds[0][0][1]], point[edge.bonds[1][0][0]]]
            slots.append(_slot(*units[f], points, chosen))
        else:
            for step in edge.steps:
                if (name := units[step.fragment][0].name) in chosen:
                    raise DecompositionError(
                        f"{name} is a part of a chain of linkers, which "
                        "cannot be exchanged one by one"
                    )
            block, member = chains[number]
            slots.append(_with_joints(block, member, [0, 1]))
    return slots


def _slot(
    unit: Unit,
    member: Member,
    joints: list[int],
    replacements: Mapping[str, Block],
) -> Slot:
    """Return the block of a unit, or the one that takes its place."""
    new = replacements.get(unit.name)
    if new is None:
        return _with_joints(finite(unit.block), member, joints)
    block = finite(new)
    if block.n_connection_points != len(joints):
        raise DecompositionError(
            f"{unit.name} has {len(joints)} connection points and "
            f"{block.name} has {block.n_connection_points}"
        )
    return Slot(block, None, np.zeros(0, dtype=int))


def _with_joints(
    block: BuildingBlock, member: Member, joints: list[int]
) -> Slot:
    """Return a block with one connection point per neighbor.

    Parameters
    ----------
    block : BuildingBlock
        The block of the unit.
    member : Member
        The copy of the unit at this place.
    joints : list of int
        Point of the fragment towards each neighbor, in slot order.
    """
    if member.is_mirrored:
        block = block.make_chiral_building_block()
    return Slot(block, np.argsort(member.points)[joints], member.atoms)


def _chains(
    crystal: Crystal, network: Network
) -> dict[int, tuple[BuildingBlock, Member]]:
    """Return blocks for the edges that lead through several linkers.

    Returns
    -------
    dict
        Maps the number of the edge to the block and the member. The ends of
        the first joint come before those of the last one.
    """
    groups, colors = defaultdict(list), Colors()
    for number, edge in enumerate(network.edges):
        if len(edge.steps) < 2:
            continue
        fragments = [network.part.fragments[s.fragment] for s in edge.steps]
        ends = [fragments[0].ends[pair[1]] for pair in edge.bonds[0]]
        ends += [fragments[-1].ends[pair[0]] for pair in edge.bonds[-1]]
        whole = Fragment(
            tuple(i for fragment in fragments for i in fragment.atoms),
            tuple(
                add(cell, step.cell)
                for fragment, step in zip(fragments, edge.steps, strict=True)
                for cell in fragment.cells
            ),
            (),
            tuple(ends),
            grouped=(0,) * len(edge.bonds[0]) + (1,) * len(edge.bonds[-1]),
        )
        shape = colors.paint(shape_of(crystal, whole))
        groups[shape.signature].append((0, number, shape, whole.atoms))
    return {
        member.fragment: (finite(block_of("chain", shape)), member)
        for copies in groups.values()
        for shape, members in sort_by_shape(copies)
        for member in members
    }


def place_vertices(
    crystal: Crystal, network: Network
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return where the vertices of a net lie in the crystal.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    network : Network
        The net of one framework.

    Returns
    -------
    cell : numpy.ndarray of shape (3, 3)
        Cell of the framework, right-handed. A layer has room above it.
    positions : numpy.ndarray of shape (n, 3)
        Fractional coordinates of the centers of the connection points.
    """
    points: list[list[list[int]]] = [[] for _ in network.vertices]
    for edge in network.edges:
        for v, pairs, side in (
            (edge.ends[0], edge.bonds[0], 0),
            (edge.ends[1], edge.bonds[-1], 1),
        ):
            points[v].append([pair[side] for pair in pairs])
    centers = []
    for fragment, joints in zip(network.vertices, points, strict=True):
        shape = shape_of(
            crystal, network.part.fragments[fragment], per_bond=True
        )
        ends = shape.positions[shape.numbers == 0]
        centers.append(np.mean([ends[j].mean(axis=0) for j in joints], axis=0))
    cell = network.basis @ cell_of(crystal.atoms)
    if network.rank == 2:
        normal = np.cross(cell[0], cell[1])
        cell[2] = _SPACING * normal / np.linalg.norm(normal)
    return cell, np.array(centers) @ np.linalg.inv(cell)


def net_of_crystal(crystal: Crystal, network: Network, name: str) -> Topology:
    """Return the net of a framework in the geometry of the crystal.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    network : Network
        The net of one framework, without parallel edges.
    name : str
        Name for messages.

    Returns
    -------
    Topology
        Its slots are the vertices and then the edges of the network.
    """
    return topology_from_graph(
        network.graph, *place_vertices(crystal, network), name
    )


def with_single_edges(network: Network) -> Network:
    """Make vertices of linkers that join the same two nodes.

    A topology has one slot for all edges between the same two vertices.

    Parameters
    ----------
    network : Network
        The net of one framework.

    Returns
    -------
    Network
        The same framework. No two edges have the same ends and the same cell.

    Raises
    ------
    DecompositionError
        If nodes are bonded directly and through a linker at the same time in
        a way that no topology describes.
    """
    groups = defaultdict(list)
    for edge in network.edges:
        back = (*edge.ends[::-1], *subtract(HOME, edge.cell))
        groups[min((*edge.ends, *edge.cell), back)].append(edge)
    if all(len(edges) == 1 for edges in groups.values()):
        return network
    vertices, edges = list(network.vertices), []
    for group in groups.values():
        direct = [edge for edge in group if not edge.steps]
        if len(direct) > 1:
            raise DecompositionError(
                "two of its nodes are bonded directly in several places"
            )
        if len(group) == 1:
            edges += group
            continue
        edges += direct
        for edge in group:
            here, cell = edge.ends[0], HOME
            for step, bonds in zip(edge.steps, edge.bonds, strict=False):
                vertices.append(step.fragment)
                there = len(vertices) - 1
                edges.append(
                    NetEdge(
                        (here, there),
                        subtract(step.cell, cell),
                        (),
                        (bonds,),
                    )
                )
                here, cell = there, step.cell
            if edge.steps:
                edges.append(
                    NetEdge(
                        (here, edge.ends[1]),
                        subtract(edge.cell, cell),
                        (),
                        (edge.bonds[-1],),
                    )
                )
    return Network(network.part, vertices, edges, network.basis)


def crystal_of(
    crystal: Crystal, network: Network
) -> tuple[Periodic, NDArray[np.int64]]:
    """Return the atoms of one framework in its own cell.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    network : Network
        The net of the framework.

    Returns
    -------
    framework : Periodic
        Its atoms as one connected piece.
    atoms : numpy.ndarray of int
        Their numbers in the crystal.
    """
    cell = cell_of(crystal.atoms)
    atoms = np.array(sorted(network.part.piece.cells))
    cells = np.array([network.part.piece.cells[i] for i in atoms.tolist()])
    return Periodic(
        crystal.atoms.numbers[atoms],
        crystal.atoms.positions[atoms] + cells @ cell,
        (network.basis @ cell)[: network.rank],
    ), atoms


def ideal_net(
    network: Network,
    topology: Topology,
    correspondence: Correspondence,
    name: str,
) -> Topology:
    """Return the net of a framework in the regular geometry of a known one.

    The regular net is described by the vertices, edges and cell vectors of the
    framework, however many cells of the known net that takes. Every unit so has
    a slot of its own, and its connection points keep their neighbors.

    Parameters
    ----------
    network : Network
        The net of one framework, without parallel edges.
    topology : Topology
        The known net.
    correspondence : Correspondence
        How the framework lies on it.
    name : str
        Name for messages.

    Returns
    -------
    Topology
        Its slots are the vertices and then the edges of the network.
    """
    k = network.rank
    known = topology.atoms.cell.array
    # The same translations, first in one lattice and then in the other one.
    cell = np.linalg.inv(np.asarray(correspondence.periods)[:, :k]) @ (
        np.asarray(correspondence.slot_periods) @ known
    )
    if k == 2:
        normal = np.cross(*cell)
        cell = np.vstack([cell, known[2, 2] * normal / np.linalg.norm(normal)])
    places = correspondence.by_vertex
    places_in_known = topology.atoms.get_scaled_positions(wrap=False)
    positions = (places_in_known[places.slots] + places.slot_cells) @ known
    fractional = np.empty((len(network.vertices), 3))
    fractional[places.elements] = positions @ np.linalg.inv(cell) - places.cells
    if np.linalg.det(cell) < 0:
        # The framework is the mirror image of the known net.
        cell = -cell
    return topology_from_graph(network.graph, cell, fractional, name)


def drawn_net(network: Network, name: str) -> Topology:
    """Return the net of a framework, drawn from its connections alone.

    Nothing but the bonds between the units is taken from the crystal: every
    vertex is at the center of its neighbors, and the edges point in all
    directions evenly.

    Parameters
    ----------
    network : Network
        The net of one framework, without parallel edges.
    name : str
        Name for messages.

    Returns
    -------
    Topology
        Its slots are the vertices and then the edges of the network. It has
        the cell vectors of the network and the hand of the crystal.

    Raises
    ------
    ValueError
        If some vertices cannot be kept apart.
    """
    basis, cell, positions = place(network.graph)
    # Back to the lattice vectors of the framework.
    cell = np.linalg.inv(basis) @ cell
    return topology_from_graph(network.graph, cell, positions @ basis, name)


class _Rebuilder(Builder):
    """Builds with blocks whose hand is known.

    Usually a block that nearly equals its mirror image is placed as the one of
    the two that suits its neighbors better. The crystal has answered that.
    """

    keeps_given_hands = True


def build_from_slots(
    topology: Topology,
    slots: Sequence[Slot],
    originals: Sequence[Slot] | None = None,
    *,
    settle: bool = True,
) -> Framework:
    """Build with given blocks on a net made from the framework.

    Parameters
    ----------
    topology : Topology
        From :func:`net_of_crystal`, :func:`ideal_net` or :func:`drawn_net`.
    slots : list of Slot
        The block for each of its slots.
    originals : list of Slot, optional
        The blocks of the crystal. If they are given, the lengths and angles
        of the net are those of the crystal, but for what other blocks change.
        If not, they follow from the blocks alone.
    settle : bool, optional
        Whether the blocks may settle in the end. With the original blocks
        the cell stays as measured.

    Returns
    -------
    Framework
        The result with all bonds, not wrapped into the unit cell.

    Raises
    ------
    DecompositionError
        If the blocks do not suit the net, with the reason.
    """
    scaler = Scaler()
    if originals:
        # The builder chooses the permutations of new blocks.
        is_kept = [slot.permutation is not None for slot in slots]
        scaler = CrystalScaler(
            [slot.block for slot in originals],
            [slot.permutation for slot in originals],
            is_kept,
        )
    try:
        framework: Framework = _Rebuilder(scaler=scaler).build(
            topology,
            [slot.block for slot in slots],
            permutations={
                k: slot.permutation
                for k, slot in enumerate(slots)
                if slot.permutation is not None
            },
            wrap=False,
            settle=settle,
            # A crystal has a cell of its own.
            max_enlarged_atoms=0,
        )
    except ValueError as error:
        raise DecompositionError(f"PORMAKE cannot build it: {error}") from error
    return framework


def build_again(
    topology: Topology,
    slots: Sequence[Slot],
    *,
    keep_cell: bool,
    settle: bool = False,
) -> tuple[Framework, NDArray[np.int64]]:
    """Build with the blocks of the crystal.

    Parameters
    ----------
    topology, slots
        See :func:`build_from_slots`. No block is exchanged.
    keep_cell : bool
        Whether the net keeps the lengths and angles that it has.
    settle : bool, optional
        Whether the blocks may move to where the bonds between them are best.
        In the measured cell, joints with several bonds always settle. Their
        midpoints alone do not tell how the blocks lean.

    Returns
    -------
    framework : Framework
        The result, not wrapped into the unit cell.
    atoms : numpy.ndarray of int
        For every atom the one of the crystal that it stands for.
    """
    if keep_cell and any(
        slot.block is not None and slot.block.has_several_bonds
        for slot in slots
    ):
        settle = True
    with without_messages():
        framework = build_from_slots(
            topology, slots, slots if keep_cell else None, settle=settle
        )
    return framework, np.concatenate([slot.atoms for slot in slots])


def as_periodic(
    atoms: ase.Atoms, rank: int, chosen: NDArray[np.int64] | None = None
) -> Periodic:
    """Return the atoms of a structure for a comparison.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure. A layer repeats along its first two cell vectors.
    rank : int
        Number of directions in which it repeats.
    chosen : numpy.ndarray of int, optional
        Atoms to take, all by default.

    Returns
    -------
    Periodic
        Elements, positions and lattice.
    """
    taken = slice(None) if chosen is None else chosen
    return Periodic(
        atoms.numbers[taken], atoms.positions[taken], cell_of(atoms)[:rank]
    )
