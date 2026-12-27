"""Build a framework again from the parts that were found in it.

The blocks are the representative copies of the units, so the result differs from
the crystal by what these copies and the net do not say. It is built by
:class:`~pormake.assembly.builder.Builder` and
:class:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder` as any other framework.
"""

import logging
from collections import defaultdict
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import pairwise

import ase
import numpy as np
from numpy.typing import NDArray

from ..assembly.builder import Builder
from ..assembly.edge_ends import resolve_edge_ends
from ..assembly.framework import Framework
from ..assembly.scaler import Scaler
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block
from ..database.net_identity import Correspondence, topology_from_graph
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from ..platform.log import logger
from .closing import Contact, close_contacts
from .comparison import Periodic
from .crystal import Crystal
from .crystal_scaler import CrystalScaler
from .errors import DecompositionError
from .graph import HOME, Cell, add, subtract
from .matching import Colors, fit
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
    holders : list of list of int
        For every neighbor the atoms of the block that are bonded to it, the
        one that holds the connection point first. Empty if every neighbor has
        one bond.
    points : list of numpy.ndarray of shape (k, 3)
        For every neighbor the connection points that were joined to one, in
        the same order as the atoms that hold them.
    """

    block: BuildingBlock | None
    permutation: NDArray[np.int64] | None
    atoms: NDArray[np.int64]
    holders: list[list[int]] = field(default_factory=list)
    points: list[NDArray[np.float64]] = field(default_factory=list)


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
    neighbors: list[list[list[int]]] = [[] for _ in network.vertices]
    for edge in network.edges:
        neighbors[edge.ends[0]].append([pair[0] for pair in edge.bonds[0]])
        neighbors[edge.ends[1]].append([pair[1] for pair in edge.bonds[-1]])
    slots = []
    for fragment, joints in zip(network.vertices, neighbors, strict=True):
        slots.append(_slot(*units[fragment], joints, chosen))
    chains = _chains(crystal, network)
    for number, edge in enumerate(network.edges):
        if not edge.steps:
            slots.append(_EMPTY)
        elif len(edge.steps) == 1:
            joints = [
                [pair[1] for pair in edge.bonds[0]],
                [pair[0] for pair in edge.bonds[1]],
            ]
            slots.append(_slot(*units[edge.steps[0].fragment], joints, chosen))
        else:
            for step in edge.steps:
                if (name := units[step.fragment][0].name) in chosen:
                    raise DecompositionError(
                        f"{name} is a part of a chain of linkers, which "
                        "cannot be exchanged one by one"
                    )
            n_first, n_last = len(edge.bonds[0]), len(edge.bonds[-1])
            points = list(range(n_first + n_last))
            joints = [points[:n_first], points[n_first:]]
            block, member = chains[number]
            slots.append(_with_joints(block, member, joints))
    return slots


def _slot(
    unit: Unit,
    member: Member,
    joints: list[list[int]],
    replacements: Mapping[str, Block],
) -> Slot:
    """Return the block of a unit, or the one that takes its place."""
    new = replacements.get(unit.name)
    if new is None:
        return _with_joints(finite(unit.block), member, joints)
    block = finite(new)
    if any(len(joint) > 1 for joint in joints):
        raise DecompositionError(
            f"{unit.name} is joined to a neighbor by several bonds at a time, "
            "and a new block would need the same"
        )
    if block.n_connection_points != len(joints):
        raise DecompositionError(
            f"{unit.name} has {len(joints)} connection points and "
            f"{block.name} has {block.n_connection_points}"
        )
    return Slot(block, None, np.zeros(0, dtype=int))


def _with_joints(
    block: BuildingBlock, member: Member, joints: list[list[int]]
) -> Slot:
    """Return a block with one connection point per neighbor.

    Parameters
    ----------
    block : BuildingBlock
        The block of the unit.
    member : Member
        The copy of the unit at this place.
    joints : list of list of int
        For every neighbor the ends of this copy that lead to it.
    """
    # From the ends of the copy to the connection points of the block.
    point_of = np.argsort(member.points)
    joints = [point_of[joint].tolist() for joint in joints]
    if member.is_mirrored:
        block = block.make_chiral_building_block()
    if all(len(joint) == 1 for joint in joints):
        permutation = np.array([joint[0] for joint in joints])
        return Slot(block, permutation, member.atoms)
    points = [block.connection_points[joint] for joint in joints]
    block, holders = _with_joined_points(block, joints)
    return Slot(block, np.arange(len(joints)), member.atoms, holders, points)


def _with_joined_points(
    block: BuildingBlock, joints: Sequence[Sequence[int]]
) -> tuple[BuildingBlock, list[list[int]]]:
    """Return a block in which several connection points became one.

    Returns
    -------
    block : BuildingBlock
        Its connection points are in the order of ``joints``, each at the mean
        of those it replaces.
    holders : list of list of int
        For every connection point the atoms that held those it replaces.
    """
    atoms = block.atoms
    real = np.flatnonzero(atoms.numbers)
    index = {int(i): k for k, i in enumerate(real)}
    attached = block.attached_atoms
    kept = [
        (index[i], index[j], kind)
        for (i, j), kind in zip(
            block.bonds.tolist(), block.bond_types, strict=True
        )
        if i in index and j in index
    ]
    holders = [[index[int(attached[p])] for p in joint] for joint in joints]
    points = [block.connection_points[joint].mean(axis=0) for joint in joints]
    merged_atoms = ase.Atoms(
        numbers=np.append(atoms.numbers[real], [0] * len(joints)),
        positions=np.vstack([atoms.positions[real], *points]),
    )
    bonds = [(i, j) for i, j, _ in kept]
    bonds += [(atom[0], len(real) + k) for k, atom in enumerate(holders)]
    types = [kind for *_, kind in kept] + ["S"] * len(joints)
    # Atoms that only hold a further bond look as if they had none.
    with without_messages():
        merged = BuildingBlock.from_atoms(
            merged_atoms, block.name, np.array(bonds, dtype=int), types
        )
    return merged, holders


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
        shape = shape_of(crystal, network.part.fragments[fragment])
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
        From :func:`net_of_crystal` or :func:`ideal_net`.
    slots : list of Slot
        The block for each of its slots.
    originals : list of Slot, optional
        The blocks of the crystal. If they are given, the lengths and angles
        of the net are those of the crystal, but for what other blocks change.
        If not, they follow from the blocks alone.
    settle : bool, optional
        Whether the blocks may settle in the end. They never do if the lengths
        and angles are those of the crystal.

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
    has_wide_joints = any(slot.holders for slot in slots)
    try:
        # The builder measures joints of several bonds before they are closed.
        with without_messages() if has_wide_joints else nullcontext():
            framework: Framework = _Rebuilder(scaler=scaler).build(
                topology,
                [slot.block for slot in slots],
                permutations={
                    k: slot.permutation
                    for k, slot in enumerate(slots)
                    if slot.permutation is not None
                },
                wrap=False,
                # The ends of joints of several bonds meet only later.
                settle=settle and not has_wide_joints,
                # A crystal has a cell of its own.
                max_enlarged_atoms=0,
            )
    except ValueError as error:
        raise DecompositionError(f"PORMAKE cannot build it: {error}") from error
    if has_wide_joints:
        _close_wide_joints(framework, slots)
        _add_further_bonds(framework, slots)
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
        Whether the blocks may move to where the bonds between them are best. By
        default they stay where the net puts them.

    Returns
    -------
    framework : Framework
        The result, not wrapped into the unit cell.
    atoms : numpy.ndarray of int
        For every atom the one of the crystal that it stands for.
    """
    with without_messages():
        framework = build_from_slots(
            topology, slots, slots if keep_cell else None, settle=settle
        )
    return framework, np.concatenate([slot.atoms for slot in slots])


def _close_wide_joints(framework: Framework, slots: Sequence[Slot]) -> None:
    """Move the blocks until the ends of all their bonds meet.

    The builder has only seen the middle of each joint.
    """
    located = framework.info["located_bbs"]
    permutations = framework.info["permutations"]
    bodies: list[NDArray[np.float64]] = []
    ranges: list[list[list[int]]] = []
    for slot, block, permutation in zip(
        slots, located, permutations, strict=True
    ):
        if slot.block is None:
            bodies.append(np.zeros((1, 3)))
            ranges.append([])
            continue
        # The points of every joint, one per row.
        joints = list(block.connection_points[permutation][:, np.newaxis])
        if slot.points:
            matrix, shift = fit(
                slot.block.atoms.positions, block.atoms.positions
            )
            joints = [points @ matrix + shift for points in slot.points]
        stops = np.cumsum([0, *map(len, joints)]).tolist()
        bodies.append(np.vstack(joints))
        ranges.append([list(range(*pair)) for pair in pairwise(stops)])

    cell, contacts = cell_of(framework.atoms), []
    for edge in resolve_edge_ends(framework.info["topology"]):
        (first, second), (a, b) = edge.nodes, edge.connections
        image = np.array(edge.image) @ cell
        ends = ranges[first][a], ranges[second][b]
        linker = ranges[edge.slot]
        if linker:
            home = np.zeros(3)
            contacts += [
                Contact((edge.slot, first), (linker[0], ends[0]), home),
                Contact((edge.slot, second), (linker[1], ends[1]), image),
            ]
        else:
            contacts.append(Contact((first, second), ends, image))

    offsets = np.cumsum([0, *(len(slot.atoms) for slot in slots)]).tolist()
    for block, (matrix, shift), (low, high) in zip(
        located,
        close_contacts(bodies, contacts),
        pairwise(offsets),
        strict=True,
    ):
        if block is None:
            continue
        block.atoms.positions = block.atoms.positions @ matrix + shift
        inside = slice(low, high)
        framework.atoms.positions[inside] = (
            framework.atoms.positions[inside] @ matrix + shift
        )


def _add_further_bonds(framework: Framework, slots: Sequence[Slot]) -> None:
    """Add the bonds of joints that consist of more than one."""
    sizes = [len(slot.atoms) for slot in slots]
    offsets = np.cumsum([0, *sizes]).tolist()

    def holders(slot: int, connection: int) -> list[int]:
        """Return the atoms at a joint, numbered as in the framework."""
        return [offsets[slot] + a for a in slots[slot].holders[connection]]

    bonds: list[tuple[int, int]] = []
    images: list[Cell] = []
    for edge in resolve_edge_ends(framework.info["topology"]):
        first, second = (
            holders(node, connection) if slots[node].holders else []
            for node, connection in zip(
                edge.nodes, edge.connections, strict=True
            )
        )
        if slots[edge.slot].block is None:
            joints = [(first, second, edge.image)]
        elif slots[edge.slot].holders:
            joints = [
                (holders(edge.slot, 0), first, (0, 0, 0)),
                (holders(edge.slot, 1), second, edge.image),
            ]
        else:
            continue
        for ours, theirs, image in joints:
            pairs = list(zip(ours, theirs, strict=False))[1:]
            bonds += pairs
            images += [image] * len(pairs)
    if bonds:
        before: NDArray[np.int64] | None = framework.bond_images
        if before is None:
            raise ValueError("The framework does not tell the images of bonds.")
        # A framework guesses the images of bonds that were added.
        all_images = np.vstack([before, np.array(images)])
        framework.bonds = np.vstack([framework.bonds, np.array(bonds)])
        framework.bond_images = all_images
        framework.bond_types += ["S"] * len(bonds)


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
