"""Build a framework again from the parts that were found in it.

The blocks are the representative copies of the units, so the result differs from
the crystal by what these copies and the net do not say. It is built by
:class:`~pormake.builder.Builder` and
:class:`~pormake.periodic_builder.PeriodicBuilder` as any other framework.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import ase
import numpy as np

from ..builder import Builder
from ..building_block import BuildingBlock
from ..edge_ends import resolve_edge_ends
from .comparison import Periodic
from .errors import DecompositionError
from .graph import HOME, add, subtract
from .matching import Colors
from .network import NetEdge, Network, topology_from_graph
from .units import Fragment, block_of, shape_of, sort_by_shape

# Length (angstrom) of the cell vectors along which a layer does not repeat.
_SPACING = 20.0

# Largest structure that is built on an ideal net in a larger cell than needed.
MAX_IDEAL_ATOMS = 5000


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
    """

    block: object
    permutation: object
    atoms: np.ndarray
    holders: list = field(default_factory=list)


_EMPTY = Slot(None, None, np.zeros(0, dtype=int))


def fill_slots(crystal, network, units, replacements=None):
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
    neighbors = [[] for _ in network.vertices]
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


def _slot(unit, member, joints, replacements):
    """Return the block of a unit, or the one that takes its place."""
    block = replacements.get(unit.name)
    if block is None:
        return _with_joints(unit.block, member, joints)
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


def _with_joints(block, member, joints):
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
    points = np.argsort(member.points)
    joints = [points[joint].tolist() for joint in joints]
    if member.is_mirrored:
        block = block.make_chiral_building_block()
    if all(len(joint) == 1 for joint in joints):
        permutation = np.array([joint[0] for joint in joints])
        return Slot(block, permutation, member.atoms)
    block, holders = _with_joined_points(block, joints)
    return Slot(block, np.arange(len(joints)), member.atoms, holders)


def _with_joined_points(block, joints):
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
    merged = ase.Atoms(
        numbers=np.append(atoms.numbers[real], [0] * len(joints)),
        positions=np.vstack([atoms.positions[real], *points]),
    )
    bonds = [(i, j) for i, j, _ in kept]
    bonds += [(atom[0], len(real) + k) for k, atom in enumerate(holders)]
    types = [kind for *_, kind in kept] + ["S"] * len(joints)
    return BuildingBlock.from_atoms(block.name, merged, bonds, types), holders


def _chains(crystal, network):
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
        member.fragment: (block_of("chain", shape), member)
        for copies in groups.values()
        for shape, members in sort_by_shape(copies)
        for member in members
    }


def place_vertices(crystal, network):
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
    points = [[] for _ in network.vertices]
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
    cell = network.basis @ crystal.atoms.cell.array
    if network.rank == 2:
        normal = np.cross(cell[0], cell[1])
        cell[2] = _SPACING * normal / np.linalg.norm(normal)
    return cell, np.array(centers) @ np.linalg.inv(cell)


def net_of_crystal(crystal, network, name):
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


def with_single_edges(network):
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


def crystal_of(crystal, network):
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
    cell = crystal.atoms.cell.array
    atoms = np.array(sorted(network.part.piece.cells))
    cells = np.array([network.part.piece.cells[i] for i in atoms.tolist()])
    return Periodic(
        crystal.atoms.numbers[atoms],
        crystal.atoms.positions[atoms] + cells @ cell,
        (network.basis @ cell)[: network.rank],
    ), atoms


def build_in_geometry_of_crystal(crystal, network, slots):
    """Build with given blocks on the net as it is in the crystal.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    network : Network
        The net of one framework.
    slots : list of Slot
        Blocks for ``with_single_edges(network)``.

    Returns
    -------
    Framework
        The result, not wrapped into the unit cell.
    """
    return Builder().build(
        net_of_crystal(crystal, with_single_edges(network), crystal.name),
        [slot.block for slot in slots],
        permutations={
            k: slot.permutation
            for k, slot in enumerate(slots)
            if slot.permutation is not None
        },
        wrap=False,
    )


def build_on_net_of_crystal(crystal, network, units):
    """Build a framework again on the net as it is in the crystal.

    Parameters
    ----------
    crystal, network, units
        See :func:`fill_slots`.

    Returns
    -------
    framework : Framework
        The result, not wrapped into the unit cell.
    atoms : numpy.ndarray of int
        For every atom the one of the crystal that it stands for.

    Raises
    ------
    DecompositionError
        If the framework cannot be built, with the reason.
    """
    if network.rank < 2:
        raise DecompositionError(
            "it is a chain, and PORMAKE builds layers and frameworks only"
        )
    slots = fill_slots(crystal, with_single_edges(network), units)
    framework = build_in_geometry_of_crystal(crystal, network, slots)
    _add_further_bonds(framework, slots)
    return framework, np.concatenate([slot.atoms for slot in slots])


def build_on_ideal_net(
    crystal, network, units, topology, correspondence, replacements=None
):
    """Build a framework again on the net that its own one is named after.

    Parameters
    ----------
    crystal, network, units
        See :func:`fill_slots`.
    topology : Topology
        The named net in its regular geometry.
    correspondence : Correspondence
        Which vertex or edge of the network belongs into each of its slots.
    replacements : dict, optional
        See :func:`fill_slots`.

    Returns
    -------
    list of Framework
        The result on the net as it is, followed by that in a larger cell if
        the blocks may suit each other better there.

    Raises
    ------
    DecompositionError
        If the framework cannot be built, with the reason.
    """
    slots = fill_slots(crystal, network, units, replacements)
    blocks = [None] * topology.n_slots
    for of_slots, offset in (
        (correspondence.by_node_slot, 0),
        (correspondence.by_edge_slot, len(network.vertices)),
    ):
        for slot, element in zip(
            of_slots.slots.tolist(), of_slots.elements.tolist(), strict=True
        ):
            blocks[slot] = slots[offset + element].block
    frameworks = []
    try:
        frameworks.append(Builder().build(topology, blocks, wrap=False))
        repeats = frameworks[0].info["better_supercell"]
        n_cells = 1 if repeats is None else int(np.prod(repeats))
        if 1 < n_cells <= MAX_IDEAL_ATOMS / len(frameworks[0].atoms):
            # The slots of all cells follow each other.
            frameworks.append(
                Builder().build(
                    topology * repeats, blocks * n_cells, wrap=False
                )
            )
    except ValueError as error:
        if not frameworks:
            raise DecompositionError(
                f"PORMAKE cannot build it: {error}"
            ) from error
    return frameworks


def _add_further_bonds(framework, slots):
    """Add the bonds of joints that consist of more than one."""
    if not any(slot.holders for slot in slots):
        return
    sizes = [len(slot.atoms) for slot in slots]
    offsets = np.cumsum([0, *sizes])

    def holders(slot, connection):
        """Return the atoms at a joint, numbered as in the framework."""
        return [offsets[slot] + a for a in slots[slot].holders[connection]]

    bonds, images = [], []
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
        framework.bonds = np.vstack([framework.bonds, bonds])
        framework.bond_images = np.vstack([framework.bond_images, images])
        framework.bond_types += ["S"] * len(bonds)


def as_periodic(atoms, rank, chosen=None):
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
    chosen = slice(None) if chosen is None else chosen
    return Periodic(
        atoms.numbers[chosen], atoms.positions[chosen], atoms.cell[:rank]
    )
