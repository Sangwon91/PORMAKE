"""What holds for every packed framework, found without ``pormake.packing``."""

import ase.neighborlist
import numpy as np
from ase.geometry import find_mic

import pormake
from pormake.contacts import CLASH_FRACTION, clash_radii
from pormake.net import NetDescription, NetNode
from pormake.net_identity import graph_from_topology
from pormake.periodic_graph import PeriodicGraph, components
from pormake.web.builds import list_owners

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


def bond_vectors(framework):
    """Return the Cartesian vector of every bond."""
    i, j = framework.bonds.T
    positions = framework.atoms.positions
    if framework.bond_images is None:
        cell = framework.atoms.cell
        return find_mic(positions[j] - positions[i], cell)[0]
    images = framework.bond_images @ framework.atoms.cell.array
    return positions[j] + images - positions[i]


def pieces(framework):
    """Return the connected pieces of the atoms."""
    return components(
        PeriodicGraph(
            len(framework.atoms), framework.bonds, framework.bond_images
        )
    )


def nets(framework):
    """Return the connected pieces of the net in ``info``."""
    return components(graph_from_topology(framework.info["topology"]))


def room(framework):
    """Return the room between copies, from a list of all close pairs."""
    radii = clash_radii(framework.atoms.numbers) / CLASH_FRACTION
    copies = framework.info["packing"]["copy_of_atom"]
    i, j, images, distances = ase.neighborlist.neighbor_list(
        "ijSd", framework.atoms, 1.6 * radii
    )
    apart = copies[i] != copies[j]
    if framework.info["packing"]["kind"] == "layers":
        # Layers of the next cell are other layers, too.
        cells = np.zeros((len(framework.atoms), 3), dtype=int)
        for piece in pieces(framework):
            cells[piece.vertices] = piece.cells
        apart |= images[:, 2] + cells[i, 2] - cells[j, 2] != 0
    ratios = distances[apart] / (radii[i] + radii[j])[apart]
    return ratios.min(initial=np.inf)


def placed_atoms(framework):
    """List the atoms of the blocks in ``info``, as a builder does."""
    info = framework.info
    net, blocks = info["topology"], info["located_bbs"]
    slots = range(net.n_slots)
    if "junctions" in info:
        slots = [*net.node_indices, *net.edge_indices]
    found = []
    for slot in slots:
        entry = blocks[slot]
        for block in entry if isinstance(entry, tuple) else (entry,):
            if block is not None:
                found.append(block.atoms[block.atoms.numbers != 0])
    return (
        np.concatenate([atoms.numbers for atoms in found]),
        np.concatenate([atoms.positions for atoms in found]),
    )


def assert_packed(before, after):
    """Check bonds, room and the description of a result.

    ``before`` is a framework with a single layer or net.
    """
    packing = after.info["packing"]
    share = len(after.atoms) // packing["copies"]
    assert np.bincount(packing["copy_of_atom"]).tolist() == (
        [share] * packing["copies"]
    )

    # No bond has changed its length, and none is missing.
    old = np.linalg.norm(bond_vectors(before), axis=1)
    new = np.linalg.norm(bond_vectors(after), axis=1)
    times = len(after.atoms) / len(before.atoms)
    assert len(new) == times * len(old)
    assert len(after.bond_types) == len(new)
    np.testing.assert_allclose(
        np.sort(new), np.sort(np.resize(old, len(new))), atol=1e-6
    )

    if "junctions" not in after.info:
        # Every copy has the same bonds in the same places, so its periodic
        # graph is the same, too. (PeriodicBuilder lists atoms by slot.)
        n_atoms, n_bonds = len(before.atoms), len(before.bonds)
        vectors = bond_vectors(before)
        for k in range(packing["copies"]):
            own = slice(k * n_bonds, (k + 1) * n_bonds)
            sign = -1 if packing.get("inverted") and k % 2 else 1
            np.testing.assert_array_equal(
                after.bonds[own] - k * n_atoms, before.bonds
            )
            np.testing.assert_allclose(
                sign * bond_vectors(after)[own], vectors, atol=1e-6
            )

    # Pairs with more room than this are not listed.
    if packing["room"] < 1.5:
        assert abs(packing["room"] - room(after)) < 1e-6
    else:
        assert room(after) >= 1.5

    # The description belongs to these atoms.
    net = after.info["topology"]
    assert net.check_validity()
    assert len(list_owners(after)) == len(after.atoms)
    numbers, positions = placed_atoms(after)
    assert numbers.tolist() == after.atoms.numbers.tolist()
    moves = (positions - after.atoms.positions) @ np.linalg.inv(
        after.atoms.cell.array
    )
    np.testing.assert_allclose(moves - np.rint(moves), 0, atol=1e-6)
    np.testing.assert_allclose(
        net.atoms.cell.array, after.atoms.cell.array, atol=1e-6
    )


def same_places(framework, other, tolerance=1e-6):
    """Return whether two frameworks have the same atoms in the same cell."""
    if len(framework.atoms) != len(other.atoms):
        return False
    cell = framework.atoms.cell.array
    if not np.allclose(cell, other.atoms.cell.array, atol=tolerance):
        return False
    moves = framework.atoms.positions - other.atoms.positions
    moves = moves @ np.linalg.inv(cell)
    moves = (moves - np.rint(moves)) @ cell
    return bool(np.abs(moves - moves[0]).max() < tolerance)
