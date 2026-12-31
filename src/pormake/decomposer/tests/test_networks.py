"""Frameworks whose nets are unusual, made by hand or from layer nets."""

from collections import Counter
from types import SimpleNamespace

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.database.net_identity import (
    Correspondence,
    SlotMap,
    graph_from_topology,
)
from pormake.decomposer import DecompositionError
from pormake.decomposer.rebuild import drawn_net, ideal_net
from pormake.decomposer.whole_crystal import _choose_cell, _short_pair

# Distances (angstrom) of a carboxylate that holds a metal atom with both oxygen
# atoms, along its axis: to carbon, and to the oxygen atoms and across.
CARBON = 2.5
OXYGEN = 1.9, 1.08
RING = 1.39
CC = 1.49
# From one metal atom to the other one across a terephthalate.
SPAN = 2 * (CARBON + CC + RING)


def terephthalate(start, axis, side):
    """Return the atoms between two metal atoms that are SPAN apart."""
    axis, side = np.array(axis, float), np.array(side, float)
    found = []
    for origin, sign in ((0.0, 1), (SPAN, -1)):
        found.append(("C", origin + sign * CARBON, 0.0))
        found += [
            ("O", origin + sign * OXYGEN[0], s * OXYGEN[1]) for s in (1, -1)
        ]
    for k in range(6):
        angle = np.pi * k / 3
        x, y = np.cos(angle), np.sin(angle)
        found.append(("C", SPAN / 2 + RING * x, RING * y))
        if k % 3:
            found.append(("H", SPAN / 2 + 2.47 * x, 2.47 * y))
    symbols, x, y = zip(*found, strict=True)
    places = np.outer(x, axis) + np.outer(y, side) + np.array(start)
    return ase.Atoms(symbols, places)


def double_walled():
    """Return a framework in which two linkers join the same two clusters.

    The cluster Zn3O2 lies along b. Both zinc atoms at its ends have linkers along
    a, so that every cluster is joined twice to the next one.
    """
    h = 3.5
    cell = [SPAN, SPAN + 2 * h, SPAN]
    atoms = ase.Atoms(
        "Zn3O2",
        [(0, 0, 0), (0, h, 0), (0, -h, 0), (0, h / 2, 0), (0, -h / 2, 0)],
    )
    x, y, z = np.eye(3)
    for y0 in (h, -h):
        atoms += terephthalate((0, y0, 0), x, z)
    atoms += terephthalate((0, h, 0), y, x)
    atoms += terephthalate((0, 0, 0), z, y)
    atoms.set_cell(cell)
    atoms.pbc = True
    return atoms


SHEARED = [[1, 1, 0], [0, 1, 0], [1, -1, 1]]
DOUBLED = [[2, 0, 0], [0, 1, 0], [0, 0, 1]]


@pytest.mark.parametrize("whole", [np.eye(3, dtype=int), SHEARED, DOUBLED])
def test_two_linkers_between_the_same_nodes(disguise, whole):
    parts = pm.decompose(disguise(double_walled(), whole))
    n = round(abs(np.linalg.det(whole)))
    (node,), (linker,) = parts.nodes, parts.linkers
    assert (node.n_connection_points, node.count) == (8, n)
    assert (linker.known_as, linker.count) == ("E14", 4 * n)
    proof = parts.verify()
    assert proof.is_complete
    own, ideal = proof.worst("own net"), proof.worst("ideal net")
    assert own.without_twist < 0.1
    # A known net has one edge there, so this one is drawn with two.
    assert parts.net.is_drawn
    assert ideal.without_twist < 0.1
    assert parts.net.names == ()
    assert "which is pcu if linkers" in parts.net.describe()


def test_a_net_without_a_name_is_drawn_from_its_connections():
    """The gap of one linker in three cells of pcu makes a net of its own."""
    database = pm.Database(download=False)
    net = database.get_topo("pcu") * (3, 1, 1)
    blocks = [None] * net.n_slots
    for slot in net.node_indices:
        blocks[slot] = database.get_bb("N16")
    for slot in net.edge_indices:
        blocks[slot] = database.get_bb("E14")
    blocks = pm.remove_linkers(net, blocks, int(net.edge_indices[0]))
    crystal = pm.Builder().build(net, blocks, settle=False)
    parts = pm.decompose(crystal.atoms)
    assert parts.net.name is None and parts.net.is_drawn
    proof = parts.verify()
    settled = proof.worst("ideal net, blocks settled")
    assert settled.is_reproduced and settled.net == ""
    said = "its net as drawn from the connections alone"
    assert f"Built on {said}, with the blocks settled" in settled.explain()
    assert f"On {said}, with the blocks settled" in proof.conclusion
    built = parts.build(net="ideal")
    np.testing.assert_allclose(
        built.atoms.cell.volume, crystal.atoms.cell.volume, rtol=0.01
    )


@pytest.mark.parametrize("hand", [1, -1])
@pytest.mark.parametrize(("net", "node"), [("srs", "N10"), ("nbo", "N13")])
def test_a_drawn_net_is_the_known_one(disguise, net, node, hand):
    """Known nets of this kind have every vertex at the center of its neighbors.

    A drawing of the other hand or in other cell vectors would not do: each slot
    has its unit and each connection point its neighbor.
    """
    database = pm.Database()
    topology = database.get_topo(net)
    blocks = [None] * topology.n_slots
    for slot in topology.node_indices:
        blocks[slot] = database.get_bb(node)
    for slot in topology.edge_indices:
        blocks[slot] = database.get_bb("E14")
    atoms = pm.Builder().build(topology, blocks, settle=False).atoms
    atoms.set_cell(hand * atoms.cell[:], scale_atoms=True)
    found = pm.decompose(disguise(atoms, SHEARED)).net
    assert found.name == net and not found.is_drawn
    known, drawn = found.ideal_topology, drawn_net(found.network, net)
    lengths, others = (t.atoms.cell.lengths() for t in (known, drawn))
    np.testing.assert_allclose(others / others[0], lengths / lengths[0])
    angles, others = (t.atoms.cell.angles() for t in (known, drawn))
    np.testing.assert_allclose(others, angles)
    apart = (
        drawn.atoms.get_scaled_positions() - known.atoms.get_scaled_positions()
    )
    apart -= apart[0]
    np.testing.assert_allclose(apart, np.rint(apart), atol=1e-4)


def test_two_linkers_are_exchanged_together():
    parts = pm.decompose(double_walled())
    longer = pm.Database().get_bb("E34")
    built = parts.replace({"linker1": longer}).build()
    again = pm.decompose(built)
    assert again.linkers[0].known_as == "E34"
    assert again.linkers[0].count == 4 * again.nodes[0].count


@pytest.mark.parametrize("name", ["hcb", "sql"])
def test_a_larger_layer_keeps_the_spacing_of_its_net(layer, name):
    """Doubling along a and tripling along b changes only the area."""
    net = layer(name) * (2, 3, 1)
    graph = graph_from_topology(net)
    nodes = net.node_indices
    network = SimpleNamespace(rank=2, graph=graph, vertices=nodes)

    def identity(slots):
        """The same vertex or edge in the same cell of either net."""
        cells = np.zeros((len(slots), 3), int)
        return SlotMap(np.arange(len(slots)), cells, slots, cells)

    vertices, edges = identity(nodes), identity(net.edge_indices)
    periods = np.eye(3, dtype=int)[:2]
    same = Correspondence(vertices, edges, vertices, edges, periods, periods)
    result = ideal_net(network, net, same, name)
    np.testing.assert_allclose(result.atoms.cell, net.atoms.cell, atol=1e-9)


@pytest.mark.parametrize("scale", [0.1, 1, 10])
def test_shortening_a_layer_uses_only_in_plane_translations(scale):
    """A change of units cannot turn the normal into a period."""
    vectors = scale * np.array([[1, 0, 0], [4, 1, 0]])
    pair = _short_pair(vectors)
    assert abs(np.linalg.det(pair)) == pytest.approx(1)
    np.testing.assert_allclose(np.linalg.norm(pair @ vectors, axis=1), scale)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("period", [1, 2, 3])
def test_a_chain_always_repeats_along_the_last_axis(axis, period):
    """One of several interleaved chains needs its own period."""
    step = period * np.eye(3, dtype=int)[axis]
    piece = SimpleNamespace(lattice=[tuple(step)])
    network = SimpleNamespace(part=SimpleNamespace(piece=piece))
    basis, rank = _choose_cell(
        [SimpleNamespace(network=network)], np.eye(3), False
    )
    assert rank == 1
    np.testing.assert_array_equal(abs(basis[-1]), step)
    assert np.linalg.det(basis) == pytest.approx(period)


@pytest.mark.parametrize("net", ["hcb", "sql"])
def test_layers_without_metal_atoms(disguise, layer, net):
    database = pm.Database()
    node = database.get_bb({"hcb": "N10", "sql": "N13"}[net])
    linker = database.get_bb("E14")
    topology = layer(net)
    blocks = [None] * topology.n_slots
    for i in topology.node_indices:
        blocks[i] = node
    for i in topology.edge_indices:
        blocks[i] = linker
    built = pm.Builder().build(topology, blocks)
    parts = pm.decompose(disguise(built.atoms, SHEARED))
    counts = Counter({u.known_as: u.count for u in parts.units})
    expected = Counter({node.name: len(topology.node_indices)})
    expected[linker.name] = len(topology.edge_indices)
    assert counts == expected
    assert parts.net.periodicity == 2
    proof = parts.verify()
    assert proof.is_complete
    assert proof.without_twist < 0.1
    # A layer can be drawn as well as a net can.
    assert proof.worst("ideal net").without_twist < 0.1


@pytest.mark.parametrize(
    "whole,seed",
    [
        (np.eye(3, dtype=int), 0),
        (SHEARED, 0),
        (DOUBLED, 0),
        # A different atom order can exchange the ends of a stepped linker
        # between translated copies, both along an axis and on the diagonal.
        (DOUBLED, 3),
        ([[1, 1, 0], [-1, 1, 0], [1, 0, 1]], 3),
    ],
)
@pytest.mark.parametrize(
    "net,node,linker", [("hcb", "N19", "E3"), ("sql", "N17", "E6")]
)
def test_a_bent_layer_fits_in_its_measured_cell(
    layer, disguise, whole, seed, net, node, linker
):
    """An edge between node centers need not point along either cut bond."""
    database = pm.Database()
    built = pm.Builder().build_by_type(
        layer(net),
        {0: database.get_bb(node)},
        {(0, 0): database.get_bb(linker)},
        gap=6.0,
        max_enlarged_atoms=0,
    )
    parts = pm.decompose(disguise(built.atoms, whole, seed))
    assert parts.net.periodicity == 2
    assert not parts.net.has_rods
    own = parts.verify().worst("own net")
    assert not own.reason
    assert own.cell_change < 1e-6
    assert own.max_heavy_displacement < 0.1


def test_chains_have_no_regular_net_but_are_built_as_they_are():
    atoms = terephthalate((0, 0, 0), (1, 0, 0), (0, 1, 0))
    atoms += ase.Atoms("Zn", [(0, 0, 0)])
    atoms.set_cell([SPAN, 12, 12])
    atoms.pbc = True
    parts = pm.decompose(atoms)
    assert Counter({u.kind: u.count for u in parts.units}) == {
        "node": 1,
        "linker": 1,
    }
    proof = parts.verify()
    assert proof.is_complete
    for kind in ("own net", "ideal net", "ideal net, blocks settled"):
        assert "it is a chain" in proof.worst(kind).reason
    with pytest.raises(DecompositionError, match="this is a chain"):
        parts.build(net="ideal")
    built = parts.build()
    # As in every chain that PORMAKE has, the last vector is the one along it.
    along = np.roll(atoms.cell[:], -1, axis=0)
    np.testing.assert_allclose(built.atoms.cell[:], along, atol=1e-6)
    assert built.info["topology"].periodicity == 1
    longer = parts.replace({"linker1": pm.Database().get_bb("E34")}).build()
    # A chain grows along itself only.
    grown = longer.atoms.cell.lengths() / built.atoms.cell.lengths()
    assert grown[2] > 1.3
    np.testing.assert_allclose(grown[:2], 1, atol=1e-6)


def crossed_rods():
    """Return rods Al-O along a and along b, joined by terephthalate along c."""
    n, step = 3, 3.4
    size = n * step
    atoms = ase.Atoms()
    for height, axis in ((0.0, 0), (SPAN, 1)):
        for k in range(n):
            places = np.zeros((2, 3))
            places[:, 2] = height
            places[:, axis] = k * step, (k + 0.5) * step
            atoms += ase.Atoms("AlO", places)
    x, y, z = np.eye(3)
    atoms += terephthalate((0, 0, 0), z, (x + y) / 2**0.5)
    atoms += terephthalate((0, 0, SPAN), z, (x + y) / 2**0.5)
    atoms.set_cell([size, size, 2 * SPAN])
    atoms.pbc = True
    return atoms


def test_rods_in_different_directions(disguise):
    parts = pm.decompose(disguise(crossed_rods(), SHEARED))
    assert all(unit.is_periodic for unit in parts.nodes)
    assert "different directions" in parts.net.describe()
    with pytest.raises(
        DecompositionError, match=r"There is no net: .*different directions"
    ):
        _ = parts.net.blocks_by_type
    proof = parts.verify()
    assert proof.is_complete
    assert proof.is_reproduced
    np.testing.assert_allclose(
        parts.build().atoms.cell.volume, (3 * 3.4) ** 2 * 2 * SPAN, rtol=0.02
    )


def test_a_single_connection_gives_a_rod_no_initial_direction():
    """Without the upper linker the crossed rods have one point each."""
    atoms = crossed_rods()
    atoms = atoms[atoms.positions[:, 2] <= SPAN]
    atoms.cell[2] *= 1.5
    parts = pm.decompose(atoms)
    assert parts.net.network.rank == 2
    assert all(unit.n_connection_points == 1 for unit in parts.nodes)
    proof = parts.verify()
    assert proof.is_complete
    assert not proof.is_reproduced
    own = proof.worst("own net")
    assert own.framework is None
    assert "no direction" in own.reason


def test_small_nodes_without_linkers_are_separated():
    """The pores of this framework are rings of 16 atoms."""
    database = pm.Database()
    built = pm.Builder().build_by_type(
        database.get_topo("nbo"), {0: database.get_bb("N4")}
    )
    parts = pm.decompose(built.atoms)
    assert {unit.known_as for unit in parts.units} == {"N4"}
    assert parts.net.name == "nbo"
    assert any("pores of the framework" in w for w in parts.warnings)


@pytest.mark.parametrize("linker", [None, "E14", "E34"])
def test_a_branching_atom_takes_its_rings_along(linker):
    """Tetraphenylmethane is one node, not a carbon atom with four linkers."""
    database = pm.Database()
    edges = {(0, 0): database.get_bb(linker)} if linker else {}
    built = pm.Builder().build_by_type(
        database.get_topo("dia"), {0: database.get_bb("N600")}, edges
    )
    parts = pm.decompose(built.atoms)
    assert parts.nodes[0].known_as == "N600"
    assert [unit.known_as for unit in parts.linkers] == [linker] * bool(linker)
    assert parts.net.name == "dia"


def test_a_missing_linker_leaves_a_node_with_fewer_connection_points():
    """UiO-66 without one of its 24 linkers, whose places take hydrogen."""
    database = pm.Database()
    whole = pm.Builder().build_by_type(
        database.get_topo("fcu"),
        {0: database.get_bb("N419")},
        {(0, 0): database.get_bb("E14")},
    )
    atoms = whole.atoms.copy()
    n = len(database.get_bb("E14").atoms) - 2
    ring = range(len(atoms) - n, len(atoms))
    assert sorted(atoms.numbers[ring]) == [1] * 4 + [6] * 6
    for i, j in whole.bonds:
        if (i in ring) != (j in ring):
            carboxylate, carbon = (j, i) if i in ring else (i, j)
            way = atoms.get_distance(
                int(carboxylate), int(carbon), mic=True, vector=True
            )
            atoms.append("H")
            atoms.positions[-1] = atoms.positions[
                carboxylate
            ] + 1.09 * way / np.linalg.norm(way)
    del atoms[list(ring)]

    parts = pm.decompose(atoms)

    counts = {
        unit.block.n_connection_points: unit.count for unit in parts.nodes
    }
    assert counts == {12: 2, 11: 2}
    assert [unit.count for unit in parts.linkers] == [23]
    assert not parts.net.names
    assert parts.verify().worst("own net").max_displacement < 0.1
