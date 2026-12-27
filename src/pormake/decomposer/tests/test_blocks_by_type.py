"""From the units of a crystal to the blocks that a new build needs."""

import json
from collections import Counter

import numpy as np
import pytest
from net_tools import DATA

import pormake as pm
from pormake.database.edge_matching import match_edges
from pormake.database.graph_isomorphism import isomorphisms
from pormake.decomposer import DecompositionError
from pormake.decomposer.blocks_by_type import choose_by_type
from pormake.nets.periodic_graph import PeriodicGraph, components

CRYSTALS = DATA / "crystals"


def build(net, nodes, linkers):
    """Build a framework from bundled blocks, with one linker for each edge."""
    database = pm.Database(download=False)
    topology = database.get_topo(net)
    names = [nodes.get(t) for t in topology.node_types]
    if linkers:
        for k, edge in enumerate(topology.edge_indices):
            names[edge] = linkers[k % len(linkers)]
    blocks = [name and database.get_bb(name) for name in names]
    return pm.Builder().build(
        topology, blocks, settle=False, max_enlarged_atoms=0
    )


def names(units):
    return {t: unit.known_as for t, unit in units.items()}


def test_named_net_with_the_units_for_its_types():
    built = build("pcu", {0: "N16"}, ["E14"])
    choice = pm.decompose(built.atoms).net.blocks_by_type

    assert choice.topology.name == "pcu"
    assert not choice.is_own
    assert names(choice.nodes) == {0: "N16"}
    assert names(choice.edges) == {(0, 0): "E14"}
    assert choice.replaced == ()

    again = pm.Builder().build_by_type(
        choice.topology,
        choice.node_bbs,
        choice.edge_bbs,
        settle=False,
        max_enlarged_atoms=0,
    )
    assert sorted(again.atoms.numbers) == sorted(built.atoms.numbers)
    assert again.atoms.cell.volume == pytest.approx(
        built.atoms.cell.volume, rel=1e-3
    )


def test_every_type_of_node_has_its_unit():
    parts = pm.decompose(build("tbo", {0: "N10", 1: "N17"}, []).atoms)
    choice = parts.net.blocks_by_type

    assert names(choice.nodes) == {0: "N10", 1: "N17"}
    assert choice.edges == {}
    assert choice.edge_bbs == {(0, 1): None}


def test_different_linkers_need_edge_classes():
    built = build("pcu", {0: "N16"}, ["E14", "E14", "E34"])
    net = pm.decompose(built.atoms).net

    with pytest.raises(DecompositionError, match=r"different units.*linker1"):
        choose_by_type(
            pm.Database().get_topo("pcu"),
            net.identity.correspondences["pcu"],
            net.units_by_slot[:1],
            net.units_by_slot[1:],
        )

    choice = net.blocks_by_type
    assert choice.is_own and choice.topology is net.topology
    assert choice.replaced == ()
    assert set(names(choice.edges).values()) == {"E14", "E34"}
    assert len(choice.edges) == 2 and all(t < 0 for t in choice.edges)
    by_type = pm.Builder().build_by_type(
        choice.topology,
        choice.node_bbs,
        choice.edge_bbs,
        settle=False,
        max_enlarged_atoms=0,
    )
    np.testing.assert_allclose(
        np.sort(by_type.atoms.cell.lengths()),
        np.sort(built.atoms.cell.lengths()),
        rtol=1e-3,
    )

    # Slot by slot, the crystal can be built all the same.
    units = net.units_by_slot
    assert len(units) == net.topology.n_slots
    assert Counter(unit.known_as for unit in units) == {
        "N16": 1,
        "E14": 2,
        "E34": 1,
    }
    again = pm.Builder().build(
        net.topology,
        [unit.block for unit in units],
        settle=False,
        max_enlarged_atoms=0,
    )
    assert np.allclose(
        np.sort(again.atoms.cell.lengths()),
        np.sort(built.atoms.cell.lengths()),
        rtol=1e-3,
    )


@pytest.mark.parametrize(
    "name, degree, width",
    [("rho-ZMOF-Mg", 4, 2), ("MFU-4-Co", 6, 3), ("CFA-7", 6, 3)],
)
def test_one_point_per_neighbor(name, degree, width):
    parts = pm.decompose(CRYSTALS / f"{name}.cif")
    for unit in parts.units:
        assert unit.n_connection_points == (degree if unit.is_node else 2)
        assert all(len(group) == width for group in unit.block.holders)
    choice = parts.net.blocks_by_type
    built = pm.Builder().build_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    assert built.info["strain"] < 0.05
    crystal = parts.crystal
    # Compare one net, even when the crystal holds two interpenetrating copies.
    indices = parts.net.network.part.piece.cells
    scale = len(built.atoms) / len(indices)
    expected = Counter(
        tuple(sorted((crystal.atoms.symbols[i], crystal.atoms.symbols[j])))
        for i, j, _ in crystal.graph.bonds
        if i in indices
    )
    found = Counter(
        tuple(sorted((built.atoms.symbols[i], built.atoms.symbols[j])))
        for i, j in built.bonds
    )
    assert found == pytest.approx(
        {pair: n * scale for pair, n in expected.items()}
    )
    assert built.atoms.cell.volume == pytest.approx(
        scale * parts.net.copies * crystal.atoms.cell.volume, rel=0.05
    )
    if name == "CFA-7":
        # One edge type stands for two different shapes of the linker.
        # Rebuilding in the crystal keeps both and their exact partners.
        assert len(choice.replaced) == 1
        assert_same_bonds(crystal, parts.build())
    else:
        assert_same_bonds(crystal, built)


def assert_same_bonds(crystal, built):
    """Match the atoms of one net and every bond, including its image."""

    def framework(structure):
        graph = PeriodicGraph(
            len(structure.atoms), structure.bonds, structure.bond_images
        )
        return next(piece for piece in components(graph) if piece.periodicity)

    first, second = framework(crystal), framework(built)
    expected = crystal.atoms.numbers[first.vertices]
    found = built.atoms.numbers[second.vertices]
    for match in isomorphisms(first, second):
        if np.array_equal(expected[match.first], found[match.second]):
            match_edges(first.graph, second.graph, match)
            return
    pytest.fail("No match preserves the elements and bonds of the crystal")


@pytest.mark.parametrize(
    "name, symbol, n_types",
    [("YULBAJ", "gis", 2), ("TIQFIJ", None, 4)],
)
def test_units_define_the_types(name, symbol, n_types, tmp_path):
    parts = pm.decompose(DATA / "core_mof_2019" / f"{name}.cif")
    net = parts.net
    assert net.name == symbol
    choice = net.blocks_by_type
    assert choice.is_own and not choice.replaced
    assert choice.topology is net.topology
    assert len(choice.nodes) == n_types
    parts.write(tmp_path)
    again = pm.Topology(tmp_path / "net1.cgd")
    np.testing.assert_array_equal(again.node_types, net.topology.node_types)
    for slot in again.node_indices:
        assert choice.nodes[again.node_types[slot]] is net.units_by_slot[slot]
    built = pm.Builder().build_by_type(again, choice.node_bbs, choice.edge_bbs)
    assert sorted(built.atoms.numbers) == sorted(parts.crystal.atoms.numbers)


def saved_edges(folder, recipe):
    """JSON stores each pair of end types as an array."""
    return {
        tuple(t) if isinstance(t, list) else t: pm.BuildingBlock(folder / f)
        for t, f in recipe["edges"]
    }


def test_a_linker_and_a_direct_bond_on_one_pair(tmp_path):
    built = build("pcu", {0: "N16"}, ["E14", None, None])
    parts = pm.decompose(built.atoms)
    choice = parts.net.blocks_by_type
    assert choice.is_own
    assert choice.edge_bbs[0, 0] is None
    (key,) = choice.edges
    assert key < 0 and choice.edges[key].known_as == "E14"
    parts.write(tmp_path)
    recipe = json.loads((tmp_path / "decomposition.json").read_text())["nets"][
        0
    ]["blocks_by_type"]
    again = pm.Builder().build_by_type(
        pm.Topology(tmp_path / recipe["topology"]),
        {t: pm.BuildingBlock(tmp_path / f) for t, f in recipe["nodes"]},
        saved_edges(tmp_path, recipe),
        max_enlarged_atoms=0,
    )
    assert_same_bonds(parts.crystal, again)


@pytest.mark.parametrize("name", ["TAVQEN", "QIXSOG"])
def test_linkers_on_two_connected_nodes(name, tmp_path):
    parts = pm.decompose(DATA / "core_mof_2019" / f"{name}.cif")
    choice = parts.net.blocks_by_type
    assert choice.is_own and not choice.replaced
    assert any(not u.is_node for u in choice.nodes.values())
    assert set(choice.nodes.values()) | set(choice.edges.values()) == set(
        parts.units
    )
    built = pm.Builder().build_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    assert_same_bonds(parts.crystal, built)
    parts.write(tmp_path)
    data = json.loads((tmp_path / "decomposition.json").read_text())
    recipe = data["nets"][0]["blocks_by_type"]
    original = pm.Topology(tmp_path / "net1.cgd")
    assert original.n_slots == parts.net.topology.n_slots
    topology = pm.Topology(tmp_path / recipe["topology"])
    np.testing.assert_array_equal(
        topology.node_types, choice.topology.node_types
    )
    saved = pm.Builder().build_by_type(
        topology,
        {t: pm.BuildingBlock(tmp_path / f) for t, f in recipe["nodes"]},
        saved_edges(tmp_path, recipe),
    )
    assert_same_bonds(parts.crystal, saved)
