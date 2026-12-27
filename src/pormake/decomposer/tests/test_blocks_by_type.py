"""From the units of a crystal to the blocks that a new build needs."""

from collections import Counter

import numpy as np
import pytest
from net_tools import DATA

import pormake as pm
from pormake.database.edge_matching import match_edges
from pormake.database.graph_isomorphism import isomorphisms
from pormake.decomposer import DecompositionError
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


def test_different_linkers_on_one_type_are_no_choice_by_type():
    built = build("pcu", {0: "N16"}, ["E14", "E14", "E34"])
    net = pm.decompose(built.atoms).net

    with pytest.raises(DecompositionError, match=r"different units.*linker1"):
        _ = net.blocks_by_type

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
