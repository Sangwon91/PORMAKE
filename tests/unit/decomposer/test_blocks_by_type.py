"""From the units of a crystal to the blocks that a new build needs."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import pormake as pm
from pormake.decomposer import DecompositionError

CRYSTALS = Path(__file__).parents[2] / "data" / "crystals"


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
    assert choice.edge_bbs == {}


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


def test_reason_if_an_edge_cannot_hold_what_joins_two_units():
    # Two linkers join the same two clusters.
    parts = pm.decompose(CRYSTALS / "rho-ZMOF-Mg.cif")
    for what in ("blocks_by_type", "units_by_slot"):
        with pytest.raises(DecompositionError, match="edge of a net takes"):
            getattr(parts.net, what)
