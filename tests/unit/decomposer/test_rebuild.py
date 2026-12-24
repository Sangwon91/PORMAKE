"""Building with blocks whose place and hand are known."""

import numpy as np
import pytest

import pormake as pm
from pormake.decomposer.matching import fit
from pormake.decomposer.rebuild import (
    Slot,
    build_again,
    build_from_slots,
)
from pormake.fits import good_fits


@pytest.fixture(scope="module")
def nearly_achiral():
    """Return a net and its slots, with a node close to its mirror image."""
    database = pm.Database()
    topology = database.get_topo("srs")
    node, linker = database.get_bb("N110"), database.get_bb("E1")
    points = node.local_structure().positions
    slots = [Slot(linker, None, np.arange(0))] * topology.n_slots
    for i in topology.node_indices:
        target = topology.local_structure(i).positions
        order = good_fits(target, points)[0].permutation
        slots[i] = Slot(node, order, np.arange(0))
    return topology, slots


def farthest_atom(framework, slots):
    """Return how far atoms of nodes are from those of the given blocks."""
    distances = []
    for i in framework.info["topology"].node_indices:
        points = slots[i].block.atoms.positions
        there = framework.info["located_bbs"][i].atoms.positions
        matrix, shift = fit(points, there)
        distances.append(
            np.linalg.norm(points @ matrix + shift - there, axis=1)
        )
    return np.max(distances)


def test_nodes_of_a_crystal_keep_their_hand(nearly_achiral):
    """The builder may take mirror images, which would exchange the atoms."""
    topology, slots = nearly_achiral
    blocks = [slot.block for slot in slots]
    orders = {i: slots[i].permutation for i in topology.node_indices}
    # Without this there would be nothing to prevent.
    usual = pm.Builder().build(topology, blocks, orders)
    assert farthest_atom(usual, slots) > 0.1

    rebuilt = build_from_slots(topology, slots)
    assert farthest_atom(rebuilt, slots) < 1e-6
    for i, order in orders.items():
        np.testing.assert_array_equal(rebuilt.info["permutations"][i], order)


def test_a_proof_judges_by_itself(nearly_achiral, caplog):
    """The builder must not warn users about a structure they never see."""
    with caplog.at_level("DEBUG"):
        build_again(*nearly_achiral, keep_cell=False)
    assert not caplog.records


def test_only_new_materials_settle():
    """In a proof the blocks have to stay where the net puts them."""
    database = pm.Database()
    zif8 = pm.Builder().build_by_type(
        database.get_topo("sod"),
        {0: database.get_bb("N_tetrahedral_Zn")},
        {(0, 0): database.get_bb("E_2-methylimidazolate")},
    )
    assert zif8.info["settled"]
    parts = pm.decompose(zif8)
    for kind in ("own net", "ideal net"):
        assert not parts.verify().worst(kind).framework.info["settled"]
    other = parts.replace({"linker1": database.get_bb("E_imidazolate")})
    assert other.build(net="ideal").info["settled"]
    assert not other.build().info["settled"]
