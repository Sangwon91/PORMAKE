"""The proof looks at blocks and nets as they are, not as they were found."""

import time
from dataclasses import replace

import numpy as np
import pytest

import pormake as pm
from pormake.assembly.framework import Framework
from pormake.decomposer.proof import Proof, _judge, prove


@pytest.fixture(scope="module")
def finite():
    """HKUST-1 as PORMAKE builds it, taken apart."""
    database = pm.Database()
    return pm.decompose(
        pm.Builder()
        .build_by_type(
            database.get_topo("tbo"),
            {0: database.get_bb("N10"), 1: database.get_bb("N409")},
        )
        .atoms
    )


@pytest.fixture(scope="module")
def rods(layer):
    """MIL-53 as PORMAKE builds it, taken apart."""
    net = layer("sql")
    blocks = [None] * net.n_slots
    for i in net.node_indices:
        blocks[i] = pm.load_periodic_block("Al-MIL-53")
    for i in net.edge_indices:
        blocks[i] = pm.Database().get_bb("E14")
    return pm.decompose(pm.PeriodicBuilder().build(net, blocks).atoms)


@pytest.fixture(params=["finite", "rods"])
def parts(request):
    return request.getfixturevalue(request.param)


def conclude(framework):
    """Return the checks of the blocks and of the net, and the conclusion."""
    proof = prove([framework], 0.0)
    return *proof.checks[0][:2], proof.conclusion


def with_block(framework, unit, change):
    """Return a framework in which one unit has a changed block."""
    block = unit.block.copy()
    block = change(block) or block
    other = replace(unit, block=block)
    units = [(other if u is unit else u, m) for u, m in framework.units]
    return replace(framework, units=units)


def with_edges(framework, edges):
    """Return a framework with other edges in its net."""
    network = replace(framework.network, edges=edges)
    return replace(framework, network=network)


def test_a_right_answer_passes(parts):
    blocks, net, text = conclude(parts.net)
    assert blocks.max_displacement < 0.05 and net.max_displacement < 0.05
    assert text.startswith("The blocks and the net are right")
    # Nothing was built, and that is said.
    assert "it is not shown that this is possible" in text


def move_an_atom(block):
    block.atoms.positions[np.flatnonzero(block.atoms.numbers)[0]] += [2, 0, 0]


def move_a_connection_point(block):
    block.atoms.positions[block.connection_point_indices[0]] += [1.5, 0, 0]


def shuffle_the_coordinates(block):
    rng = np.random.default_rng(0)
    block.atoms.positions[:] = 3 * rng.normal(size=(len(block.atoms), 3))


def exchange_an_element(block):
    block.atoms.numbers[np.flatnonzero(block.atoms.numbers == 6)[0]] = 7


@pytest.mark.parametrize(
    "change, reason",
    [
        (move_an_atom, "has a different shape"),
        (move_a_connection_point, "from the middle of its bond"),
        (shuffle_the_coordinates, "has a different"),
        (exchange_an_element, "has different atoms"),
    ],
)
def test_a_changed_block_is_noticed(parts, change, reason):
    node = parts.nodes[0]
    wrong = with_block(parts.net, node, change)
    blocks, net, text = conclude(wrong)
    assert reason in blocks.reason and node.name in blocks.reason
    assert not net.reason
    assert text.startswith("The blocks do not describe the crystal")
    assert "right" not in text.split(".")[0]


def test_a_bond_that_the_crystal_does_not_have_is_noticed(finite):
    def change(block):
        first, *_, last = np.flatnonzero(block.atoms.numbers)
        assert [first, last] not in block.bonds.tolist()
        return pm.BuildingBlock.from_atoms(
            block.atoms, block.name, [*block.bonds.tolist(), (first, last)]
        )

    blocks, _, _ = conclude(with_block(finite.net, finite.nodes[0], change))
    assert "a bond that the crystal does not have" in blocks.reason


def test_a_missing_bond_is_noticed(finite):
    def change(block):
        bonds = block.bonds.tolist()
        bonds.remove(next(b for b in bonds if block.atoms.numbers[b].all()))
        return pm.BuildingBlock.from_atoms(block.atoms, block.name, bonds)

    blocks, _, _ = conclude(with_block(finite.net, finite.nodes[0], change))
    assert blocks.reason == "bonds are missing or occur twice"


def test_a_rod_with_another_period_is_noticed(rods):
    def change(block):
        block.atoms.set_cell(1.2 * block.atoms.cell.array, scale_atoms=False)

    blocks, _, _ = conclude(with_block(rods.net, rods.nodes[0], change))
    assert "has a different period" in blocks.reason


def test_exchanged_edges_are_noticed(parts):
    first, second, *others = parts.net.network.edges
    exchanged = [
        replace(first, ends=(first.ends[0], second.ends[1]), cell=second.cell),
        replace(second, ends=(second.ends[0], first.ends[1]), cell=first.cell),
    ]
    assert (first.ends, first.cell) != (second.ends, second.cell)
    blocks, net, text = conclude(with_edges(parts.net, exchanged + others))
    assert net.reason and not blocks.reason
    assert text.startswith("The blocks are right")
    assert "The net does not describe the crystal" in text


def test_an_edge_into_another_cell_is_noticed(finite):
    first, *others = finite.net.network.edges
    moved = replace(first, cell=(first.cell[0] + 1, *first.cell[1:]))
    _, net, _ = conclude(with_edges(finite.net, [moved, *others]))
    assert net.reason == "an edge of the net leads to a different cell"


def test_an_edge_to_a_missing_connection_point_is_reported(finite):
    """A valid start does not guarantee a valid destination."""
    network = finite.net.network
    edge, *others = network.edges
    target = network.part.fragments[network.vertices[edge.ends[1]]]
    *steps, last = edge.bonds
    (start, _), *rest = last
    wrong = replace(edge, bonds=(*steps, ((start, len(target.ends)), *rest)))

    blocks, net, _ = conclude(with_edges(finite.net, [wrong, *others]))
    assert not blocks.reason
    assert "connection point" in net.reason


def test_missing_and_double_edges_are_noticed(parts):
    edges = parts.net.network.edges
    for wrong in (edges[1:], [*edges, edges[0]]):
        _, net, _ = conclude(with_edges(parts.net, wrong))
        assert net.reason == "connections are missing or occur twice"


def test_a_wrong_name_is_noticed(finite):
    wrong = replace(finite.net)
    vars(wrong)["identity"] = replace(finite.net.identity, names=("pto",))
    blocks, net, text = conclude(wrong)
    assert net.reason == "it is not pto" and not blocks.reason
    assert "The net does not describe the crystal: it is not pto." in text


def mirrored(framework):
    """Return the mirror image of a structure."""
    atoms = framework.atoms.copy()
    atoms.positions[:, 0] *= -1
    atoms.set_cell(atoms.cell.array * [-1, 1, 1])
    return Framework(
        atoms, framework.bonds, framework.bond_types, dict(framework.info)
    )


@pytest.mark.parametrize("net, is_chiral", [("srs", True), ("pcu", False)])
def test_the_mirror_image_of_a_chiral_crystal_is_another_one(net, is_chiral):
    database = pm.Database()
    node = {"srs": "N10", "pcu": "N16"}[net]
    built = pm.Builder().build_by_type(
        database.get_topo(net),
        {0: database.get_bb(node)},
        {(0, 0): database.get_bb("E14")},
    )
    parts = pm.decompose(built.atoms)
    framework = parts.net
    check = _judge(
        "own net",
        "",
        framework.crystal,
        framework,
        [mirrored(built)],
        time.monotonic() + 30,
    )
    assert check.max_heavy_displacement < 0.05
    assert check.is_mirrored == is_chiral
    assert check.is_reproduced != is_chiral
    assert ("mirror image" in check.explain()) == is_chiral
    blocks_and_net = prove([framework], 0.0).checks[0][:2]
    text = Proof([[*blocks_and_net, check]], 30.0).conclusion
    assert text.startswith("The blocks and the net are right")
    assert ("is the mirror image of the crystal" in text) == is_chiral
