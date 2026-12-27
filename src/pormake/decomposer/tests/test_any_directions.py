"""Crystals whose units repeat in different ways are built again."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import pormake as pm
from pormake.decomposer import DecompositionError
from pormake.decomposer import proof as proof_module
from pormake.decomposer.any_directions import build_any, net_of_blocks
from pormake.nets.net import NetDescription, NetEdge, NetNode
from pormake.rods_sheets.block_net import solve
from pormake.rods_sheets.tests.test_build_periodic import same_bonds

CRYSTALS = Path(__file__).parents[4] / "tests" / "data" / "core_mof_2019"

# Directions in which the units repeat, and the connection points of the others.
CONTENT = {
    "DUDZOT": ({(1, 4), (0, 4)}, 1),
    "IYOQAQ": ({(1, 6), (0, 3)}, 1),
    "HADYAP": ({(2, 6), (0, 6)}, 1),
    "EHODOV": ({(1, 8), (0, 2)}, 2),
}


@pytest.fixture(scope="module", params=CONTENT)
def crystal(request):
    path = CRYSTALS / f"{request.param}.cif"
    return request.param, pm.decompose(path)


def bond_counts(numbers, bonds):
    """Return how many bonds there are between every two elements."""
    pairs = np.sort(numbers[np.asarray(bonds)], axis=1)
    return {
        tuple(pair): int(n)
        for pair, n in zip(
            *map(
                np.ndarray.tolist, np.unique(pairs, axis=0, return_counts=True)
            ),
            strict=True,
        )
    }


def test_the_crystal_comes_back(crystal):
    name, parts = crystal
    units, n_directions = CONTENT[name]
    assert {
        (len(u.shape.lattice), u.n_connection_points) for u in parts.units
    } == units
    (framework,) = parts.frameworks
    lines = {
        tuple(np.abs(np.array(f.lattice[0]) // np.gcd.reduce(f.lattice[0])))
        for f in framework.network.part.fragments
        if f.rank == 1
    }
    assert len(lines) in (0, n_directions)

    proof = parts.verify()
    assert proof.is_complete
    assert proof.is_reproduced
    assert proof.cell_change < 0.05
    # No place in the crystal was needed for that.
    assert proof.worst("own net").start == "bonds"
    assert (
        "Only the bonds between the blocks" in proof.worst("own net").explain()
    )

    built = parts.build()
    original = framework.crystal
    np.testing.assert_allclose(
        built.atoms.cell.volume, original.atoms.cell.volume, rtol=0.05
    )
    # The bonds are those of the crystal, and none is far too long or short.
    assert bond_counts(built.atoms.numbers, built.bonds) == bond_counts(
        original.atoms.numbers, [bond[:2] for bond in original.graph.bonds]
    )
    assert built.info["max_gap"] < 0.05
    assert built.info["min_contact"] > 0.7


def test_slots_name_the_units(crystal):
    _, parts = crystal
    built = parts.build()
    net, blocks = built.info["topology"], built.info["located_bbs"]
    assert net.n_slots == len(blocks)
    assert net.periodicity == 3
    n_atoms = [0] * net.n_slots
    for slot, block in enumerate(blocks):
        for one in block if isinstance(block, tuple) else (block,):
            if one is not None:
                n_atoms[slot] += int(np.count_nonzero(one.atoms.numbers))
    counted = np.bincount(built.atom_slots, minlength=net.n_slots)
    assert counted.tolist() == n_atoms


def test_the_result_does_not_depend_on_the_start():
    """A cell that is 5 % off leads to the same arrangement."""
    parts = pm.decompose(CRYSTALS / "IYOQAQ.cif")
    (framework,) = parts.frameworks
    placed = net_of_blocks(
        framework.crystal, framework.network, framework.units
    )
    volumes = []
    for change in (np.zeros((3, 3)), np.diag([0.05, -0.05, 0.04])):
        wrong = np.eye(3) + change
        solution = solve(
            placed.net, placed.cell @ wrong, placed.centers @ wrong
        )
        assert solution.is_joined
        volumes.append(np.linalg.det(solution.cell))
    np.testing.assert_allclose(*volumes, rtol=1e-3)


def test_the_proof_says_that_it_started_from_the_crystal(monkeypatch):
    """This shows less, so it is the last resort and never goes unsaid."""

    def build(*args, start, **options):
        if start == "bonds":
            raise DecompositionError("The bonds alone lead nowhere.")
        return build_any(*args, start=start, **options)

    monkeypatch.setattr(proof_module, "build_any", build)
    proof = pm.decompose(CRYSTALS / "IYOQAQ.cif").verify()
    assert proof.is_reproduced
    assert proof.worst("own net").start == "places"
    assert (
        "The build started from the crystal" in proof.worst("own net").explain()
    )
    assert "had to start from the places in the crystal" in str(proof)


def test_a_linker_with_three_ends_is_exchanged():
    parts = pm.decompose(CRYSTALS / "IYOQAQ.cif")
    (linker,) = [u for u in parts.units if not u.is_periodic]
    assert (linker.known_as, linker.n_connection_points) == ("N10", 3)
    larger = pm.Database().get_bb("N20")
    built = parts.replace({"N10": larger}).build()
    assert built.atoms.cell.volume > 1.3 * parts.build().atoms.cell.volume
    assert built.info["min_contact"] > 0.8
    again = pm.decompose(built)
    assert {u.known_as for u in again.units if not u.is_periodic} == {"N20"}
    assert again.verify().is_reproduced


def test_a_linker_of_another_form_is_refused():
    """The ends of N7 are too far apart for the period of the rods."""
    parts = pm.decompose(CRYSTALS / "DUDZOT.cif")
    other = pm.Database().get_bb("N7")
    design = parts.replace({"node2": other})
    with pytest.raises(
        DecompositionError, match=r"N7 .*limits are 0.5 angstrom"
    ):
        design.build()
    with pytest.raises(ValueError, match="has 4 connection points"):
        parts.replace({"node2": pm.Database().get_bb("N10")})


def test_a_rod_is_exchanged():
    """Any rod with as many connection points per period takes the place."""
    parts = pm.decompose(CRYSTALS / "IYOQAQ.cif")
    (rod,) = [u for u in parts.units if u.is_periodic]
    # The same rod, but described otherwise.
    turned = rod.block.transformed(np.diag([-1.0, -1.0, 1.0]))
    built = parts.replace({rod.name: turned}).build()
    np.testing.assert_allclose(
        built.atoms.cell.volume, parts.build().atoms.cell.volume, rtol=0.01
    )


# Layers of rods (first) and linkers: the cell, the places and the edges.
LAYERS = {
    # Linkers with three ends, kgd.
    "IYOQAQ": (
        (3**0.5, 3**0.5, 1.0, 90.0, 90.0, 120.0),
        [(0, 0, 0), (1 / 3, 2 / 3, 0), (2 / 3, 1 / 3, 0)],
        [
            (0, 1, (0, 0, 0)),
            (0, 1, (0, -1, 0)),
            (0, 1, (-1, -1, 0)),
            (0, 2, (0, 0, 0)),
            (0, 2, (-1, 0, 0)),
            (0, 2, (-1, -1, 0)),
        ],
    ),
    # Linkers with four ends, sql.
    "DUDZOT": (
        (1.0, 1.0, 1.0, 90.0, 90.0, 90.0),
        [(0, 0, 0), (0.5, 0.5, 0)],
        [(0, 1, (x, y, 0)) for x in (0, -1) for y in (0, -1)],
    ),
}


@pytest.mark.parametrize("name", LAYERS)
def test_the_crystal_follows_from_blocks_and_net(name):
    """Without the bonds, the builder finds which ends meet and how high."""
    parts = pm.decompose(CRYSTALS / f"{name}.cif")
    (rod,) = [u.block for u in parts.units if u.is_periodic]
    (linker,) = [u.block for u in parts.units if not u.is_periodic]
    cell, places, edges = LAYERS[name]
    ends = [
        (np.array(places[i]), np.array(places[j]) + image)
        for i, j, image in edges
    ]
    degrees = np.bincount(np.array([edge[:2] for edge in edges]).ravel())
    layer = pm.Topology.from_net(
        NetDescription(
            name=name,
            space_group="P1",
            cell=cell,
            nodes=tuple(
                NetNode(f"V{k}", int(degree), place)
                for k, (degree, place) in enumerate(
                    zip(degrees, places, strict=True)
                )
            ),
            edges=tuple(
                NetEdge(tuple((a + b) / 2), (tuple(a), tuple(b)))
                for a, b in ends
            ),
            periodicity=2,
        )
    )
    blocks = {0: rod} | dict.fromkeys(range(1, len(places)), linker)
    built = pm.PeriodicBuilder().build_by_type(layer, blocks)

    original = parts.frameworks[0].crystal.atoms
    assert same_bonds(built.atoms, original)
    assert built.atoms.cell.volume == pytest.approx(
        original.cell.volume, rel=0.03
    )
    assert built.info["min_contact"] > 0.75


@pytest.mark.parametrize("name, symbol", [("IYOQAQ", None), ("DUDZOT", "sql")])
def test_the_layer_follows_from_the_crystal(name, symbol, tmp_path, layers):
    parts = pm.decompose(CRYSTALS / f"{name}.cif")
    net = parts.net
    # The offline catalogue has sql but no kgd.
    assert net.name == symbol
    assert net.topology.periodicity == 2
    choice = net.blocks_by_type
    assert len(choice.nodes) == 2
    path = tmp_path / "layer.cgd"
    choice.topology.write_cgd(path)
    layer = pm.Topology(path)
    np.testing.assert_array_equal(layer.node_types, choice.topology.node_types)
    built = pm.PeriodicBuilder().build_by_type(
        layer, choice.node_bbs, choice.edge_bbs
    )
    assert same_bonds(built.atoms, net.crystal.atoms)


def test_copies_at_two_heights_make_one_node():
    parts = pm.decompose(CRYSTALS / "QEKLUP.cif")
    assert len(parts.net.network.vertices) == 3
    choice = parts.net.blocks_by_type
    assert choice.topology.n_nodes == 2
    assert choice.topology.n_edges == 4
    assert len(parts.net.units_by_slot) == 6


@pytest.mark.parametrize("name", ["AMUFEV", "WENSIS"])
def test_periodic_units_can_share_a_type_on_sql(name, layers, tmp_path):
    parts = pm.decompose(CRYSTALS / f"{name}.cif")
    assert parts.net.name == "sql"
    choice = parts.net.blocks_by_type
    assert choice.is_own and not choice.replaced
    if name == "AMUFEV":
        assert choice.edge_bbs[0, 0] is None
        assert next(iter(choice.edges)) < 0
    else:
        assert len(choice.nodes) == 2
    parts.write(tmp_path)
    layer = pm.Topology(tmp_path / "net1.cgd")
    np.testing.assert_array_equal(layer.node_types, choice.topology.node_types)
    built = pm.PeriodicBuilder().build_by_type(
        layer, choice.node_bbs, choice.edge_bbs
    )
    assert bond_counts(built.atoms.numbers, built.bonds) == bond_counts(
        parts.net.crystal.atoms.numbers, parts.net.crystal.bonds
    )


def test_a_sheet_and_a_ring_at_its_own_height():
    parts = pm.decompose(CRYSTALS / "HADYAP.cif")
    with pytest.raises(DecompositionError, match="same position"):
        _ = parts.net.blocks_by_type


def test_a_joint_along_a_rod_cannot_be_projected():
    parts = pm.decompose(CRYSTALS / "DUDZOT.cif")
    network = parts.net.network
    v = next(
        i
        for i, f in enumerate(network.vertices)
        if not network.part.fragments[f].rank
    )
    rod = next(f for f in network.part.fragments if f.rank)
    edge = replace(network.edges[0], ends=(v, v), cell=rod.lattice[0])
    changed = replace(network, edges=[*network.edges, edge])
    with pytest.raises(DecompositionError, match="own copy"):
        _ = replace(parts.net, network=changed).blocks_by_type


def test_a_layer_of_rods_has_no_room_for_a_layer_between_them():
    parts = pm.decompose(CRYSTALS / "DUDZOT.cif")
    network = parts.net.network
    # Keep only two of the four neighbours, a single row.
    changed = replace(network, edges=network.edges[:2])
    with pytest.raises(DecompositionError, match="too few directions"):
        _ = replace(parts.net, network=changed).blocks_by_type


def test_a_projection_needs_edges():
    net = pm.decompose(CRYSTALS / "DUDZOT.cif").net
    isolated = replace(net, network=replace(net.network, edges=[]))
    with pytest.raises(DecompositionError, match="no edges"):
        _ = isolated.blocks_by_type
