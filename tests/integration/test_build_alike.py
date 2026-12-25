"""Linkers that a net makes equivalent are turned alike.

The space group of the finished atoms is found with spglib, which knows
neither the net nor the blocks. Hydrogen atoms are left out, since methyl
groups turn freely.
"""

import numpy as np
import pytest
import spglib

from pormake import builder as builder_module


def build(builder, database, net, nodes, linker, **options):
    """Put the same linker on all edges of a net."""
    topology = database.get_topology(net)
    if isinstance(linker, str):
        linker = database.get_building_block(linker)
    return builder.build_by_type(
        topology,
        {n: database.get_building_block(name) for n, name in enumerate(nodes)},
        {tuple(edge): linker for edge in topology.unique_edge_types},
        **{"settle": False} | options,
    )


def symmetry(framework):
    """Return the space group, and the number of different atoms."""
    atoms = framework.atoms[framework.atoms.numbers > 1]
    data = spglib.get_symmetry_dataset(
        (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers),
        symprec=0.05,
    )
    return data.international, len(set(data.equivalent_atoms.tolist()))


@pytest.mark.parametrize(
    ("net", "nodes", "linker", "space_group"),
    [
        # That of ZIF-8. The net has Im-3m, which this linker does not fit.
        ("sod", ["N_tetrahedral_Zn"], "E_2-methylimidazolate", "I-43m"),
        ("sod", ["N_tetrahedral_Zn"], "E_2-nitroimidazolate", "I-43m"),
        # That of ZIF-11 and of ZIF-7 before its cell shrinks along an axis.
        ("sod", ["N_tetrahedral_Zn"], "E_imidazolate", "Im-3m"),
        # A flat ring has no fourfold axis.
        ("pcu", ["N_octahedral_Fe"], "E14", "Pm-3"),
        ("nbo", ["N_square_Cu"], "E14", "I432"),
        ("dia", ["N_tetrahedral_Zn"], "E14", "I4_1/amd"),
        ("dia", ["N_tetrahedral_Zn"], "E_2-methylimidazolate", "I4_122"),
        ("qtz", ["N_tetrahedral_Zn"], "E14", "P6_222"),
        ("srs", ["N_trigonal_B"], "E14", "I4_132"),
        ("cds", ["N_square_Cu"], "E14", "Cccm"),
        ("pts", ["N_square_Pt", "N_tetrahedral_Zn"], "E14", "P-42c"),
        ("fcu", ["N419"], "E14", "F-43m"),
        # A mirror plane would need flat joints, which cost more.
        ("tbo", ["N10", "N409"], "E14", "Pa-3"),
    ],
)
def test_space_group(builder, database, net, nodes, linker, space_group):
    framework = build(builder, database, net, nodes, linker)
    found, n_different = symmetry(framework)
    assert found == space_group
    assert framework.info["min_contact"] > 0.74
    if len(nodes) == 1:
        # One node and one linker tell everything.
        blocks = framework.info["located_bbs"]
        sizes = [
            np.count_nonzero(bb.atoms.numbers > 1)
            for bb in (blocks[0], blocks[-1])
        ]
        assert n_different <= sum(sizes)


@pytest.mark.parametrize(
    ("net", "nodes", "space_group"),
    [
        ("spn", ["N10", "N16"], "F-43m"),
        ("pyr", ["N10", "N16"], "P2_13"),
        ("tbo", ["N10", "N409"], "Pa-3"),
    ],
)
def test_clusters_that_fit_in_many_ways_are_put_alike(
    builder, database, net, nodes, space_group
):
    framework = builder.build_by_type(
        database.get_topology(net),
        {n: database.get_building_block(name) for n, name in enumerate(nodes)},
        settle=False,
    )
    assert symmetry(framework)[0] == space_group


def turned(linker, degrees):
    """Return a linker that was drawn in another position about its axis."""
    linker = linker.copy()
    first, second = linker.connection_points
    linker.atoms.rotate(degrees, second - first, center=linker.centroid)
    return linker


@pytest.mark.parametrize("degrees", [17, 101])
def test_the_drawing_of_a_linker_does_not_matter(builder, database, degrees):
    linker = turned(database.get_building_block("E14"), degrees)
    framework = build(builder, database, "nbo", ["N_square_Cu"], linker)
    assert symmetry(framework)[0] == "I432"


@pytest.mark.parametrize(
    ("net", "node", "n_operations"),
    [("dia", "N_tetrahedral_Zn", 16), ("pcu", "N_octahedral_Fe", 3)],
)
def test_two_ends_get_one_order(builder, database, net, node, n_operations):
    """The ring of E142 has a CH2 group on one side only."""
    framework = build(builder, database, net, [node], "E142")
    atoms = framework.atoms[framework.atoms.numbers > 1]
    found = spglib.get_symmetry(
        (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers), 0.05
    )
    assert len(found["rotations"]) >= n_operations
    linker = database.get_building_block("E142")
    heavy = np.count_nonzero(linker.atoms.numbers > 1)
    assert symmetry(framework)[1] == heavy + 1


def test_given_permutations_are_kept(builder, database):
    topology = database.get_topology("dia")
    first, second, *_ = map(int, topology.edge_indices)
    given = {first: [0, 1], second: [1, 0]}
    framework = build(
        builder,
        database,
        "dia",
        ["N_tetrahedral_Zn"],
        "E142",
        permutations=given,
    )
    for slot, order in given.items():
        assert list(framework.info["permutations"][slot]) == order


def test_linkers_between_different_nodes_keep_their_direction(
    builder, database, monkeypatch
):
    """Which end goes to which node is asked for by their types."""
    nodes = ["N_square_Pt", "N_tetrahedral_Zn"]
    alike = build(builder, database, "pts", nodes, "E142")
    monkeypatch.setattr(
        builder_module, "_turn_alike", lambda topology, draft, *_: draft
    )
    apart = build(builder, database, "pts", nodes, "E142")
    for slot in alike.info["topology"].edge_indices:
        np.testing.assert_array_equal(
            alike.info["permutations"][slot], apart.info["permutations"][slot]
        )


def test_atoms_do_not_overlap_much_more_for_it(builder, database, monkeypatch):
    """Four bromine atoms on each ring leave no room for the full symmetry."""
    crowded = ("dia", ["N_tetrahedral_Zn"], "E185")
    alike = build(builder, database, *crowded).info
    monkeypatch.setattr(
        builder_module, "_turn_alike", lambda topology, draft, *_: draft
    )
    apart = build(builder, database, *crowded).info
    assert alike["strain"] < 1.2 * apart["strain"] + 0.3


def test_settled_zif8_keeps_the_symmetry(builder, database):
    framework = build(
        builder,
        database,
        "sod",
        ["N_tetrahedral_Zn"],
        "E_2-methylimidazolate",
        settle=True,
    )
    assert symmetry(framework)[0] == "I-43m"
    assert framework.info["min_contact"] > 0.75
    # COD 7236367
    assert framework.atoms.cell.cellpar()[0] == pytest.approx(16.97, rel=0.01)


@pytest.mark.parametrize(
    ("net", "node"),
    [
        # The rings of UiO-66 are coplanar with their carboxylates anyway.
        ("fcu", "N419"),
        # One cell of MOF-5 has three rings at 45 degrees, related by a
        # threefold axis. There are four such axes, and three others are found
        # as images of this one only.
        ("pcu", "N16"),
    ],
)
def test_linkers_that_are_alike_already_are_left_alone(
    builder, database, monkeypatch, net, node
):
    alike = build(builder, database, net, [node], "E14")
    monkeypatch.setattr(
        builder_module, "_turn_alike", lambda topology, draft, *_: draft
    )
    apart = build(builder, database, net, [node], "E14")
    np.testing.assert_array_equal(alike.atoms.positions, apart.atoms.positions)
