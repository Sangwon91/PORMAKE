"""Linkers that a net makes equivalent are turned alike.

The space group of the finished atoms is found with spglib, which knows
neither the net nor the blocks. Hydrogen atoms are left out, since those of
methyl groups cannot follow every operation. ``test_build_methyls.py`` is
about them.
"""

import ase
import numpy as np
import pytest
import spglib

from pormake import BuildingBlock
from pormake.assembly import cells
from pormake.assembly import scaler as scaler_module
from pormake.assembly.alike import _laid_like
from pormake.assembly.linker_states import Linkers
from pormake.nets.subgroups import lower_symmetry, maximal_subgroups


def test_a_changed_arm_follows_a_rigid_turn_and_translation(database):
    """One adjusted point follows the block even far from the origin."""
    here = database.get_bb("N10").copy()
    here.atoms.translate([2, 3, -5])
    there, changed = here.copy(), here.copy()
    turn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    shift = [7, -8, 3]
    there.atoms.positions[:] = here.atoms.positions @ turn + shift
    changed.atoms.positions[0] += [0.5, 0.25, -0.1]
    result = _laid_like(changed, here, there)
    np.testing.assert_allclose(
        result.atoms.positions,
        changed.atoms.positions @ turn + shift,
        atol=1e-10,
    )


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
        ("nbo", ["N_square_Cu"], "E14", "Im-3"),
        ("dia", ["N_tetrahedral_Zn"], "E14", "I4_1/amd"),
        ("dia", ["N_tetrahedral_Zn"], "E_2-methylimidazolate", "I4_122"),
        ("qtz", ["N_tetrahedral_Zn"], "E14", "P6_222"),
        ("srs", ["N_trigonal_B"], "E14", "I4_132"),
        ("cds", ["N_square_Cu"], "E14", "Cccm"),
        ("pts", ["N_square_Pt", "N_tetrahedral_Zn"], "E14", "P-42c"),
        ("fcu", ["N419"], "E14", "F-43m"),
        # The diagonal mirror planes would need flat joints, which cost more.
        ("tbo", ["N10", "N409"], "E14", "Fm-3"),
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


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize(
    ("net", "nodes", "linker"),
    [
        ("sod", ["N_tetrahedral_Zn"], "E_2-methylimidazolate"),
        ("dia", ["N_tetrahedral_Zn"], "E_2-methylimidazolate"),
        ("cds", ["N_square_Cu"], "E14"),
        ("pts", ["N_square_Pt", "N_tetrahedral_Zn"], "E14"),
        ("tbo", ["N10", "N409"], "E14"),
    ],
)
def test_rounding_does_not_decide_between_equal_arrangements(
    builder, database, monkeypatch, net, nodes, linker, seed
):
    """Computers round differently, and still have to build the same."""
    wanted = build(builder, database, net, nodes, linker)
    rng = np.random.default_rng(seed)
    resize = scaler_module.resize
    joint_energies = Linkers.joint_energies

    def rough(values):
        return values + 1e-9 * rng.normal(size=np.shape(values))

    monkeypatch.setattr(
        scaler_module,
        "resize",
        lambda topology, edges, positions, cell: resize(
            topology, edges, rough(positions), rough(cell)
        ),
    )
    monkeypatch.setattr(
        Linkers,
        "joint_energies",
        lambda self, *state: rough(joint_energies(self, *state)),
    )
    found = build(builder, database, net, nodes, linker)
    apart = found.atoms.positions - wanted.atoms.positions
    apart = np.linalg.solve(wanted.atoms.cell[:].T, apart.T).T
    apart -= np.rint(apart)
    np.testing.assert_allclose(apart @ wanted.atoms.cell[:], 0, atol=1e-4)


def test_equally_good_nodes_are_compared_in_the_structure(builder, database):
    """The uranyl groups can point to either side of their three linkers.

    For the joints that is the same. Atoms come closer on one side.
    """
    framework = build(builder, database, "rht", ["N22", "N682"], "E44")
    assert symmetry(framework)[0] == "Fm-3m"


@pytest.mark.parametrize(
    ("net", "nodes", "space_group"),
    [
        ("spn", ["N10", "N16"], "F-43m"),
        ("pyr", ["N10", "N16"], "P2_13"),
        # The group of HKUST-1.
        ("tbo", ["N10", "N409"], "Fm-3m"),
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
    assert symmetry(framework)[0] == "Im-3"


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


@pytest.mark.parametrize(
    ("net", "node", "space_group"),
    [
        # Half of the metal atoms get four C, the others four N.
        ("dia", "N_tetrahedral_Zn", "F-43m"),
        ("nbo", "N_square_Cu", "Im-3"),
        ("sod", "N_tetrahedral_Zn", "Im-3"),
    ],
)
def test_cyanide_gets_a_regular_order(
    builder, database, net, node, space_group
):
    """It is straight, so only the order of its ends is left to choose."""
    cyanide = BuildingBlock.from_atoms(
        ase.Atoms(
            "CNXX", [[0, 0, 0], [0, 0, 1.15], [0, 0, -0.75], [0, 0, 1.9]]
        ),
        "E_cyanide",
        bonds=[(0, 1), (0, 2), (1, 3)],
    )
    framework = build(builder, database, net, [node], cyanide)
    assert symmetry(framework)[0] == space_group


def test_linkers_between_different_nodes_keep_their_direction(
    builder, database, monkeypatch
):
    """Which end goes to which node is asked for by their types."""
    nodes = ["N_square_Pt", "N_tetrahedral_Zn"]
    alike = build(builder, database, "pts", nodes, "E142")
    monkeypatch.setattr(cells, "turn_alike", lambda task, draft: draft)
    apart = build(builder, database, "pts", nodes, "E142")
    for slot in alike.info["topology"].edge_indices:
        np.testing.assert_array_equal(
            alike.info["permutations"][slot], apart.info["permutations"][slot]
        )


def test_atoms_do_not_overlap_much_more_for_it(builder, database, monkeypatch):
    """Four bromine atoms on each ring leave no room for the full symmetry."""
    crowded = ("dia", ["N_tetrahedral_Zn"], "E185")
    alike = build(builder, database, *crowded).info
    monkeypatch.setattr(cells, "turn_alike", lambda task, draft: draft)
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
    # Wong-Ng et al., Powder Diffr. 2011, 26, 234
    assert framework.atoms.cell.cellpar()[0] == pytest.approx(17.01, rel=0.01)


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
    monkeypatch.setattr(cells, "turn_alike", lambda task, draft: draft)
    apart = build(builder, database, net, [node], "E14")
    np.testing.assert_allclose(
        alike.atoms.positions, apart.atoms.positions, rtol=0, atol=1e-6
    )


def build_slots(builder, database, net, node, linkers):
    """Give every edge a linker of its own, or none."""
    blocks = [None] * net.n_slots
    for slot in net.node_indices:
        blocks[slot] = database.get_building_block(node)
    for slot, name in zip(net.edge_indices, linkers, strict=True):
        blocks[slot] = name and database.get_building_block(name)
    return builder.build(net, blocks, settle=False, max_enlarged_atoms=0)


@pytest.mark.parametrize(
    ("net", "subgroup", "linker", "space_group"),
    [
        ("dia", "F-43m", "E14", "I-4m2"),
        ("sod", "Pm-3n", "E_2-methylimidazolate", "P-43n"),
    ],
)
def test_two_metals_in_turn(
    builder, database, net, subgroup, linker, space_group
):
    """The net lists some edges from one metal to the other, some back."""
    net = database.get_topology(net)
    (step,) = (s for s in maximal_subgroups(net) if s.space_group == subgroup)
    net = lower_symmetry(net, step)
    linker = database.get_building_block(linker)
    framework = builder.build_by_type(
        net,
        {
            n: database.get_building_block(f"N_tetrahedral_{metal}")
            for n, metal in enumerate(["Zn", "Cd"])
        },
        {tuple(edge): linker for edge in net.unique_edge_types},
        settle=False,
    )
    assert symmetry(framework)[0] == space_group


def test_straight_linkers_do_not_forbid_an_axis(builder, database):
    """C2 looks the same after any turn about its axis."""
    net = database.get_topology("fsc")
    framework = builder.build_by_type(
        net,
        {
            0: database.get_building_block("N_square_Cu"),
            1: database.get_building_block("N_octahedral_Fe"),
        },
        {
            (0, 1): database.get_building_block("E_2-methylimidazolate"),
            (1, 1): database.get_building_block("E44"),
        },
        settle=False,
    )
    assert symmetry(framework) == ("P222", 9)


@pytest.mark.parametrize("place", [0, 1, 2])
def test_different_linkers_on_one_type_of_edge(builder, database, place):
    """Only equal linkers can be alike, wherever they are in the list."""
    linkers = ["E44"] * 3
    linkers[place] = "E14"
    net = database.get_topology("pcu")
    framework = build_slots(builder, database, net, "N16", linkers)
    assert symmetry(framework)[0] == "Cmm2"
    framework = build_slots(builder, database, net, "N_octahedral_Fe", linkers)
    assert symmetry(framework)[0] == "Cmmm"


@pytest.mark.parametrize(
    ("net", "repeats", "node"), [("pcu", (2, 1, 1), "N16"), ("dia", 1, "N238")]
)
def test_empty_edges_do_not_make_it_worse(
    builder, database, monkeypatch, net, repeats, node
):
    net = database.get_topology(net) * repeats
    linkers = ["E14" if n % 4 else None for n in range(net.n_edges)]
    alike = build_slots(builder, database, net, node, linkers)
    monkeypatch.setattr(cells, "turn_alike", lambda task, draft: draft)
    apart = build_slots(builder, database, net, node, linkers)
    assert alike.info["strain"] <= apart.info["strain"] + 1e-6
    assert alike.info["min_contact"] >= apart.info["min_contact"] - 1e-6


def test_strain_does_not_rise_for_nothing(builder, database, monkeypatch):
    """Here another arrangement is as regular as the first one."""
    nodes = ["N282", "N419"]
    alike = build(builder, database, "edc", nodes, "E139")
    monkeypatch.setattr(cells, "turn_alike", lambda task, draft: draft)
    apart = build(builder, database, "edc", nodes, "E139")
    assert alike.info["strain"] <= apart.info["strain"] + 1e-6
