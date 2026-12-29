"""Frameworks from rods and sheets, compared with published crystals."""

import re
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import ase
import ase.io
import ase.neighborlist
import networkx as nx
import numpy as np
import pytest
import spglib
from ase.data import covalent_radii
from ase.geometry import cell_to_cellpar
from ase.spacegroup import crystal
from scipy.spatial.transform import Rotation

from pormake import BuildingBlock, Database, Topology, find_doubts
from pormake.assembly.capping import cap_ends
from pormake.blocks.periodic_block import PeriodicBlock, cut_blocks
from pormake.blocks.periodic_index import load_periodic_block as load
from pormake.nets.net import NetDescription, NetNode
from pormake.rods_sheets import arrangements, making_room
from pormake.rods_sheets.combining import search
from pormake.rods_sheets.common_period import _common_multiple
from pormake.rods_sheets.copies import distinct
from pormake.rods_sheets.parallel_task import make_task
from pormake.rods_sheets.periodic_builder import (
    PeriodicBuilder,
    PeriodicBuildError,
    stack,
)

HEXAGONAL = (120.0, "P6/mmm")
TETRAGONAL = (90.0, "P4/mmm")

# COD 1517474, Zn2(dobdc) at 10 K. The experimental cell is an R-3 one with
# three times the content of the cell that is built.
MOF_74 = crystal(
    ["Zn", "O", "O", "O", "C", "C", "C", "C", "H"],
    [
        (0.3833, 0.3534, 0.1394),
        (0.3305, 0.2968, 0.3816),
        (0.2999, 0.2273, 0.6027),
        (0.3541, 0.2723, 0.0013),
        (0.3166, 0.2450, 0.4287),
        (0.3267, 0.2058, 0.2859),
        (0.3441, 0.2235, 0.0940),
        (0.3521, 0.1845, -0.0294),
        (0.3651, 0.1942, -0.158),
    ],
    spacegroup=148,
    cellpar=[25.9292, 25.9292, 6.7962, 90, 90, 120],
)

# COD 4002106, Al(OH)(bdc) in the open form, without hydrogen.
MIL_53 = crystal(
    ["Al", "O", "O", "C", "C", "C"],
    [
        (0.25, 0.25, 0.75),
        (0.0, 0.25, 0.6863),
        (0.16551, 0.16834, 0.84281),
        (-0.1908, 0.03541, 0.9673),
        (0.0, 0.0629, 0.9459),
        (0.0, 0.1369, 0.8703),
    ],
    spacegroup=74,
    cellpar=[6.62905, 16.73997, 12.81723, 90, 90, 90],
)

# COD 7038645, Zn2(bdc)2(dabco), with split oxygen atoms at their mean and
# without the CH2 groups, which are disordered over four orientations.
PILLARED = crystal(
    ["Zn", "O", "N", "C", "C", "C", "H"],
    [
        (0.0, 0.0, 0.34992),
        (0.18272, 0.0, 0.38486),
        (0.0, 0.0, 0.1337),
        (0.2353, 0.0, 0.5),
        (0.3728, 0.0, 0.5),
        (0.43672, 0.0, 0.6214),
        (0.3948, 0.0, 0.7055),
    ],
    spacegroup=123,
    cellpar=[10.9399, 10.9399, 9.6140, 90, 90, 90],
)


def layer(name, lattice, a, coordination, position):
    """Return a layer net with one kind of node and edges of unit length."""
    angle, group = lattice
    return Topology.from_net(
        NetDescription(
            name=name,
            space_group=group,
            cell=(a, a, 10.0, 90.0, 90.0, angle),
            nodes=(NetNode("V1", coordination, position),),
            edges=(),
            periodicity=2,
        )
    )


@pytest.fixture(scope="module")
def hcb():
    """Return the honeycomb net."""
    return layer("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))


@pytest.fixture(scope="module")
def sql():
    """Return the square net."""
    return layer("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0))


@pytest.fixture(scope="module")
def kgm():
    """Return the kagome net."""
    return layer("kgm", HEXAGONAL, 2.0, 4, (0.5, 0.0, 0.0))


def build(net, node, edge=None, **options):
    """Build a framework from one kind of node and linker."""
    return PeriodicBuilder().build(net, blocks(net, node, edge), **options)


def blocks(net, node, edge=None):
    """Return the same node and the same linker for all slots of a net."""
    return [node if i in net.node_indices else edge for i in range(net.n_slots)]


def symmetry(atoms, tolerance=0.05):
    """Return the space group number and the conventional cell."""
    data = spglib.get_symmetry_dataset(
        (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
        symprec=tolerance,
    )
    return data.number, cell_to_cellpar(data.std_lattice)


def neighbors(atoms):
    """Count the bonds between all pairs of atoms, going by distance."""
    first, second = ase.neighborlist.neighbor_list(
        "ij", atoms, 1.2 * covalent_radii[atoms.numbers]
    )
    pairs = Counter(
        (min(pair), max(pair))
        for pair in zip(first.tolist(), second.tolist(), strict=True)
    )
    return {pair: n // 2 for pair, n in pairs.items()}


def bond_graph(atoms):
    """Return the bond graph of a primitive cell without hydrogen.

    Two crystals with equal graphs have the same atoms, each with the same
    neighbors, second neighbors and so on.
    """
    cell, positions, numbers = spglib.find_primitive(
        (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
        symprec=0.05,
    )
    heavy = numbers != 1
    atoms = ase.Atoms(
        numbers=numbers[heavy],
        scaled_positions=positions[heavy],
        cell=cell,
        pbc=True,
    )
    graph = nx.Graph()
    graph.add_nodes_from(
        (i, {"number": int(number)}) for i, number in enumerate(atoms.numbers)
    )
    graph.add_edges_from(
        (i, j, {"bonds": n}) for (i, j), n in neighbors(atoms).items()
    )
    return graph


def same_bonds(atoms, others):
    """Return whether two crystals have the same bond graph."""
    return nx.is_isomorphic(
        bond_graph(atoms),
        bond_graph(others),
        node_match=lambda a, b: a["number"] == b["number"],
        edge_match=lambda a, b: a["bonds"] == b["bonds"],
    )


def assert_sound(framework):
    """Check that bonds are bonds, everything else is apart, joints fit."""
    stored = Counter(
        (min(pair), max(pair)) for pair in framework.bonds.tolist()
    )
    assert dict(stored) == neighbors(framework.atoms)
    assert framework.info["min_contact"] > 0.75
    assert "X" not in framework.atoms.get_chemical_symbols()
    assert np.linalg.det(framework.atoms.cell.array) > 0


# Real materials.


def test_mof_74_equals_the_experiment(hcb):
    """Rods alternate in handedness, and their heights give the R-3 cell."""
    framework = build(hcb, load("Zn-MOF-74"), load("dobdc-ring"))
    assert_sound(framework)
    assert framework.atoms.get_chemical_formula() == "C24H6O18Zn6"
    number, cell = symmetry(framework.atoms)
    assert number == 148
    np.testing.assert_allclose(
        cell, [25.929, 25.929, 6.796, 90, 90, 120], atol=0.01
    )
    assert same_bonds(framework.atoms, MOF_74)
    assert framework.info["max_gap"] < 1e-3


def test_mil_53_has_the_bonds_and_symmetry_of_the_experiment(sql):
    """The rods set the angle of the rhombic channels.

    That angle is soft in the real material: the published diagonals vary by
    more than an angstrom with temperature and guests. The distance between
    neighboring rods depends on the linker only.
    """
    framework = build(sql, load("Al-MIL-53"), load("phenylene"))
    assert_sound(framework)
    assert framework.atoms.get_chemical_formula() == "C16H10Al2O10"
    number, (a, b, c, *angles) = symmetry(framework.atoms)
    assert number == 74
    assert angles == pytest.approx([90, 90, 90])
    assert a == pytest.approx(6.629, abs=1e-3)
    assert [b, c] == pytest.approx([16.740, 12.817], rel=0.04)
    assert np.hypot(b, c) / 2 == pytest.approx(10.542, rel=0.015)
    assert same_bonds(framework.atoms, MIL_53)


def test_a_crystal_is_rebuilt_from_its_own_units(sql):
    """The bonds at the ends of this linker miss its axis by some degrees.

    It fits if its plane is turned the right way round, and not if turned by
    180 degrees from there, which leaves the plane the same.
    """
    first, second, lengths = ase.neighborlist.neighbor_list("ijd", MIL_53, 1.7)
    is_carbon = MIL_53.numbers == 6
    cuts = [
        (i, j)
        for i, j, length in zip(first, second, lengths, strict=True)
        if is_carbon[[i, j]].all() and length > 1.5
    ]
    units = cut_blocks(MIL_53, cuts)
    rod = next(unit for unit in units if isinstance(unit, PeriodicBlock))
    linker = next(unit for unit in units if isinstance(unit, BuildingBlock))

    framework = build(sql, rod, linker)
    assert framework.info["max_bend"] < 0.1
    number, cell = symmetry(framework.atoms)
    assert number == 74
    assert cell == pytest.approx(symmetry(MIL_53)[1], abs=0.01)


def test_a_pillared_layer_equals_the_experiment():
    """Sheets stack through the pillars, straight above each other."""
    framework = build(stack(), load("Zn2-bdc2"), load("dabco"))
    assert_sound(framework)
    assert framework.atoms.get_chemical_formula() == "C22H20N2O8Zn2"
    np.testing.assert_allclose(
        framework.atoms.cell.cellpar(),
        [10.940, 10.940, 9.614, 90, 90, 90],
        atol=0.01,
    )
    # The CH2 groups stand 1.35 angstrom off the axis through Zn and N. One
    # ordered orientation of them breaks the fourfold axis of the rest.
    assert symmetry(framework.atoms)[0] == 25
    across = framework.atoms.get_scaled_positions()[:, :2]
    off_axis = np.linalg.norm((across - np.rint(across)) * 10.940, axis=1)
    pillar = np.isin(framework.atoms.numbers, [1, 6]) & (off_axis < 2.3)
    assert np.count_nonzero(pillar) == 18
    ordered = framework.atoms[~pillar]
    assert symmetry(ordered)[0] == 123
    assert same_bonds(ordered, PILLARED)


@pytest.mark.parametrize(
    ("rod", "numbers", "a"),
    [
        # COD 1547804, Zn2(pc-dobpdc) with an amine on every Zn.
        ("Zn-IRMOF-74", {148}, 36.594),
        # COD 1567635, Zn2(dobpdc) with an amine on every Zn; P3_121 or its
        # mirror image P3_221.
        ("Zn-dobpdc", {152, 154}, 21.598),
    ],
)
def test_rods_from_one_material_predict_another(hcb, rod, numbers, a):
    """Two isomers of a longer linker crystallize in different groups.

    The rods come from MOF-74; nothing was taken from the materials that are
    compared. Of the two ways to join the rods, the first material has the
    better one, the second the other one.
    """
    found = {
        symmetry(framework.atoms)[0]: framework
        for framework in PeriodicBuilder().build_all(
            hcb, blocks(hcb, load(rod))
        )
    }
    assert set(found) in ({148, 152}, {148, 154})
    (number,) = numbers & set(found)
    assert symmetry(found[number].atoms)[1][0] == pytest.approx(a, rel=0.02)
    if number == 148:
        assert next(iter(found)) == 148


# Other linkers.


@pytest.mark.parametrize(
    ("net", "rod", "linker", "number"),
    [
        ("hcb", "Zn-IRMOF-74", "E14", 148),
        ("sql", "Al-MIL-53", "E34", 74),
    ],
)
def test_longer_linkers_from_the_database_expand_rod_frameworks(
    net, rod, linker, number, database, request
):
    """Rods move apart by the length of the linker and keep their symmetry."""
    net = request.getfixturevalue(net)
    short = None if rod == "Zn-IRMOF-74" else load("phenylene")
    before = build(net, load(rod), short)
    after = build(net, load(rod), database.get_bb(linker))
    assert_sound(after)
    assert symmetry(after.atoms, 0.1)[0] == number
    assert after.atoms.cell[2] == pytest.approx(before.atoms.cell[2])
    assert after.info["max_bend"] < 1.0

    def distance(framework):
        """Return the distance between neighboring rods."""
        topology = framework.info["topology"]
        edge = topology.edge_indices[0]
        first, second = topology.neighbor_list[edge]
        vector = second.distance_vector - first.distance_vector
        return np.linalg.norm(vector[:2])

    length = np.ptp(database.get_bb(linker).connection_points, axis=0)
    length = np.linalg.norm(length)
    if short is not None:
        length -= np.linalg.norm(np.ptp(short.connection_points, axis=0))
    # Arms and linkers are neither radial nor level, so somewhat less.
    assert 0.7 * length < distance(after) - distance(before) < length + 0.01


def test_a_longer_pillar_moves_sheets_apart(database):
    """The cell grows by exactly the length of the inserted ring."""
    sheet = load("Zn2-bdc2-py2")
    # COD 4122745, a bipyridine-type pillar of the same length: c = 14.064.
    short = build(stack(), sheet)
    assert short.atoms.cell[2, 2] == pytest.approx(14.064, rel=0.01)
    long = build(stack(), sheet, database.get_bb("E14"))
    assert_sound(long)
    assert long.atoms.cell[2, 2] - short.atoms.cell[2, 2] == pytest.approx(
        4.30, abs=0.01
    )
    assert symmetry(long.atoms)[0] == 65


@pytest.mark.parametrize(("linker", "twist"), [("E17", 15.0), ("E5", 30.0)])
def test_bulky_linkers_turn_about_their_axis_to_make_room(
    sql, database, linker, twist
):
    """Coplanar with the carboxylates, they would run into each other."""
    framework = build(sql, load("Al-MIL-53"), database.get_bb(linker))

    assert framework.info["min_contact"] > 0.75
    # No further than necessary.
    assert framework.info["max_twist"] == pytest.approx(twist, abs=2.0)
    # Turning costs neither gaps nor bends.
    assert framework.info["max_gap"] < 0.05
    assert framework.info["max_bend"] < 2.0
    assert_sound(framework)


def test_linkers_turn_in_the_same_sense_around_a_rod(hcb):
    """A turn costs mirror planes, but no rotations and no inversions."""
    framework = build(hcb, load("Zn-IRMOF-74"), load("phenylene"))
    assert_sound(framework)
    assert framework.info["max_twist"] > 10.0
    assert symmetry(framework.atoms)[0] == 148


def test_bent_linkers_turn_about_the_line_between_their_ends(database):
    """This bends their joints, but no more than a bond allows."""
    framework = build(stack(), load("Zn2-bdc2-py2"), database.get_bb("E212"))
    assert framework.info["min_contact"] >= 0.75
    assert 10 < framework.info["max_bend"] < 24
    assert framework.info["max_gap"] < 0.05
    assert_sound(framework)


def test_the_arrangement_that_bends_least_to_make_room_wins(database):
    """Both fit equally well as long as their atoms may overlap."""
    bbs = blocks(stack(), load("Zn2-bdc2-py2"), database.get_bb("E134"))
    found = PeriodicBuilder().build_all(stack(), bbs)
    assert all(f.info["min_contact"] >= 0.75 for f in found)
    bends = [f.info["max_bend"] for f in found]
    assert 10 < bends[0] < bends[1] - 0.5

    framework = PeriodicBuilder().build(stack(), bbs)
    assert np.allclose(found[0].atoms.positions, framework.atoms.positions)


def test_joints_are_bent_on_purpose_where_that_fits_better(hcb, database):
    """The best arrangement that has room by itself bends them by 11 degrees."""
    framework = build(hcb, load("Zn-IRMOF-74"), database.get_bb("E54"))
    assert framework.info["min_contact"] >= 0.75
    assert framework.info["max_bend"] < 4


def test_joints_are_not_bent_on_purpose_where_an_arrangement_fits(
    sql, database
):
    """Not even if that brings planes closer to being coplanar."""
    bbs = blocks(sql, load("Al-MIL-53"), database.get_bb("E85"))
    found = [f.info for f in PeriodicBuilder().build_all(sql, bbs)]
    free = [info for info in found if info["min_contact"] >= 0.75]
    assert free[0]["max_bend"] < 0.1
    assert any(
        info["max_bend"] > 10 and info["max_twist"] < free[0]["max_twist"] - 60
        for info in free
    )


def test_straight_joints_come_before_coplanar_groups(hcb, database):
    """Another arrangement has smaller twists, but bends of 10 degrees."""
    framework = build(hcb, load("Zn-IRMOF-74"), database.get_bb("E81"))
    assert framework.info["min_contact"] >= 0.75
    assert framework.info["max_bend"] < 0.1


def test_joints_are_not_bent_in_vain(hcb, caplog):
    """No turn makes enough room."""
    linker = Database(repaired=False).get_bb("E211")
    framework = build(hcb, load("Zn-IRMOF-74"), linker)
    assert 0.41 < framework.info["min_contact"] < 0.75
    assert framework.info["max_bend"] < 0.1
    assert "Atoms overlap" in caplog.text


def test_joints_are_not_bent_for_an_overlap_of_next_to_nothing(
    hcb, monkeypatch
):
    """Bends of 20 degrees would make enough room."""
    # The closest contact of this linker is 0.753.
    linker = Database(repaired=False).get_bb("E119")
    for module in arrangements, making_room:
        monkeypatch.setattr(module, "CLASH_FRACTION", 0.76)
    framework = build(hcb, load("Zn-IRMOF-74"), linker, max_enlarged_atoms=0)
    assert 0.75 < framework.info["min_contact"] < 0.76
    assert framework.info["max_bend"] < 1


def test_a_hydrogen_bond_inside_a_linker_is_no_overlap(sql, caplog, tmp_path):
    """Blocks are rigid, so it says nothing about how they are arranged."""
    # Two acid groups, X-C(=O)-O-H and its image, as in the dimer of an acid.
    half = [
        ("X", 2.70, 0.00),
        ("C", 1.95, 0.00),
        ("O", 1.35, 1.10),
        ("O", 1.35, -1.12),
        ("H", 0.35, -1.10),
    ]
    rows = [(e, x, y, 0.0) for e, x, y in half]
    rows += [(e, -x, -y, 0.0) for e, x, y in half]
    bonds = [(0, 1), (1, 2), (1, 3), (3, 4)]
    bonds += [(i + 5, j + 5) for i, j in bonds]
    linker = write_linker(tmp_path / "acid-dimer.xyz", rows, bonds)
    inside = linker.atoms.get_distance(4, 7)
    assert inside < 0.65 * (1.20 + 1.52)

    framework = build(sql, load("Al-MIL-53"), linker)
    assert framework.info["min_contact"] >= 0.75
    # Nor is the linker turned out of the plane of the carboxylates.
    assert framework.info["max_twist"] < 1.0
    assert "overlap" not in caplog.text


def test_a_file_shows_a_net_laid_on_its_face_and_no_mirror_image(sql, tmp_path):
    """The cell vectors that follow from this rod are left-handed."""
    framework = build(sql, load("R417"), max_enlarged_atoms=0)
    atoms, net = framework.atoms, framework.info["topology"].atoms
    np.testing.assert_allclose(net.cell.array, atoms.cell.array)
    assert np.linalg.det(atoms.cell.array) > 0
    first, second = atoms.positions[framework.bonds.T]
    there = second + framework.bond_images @ atoms.cell.array
    assert np.linalg.norm(there - first, axis=1).max() < 3
    # Only the direction of the rod was open, not that of the layer net.
    for slot in sql.edge_indices:
        image, given = (
            n.get_edge_ends(slot)[2] for n in (framework.info["topology"], sql)
        )
        assert tuple(image[:2]) == tuple(given[:2])

    framework.write_cif(tmp_path / "written.cif")
    written = ase.io.read(tmp_path / "written.cif")
    turn = np.linalg.solve(atoms.cell.array, written.cell.array)
    assert np.linalg.det(turn) == pytest.approx(1, abs=1e-3)


def test_images_of_one_linker_can_overlap(sql, tmp_path):
    """Only what is inside a block is left out, not its periodic images."""
    # The period of the rod is 6.6 angstrom, and this is 8 angstrom wide.
    rows = [("X", 1.40, 0.0, 0.0), ("C", 0.65, 0.0, 0.0)]
    rows += [("C", -0.65, 0.0, 0.0), ("X", -1.40, 0.0, 0.0)]
    rows += [("Br", 0.65, 0.0, 4.0), ("Br", 0.65, 0.0, -4.0)]
    rows += [("Br", 0.65, 4.0, 0.0), ("Br", 0.65, -4.0, 0.0)]
    bonds = [(0, 1), (1, 2), (2, 3), (1, 4), (1, 5), (1, 6), (1, 7)]
    linker = write_linker(tmp_path / "wide.xyz", rows, bonds)
    framework = build(sql, load("Al-MIL-53"), linker)
    assert framework.info["min_contact"] < 0.75


def test_linkers_with_parallel_but_offset_ends_keep_their_fit(sql, database):
    """They cannot turn about the line between their ends without bending."""
    # HC=CH, which gives aluminum fumarate.
    framework = build(sql, load("Al-MIL-53"), database.get_bb("E19"))
    assert_sound(framework)
    assert framework.info["max_gap"] < 0.01
    assert framework.info["max_bend"] < 1.0


@pytest.mark.parametrize("linker", ["E90", "E106"])
def test_bonds_that_a_linker_file_lists_twice_count_once(linker, database):
    framework = build(stack(), load("Zn2-bdc2-py2"), database.get_bb(linker))
    pairs = [tuple(sorted(pair)) for pair in framework.bonds.tolist()]
    assert len(pairs) == len(set(pairs)) == len(framework.bond_types)


def test_the_best_joint_of_one_edge_may_not_suit_the_others(kgm, database):
    """With the second best on some edges, everything fits."""
    framework = build(kgm, load("Al-MIL-53"), database.get_bb("E65"))
    assert_sound(framework)
    assert framework.info["max_bend"] < 5.0


def test_copies_of_one_arrangement_do_not_hide_a_better_one(hcb, skewed_block):
    """The symmetry of net and rod repeats every poor fit many times."""
    framework = build(hcb, load("Zn-IRMOF-74"), skewed_block("E58"))
    assert framework.info["max_bend"] < 1.0


def with_groups_along_x(name, group, places):
    """Return the Zn2(bdc)2 sheet with other rings in one direction.

    ``places`` are indices of ring hydrogen atoms, and ``group`` lists the
    atoms that replace each of them with their distances from the ring.
    """
    sheet = load("Zn2-bdc2")
    atoms = sheet.atoms.copy()
    for h in places:
        assert atoms.symbols[h] == "H"
        ((bond, end),) = np.argwhere(sheet.bonds == h)
        outward = sheet.bond_vectors[bond] * (1 if end == 1 else -1)
        start = atoms.positions[h] - outward
        outward = outward / np.linalg.norm(outward)
        for symbol, distance in group:
            atoms += ase.Atoms(symbol, [start + distance * outward])
    del atoms[list(places)]
    return PeriodicBlock.from_atoms(atoms, name)


def test_arrangements_that_differ_in_their_linkers_only_are_not_copies():
    """The same sheets leave more room for dabco in one place than another."""
    sheet = with_groups_along_x(
        "Zn2-bdc-bdcCN2", [("C", 1.43), ("N", 2.58)], [26, 30]
    )
    framework = build(stack(2), sheet, load("dabco"))
    assert framework.info["min_contact"] > 0.75


def test_crossed_and_parallel_sheets_are_not_copies():
    """Both have the same volume, and all bonds fit in both."""
    sheet = with_groups_along_x(
        "Zn2-bdc-bdcF4", [("F", 1.35)], [26, 27, 30, 31]
    )
    net = stack(2)
    frameworks = PeriodicBuilder().build_all(
        net, blocks(net, sheet, load("phenylene"))
    )

    def rings(framework):
        """Return whether the fluorinated rings run the same way."""
        atoms = framework.atoms
        is_fluorine = atoms.numbers == 9
        fluorine = atoms.positions[is_fluorine]
        # The first sheet is at height 0, the second one in the middle.
        height = atoms.get_scaled_positions()[is_fluorine, 2]
        upper = np.abs(height - 0.5) < 0.25
        # Within a sheet, all F atoms lie in one plane across x or y.
        across = [
            np.ptp(np.cos(2 * np.pi * f / 10.9399), axis=0).argmin()
            for f in (fluorine[upper][:, :2], fluorine[~upper][:, :2])
        ]
        return across[0] == across[1]

    assert {rings(f) for f in frameworks} == {True, False}


@pytest.mark.parametrize("linker", ["E19", "E127"])
def test_arrangements_without_overlap_come_first(hcb, database, linker):
    """A bent linker may fit best where it folds back onto its rod."""
    bbs = blocks(hcb, load("Zn-IRMOF-74"), database.get_bb(linker))
    frameworks = PeriodicBuilder().build_all(hcb, bbs)
    overlaps = [f.info["min_contact"] < 0.75 for f in frameworks]
    assert overlaps == sorted(overlaps)
    assert not overlaps[0]
    assert overlaps[-1]
    # The builder logs only what is wrong with the first.
    text = "".join(find_doubts(frameworks[-1]))
    assert "Atoms overlap" in text
    first, second = map(int, re.findall(r"atoms (\d+) and (\d+)", text)[0])
    distance = frameworks[-1].atoms.get_distance(first, second, mic=True)
    assert f"{distance:.2f} angstrom apart" in text
    assert "Atoms overlap" not in "".join(find_doubts(frameworks[0]))
    first = PeriodicBuilder().build(hcb, bbs)
    np.testing.assert_allclose(first.atoms.cell, frameworks[0].atoms.cell)


def write_linker(path, rows, bonds):
    """Write a finite block file and load it."""
    lines = [str(len(rows)), path.stem]
    lines += ["{} {} {} {}".format(*row) for row in rows]
    lines += [f"{i} {j} S" for i, j in bonds]
    path.write_text("\n".join(lines) + "\n")
    return BuildingBlock(path)


def test_an_atom_overlaps_with_the_image_of_its_neighbor(sql, tmp_path):
    """Two F atoms on one Si are close anyway, but not those one period on."""
    arms = [[4, 0, 0], [-4, 0, 0], [0, 4, 0], [0, -4, 0]]
    rod = PeriodicBlock.from_atoms(
        ase.Atoms(
            "ZnX4",
            positions=[[0, 0, 0], *arms],
            cell=[0, 0, 4.0],
            pbc=[False, False, True],
        ),
        "short",
        bonds=[(0, k) for k in range(1, 5)],
    )
    linker = write_linker(
        tmp_path / "SiF4.xyz",
        [
            ("Si", 0, 0, 0),
            ("F", 0, 1.68, 0),
            ("F", 0, -1.68, 0),
            ("F", 0, 0, 1.68),
            ("F", 0, 0, -1.68),
            ("X", 1, 0, 0),
            ("X", -1, 0, 0),
        ],
        [(0, k) for k in range(1, 7)],
    )
    framework = build(sql, rod, linker)
    first, second, distances = ase.neighborlist.neighbor_list(
        "ijd", framework.atoms, 2.3
    )
    fluorine = framework.atoms.numbers == 9
    # Within a linker they are 2.38 angstrom apart.
    shortest = distances[fluorine[first] & fluorine[second]].min()
    # The van der Waals radius of fluorine is 1.47 angstrom.
    assert framework.info["min_contact"] == pytest.approx(shortest / 2.94)


def test_an_overlap_that_no_turn_removes_is_reported(sql, database, caplog):
    framework = build(sql, load("Al-MIL-53"), database.get_bb("E89"))

    assert framework.info["min_contact"] < 0.75
    assert "Atoms overlap" in caplog.text


@pytest.mark.parametrize("make", ["build", "build_all"])
@pytest.mark.parametrize("linker", ["E14", "E34", "E1"])
def test_a_cell_without_room_is_refused(database, make, linker):
    """The connection points of this sheet lie 6 angstrom deep inside of it.

    A short linker between them presses the sheets into each other. With E14 the cell
    would have a height of 0.17 angstrom.
    """
    bbs = blocks(stack(), database.get_bb("S119"), database.get_bb(linker))
    with pytest.raises(
        PeriodicBuildError, match=f"S119 and {linker} .* no room for the atoms"
    ):
        getattr(PeriodicBuilder(), make)(stack(), bbs)


def test_bonds_keep_the_images_of_the_rod(sql, database):
    """The CIF file need not guess them from the nearest copies of the atoms."""
    rod = load("Al-MIL-53")
    framework = build(sql, rod, database.get_bb("E14"))
    first, second = framework.bonds.T
    atoms = framework.atoms
    vectors = (
        atoms.positions[second]
        + framework.bond_images @ atoms.cell.array
        - atoms.positions[first]
    )
    real = (rod.atoms.numbers[rod.bonds] != 0).all(axis=1)
    expected = np.linalg.norm(rod.bond_vectors[real], axis=1)
    np.testing.assert_allclose(
        np.linalg.norm(vectors, axis=1)[: len(expected)], expected, atol=1e-6
    )


def test_caps_that_replace_one_linker_can_overlap(sql, database, caplog):
    """The fluorine atoms are 1.55 angstrom apart, with radii of 1.47."""
    caps = cap_ends(database.get_bb("E19"), "F")
    framework = build(sql, load("Al-MIL-53"), caps)
    assert framework.info["min_contact"] == pytest.approx(1.55 / 2.94, abs=0.01)
    assert "Atoms overlap" in caplog.text


def test_the_net_decides_how_rods_are_arranged(kgm):
    """The chains of MIL-53 on a kagome net give MIL-68."""
    framework = build(kgm, load("Al-MIL-53"), load("phenylene"))
    assert_sound(framework)
    assert symmetry(framework.atoms)[0] == 63
    # The rods are made for rhombic channels; the misfit is reported.
    assert 10 < framework.info["max_bend"] < 30


def test_an_arbitrary_choice_is_reported(hcb, sql, caplog):
    """Two arrangements of this rod fit perfectly, and one is the crystal."""
    caplog.set_level("INFO", logger="pormake")
    first = build(hcb, load("Zn-dobpdc"))
    assert "build_all" in caplog.text

    found = PeriodicBuilder().build_all(hcb, blocks(hcb, load("Zn-dobpdc")))
    assert np.allclose(found[0].atoms.positions, first.atoms.positions)
    assert [symmetry(f.atoms)[0] for f in found] == [148, 152]

    # Here all other arrangements fit worse, or their atoms overlap.
    for net, rod, linker in (
        (sql, "Al-MIL-53", load("phenylene")),
        (hcb, "Zn-IRMOF-74", None),
    ):
        caplog.clear()
        build(net, load(rod), linker)
        assert "build_all" not in caplog.text


def test_strongly_bent_joints_are_reported(database, caplog):
    """The ends of E173 are not opposite to each other."""
    net, sheet = stack(), load("Zn2-bdc2-py2")
    bent = build(net, sheet, database.get_bb("E173"))
    assert 17 < bent.info["max_bend"] < 21
    assert "19 degrees" in caplog.text

    # Those of E97 are, within a few degrees.
    for linker in ("E14", "E97"):
        caplog.clear()
        straight = build(net, sheet, database.get_bb(linker))
        assert straight.info["max_bend"] < 10
        assert caplog.text == ""


# Handedness.


def with_stereocenters(rod):
    """Return the MOF-74 rod with one CHFCl group on every Zn, all alike."""
    atoms = rod.atoms.copy()
    for zn in np.flatnonzero(rod.atoms.numbers == 30):
        # The open site points away from the axis of the rod.
        outward = atoms.positions[zn] * [1, 1, 0]
        outward /= np.linalg.norm(outward)
        side = np.cross([0, 0, 1], outward)
        carbon = atoms.positions[zn] + 2.0 * outward
        atoms += ase.Atoms("C", [carbon])
        for k, (symbol, length) in enumerate(
            [("H", 1.09), ("F", 1.36), ("Cl", 1.77)]
        ):
            angle = 2 * np.pi * k / 3
            across = np.array([0, 0, np.cos(angle)]) + np.sin(angle) * side
            arm = outward / 3 + 8**0.5 / 3 * across
            atoms += ase.Atoms(symbol, [carbon + length * arm])
    return PeriodicBlock.from_atoms(atoms, "enantiopure")


def hands(framework):
    """Return how many of the CHFCl groups are left- and right-handed."""
    atoms = framework.atoms
    count = Counter()
    for carbon in np.flatnonzero(atoms.numbers == 6):
        arms = {
            atoms.symbols[k]: atoms.get_distance(carbon, k, True, True)
            for k in framework.bonds[(framework.bonds == carbon).any(axis=1)]
            .ravel()
            .tolist()
            if k != carbon
        }
        if "Cl" in arms:
            volume = np.linalg.det([arms["H"], arms["F"], arms["Cl"]])
            count[bool(volume > 0)] += 1
    return sorted(count.values())


def test_an_enantiopure_rod_gives_an_enantiopure_framework(hcb):
    """Stereocenters do not change their hand unless asked to."""
    bbs = blocks(hcb, with_stereocenters(load("Zn-MOF-74")), load("dobdc-ring"))
    builder = PeriodicBuilder()
    for framework in builder.build_all(hcb, bbs):
        assert hands(framework) == [6]
        assert framework.info["mirrored"] == ()

    racemic = builder.build(hcb, bbs, mirror=True)
    assert hands(racemic) == [3, 3]


def with_phosphonates(rod):
    """Return the MOF-74 rod with C-PO3 in place of C-CO2 and without O-C."""
    atoms, bonds = rod.atoms.copy(), rod.bonds.tolist()
    for point in rod.connection_point_indices:
        ((anchor, outward),) = neighbor_vectors(rod, point)
        if atoms.symbols[anchor] == "O":
            atoms.symbols[point] = "H"
            continue
        oxygens = [
            arm for k, arm in neighbor_vectors(rod, anchor) if k != point
        ]
        # Up along the rod, which its screw axis does not change.
        upward = np.cross(*oxygens)
        upward *= np.sign(upward[2]) / np.linalg.norm(upward)
        outward = -outward / np.linalg.norm(outward)
        atoms.symbols[anchor] = "P"
        center = atoms.positions[anchor]
        atoms.positions[point] = center + 0.9 * (0.58 * outward + 0.81 * upward)
        bonds.append((anchor, len(atoms)))
        atoms += ase.Atoms(
            "O", [center + 1.5 * (0.58 * outward - 0.81 * upward)]
        )
    return PeriodicBlock.from_atoms(atoms, "phosphonate", bonds)


def neighbor_vectors(rod, atom):
    """Return the neighbors of an atom with the vectors to them."""
    return [
        (int(j), vector) if i == atom else (int(i), -vector)
        for (i, j), vector in zip(rod.bonds, rod.bond_vectors, strict=True)
        if atom in (i, j)
    ]


def test_phosphonates_do_not_fix_the_hand_of_a_rod(hcb, database, caplog):
    """Their oxygen atoms differ in the metal atoms they hold only.

    Phosphonates with the rods of MOF-74 are centrosymmetric like MOF-74, for
    example STA-12.
    """
    caplog.set_level("INFO", logger="pormake")
    rod = with_phosphonates(load("Zn-MOF-74"))
    framework = build(hcb, rod, database.get_bb("E44"))
    assert symmetry(framework.atoms)[0] == 148
    assert len(framework.info["mirrored"]) == 1
    assert "stereocenter" not in caplog.text


def test_the_atoms_that_forbid_a_mirror_image_are_named(hcb, caplog):
    """The default excludes arrangements that may be the better ones."""
    caplog.set_level("INFO", logger="pormake")
    rod = with_stereocenters(load("Zn-MOF-74"))
    bbs = blocks(hcb, rod, load("dobdc-ring"))
    PeriodicBuilder().build(hcb, bbs)
    # Two nodes have the same block.
    (line,) = [m for m in caplog.messages if "stereocenter" in m]
    assert "enantiopure" in line
    assert "mirror=True" in line
    carbons = np.flatnonzero(rod.atoms.numbers == 6)[-3:]
    assert all(f"C{k}" in line for k in carbons)

    # Nothing was decided by default.
    for mirror in (True, False):
        caplog.clear()
        PeriodicBuilder().build(hcb, bbs, mirror=mirror)
        assert "stereocenter" not in caplog.text


def test_a_block_with_both_hands_excludes_nothing(caplog):
    """Its mirror image is the block itself."""
    caplog.set_level("INFO", logger="pormake")
    atoms = load("Zn2-bdc2").atoms.copy()
    tetrahedron = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    # Bond lengths of 1.09, 1.36, 1.77 and 1.94 angstrom.
    arms = tetrahedron * np.array([[0.63], [0.79], [1.02], [1.12]])
    guest = ase.Atoms("CHFClBr", [[0, 0, 0], *arms])
    guest.translate(atoms.cell.sum(axis=0) / 2 + [0, 0, 3])
    atoms += guest
    guest.positions[:, 2] *= -1
    atoms += guest

    sheet = PeriodicBlock.from_atoms(atoms, "both hands")
    assert len(sheet.stereocenters) == 2
    build(stack(), sheet, load("dabco"))
    assert "stereocenter" not in caplog.text


def test_mirrored_rods_are_reported(hcb, caplog):
    """The rod of MOF-74 is a helix, and the crystal contains both hands."""
    bbs = blocks(hcb, load("Zn-MOF-74"), load("dobdc-ring"))
    caplog.set_level("INFO", logger="pormake")
    framework = PeriodicBuilder().build(hcb, bbs)
    assert len(framework.info["mirrored"]) == 1
    assert "mirror image" in caplog.text
    assert "Zn-MOF-74" in caplog.text


def test_mirroring_can_be_forbidden(hcb):
    """Rods of one hand cannot be related by the inversion of R-3."""
    bbs = blocks(hcb, load("Zn-dobpdc"))
    framework = PeriodicBuilder().build(hcb, bbs, mirror=False)
    assert framework.info["mirrored"] == ()
    # COD 1567635, or its mirror image.
    assert symmetry(framework.atoms)[0] in {152, 154}


def test_a_mirrored_rod_that_equals_the_original_is_not_reported(sql, kgm):
    """The chain of MIL-53 has mirror planes."""
    for net in (sql, kgm):
        framework = build(net, load("Al-MIL-53"), load("phenylene"))
        assert framework.info["mirrored"] == ()


# The report on the fit.


def test_junctions_describe_the_actual_misfit(kgm):
    """Gaps and bends agree with the placed blocks."""
    framework = build(kgm, load("Al-MIL-53"), load("phenylene"))
    info = framework.info
    assert len(info["junctions"]) == 2 * 6 * 1
    lattice = framework.atoms.cell.array
    for junction in info["junctions"]:
        node = info["located_bbs"][junction.node]
        (linker,) = info["located_bbs"][junction.edge]
        k = junction.connection_point
        own = node.atoms.positions[k]
        inward = node.bond_vectors[(node.bonds == k).any(axis=1)][0]
        inward *= 1 if k in node.bonds[:, 0] else -1
        offsets = (linker.connection_points - own) @ np.linalg.inv(lattice)
        offsets = (offsets - np.rint(offsets)) @ lattice
        gaps = np.linalg.norm(offsets, axis=1)
        assert gaps.min() == pytest.approx(junction.gap, abs=1e-6)
        x = linker.connection_point_indices[np.argmin(gaps)]
        (bond,) = (b for b in linker.bonds.tolist() if x in b)
        (carbon,) = set(bond) - {x}
        outward = linker.atoms.positions[x] - linker.atoms.positions[carbon]
        cosine = (outward @ inward) / (
            np.linalg.norm(outward) * np.linalg.norm(inward)
        )
        assert np.degrees(np.arccos(cosine)) == pytest.approx(
            junction.bend, abs=0.01
        )
    assert info["max_bend"] == max(j.bend for j in info["junctions"])


def test_rods_with_different_periods_meet_in_the_middle(hcb):
    """The strain is shared and reported."""
    rod = load("Zn-MOF-74")
    longer = rod.fitted((1,), rod.lattice * 1.01)
    bbs = blocks(hcb, rod, load("dobdc-ring"))
    bbs[hcb.node_indices[1]] = longer
    framework = PeriodicBuilder().build(hcb, bbs)
    assert framework.atoms.cell[2, 2] == pytest.approx(1.005 * 6.7962)
    assert framework.info["strains"] == pytest.approx(
        {0: 0.005, 1: 0.005}, abs=1e-4
    )
    assert 0 < framework.info["max_gap"] < 0.05


def test_a_double_period_holds_two_linkers_per_edge(hcb):
    """Connection points on one edge are paired up in the right order."""
    rod = load("Zn-MOF-74")
    double = rod.fitted((2,), 2 * rod.lattice)
    bbs = blocks(hcb, rod, load("dobdc-ring"))
    bbs[hcb.node_indices[1]] = double
    framework = PeriodicBuilder().build(hcb, bbs)
    assert_sound(framework)
    assert framework.atoms.get_chemical_formula() == "C48H12O36Zn12"
    number, cell = symmetry(framework.atoms)
    assert number == 148
    np.testing.assert_allclose(cell[:3], [25.929, 25.929, 6.796], atol=0.01)
    assert all(
        len(framework.info["located_bbs"][e]) == 2 for e in hcb.edge_indices
    )


# Properties of the build.


@pytest.mark.parametrize("seed", range(3))
def test_the_result_does_not_depend_on_how_a_rod_is_stored(hcb, seed):
    """Turning, shifting or mirroring a rod gives the same crystal."""
    random = np.random.default_rng(seed)
    angle = random.uniform(0, 2 * np.pi)
    cos, sin = np.cos(angle), np.sin(angle)
    matrix = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1.0]])
    matrix = np.diag(random.choice([-1.0, 1.0], 3)) @ matrix
    rod = load("Zn-MOF-74").transformed(matrix, random.uniform(-9, 9, 3))
    # The lattice vector may now point down, which files allow as well.
    rod = PeriodicBlock.from_atoms(rod.atoms, "moved", rod.bonds)
    framework = build(hcb, rod, load("dobdc-ring"))
    number, cell = symmetry(framework.atoms)
    assert number == 148
    np.testing.assert_allclose(cell[:3], [25.929, 25.929, 6.796], atol=0.01)


def with_rounding_errors(block, seed):
    """Return a block whose coordinates differ in the last digits."""
    rng = np.random.default_rng(seed)
    disturbed = deepcopy(block)
    positions = block.atoms.positions
    disturbed.atoms.set_positions(
        positions + rng.normal(0, 1e-12, (len(positions), 3))
    )
    if isinstance(block, PeriodicBlock):
        vectors = block.bond_vectors
        disturbed.bond_vectors = vectors + rng.normal(0, 1e-12, vectors.shape)
    return disturbed


def assert_same_atoms(framework, other, tolerance):
    """Check that two frameworks have the same cell and atoms."""
    cell = framework.atoms.cell.array
    assert np.allclose(other.atoms.cell.array, cell, atol=tolerance)
    offsets = other.atoms.positions - framework.atoms.positions
    offsets = offsets @ np.linalg.inv(cell)
    offsets = (offsets - np.rint(offsets)) @ cell
    assert np.abs(offsets).max() < tolerance


@pytest.mark.parametrize(
    "net, block, linker",
    [
        pytest.param("sql", "Al-MIL-53", "E30", id="straight between rods"),
        pytest.param("sql", "Al-MIL-53", "E78", id="offset between rods"),
        pytest.param("sql", "Al-MIL-53", "E97", id="bent between rods"),
        pytest.param("sql", "Al-MIL-53", "E218", id="bent to make room"),
        pytest.param("stack", "Zn2-bdc2-py2", "E61", id="between sheets"),
        pytest.param("stack", "Zn2-bdc2-py2", "E81", id="bent, sheets"),
    ],
)
def test_rounding_errors_do_not_choose_the_arrangement(
    request, database, net, block, linker
):
    """They differ between libraries for linear algebra."""
    net = stack() if net == "stack" else request.getfixturevalue(net)
    node, edge = load(block), database.get_bb(linker)
    found = PeriodicBuilder().build_all(net, blocks(net, node, edge))
    for seed in range(2):
        disturbed = blocks(
            net,
            with_rounding_errors(node, seed),
            with_rounding_errors(edge, seed),
        )
        others = PeriodicBuilder().build_all(net, disturbed)
        assert len(others) == len(found)
        for framework, other in zip(found, others, strict=True):
            assert_same_atoms(framework, other, 1e-5)


@pytest.mark.parametrize("name", ["E73", "E147"])
def test_the_order_of_atoms_does_not_choose_the_arrangement(
    sql, database, tmp_path, name
):
    """Nor does the end of a linker that is listed first, or the axes."""
    rod, linker = load("Al-MIL-53"), database.get_bb(name)
    rows = [(atom.symbol, *atom.position) for atom in reversed(linker.atoms)]
    turned = write_linker(
        tmp_path / f"{name}.xyz", rows, linker.n_atoms - 1 - linker.bonds
    )
    stored = PeriodicBlock.from_atoms(
        rod.atoms[::-1],
        rod.name,
        rod.n_atoms - 1 - rod.bonds,
    ).transformed(Rotation.from_rotvec([0, 0, 1.234]).as_matrix())

    def measures(rod, linker):
        """Return numbers that tell the arrangements apart."""
        return [
            [f.info["relax_obj"], f.info["min_contact"], f.atoms.cell.volume]
            for f in PeriodicBuilder().build_all(sql, blocks(sql, rod, linker))
        ]

    np.testing.assert_allclose(
        measures(stored, turned), measures(rod, linker), atol=1e-3
    )


def test_two_builds_are_identical(sql):
    """Nothing in the search is random."""
    one, two = (
        build(sql, load("Al-MIL-53"), load("phenylene")) for _ in range(2)
    )
    np.testing.assert_allclose(
        one.atoms.positions, two.atoms.positions, rtol=0, atol=1e-6
    )
    np.testing.assert_array_equal(one.bonds, two.bonds)


def test_a_built_framework_can_be_cut_and_built_again(hcb):
    """Cutting is the inverse of building."""
    framework = build(hcb, load("Zn-MOF-74"), load("dobdc-ring"))
    atoms = framework.atoms
    is_carbon, is_oxygen = atoms.numbers == 6, atoms.numbers == 8
    n_oxygen = np.zeros(len(atoms), dtype=int)
    for i, j in framework.bonds:
        n_oxygen[i] += is_oxygen[j]
        n_oxygen[j] += is_oxygen[i]
    # Separate rings from carboxylates (two oxygen atoms) and from oxides.
    cuts = [
        (i, j)
        for i, j in framework.bonds
        if (is_carbon[[i, j]].all() and 2 in n_oxygen[[i, j]])
        or (
            is_oxygen[[i, j]].any() and 1 in n_oxygen[[i, j]][is_carbon[[i, j]]]
        )
    ]
    units = cut_blocks(atoms, cuts)
    rods = [unit for unit in units if isinstance(unit, PeriodicBlock)]
    assert [rod.n_connection_points for rod in rods] == [6, 6]
    linkers = [unit for unit in units if isinstance(unit, BuildingBlock)]
    assert [unit.n_connection_points for unit in linkers] == [4, 4, 4]
    again = build(hcb, rods[0], linkers[0])
    assert symmetry(again.atoms)[1] == pytest.approx(
        symmetry(atoms)[1], abs=0.01
    )


def test_the_framework_is_written_like_any_other(sql, tmp_path):
    """The CIF file lists every bond with the image it reaches."""
    framework = build(sql, load("Al-MIL-53"), load("phenylene"))
    framework.write_cif(tmp_path / "mil53.cif")
    text = (tmp_path / "mil53.cif").read_text()
    assert "PeriodicBlock: Al-MIL-53 (rod)" in text
    rows = text.split("_ccdc_geom_bond_type\n")[1].splitlines()
    lengths = [float(row.split()[2]) for row in rows]
    assert len(lengths) == len(framework.bonds)
    assert min(lengths) > 0.9
    assert max(lengths) < 2.0


# What cannot be built.


def test_rods_without_a_common_period_are_refused(hcb):
    """The message has the periods and the strain they would need."""
    rod = load("Zn-MOF-74")
    bbs = blocks(hcb, rod, load("dobdc-ring"))
    bbs[hcb.node_indices[1]] = rod.fitted((1,), rod.lattice * 1.2)
    with pytest.raises(PeriodicBuildError, match=r"6\.796.*8\.155.*strain of"):
        PeriodicBuilder().build(hcb, bbs)


def test_sheets_with_different_angles_are_refused():
    """A square and a slanted sheet have no lattice in common."""
    sheet = load("Zn2-bdc2")
    slanted = sheet.fitted((1, 1), [[10.94, 0, 0], [1.0, 10.89, 0]])
    bbs = [sheet, slanted, load("dabco"), load("dabco")]
    with pytest.raises(PeriodicBuildError, match=r"90\.0 degrees.*84\.8"):
        PeriodicBuilder().build(stack(2), bbs)


def test_blocks_have_to_repeat_where_the_net_does_not(hcb, database):
    """Rods need a layer or strands, sheets a chain, finite ones the Builder."""
    with pytest.raises(PeriodicBuildError, match="not clear on which edges"):
        build(database.get_topo("pcu"), load("Al-MIL-53"))
    with pytest.raises(PeriodicBuildError, match="finite blocks"):
        build(database.get_topo("pcu"), database.get_bb("N16"))
    with pytest.raises(PeriodicBuildError, match=r"the other 1.*in 2"):
        build(hcb, load("Zn2-bdc2"))
    with pytest.raises(PeriodicBuildError, match=r"N10.*in 0"):
        build(hcb, database.get_bb("N10"))


def test_a_linker_without_a_length_is_refused(hcb):
    """Both of its connection points are at the same place."""
    atoms = ase.Atoms("CX2", [(0, 0, 0), (1, 0, 0), (1, 0, 0)])
    linker = BuildingBlock.from_atoms(atoms, "short")
    with pytest.raises(ValueError, match=r"short cannot be used: .*center"):
        build(hcb, load("Zn-MOF-74"), linker)


def test_rods_and_sheets_on_the_edges_of_a_layer_are_refused(sql):
    """An edge between two rods is for finite linkers."""
    for name in ("Al-MIL-53", "Zn2-bdc2"):
        with pytest.raises(
            PeriodicBuildError, match=r"edge slot 1.*nodes only"
        ):
            build(sql, load("Al-MIL-53"), load(name))


def test_too_few_connection_points_are_refused(sql):
    """Three arms cannot reach four neighbors."""
    with pytest.raises(PeriodicBuildError, match="its 3 connection points"):
        build(sql, load("Zn-IRMOF-74"))


def test_connection_points_that_find_no_partner_are_refused(hcb):
    """The counts on both sides of the edge are given."""
    bbs = blocks(hcb, load("Zn-MOF-74"))
    bbs[hcb.node_indices[1]] = load("Zn-IRMOF-74")
    with pytest.raises(PeriodicBuildError, match=r"\[2\].*\[1\]"):
        PeriodicBuilder().build(hcb, bbs)


def test_a_flat_linker_with_three_points_is_refused(hcb, database):
    """Two of the points would have to go to one side."""
    with pytest.raises(PeriodicBuildError, match=r"N10.*away from its partner"):
        build(hcb, load("Zn-IRMOF-74"), database.get_bb("N10"))


def test_connection_points_that_stay_apart_are_refused():
    """The feet of this sheet are 3 angstrom apart, its heads 5.

    Feet fit on feet, and heads on heads, so every other sheet is turned over.
    """
    x = [0.0, 3.0, 0.0, 3.0, 0.0, 5.0, 0.0, 5.0]
    z = [0.0, 0.0, -0.7, -0.7, 1.4, 1.4, 2.1, 2.1]
    sheet = PeriodicBlock.from_atoms(
        ase.Atoms(
            "C2X2C2X2",
            positions=np.column_stack([x, np.zeros(8), z]),
            cell=[12.0, 9.0, 0.0],
            pbc=[True, True, False],
        ),
        "crooked",
        bonds=[(0, 2), (1, 3), (4, 6), (5, 7)],
    )
    with pytest.raises(PeriodicBuildError, match=r"is 1\.00 angstrom away"):
        build(stack(), sheet, max_enlarged_atoms=0)
    framework = build(stack(), sheet)
    assert framework.info["supercell"] == (1, 1, 2)
    assert framework.info["max_gap"] < 1e-6


def test_arrangements_with_a_flat_cell_are_left_out(sql, monkeypatch):
    """Joints that fit badly can span a cell without a volume."""
    task = make_task(sql, blocks(sql, load("Al-MIL-53")), mirror=None)
    start = search(task)[0]
    flat = start.cell.copy()
    flat[task.net_axes[0]] = 0.9 * flat[task.block_axes[0]]
    starts = [replace(start, cell=flat), replace(start, cell=flat), start]

    (kept,) = distinct(task, starts)
    assert kept is start

    monkeypatch.setattr(arrangements, "search", lambda *_, **__: starts[:2])
    monkeypatch.setattr(arrangements, "refine", lambda task, start: start)
    with pytest.raises(PeriodicBuildError, match="would have zero volume"):
        arrangements.find_arrangements(task)


def test_linkers_that_would_have_to_bend_are_refused(database):
    """A strongly bent linker cannot continue a straight pillar."""
    with pytest.raises(PeriodicBuildError, match=r"bent by \d+ degrees"):
        build(stack(), load("Zn2-bdc2-py2"), database.get_bb("E226"))


@pytest.mark.parametrize(
    "lengths, counts",
    [
        ([2, 8], [4, 1]),
        ([8, 2], [1, 4]),
        ([4, 6, 8], None),
        ([10, 2], None),
        ([2, 10], None),
        ([3, 4], [4, 3]),
    ],
)
def test_a_common_repeat_needs_one_to_four_periods_of_every_rod(
    lengths, counts
):
    """Whole periods must agree, regardless of which rod comes first."""
    names = [str(k) for k in range(len(lengths))]
    if counts is None:
        with pytest.raises(PeriodicBuildError, match="no common period"):
            _common_multiple(np.array(lengths), names)
    else:
        np.testing.assert_array_equal(
            _common_multiple(np.array(lengths), names), counts
        )


def test_two_points_of_one_linker_atom_keep_their_types(sql, database):
    """Only one of the two cuts on the same atom agrees with the rod."""
    rod = database.get_bb("Al-MIL-53").copy()
    rod.bond_types[-4:] = ["D"] * 4
    linker = BuildingBlock.from_atoms(
        ase.Atoms("XCX", positions=[[-0.76, 0, 0], [0, 0, 0], [0.76, 0, 0]]),
        "bridge",
        [(0, 1), (1, 2)],
        ["D", "S"],
    )
    result = build(sql, rod, linker, max_enlarged_atoms=0)
    assert result.bond_types.count("D") == rod.bond_types[:-4].count("D") + 2
