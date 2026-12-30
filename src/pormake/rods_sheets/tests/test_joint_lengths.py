"""Bonds between blocks have the lengths of crystals."""

from dataclasses import replace
from pathlib import Path

import ase.io
import numpy as np
import pytest
import spglib
from ase.neighborlist import neighbor_list

import pormake as pm
from pormake import find_doubts
from pormake.assembly.bond_lengths import is_sound
from pormake.rods_sheets.block_net import PeriodicBuildError
from pormake.rods_sheets.joint_doubts import describe_doubts
from pormake.rods_sheets.joint_lengths import (
    Arm,
    extension,
    find_arms,
    strangeness,
)
from pormake.rods_sheets.periodic_builder import PeriodicBuilder, stack
from pormake.rods_sheets.poses import find_poses
from pormake.rods_sheets.tests.test_block_net import rod, star
from pormake.rods_sheets.tests.test_build_periodic import (
    HEXAGONAL,
    PILLARED,
    TETRAGONAL,
    layer,
)
from pormake.rods_sheets.tests.test_mixed_nets import blocks_on, honeycomb, net
from pormake.rods_sheets.tests.test_mixed_nets import lengths as bond_lengths
from pormake.rods_sheets.tests.test_periodic_metal_caps import two_faced

CRYSTALS = Path(__file__).parents[4] / "tests/data/crystals"


@pytest.fixture(scope="module")
def bb():
    return pm.Database().get_bb


@pytest.fixture(scope="module")
def hcb():
    return layer("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))


@pytest.fixture(scope="module")
def sql():
    return layer("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0))


def on(net, node, edge):
    return [node if i in net.node_indices else edge for i in range(net.n_slots)]


def lengths(framework):
    """Return the lengths of all bonds between blocks by their elements."""
    found = {}
    for junction in framework.info["junctions"]:
        pair = "-".join(sorted(junction.elements))
        found.setdefault(pair, []).append(junction.length)
    return found


def in_crystal(name, one, other, longest):
    """Return the lengths of all bonds of two elements in a crystal."""
    atoms = ase.io.read(CRYSTALS / f"{name}.cif")
    return neighbor_list("d", atoms, {(one, other): longest})


# --- The rule --------------------------------------------------------------

ZINC = Arm(30, 1.04, True)
CARBOXYLATE = Arm(6, 0.75, True)
PHOSPHONATE = Arm(15, 0.90, True)
CARBON = Arm(6, 0.75, False)
NITROGEN = Arm(7, 0.71, False)
OXYGEN = Arm(8, 0.66, False)


@pytest.mark.parametrize(
    ("one", "other", "length"),
    [
        # The bond that was cut knows the distance.
        (ZINC, NITROGEN, 2.08),
        (PHOSPHONATE, CARBON, 1.80),
        # Both halves of one bond, and two atoms of one element.
        (ZINC, Arm(7, 1.04, False), 2.08),
        (CARBOXYLATE, CARBON, 1.50),
        (Arm(6, 0.74, True), Arm(6, 0.664, False), 1.404),
        # The oxygen atom was cut off a metal atom, and a carbon atom follows.
        (Arm(8, 1.00, True), CARBON, 0.66 + 0.75),
        # Finite blocks are as in Builder.
        (Arm(30, 1.28, False), NITROGEN, 1.99),
    ],
)
def test_the_length_follows_from_what_is_joined(one, other, length):
    assert extension(one, other) == extension(other, one)
    found = one.length + other.length + extension(one, other)
    assert found == pytest.approx(length, abs=1e-6)


def test_a_shared_point_on_a_finite_block_measures_from_the_middle():
    """A point shared by two zinc atoms still uses the finite arm length."""
    from pormake.rods_sheets.sites import block_sites

    pair = pm.BuildingBlock.from_atoms(
        ase.Atoms("Zn2X", [(-1.3, 0, 0), (1.3, 0, 0), (0, 1.04, 0)]),
        "pair",
        [(0, 1), (0, 2), (1, 2)],
        joint_bonds=True,
    )
    sites = block_sites(pair)
    np.testing.assert_allclose(sites.anchor_points, [[0, 0, 0]], atol=1e-10)
    (arm,) = sites.arms
    assert arm.length == pytest.approx(1.04)
    assert extension(arm, NITROGEN) == 0


def test_ends_are_strange_to_each_other_if_their_bonds_do_not_match():
    to_carbon, to_oxygen = Arm(6, 0.76, False), Arm(6, 0.66, False)
    carbon, oxygen = Arm(6, 0.76, True), Arm(8, 0.66, True)
    right = strangeness(carbon, to_carbon) + strangeness(oxygen, to_oxygen)
    swapped = strangeness(carbon, to_oxygen) + strangeness(oxygen, to_carbon)
    assert right < swapped - 0.03
    assert strangeness(ZINC, NITROGEN) == 0.0


# --- All bundled blocks ----------------------------------------------------


@pytest.fixture(scope="module")
def bundled_arms():
    """Return the arms of all bundled rods and sheets."""
    database = pm.Database()
    folder = Path(pm.__file__).parent / "database/periodic_bbs"
    blocks = [database.get_bb(path.stem) for path in folder.glob("*.xyz")]
    return [arm for block in blocks for arm in find_arms(block) if arm.is_cut]


def joined(arm, other):
    return arm.length + other.length + extension(arm, other)


@pytest.mark.parametrize("other", [CARBON, NITROGEN, OXYGEN])
def test_no_bond_to_a_bundled_block_has_an_unusual_length(bundled_arms, other):
    odd = {
        (arm, round(joined(arm, other), 2))
        for arm in bundled_arms
        if not is_sound(arm.number, other.number, joined(arm, other))
    }
    assert len(bundled_arms) > 10_000
    assert not odd


@pytest.mark.parametrize(
    ("number", "length"), [(6, 1.50), (15, 1.80), (16, 1.77)]
)
def test_most_bonds_to_carbon_have_the_mean_length_of_crystals(
    bundled_arms, number, length
):
    """The values are those for sp2 carbon in the International Tables."""
    found = [joined(a, CARBON) for a in bundled_arms if a.number == number]
    assert np.median(found) == pytest.approx(length, abs=0.01)


# --- Structures ------------------------------------------------------------


@pytest.mark.parametrize("pillar", ["dabco", "E_pyrazine", "E_bipyridine"])
def test_pillars_are_as_far_from_zinc_as_in_the_crystal(bb, pillar):
    crystal = in_crystal("Zn2-bdc2-dabco", "Zn", "N", 2.4)
    built = PeriodicBuilder().build(
        stack(), on(stack(), bb("Zn2-bdc2"), bb(pillar))
    )
    found = lengths(built)["N-Zn"]
    assert found == pytest.approx([crystal.mean()] * len(found), abs=0.02)
    assert built.info["max_joint_length"] == pytest.approx(max(found))
    assert built.info["max_gap"] < 0.01
    assert not find_doubts(built)


@pytest.mark.parametrize(
    ("name", "pair", "length"),
    [
        # Mean values for sp2 carbon in the International Tables, vol. C, 9.5.
        ("R589", "C-P", 1.80),
        ("R452", "C-P", 1.80),
        ("R423", "As-C", 1.90),
        ("R432", "C-S", 1.77),
        ("Al-MIL-53", "C-C", 1.50),
    ],
)
def test_linkers_of_carbon_are_at_the_usual_distance(
    sql, bb, name, pair, length
):
    built = PeriodicBuilder().build(sql, on(sql, bb(name), bb("E44")))
    found = lengths(built)[pair]
    assert found == pytest.approx([length] * len(found), abs=0.04)
    assert not find_doubts(built)


RINGS = [
    *("Zn-MOF-74", "R2", "R50", "R382", "R385", "R597"),
    *("R3", "R7", "R17", "R25", "R384"),
]


@pytest.mark.parametrize("name", RINGS)
def test_the_ring_of_mof_74_is_the_right_way_round(hcb, bb, name):
    """The first arrangement is that of the crystal for every metal.

    The ring has two ends for carboxylates and two for oxygen atoms.
    """
    built = PeriodicBuilder().build(hcb, on(hcb, bb(name), bb("dobdc-ring")))
    found = lengths(built)

    c_c = in_crystal("CPO-27-Mg", "C", "C", 1.65)
    c_o = in_crystal("CPO-27-Mg", "C", "O", 1.60)
    assert found["C-C"] == pytest.approx([c_c.max()] * 6, abs=0.12)
    assert found["C-O"] == pytest.approx([c_o.max()] * 6, abs=0.08)
    assert min(found["C-C"]) > max(found["C-O"]) + 0.12
    atoms = built.atoms
    group = spglib.get_symmetry_dataset(
        (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
        symprec=0.1,
    ).number
    assert group == 148


def test_magnesium_gives_the_crystal(hcb, bb):
    """Its cell and its bonds are those of CPO-27-Mg."""
    crystal = ase.io.read(CRYSTALS / "CPO-27-Mg.cif")
    built = PeriodicBuilder().build(hcb, on(hcb, bb("R50"), bb("dobdc-ring")))
    dataset = spglib.get_symmetry_dataset(
        (
            built.atoms.cell.array,
            built.atoms.get_scaled_positions(),
            built.atoms.numbers,
        ),
        symprec=0.1,
    )
    found = np.linalg.norm(dataset.std_lattice, axis=1)
    assert found == pytest.approx(crystal.cell.lengths(), rel=0.015)


@pytest.mark.parametrize("edge", [1, 2, 3])
def test_sheets_on_pcu_join_across_the_remaining_axis(database, edge):
    """The Zn-N distance between sheets is that of COD 7038645."""
    topology = database.get_topo("pcu")
    sheet = two_faced()
    bbs = [sheet] * topology.n_slots
    bbs[edge] = None
    built = PeriodicBuilder().build(topology, bbs)

    # N has one Zn in its sheet and one in the next. The Zn end was cut
    # halfway along the bond, the N end at its 0.71 Å radius.
    distance = neighbor_list("d", PILLARED, {("Zn", "N"): 2.4}).mean()
    at_n = (built.atoms.numbers[built.bonds] == 7).any(axis=1)
    assert bond_lengths(built)[at_n] == pytest.approx([distance] * 2, abs=0.01)
    _, _, image = topology.get_edge_ends(edge)
    thickness = np.ptp(sheet.atoms.positions[sheet.anchors, 2])
    expected = np.full(3, PILLARED.cell.lengths()[0])
    expected[image != 0] = thickness + distance
    assert built.atoms.cell.lengths() == pytest.approx(expected, abs=0.01)


def test_rods_on_strands_have_the_same_lengths(bb):
    """Other code joins the blocks of nets like etb."""
    etb, zinc = pm.Database().get_topo("etb"), bb("Zn-MOF-74")
    built = PeriodicBuilder().build_by_type(
        etb, {0: zinc}, {-2: zinc, -1: bb("dobdc-ring")}
    )
    found = lengths(built)
    assert found["C-C"] == pytest.approx([1.52] * len(found["C-C"]), abs=0.02)
    assert found["C-O"] == pytest.approx([1.32] * len(found["C-O"]), abs=0.02)
    assert built.info["max_joint_length"] == max(found["C-C"])


def test_a_mixed_net_has_the_same_lengths(bb):
    """Pillars on nodes are joined by other code than those on edges."""
    pillars = net(
        "stack-e",
        (10.0, 10.0, 2.0, 90.0, 90.0, 90.0),
        [("A", (0, 0, 0)), ("B", (0, 0, 0.5))],
        [(0, 1, (0, 0, 0)), (1, 0, (0, 0, 1))],
        1,
    )
    sheet, linker = bb("Zn2-bdc2"), bb("E_pyrazine")
    known = PeriodicBuilder().build(stack(), on(stack(), sheet, linker))
    built = PeriodicBuilder().build_by_type(pillars, {0: sheet, 1: linker})
    longest = known.info["max_joint_length"]
    assert built.info["max_joint_length"] == pytest.approx(longest, abs=1e-3)
    assert lengths(built)["N-Zn"] == pytest.approx([longest] * 4, abs=1e-3)
    assert built.info["max_gap"] < 0.01


def test_blocks_keep_their_connection_points(bb):
    """A joint is longer than two arms, but the blocks are as they were."""
    sheet, linker = bb("Zn2-bdc2"), bb("E_pyrazine")
    built = PeriodicBuilder().build(stack(), on(stack(), sheet, linker))
    placed_sheet, (placed_linker,) = built.info["located_bbs"]
    for placed, given in ((placed_sheet, sheet), (placed_linker, linker)):
        now, before = find_arms(placed), find_arms(given)
        assert [arm.length for arm in now] == pytest.approx(
            [arm.length for arm in before]
        )


# --- Warnings --------------------------------------------------------------


def test_an_unusual_length_is_named(bb):
    built = PeriodicBuilder().build(
        stack(), on(stack(), bb("Zn2-bdc2"), bb("E_pyrazine"))
    )
    assert not find_doubts(built)
    junctions = built.info["junctions"]
    junctions = [replace(junctions[0], length=1.4), *junctions]
    (doubt,) = describe_doubts(
        junctions, built.atoms.get_chemical_symbols(), built.bonds
    )
    assert "N-Zn measures 1.40 angstrom" in doubt
    assert "about 1.93" in doubt


@pytest.mark.parametrize(
    ("linker", "n_doubts"), [("E14", 1), ("E_pyrazine", 0)]
)
def test_a_linker_without_a_donor_atom_is_named(bb, linker, n_doubts):
    """A phenylene group is as near to the zinc atoms as pyrazine would be."""
    built = PeriodicBuilder().build(
        stack(), on(stack(), bb("Zn2-bdc2"), bb(linker))
    )
    doubts = [text for text in find_doubts(built) if "carbon atoms" in text]
    assert len(doubts) == n_doubts
    assert all("2 bonds" in text and "join Zn" in text for text in doubts)


# --- Limited time ----------------------------------------------------------


def test_both_ways_to_build_can_be_limited_in_time(hcb, bb):
    builder = PeriodicBuilder()
    zinc, ring = bb("Zn-MOF-74"), bb("dobdc-ring")
    with pytest.raises(PeriodicBuildError, match="did not finish within 0 s"):
        builder.build(hcb, on(hcb, zinc, ring), seconds=0.0)
    with pytest.raises(PeriodicBuildError, match="did not finish within 0 s"):
        builder.build_by_type(hcb, {0: zinc}, {(0, 0): ring}, seconds=0.0)
    with pytest.raises(PeriodicBuildError, match="did not finish within 0 s"):
        builder.build(
            honeycomb(),
            blocks_on(honeycomb(), {0: rod(3), 1: star(3)}),
            seconds=0.0,
        )
    assert builder.build(hcb, on(hcb, zinc, ring), seconds=100.0).info


def test_turning_a_rod_can_be_ended(bb):
    """It takes most of the time on nets like fgl."""

    def check():
        raise PeriodicBuildError("over")

    zinc = bb("Zn-MOF-74")
    points = zinc.connection_points
    with pytest.raises(PeriodicBuildError, match="over"):
        find_poses(zinc, points, points, zinc.lattice, check=check)
