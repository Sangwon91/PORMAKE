"""Leaving blocks out of frameworks that are finished."""

import functools
import itertools
import logging
import re
from collections import Counter

import numpy as np
import pytest
from ase.data import covalent_radii
from net_tools import DATA

import pormake as pm
from pormake.assembly.doubts import measure_contact
from pormake.assembly.framework import bond_images_of


@pytest.fixture(scope="module")
def crystal():
    """Return a function that builds a published crystal from its parts."""

    @functools.cache
    def build(name, repeats=1):
        path = DATA / "crystals" / f"{name}.cif"
        return pm.make_supercell(pm.decompose(path).build(), repeats)

    return build


@pytest.fixture
def messages(caplog, monkeypatch):
    """Return a function that lists the warnings so far."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    caplog.set_level(logging.WARNING, logger="pormake")
    return lambda: [record.getMessage() for record in caplog.records]


def places_in(framework, other):
    """Return for each atom which one of another framework is at its place, or -1."""
    cell = framework.atoms.cell.array
    moves = (
        framework.atoms.get_scaled_positions(wrap=False)[:, None]
        - other.atoms.get_scaled_positions(wrap=False)[None]
    )
    away = np.linalg.norm((moves - np.rint(moves)) @ cell, axis=2)
    away[framework.atoms.numbers[:, None] != other.atoms.numbers] = np.inf
    nearest = away.argmin(axis=1)
    is_there = away[np.arange(len(nearest)), nearest] < 1e-6
    return np.where(is_there, nearest, -1)


def bond_vectors(framework):
    """Return the vectors along all bonds."""
    i, j = framework.bonds.T
    images = bond_images_of(framework) @ framework.atoms.cell.array
    positions = framework.atoms.positions
    return positions[j] + images - positions[i]


def bonds_of(framework, numbers=None):
    """Return all bonds with their types, sorted, under other numbers of the atoms."""
    numbers = np.arange(len(framework.atoms)) if numbers is None else numbers
    return sorted(
        (*sorted((int(numbers[i]), int(numbers[j]))), kind)
        for (i, j), kind in zip(
            framework.bonds.tolist(), framework.bond_types, strict=True
        )
    )


def caps_of(framework, whole):
    """Return which atoms are caps, and check that no other one has moved."""
    before = places_in(framework, whole)
    slots = [k for k, b in enumerate(framework.info["located_bbs"]) if b]
    is_missing = np.isin(
        framework.atom_slots,
        [
            k
            for k in slots
            if any(
                block.replaces is not None
                for block in np.atleast_1d(framework.info["located_bbs"][k])
            )
        ],
    )
    kept = before[~is_missing]
    assert (kept >= 0).all()
    assert len(set(kept.tolist())) == len(kept)
    np.testing.assert_array_equal(
        framework.atom_slots[~is_missing], whole.atom_slots[kept]
    )
    return is_missing


# --- The builders give the same ----------------------------------------------


def on_net(database, name, cells, nodes, edges):
    """Return a net and its blocks by slot."""
    net = database.get_topo(name) * cells
    blocks = [
        {t: database.get_bb(block) for t, block in group.items()}
        for group in (nodes, edges)
    ]
    return net, pm.Builder().make_bbs_by_type(net, *blocks)


@pytest.mark.parametrize(
    ("order", "is_node", "chosen", "caps"),
    [
        (("fcu", 1, {0: "N419"}, {(0, 0): "E14"}), False, [0], ("H",)),
        (("fcu", 1, {0: "N419"}, {(0, 0): "E14"}), False, [2, 5], ("H",)),
        (("fcu", 1, {0: "N419"}, {(0, 0): "E14"}), True, [0, 1], ("H",)),
        (("pcu", 2, {0: "N16"}, {(0, 0): "E14"}), False, [3], ("F",)),
        (("pcu", 2, {0: "N16"}, {(0, 0): "E14"}), True, [0], ("F",)),
        (("tbo", 1, {0: "N10", 1: "N409"}, {}), True, [0], ("H", "C_water")),
        (
            ("tbo", 1, {0: "N10", 1: "N409"}, {}),
            True,
            [1, 40],
            ("H", "C_water"),
        ),
    ],
)
def test_it_is_as_if_the_blocks_had_never_been_there(
    database, builder, order, is_node, chosen, caps
):
    """Atoms, bonds and slots are those of a framework that is built without them."""
    net, bbs = on_net(database, *order)
    # A name of more than one letter is that of a block.
    caps = [database.get_bb(cap) if cap[1:] else cap for cap in caps]
    slots = (net.node_indices if is_node else net.edge_indices)[chosen]
    remove = pm.remove_nodes if is_node else pm.remove_linkers
    expected = builder.build(net, remove(net, bbs, slots, *caps))

    whole = builder.build(net, bbs)
    found = pm.remove_blocks(whole, slots, *caps)

    np.testing.assert_array_equal(
        places_in(found, expected), np.arange(len(expected.atoms))
    )
    assert bonds_of(found) == bonds_of(expected)
    np.testing.assert_array_equal(found.atom_slots, expected.atom_slots)
    np.testing.assert_allclose(
        np.sort(np.linalg.norm(bond_vectors(found), axis=1)),
        np.sort(np.linalg.norm(bond_vectors(expected), axis=1)),
        atol=1e-6,
    )
    assert found.info["min_contact"] == pytest.approx(
        expected.info["min_contact"], abs=1e-6
    )
    np.testing.assert_allclose(
        found.info["twist_residuals"],
        expected.info["twist_residuals"],
        atol=1e-6,
    )


@pytest.mark.usefixtures("layers")
@pytest.mark.parametrize("is_node", [False, True])
def test_rods_are_taken_out_as_a_whole(is_node):
    """MIL-53 lacks one linker, or one of its rods with all of its periods."""
    net, bbs = on_net(
        pm.Database(), "sql", (2, 1, 3), {0: "Al-MIL-53"}, {(0, 0): "phenylene"}
    )
    slot = (net.node_indices if is_node else net.edge_indices)[0]
    remove = pm.remove_nodes if is_node else pm.remove_linkers
    builder = pm.PeriodicBuilder()
    expected = builder.build(net, remove(net, bbs, slot))
    whole = builder.build(net, bbs)
    found = pm.remove_blocks(whole, slot)
    numbers = places_in(found, expected)
    assert sorted(numbers.tolist()) == list(range(len(expected.atoms)))
    assert bonds_of(found, numbers) == bonds_of(expected)
    np.testing.assert_array_equal(
        found.atom_slots, expected.atom_slots[numbers]
    )
    # Nothing is said about the caps, unlike by the builder.
    assert sorted(
        (joint.edge, joint.node, joint.connection_point)
        for joint in found.info["junctions"]
    ) == sorted(
        (joint.edge, joint.node, joint.connection_point)
        for joint in expected.info["junctions"]
        if "H" not in joint.elements
    )
    left = set(found.info["strains"])
    assert left == set(net.node_indices[found_blocks(found, net)].tolist())
    assert left <= set(expected.info["strains"])


def found_blocks(framework, net):
    """Tell for every node whether its block is there."""
    located = framework.info["located_bbs"]
    return [located[i].replaces is None for i in net.node_indices]


# --- Crystals ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "repeats", "unit", "expected"),
    [
        # Rods with their linkers on nodes, on edges, or on both.
        ("CPO-27-Mg", (1, 1, 2), "linker1", {"C-H": 2, "H-O": 2}),
        ("CPO-27-Mg", (1, 1, 2), "node1", {"C-H": 12}),
        ("Co-BDP", 1, "linker1", {"C-H": 2}),
        ("Co-BDP", 1, "node1", {"C-H": 4}),
        ("MIL-53-Cr", (2, 1, 1), "linker1", {"C-H": 2}),
        ("ZIF-8", 1, "node1", {"H-Zn": 4}),
        ("bio-MOF-1", 1, "node2", {"C-H": 2, "H-N": 2}),
    ],
)
def test_a_crystal_stays_as_it_is_around_the_gap(
    crystal, name, repeats, unit, expected
):
    """No atom moves, and each bond that was cut has a cap of the usual length."""
    whole = crystal(name, repeats)
    slot = whole.info["units"].index(unit)
    found = pm.remove_blocks(whole, slot)
    is_cap = caps_of(found, whole)

    kept = set(places_in(found, whole)[~is_cap].tolist())
    cut = [len(kept.intersection(bond)) == 1 for bond in whole.bonds.tolist()]
    joints = is_cap[found.bonds].sum(axis=1) == 1
    assert sum(cut) == joints.sum()
    assert joints_of(found, joints) == expected
    lengths = np.linalg.norm(bond_vectors(found)[joints], axis=1)
    usual = covalent_radii[found.atoms.numbers][found.bonds[joints]].sum(axis=1)
    np.testing.assert_allclose(lengths, usual, rtol=0.08)
    assert found.info["units"] == whole.info["units"]
    assert found.info["min_contact"] == pytest.approx(measure_contact(found))


def joints_of(framework, chosen):
    """Count the pairs of elements that some bonds join."""
    symbols = framework.atoms.symbols
    names = [
        "-".join(sorted([symbols[i], symbols[j]]))
        for i, j in framework.bonds[chosen].tolist()
    ]
    return dict(Counter(names))


def test_an_oxygen_atom_between_metal_atoms_gets_one_hydrogen_atom(crystal):
    """In STA-12, each phosphonate holds a rod with 3 oxygen atoms and 4 bonds."""
    whole = crystal("STA-12-Ni", (2, 1, 1))
    found = pm.remove_blocks(whole, whole.info["units"].index("node1"))
    is_cap = caps_of(found, whole)
    joints = is_cap[found.bonds].sum(axis=1) == 1
    assert joints_of(found, joints) == {"H-N": 3, "H-O": 6}
    capped = found.bonds[joints][~is_cap[found.bonds[joints]]]
    assert len(set(capped.tolist())) == len(capped)
    # The connection point was in the middle of a longer bond.
    lengths = np.linalg.norm(bond_vectors(found)[joints], axis=1)
    assert lengths.max() < 1.05


def test_caps_go_along_with_atoms_that_were_moved(crystal):
    """After a relaxation, the bond to a cap starts where the atom is now."""
    whole = crystal("ZIF-8")
    moved = pm.make_supercell(whole, 1)
    chance = np.random.default_rng(1)
    moved.atoms.positions += chance.normal(scale=0.05, size=(276, 3))
    moved.atoms.positions += [1.0, 2.0, 3.0]
    water = pm.Database().get_bb("C_water")
    slot = whole.info["units"].index("node1")
    found = pm.remove_blocks(moved, slot, water)
    is_cap = caps_of(found, moved)
    before = pm.remove_blocks(whole, slot, water)
    for framework in (before, found):
        joints = is_cap[framework.bonds].sum(axis=1) == 1
        lengths = np.linalg.norm(bond_vectors(framework)[joints], axis=1)
        if framework is before:
            expected = np.sort(lengths)
    np.testing.assert_allclose(np.sort(lengths), expected, atol=1e-6)


@pytest.mark.parametrize(
    ("name", "repeats"), [("CPO-27-Mg", (2, 1, 1)), ("bio-MOF-1", 1)]
)
def test_blocks_can_be_taken_out_one_after_the_other(crystal, name, repeats):
    """The order makes no difference, also for blocks that were bonded."""
    whole = crystal(name, repeats)
    units = whole.info["units"]
    node = units.index("node1")
    beside = next(
        neighbor.index
        for edge in whole.info["topology"].neighbor_list[node]
        for neighbor in whole.info["topology"].neighbor_list[edge.index]
        if neighbor.index != node and units[neighbor.index] is not None
    )
    at_once = pm.remove_blocks(whole, [node, beside])
    for first, second in ([node, beside], [beside, node]):
        found = pm.remove_blocks(pm.remove_blocks(whole, first), second)
        np.testing.assert_array_equal(
            places_in(found, at_once), np.arange(len(at_once.atoms))
        )
        assert bonds_of(found) == bonds_of(at_once)


def test_caps_can_be_exchanged(crystal):
    """Taking out what is missing already puts other caps there."""
    whole = crystal("ZIF-8")
    slot = whole.info["units"].index("linker1")
    hydrogen = pm.remove_blocks(whole, slot, "H")
    expected = pm.remove_blocks(whole, slot, "F")
    found = pm.remove_blocks(hydrogen, slot, "F")
    np.testing.assert_array_equal(
        places_in(found, expected), np.arange(len(expected.atoms))
    )
    assert bonds_of(found) == bonds_of(expected)


def test_older_caps_stay_as_they_are(crystal):
    """Those of a missing rod are on linkers, and one of these goes as well."""
    whole = crystal("CPO-27-Mg", (2, 1, 1))
    units = whole.info["units"]
    rodless = pm.remove_blocks(whole, units.index("node1"), "F")
    capped = rodless.atom_slots[
        rodless.bonds[rodless.atoms.numbers[rodless.bonds] == 9]
    ]
    assert len(capped)
    i, j = rodless.bonds.T
    fluorine = np.flatnonzero(rodless.atoms.symbols == "F")
    beside = np.concatenate([i[np.isin(j, fluorine)], j[np.isin(i, fluorine)]])
    slots = rodless.atom_slots[beside]
    left = pm.remove_blocks(rodless, slots[0], "H")
    n_gone = np.count_nonzero(slots == slots[0])
    assert 0 < n_gone < len(slots)
    n_left = np.count_nonzero(left.atoms.symbols == "F")
    assert n_left == len(fluorine) - n_gone


def test_a_shared_atom_keeps_its_cap(database, builder):
    """In rutile, each oxygen atom has three neighbors, and none has a linker."""
    net = database.get_topo("rtl") * (2, 2, 2)
    kinds = {
        t: "N_octahedral_Ti" if n == 6 else "N_trigonal_O"
        for t, n in zip(net.unique_node_types, net.unique_cn, strict=True)
    }
    whole = builder.build_by_type(
        net, {t: database.get_bb(name) for t, name in kinds.items()}
    )
    metals = np.flatnonzero(whole.atoms.symbols == "Ti")
    neighbors = [
        set(whole.bonds[(whole.bonds == atom).any(axis=1)].ravel()) - {atom}
        for atom in metals
    ]
    second = next(k for k in range(1, 16) if neighbors[0] & neighbors[k])
    slots = whole.atom_slots[metals[[0, second]]].tolist()
    at_once = pm.remove_blocks(whole, slots)
    one_by_one = pm.remove_blocks(pm.remove_blocks(whole, slots[0]), slots[1])
    n = len(neighbors[0] | neighbors[second])
    assert n < 12
    for found in (at_once, one_by_one):
        assert np.count_nonzero(found.atoms.symbols == "H") == n


def test_mirror_images_that_are_gone_are_not_listed(crystal):
    whole = pm.make_supercell(crystal("ZIF-8"), 1)
    whole.info["mirrored"] = (0, 5)
    assert pm.remove_blocks(whole, 5).info["mirrored"] == (0,)
    assert whole.info["mirrored"] == (0, 5)


def test_hydrogen_on_a_metal_atom_is_reported(crystal, messages):
    """This is no cap that anybody finds in a crystal."""
    whole = crystal("ZIF-8")
    slot = whole.info["units"].index("linker1")
    pm.remove_blocks(whole, slot, "F")
    assert not messages()
    pm.remove_blocks(whole, slot)
    [message] = messages()
    assert "Zn" in message
    assert "C_water" in message


def test_a_bond_without_a_connection_point_is_refused(crystal):
    """Somebody has added one, and no cap can be put there."""
    given = crystal("ZIF-8")
    slot = given.info["units"].index("linker1")
    own = np.flatnonzero(given.atom_slots == slot)
    hydrogen = own[given.atoms.numbers[own] == 1][0]
    # It takes the place of a bond that is at a connection point.
    cut = np.flatnonzero(np.isin(given.bonds, own).sum(axis=1) == 1)[0]
    bonds = given.bonds.copy()
    bonds[cut][np.isin(bonds[cut], own)] = hydrogen
    whole = pm.Framework(
        given.atoms,
        bonds,
        given.bond_types,
        given.info,
        bond_images=bond_images_of(given),
    )
    with pytest.raises(ValueError, match="has no connection point"):
        pm.remove_blocks(whole, slot)


def test_ends_can_stay_open(crystal):
    """Without a cap, only the atoms of the block are gone, and their bonds."""
    whole = crystal("ZIF-8")
    slot = whole.info["units"].index("linker1")
    found = pm.remove_blocks(whole, slot, None)
    kept = np.flatnonzero(whole.atom_slots != slot)
    np.testing.assert_array_equal(places_in(found, whole), kept)
    # 10 atoms, 10 bonds between them, and 2 to zinc atoms.
    assert len(whole.atoms) - len(found.atoms) == 11
    assert len(whole.bonds) - len(found.bonds) == 13


def test_a_metal_atom_between_two_chelating_groups_can_be_left_out(
    database, builder
):
    """Each of its two connection points stands for two bonds."""
    net = database.get_topo("srs")
    whole = builder.build_by_type(
        net,
        {0: database.get_bb("N_hexaiminobenzene")},
        {(0, 0): database.get_bb("N_bischelate_Pt")},
    )
    found = pm.remove_blocks(whole, net.edge_indices[0], cap=None)
    lost = Counter(whole.atoms.symbols)
    lost.subtract(found.atoms.symbols)
    assert +lost == {"Pt": 1}
    assert len(whole.bonds) - len(found.bonds) == 4
    with pytest.raises(ValueError, match="Use cap=None to leave them open"):
        pm.remove_blocks(whole, net.edge_indices[0])
    with pytest.raises(ValueError, match="several bonds"):
        pm.remove_blocks(found, net.edge_indices[0])


def test_a_missing_block_is_no_warning_by_itself(crystal, tmp_path, messages):
    """The file is that of any framework, and nobody doubts its bonds."""
    whole = crystal("bio-MOF-1")
    found = pm.remove_blocks(whole, whole.info["units"].index("linker1a"))
    assert pm.find_doubts(found) == pm.find_doubts(whole)
    found.write_cif(tmp_path / "defect.cif")
    assert not messages()


def test_caps_without_room_are_reported(crystal, messages):
    """The nitrogen atoms of an imidazolate are closer than two water molecules."""
    whole = crystal("ZIF-8")
    water = pm.Database().get_bb("C_water")
    found = pm.remove_blocks(
        whole, whole.info["units"].index("linker1"), metal_cap=water
    )
    # They are turned away from each other as far as they can be.
    assert 0.6 < found.info["min_contact"] < 0.7
    [message] = messages()
    assert "linker1 replaced by 2 C_water" in message


@pytest.mark.parametrize(
    ("slots", "options", "expected"),
    [
        (0, {"cap": None, "metal_cap": "H"}, "metal_cap also needs cap"),
        (999, {}, "has slots 0 to 95, not 999"),
        (1.5, {}, "Slots must be whole numbers, not [1.5]"),
        (range(24), {}, "This would remove every node of"),
    ],
)
def test_impossible_wishes_are_refused(crystal, slots, options, expected):
    whole = crystal("CPO-27-Mg", (1, 1, 2))
    if slots == 999:
        expected = expected.replace(
            "95", str(whole.info["topology"].n_slots - 1)
        )
    if isinstance(slots, range):
        slots = whole.info["topology"].node_indices.tolist()
    with pytest.raises(ValueError, match=re.escape(expected)):
        pm.remove_blocks(whole, slots, **options)


def test_an_edge_without_a_linker_has_no_block(database, builder):
    net, bbs = on_net(database, "tbo", 1, {0: "N10", 1: "N409"}, {})
    whole = builder.build(net, bbs)
    with pytest.raises(ValueError, match="its nodes are bonded to each other"):
        pm.remove_blocks(whole, net.edge_indices[0])


def test_a_framework_that_nobody_knows_is_refused(crystal):
    whole = crystal("ZIF-8")
    edited = pm.make_supercell(whole, 1)
    del edited.atoms[0]
    kept = (edited.bonds > 0).all(axis=1)
    edited.bonds = edited.bonds[kept] - 1
    edited.bond_types = [*itertools.compress(edited.bond_types, kept)]
    with pytest.raises(ValueError, match="slot"):
        pm.remove_blocks(edited, 0)


def test_open_copper_gets_water_on_both_sides(database, builder):
    """Both ends of the missing linker lead to the same atom in different cells."""
    whole = builder.build_by_type(
        pm.stack(),
        {0: pm.single_atom("Cu", "linear", 1.2)},
        {(0, 0): database.get_bb("E_dipyridylethylene")},
    )
    opened = pm.remove_blocks(whole, 1, cap=None)
    water = database.get_bb("C_water")
    hydrated = pm.remove_blocks(opened, 1, metal_cap=water)
    assert opened.atoms.get_chemical_formula() == "Cu"
    assert hydrated.atoms.get_chemical_formula() == "H4CuO2"
    assert joints_of(hydrated, slice(None)) == {"Cu-O": 2, "H-O": 4}
    vectors = bond_vectors(hydrated)
    copper = hydrated.atoms.numbers[hydrated.bonds] == 29
    arms = np.vstack([vectors[copper[:, 0]], -vectors[copper[:, 1]]])
    lengths = np.linalg.norm(arms, axis=1)
    assert np.all((lengths > 1.8) & (lengths < 2.4))
    # The two ends of the linker are nearly opposite.
    assert arms[0] @ arms[1] < -0.99 * np.prod(lengths)


def test_open_sites_survive_other_removals(crystal):
    """Changing the atom numbers must not move the ends to a different zinc."""
    whole = crystal("ZIF-8")
    slots = [
        i for i, unit in enumerate(whole.info["units"]) if unit == "linker1"
    ]
    late, early = slots[-1], slots[0]
    opened = pm.remove_blocks(whole, late, None)
    changed = pm.remove_blocks(opened, early, "F")
    found = pm.remove_blocks(changed, late, "F")
    expected = pm.remove_blocks(whole, [early, late], "F")
    assert np.count_nonzero(found.atoms.numbers == 9) == 4
    np.testing.assert_array_equal(
        places_in(found, expected), np.arange(len(expected.atoms))
    )
    assert bonds_of(found) == bonds_of(expected)


def test_a_copy_with_no_record_of_the_cut_refuses_caps(crystal):
    whole = crystal("ZIF-8")
    slot = whole.info["units"].index("linker1")
    opened = pm.remove_blocks(whole, slot, None)
    larger = pm.make_supercell(opened, (2, 1, 1))
    with pytest.raises(ValueError, match="former bonds are unknown"):
        pm.remove_blocks(larger, slot, "F")


@pytest.mark.parametrize(
    ("name", "repeats", "count"),
    [("CPO-27-Mg", (1, 1, 2), 12), ("Co-BDP", 1, 4)],
)
def test_all_periods_of_a_missing_rod_get_new_caps(
    crystal, name, repeats, count
):
    whole = crystal(name, repeats)
    slot = whole.info["units"].index("node1")
    previous = pm.remove_blocks(whole, slot, "F")
    opened = pm.remove_blocks(previous, slot, None)
    assert "F" not in opened.atoms.symbols
    capped = pm.remove_blocks(opened, slot)
    assert len(capped.atoms) - len(opened.atoms) == count
    assert len(capped.bonds) - len(opened.bonds) == count
