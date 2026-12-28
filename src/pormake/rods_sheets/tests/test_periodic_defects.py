"""Rods, sheets and the linkers between them can be missing."""

from collections import Counter

import numpy as np
import pytest

import pormake as pm
from pormake.assembly.capping import (
    cap_ends,
    remove_linkers,
    remove_nodes,
    vacancy,
)
from pormake.assembly.draws import draw_linkers, draw_nodes
from pormake.blocks.periodic_index import load_periodic_block as load
from pormake.rods_sheets.periodic_builder import (
    PeriodicBuilder,
    PeriodicBuildError,
    stack,
)
from pormake.rods_sheets.tests.test_build_periodic import (
    assert_sound,
    blocks,
    build,
    hcb,  # noqa: F401
    same_bonds,
    sql,  # noqa: F401
    symmetry,
)


def count(framework):
    """Return how many atoms of every element there are."""
    return Counter(framework.atoms.get_chemical_symbols())


def positions_of(framework):
    """Return the places of all atoms but hydrogen, rounded and sorted."""
    atoms = framework.atoms[framework.atoms.numbers != 1]
    inside = np.round(atoms.get_scaled_positions(), 4) % 1.0
    return {
        (int(n), *row)
        for n, row in zip(atoms.numbers, inside.tolist(), strict=True)
    }


# Larger cells.


@pytest.mark.parametrize("repeats", [(2, 1), (2, 2), (1, 3)])
def test_a_repeated_net_gives_the_same_crystal(hcb, repeats):  # noqa: F811
    """A search in the large cell misses it among those that do not close."""
    rod, linker = load("Zn-MOF-74"), load("dobdc-ring")
    whole = build(hcb, rod, linker)
    larger = build(hcb * repeats, rod, linker)

    assert_sound(larger)
    n = np.prod(repeats)
    assert len(larger.atoms) == n * len(whole.atoms)
    assert larger.atoms.get_volume() == pytest.approx(
        n * whole.atoms.get_volume()
    )
    assert symmetry(larger.atoms)[0] == symmetry(whole.atoms)[0] == 148
    assert same_bonds(larger.atoms, whole.atoms)


@pytest.mark.parametrize(
    ("net", "node", "linker", "periods"),
    [
        ("sql", "Al-MIL-53", "phenylene", (1, 1, 3)),
        # Some of these rods are turned over, so their periods count backwards.
        ("hcb", "Zn-MOF-74", "dobdc-ring", (1, 1, 2)),
        ("hcb", "Zn-IRMOF-74", None, (2, 1, 2)),
        ("stack", "Zn2-bdc2", "dabco", (2, 3, 1)),
        ("stack", "Zn2-bdc2-py2", None, (1, 2, 2)),
    ],
)
def test_layers_of_the_net_are_periods_of_the_blocks(
    net, node, linker, periods, request
):
    net = stack() if net == "stack" else request.getfixturevalue(net)
    linker = linker and load(linker)
    whole = build(net, load(node), linker)
    longer = build(net * periods, load(node), linker)

    n = np.prod(periods)
    assert len(longer.atoms) == n * len(whole.atoms)
    assert longer.atoms.get_volume() == pytest.approx(
        n * whole.atoms.get_volume()
    )
    assert len(longer.info["junctions"]) == n * len(whole.info["junctions"])
    assert longer.info["max_gap"] == pytest.approx(
        whole.info["max_gap"], abs=1e-9
    )
    assert_sound(longer)
    assert same_bonds(longer.atoms, whole.atoms)


@pytest.mark.parametrize(
    ("net", "rod", "linker", "repeats"),
    [
        ("sql", "Al-MIL-53", "phenylene", (1, 1, 2)),
        ("sql", "Al-MIL-53", "phenylene", (2, 1, 3)),
        ("hcb", "Zn-MOF-74", "dobdc-ring", (2, 1, 2)),
    ],
)
def test_a_larger_cell_can_be_made_before_or_after(
    net, rod, linker, repeats, request
):
    """A slot has the same atoms, up to whole cells of the small framework."""
    net = request.getfixturevalue(net)
    small = build(net, load(rod), load(linker))
    built = build(net * repeats, load(rod), load(linker))
    repeated = pm.make_supercell(small, repeats)

    def assert_whole_cells(vectors):
        """Every vector leads from one small cell to the same place in another."""
        numbers = vectors @ np.linalg.inv(small.atoms.cell.array)
        assert np.allclose(numbers, np.rint(numbers), atol=1e-4)

    # The large cells can differ, but only by cells of the small framework.
    assert_whole_cells(built.atoms.cell.array - repeated.atoms.cell.array)
    assert built.atoms.get_volume() == pytest.approx(
        repeated.atoms.get_volume()
    )
    shift = built.atoms.positions[0] - repeated.atoms.positions[0]
    for slot in range(len(repeated.info["located_bbs"])):
        one = built.atoms[built.atom_slots == slot]
        other = repeated.atoms[repeated.atom_slots == slot]
        assert one.numbers.tolist() == other.numbers.tolist()
        assert_whole_cells(one.positions - other.positions - shift)


def test_every_slot_of_a_long_rod_has_its_own_atoms(sql):  # noqa: F811
    """A rod is divided into its periods, one for each layer of the net."""
    net = sql * (2, 1, 3)
    framework = build(net, load("Al-MIL-53"), load("phenylene"))
    placed = framework.info["located_bbs"]
    nodes = net.node_indices.tolist()
    assert {len(placed[i].atoms) for i in nodes} == {load("Al-MIL-53").n_atoms}
    counted = Counter(framework.atom_slots.tolist())
    assert all(counted[i] == placed[i].n_atoms - 4 for i in nodes)
    assert all(counted[int(e)] == 10 for e in net.edge_indices)
    # The atoms of a slot are those of its block.
    for slot in (nodes[1], int(net.edge_indices[2])):
        block = placed[slot]
        block = block[0] if isinstance(block, tuple) else block
        own = block.atoms.positions[block.atoms.numbers > 0]
        found = framework.atoms.positions[framework.atom_slots == slot]
        apart = (own - found) @ np.linalg.inv(framework.atoms.cell.array)
        assert np.allclose(apart, np.rint(apart), atol=1e-6)


def test_all_periods_need_the_same_blocks(sql, database):  # noqa: F811
    net = sql * (1, 1, 2)
    bbs = blocks(net, load("Al-MIL-53"), load("phenylene"))
    bbs[int(net.edge_indices[0])] = database.get_bb("E1")
    with pytest.raises(PeriodicBuildError, match="period"):
        PeriodicBuilder().build(net, bbs)


def test_all_arrangements_of_a_repeated_net_start_with_the_small_ones(
    hcb,  # noqa: F811
):
    rod = load("Zn-dobpdc")
    small = PeriodicBuilder().build_all(hcb, blocks(hcb, rod))
    net = hcb * (2, 1)
    large = PeriodicBuilder().build_all(net, blocks(net, rod))

    groups = [symmetry(f.atoms)[0] for f in small]
    assert [symmetry(f.atoms)[0] for f in large[: len(small)]] == groups
    assert np.allclose(
        large[0].atoms.positions,
        PeriodicBuilder().build(net, blocks(net, rod)).atoms.positions,
    )


# Missing blocks.


def test_one_linker_of_a_long_rod_is_missing(sql):  # noqa: F811
    """Its place is taken by two hydrogen atoms, and nothing else moves."""
    net = sql * (2, 1, 4)
    bbs = blocks(net, load("Al-MIL-53"), load("phenylene"))
    edge = int(net.edge_indices[5])
    whole = PeriodicBuilder().build(net, bbs)
    framework = PeriodicBuilder().build(net, remove_linkers(net, bbs, edge))

    assert_sound(framework)
    assert count(whole) - count(framework) == {"C": 6, "H": 2}
    assert positions_of(framework) < positions_of(whole)
    is_capped = [
        placed[0].caps is not None
        for placed in framework.info["located_bbs"]
        if isinstance(placed, tuple)
    ]
    assert sum(is_capped) == 1
    # The list that was given has not changed.
    assert bbs[edge].name == "phenylene"


def test_linkers_of_rods_can_be_drawn_by_chance(sql):  # noqa: F811
    net = sql * (2, 2, 2)
    bbs = blocks(net, load("Al-MIL-53"), load("phenylene"))
    drawn = draw_linkers(net, {(0, 0): "25%"}, seed=3)
    assert len(drawn) == 4
    framework = PeriodicBuilder().build(net, remove_linkers(net, bbs, drawn))
    assert_sound(framework)
    whole = PeriodicBuilder().build(net, bbs)
    assert count(whole) - count(framework) == {"C": 24, "H": 8}


@pytest.mark.parametrize("periods", [1, 2])
def test_a_missing_rod_leaves_caps_on_its_neighbors(sql, periods):  # noqa: F811
    """Its linkers go as well: each neighbor gets hydrogen in their place."""
    net = sql * (2, 2, periods)
    bbs = blocks(net, load("Al-MIL-53"), load("phenylene"))
    # One of its periods is enough to name it.
    node = int(net.node_indices[-1])
    whole = PeriodicBuilder().build(net, bbs)
    framework = PeriodicBuilder().build(net, remove_nodes(net, bbs, node))

    assert_sound(framework)
    # One rod is Al2(OH)2(CO2)4, and it had four linkers C6H4.
    assert count(whole) - count(framework) == {
        "Al": periods * 2,
        "O": periods * 10,
        "C": periods * (4 + 4 * 6),
        "H": periods * (2 + 4 * 4 - 4),
    }
    assert positions_of(framework) < positions_of(whole)
    assert framework.atoms.cell.array == pytest.approx(whole.atoms.cell.array)
    assert all(j.node != node for j in framework.info["junctions"])
    assert framework.info["located_bbs"][node].replaces.n_atoms > 0


@pytest.mark.parametrize("cap", ["H", "Cl"])
def test_a_rod_that_is_bonded_to_others_directly_can_be_missing(
    hcb,  # noqa: F811
    cap,
):
    """These rods share the bonds in the middle of the biphenyl linkers."""
    net = hcb * (2, 1)
    bbs = blocks(net, load("Zn-IRMOF-74"))
    node = int(net.node_indices[0])
    whole = PeriodicBuilder().build(net, bbs)
    framework = PeriodicBuilder().build(net, remove_nodes(net, bbs, node, cap))

    assert_sound(framework)
    lost = count(whole)
    lost.subtract(count(framework))
    rod = count(whole)["Zn"] // 4
    assert lost["Zn"] == rod
    # The rod had one bond per zinc atom, and each of them is closed.
    assert lost[cap] == count(whole)[cap] // 4 - rod
    assert positions_of(framework) - {
        p for p in positions_of(framework) if p[0] == 17
    } < positions_of(whole)


def test_rods_that_share_a_bond_cannot_both_be_missing(hcb):  # noqa: F811
    """Nothing moves the caps of a rod to the sides that need them."""
    net = hcb * (3, 3)
    bbs = blocks(net, load("Zn-IRMOF-74"))
    first, second, _ = net.get_edge_ends(int(net.edge_indices[0]))
    with pytest.raises(ValueError, match="to a node that is removed as well"):
        remove_nodes(net, bbs, [first, second])
    with pytest.raises(ValueError, match="to a node that is removed as well"):
        remove_nodes(net, remove_nodes(net, bbs, first), second)


def test_rods_that_can_be_missing_together_are_drawn(hcb):  # noqa: F811
    """Without a look at their neighbors, 23 of 30 such draws were refused."""
    net = hcb * (3, 3, 2)
    bbs = blocks(net, load("Zn-IRMOF-74"))
    for seed in range(30):
        drawn = draw_nodes(net, bbs, {0: 4}, seed=seed)
        # Both periods of every rod are drawn.
        assert len(drawn) == 8
        places = net.atoms.get_scaled_positions()[drawn, :2]
        assert len({tuple(place) for place in places.round(3) % 1}) == 4
        remove_nodes(net, bbs, drawn)
    framework = PeriodicBuilder().build(net, remove_nodes(net, bbs, drawn))
    assert_sound(framework)
    whole = PeriodicBuilder().build(net, bbs)
    assert count(framework)["Zn"] * 18 == count(whole)["Zn"] * 14


def test_a_missing_sheet_leaves_caps_on_the_pillars_places():
    net = stack(3)
    bbs = blocks(net, load("Zn2-bdc2"), load("dabco"))
    node = int(net.node_indices[1])
    whole = PeriodicBuilder().build(net, bbs)
    framework = PeriodicBuilder().build(net, remove_nodes(net, bbs, node))
    assert_sound(framework)
    assert count(framework)["Zn"] == 4
    assert count(framework)["N"] == 2
    assert framework.atoms.cell.array == pytest.approx(whole.atoms.cell.array)


def test_water_caps_the_metal_atoms_of_a_sheet(database):
    """The pillar was cut in the middle of its bond to zinc, 1.04 A from N."""
    net = stack(3)
    bbs = blocks(net, load("Zn2-bdc2"), load("dabco"))
    slot, water = int(net.edge_indices[0]), database.get_bb("C_water")
    framework = PeriodicBuilder().build(
        net, remove_linkers(net, bbs, slot, water)
    )
    atoms, owners = framework.atoms, framework.atom_slots
    lengths = [
        atoms.get_distance(i, j, mic=True)
        for i, j in framework.bonds.tolist()
        if atoms.symbols[[i, j]].get_chemical_formula() in ("OZn", "ZnO")
        and slot in (owners[i], owners[j])
    ]
    assert len(lengths) == 2
    assert 2.0 < min(lengths) <= max(lengths) < 2.2


def test_a_rod_and_a_linker_can_both_be_missing(sql):  # noqa: F811
    """Caps that were on a linker to the removed rod turn into open ends."""
    net = sql * (3, 1, 2)
    bbs = blocks(net, load("Al-MIL-53"), load("phenylene"))
    node = int(net.node_indices[0])
    beside = {
        n.index
        for i in net.node_indices.tolist()
        if remove_nodes(net, bbs, node)[i] is not bbs[i]
        for n in net.neighbor_list[i]
    }
    far = next(int(e) for e in net.edge_indices if e not in beside)
    near = int(min(beside))

    one = remove_nodes(net, remove_linkers(net, bbs, [far, near]), node)
    other = remove_linkers(net, remove_nodes(net, bbs, node), far)
    builder = PeriodicBuilder()
    frameworks = [builder.build(net, each) for each in (one, other)]
    for framework in frameworks:
        assert_sound(framework)
    assert positions_of(frameworks[0]) == positions_of(frameworks[1])
    assert count(frameworks[0]) == count(frameworks[1])


def test_a_rod_cannot_be_missing_in_some_periods_only(sql):  # noqa: F811
    net = sql * (2, 1, 2)
    bbs = blocks(net, load("Al-MIL-53"), load("phenylene"))
    node = int(net.node_indices[0])
    bbs[node] = vacancy(bbs[node])
    with pytest.raises(PeriodicBuildError, match="goes through the node slots"):
        PeriodicBuilder().build(net, bbs)


def test_a_linker_with_an_odd_number_of_ends_gets_a_cap_on_each(
    sql,  # noqa: F811
):
    """Its ends are not halved between two nodes, so none may be forgotten."""
    net = sql * (2, 1)
    linker = pm.Database().get_bb("N10")
    bbs = blocks(net, load("Al-MIL-53"), linker)
    edge = int(net.edge_indices[0])
    capped = remove_linkers(net, bbs, edge)[edge]
    assert linker.n_connection_points == 3
    assert (capped.atoms.numbers == 1).sum() == 3
    assert not len(capped.open_ends)
    with pytest.raises(ValueError, match="is not known before the build"):
        remove_nodes(net, bbs, int(net.node_indices[0]))


def test_not_every_rod_can_be_missing(sql):  # noqa: F811
    bbs = blocks(sql, load("Al-MIL-53"), load("phenylene"))
    with pytest.raises(ValueError, match="remove every node"):
        remove_nodes(sql, bbs, int(sql.node_indices[0]))


def test_defects_of_rods_do_not_reach_the_builder_of_finite_nodes(
    sql,  # noqa: F811
):
    net = sql * (2, 1)
    bbs = blocks(net, load("Al-MIL-53"), load("phenylene"))
    given = remove_nodes(net, bbs, int(net.node_indices[0]))
    with pytest.raises(ValueError, match="rod"):
        pm.Builder().build(net, given)


# The blocks that take the place of rods.


def test_a_vacancy_of_a_rod_has_its_connection_points_only():
    rod = load("Al-MIL-53")
    empty = vacancy(rod)
    assert empty.n_atoms == empty.n_connection_points == len(empty.open_ends)
    assert empty.connection_points == pytest.approx(rod.connection_points)
    assert empty.lattice == pytest.approx(rod.lattice)
    assert empty.replaces.n_atoms == rod.n_atoms


def test_caps_on_a_rod_point_where_its_atoms_were():
    rod = load("Zn-IRMOF-74")
    capped = cap_ends(rod, "H")
    anchors, inward = capped.find_anchors()
    assert (capped.atoms.numbers[anchors] == 1).all()
    _, before = rod.find_anchors()
    cosines = np.sum(inward * before, axis=1) / (
        np.linalg.norm(inward, axis=1) * np.linalg.norm(before, axis=1)
    )
    assert cosines == pytest.approx(1.0)
    assert len(set(capped.parts.tolist())) == rod.n_connection_points
