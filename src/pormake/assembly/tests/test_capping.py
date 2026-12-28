"""Removing linkers and nodes, and closing what they leave open."""

import logging

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.assembly import cap_places
from pormake.assembly.capping import (
    _cut_out,
    cap_ends,
    remove_linkers,
    remove_nodes,
    vacancy,
)
from pormake.assembly.contacts import CLASH_FRACTION


@pytest.fixture
def methyl():
    """Return a methyl group with its connection point on the x axis."""
    turns = np.radians([0, 120, 240])
    hydrogens = np.column_stack(
        [np.full(3, 0.363), 1.028 * np.cos(turns), 1.028 * np.sin(turns)]
    )
    return pm.BuildingBlock.from_atoms(
        ase.Atoms("CH3X", [[0, 0, 0], *hydrogens, [-0.75, 0, 0]]),
        "methyl",
        [(0, 1), (0, 2), (0, 3), (0, 4)],
    )


def with_one_end(linker, symbol=None):
    """Return a linker as a cap, with an atom or nothing at its second end."""
    second = linker.connection_point_indices[1]
    atoms = linker.atoms.copy()
    atoms.symbols[second] = symbol or "X"
    kept = [i for i in range(len(atoms)) if symbol or i != second]
    return pm.BuildingBlock.from_atoms(
        atoms[kept],
        "cap",
        [
            (kept.index(i), kept.index(j))
            for i, j in linker.bonds.tolist()
            if i in kept and j in kept
        ],
    )


def unit_bond(block, end):
    """Return the direction of the bond at one connection point."""
    vector = (
        block.connection_points[end] - block.atoms.positions[block.anchors[end]]
    )
    return vector / np.linalg.norm(vector)


def bond_directions(block):
    """Return the unit vectors from the atoms to the connection points."""
    vectors = block.connection_points - block.atoms.positions[block.anchors]
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def fcu(database):
    """Return a net of one node with twelve edges, and its blocks."""
    net = database.get_topo("fcu")
    edges = {
        e: database.get_bb("E14") for e in map(tuple, net.unique_edge_types)
    }
    nodes = {0: database.get_bb("N419")}
    return net, pm.Builder().make_bbs_by_type(net, nodes, edges)


@pytest.fixture
def tbo(database):
    """Return a net whose nodes are joined without linkers."""
    net = database.get_topo("tbo")
    nodes = {0: database.get_bb("N10"), 1: database.get_bb("N409")}
    return net, pm.Builder().make_bbs_by_type(net, nodes)


# E52 is bent.
@pytest.mark.parametrize("name", ["E14", "E52", "N419", "N10"])
def test_caps_stand_where_the_removed_block_was_bonded(database, name):
    block = database.get_bb(name)
    capped = cap_ends(block)
    n = block.n_connection_points
    assert sorted(capped.atoms.symbols) == ["H"] * n + ["X"] * n
    assert capped.open_ends.size == 0
    np.testing.assert_allclose(
        capped.connection_points, block.connection_points
    )
    # The bond of the neighbor keeps its direction.
    np.testing.assert_allclose(
        bond_directions(capped), bond_directions(block), atol=1e-6
    )


@pytest.mark.parametrize(
    ("cap", "neighbor_radius", "length"),
    [("H", 0.75, 1.08), ("F", 0.75, 1.32), ("H", 0.66, 0.99), ("C", 0.75, 1.5)],
)
def test_bonds_to_caps_have_the_usual_length(
    database, cap, neighbor_radius, length
):
    """Each half of a joint has the covalent radius of its atom."""
    capped = cap_ends(database.get_bb("E14"), cap)
    half = np.linalg.norm(
        capped.connection_points - capped.atoms.positions[capped.anchors],
        axis=1,
    )
    assert neighbor_radius + half == pytest.approx(length, abs=0.01)


def test_one_end_can_stay_open(database):
    linker = database.get_bb("E14")
    for end in (0, 1):
        capped = cap_ends(linker, "H", ends=(end,))
        assert capped.open_ends.tolist() == [1 - end]
        assert capped.atoms.symbols.count("H") == 1
        np.testing.assert_allclose(
            capped.connection_points, linker.connection_points
        )


def test_a_vacancy_is_a_node_without_atoms(database):
    node = database.get_bb("N419")
    empty = vacancy(node)
    assert set(empty.atoms.symbols) == {"X"}
    assert empty.open_ends.tolist() == list(range(12))
    np.testing.assert_allclose(empty.connection_points, node.connection_points)


def test_a_molecule_can_be_the_cap(database, methyl):
    linker = database.get_bb("E63")  # bent
    capped = cap_ends(linker, methyl)
    assert capped.atoms.symbols.count("C") == 2
    assert capped.atoms.symbols.count("H") == 6
    np.testing.assert_allclose(
        bond_directions(capped), bond_directions(linker), atol=1e-6
    )
    # The cap has kept its shape and its hand.
    shape = methyl.atoms.get_all_distances()
    for own in ([0, 1, 2, 3, 8], [4, 5, 6, 7, 9]):
        found = capped.atoms[own].get_all_distances()
        np.testing.assert_allclose(found, shape, atol=1e-6)


@pytest.fixture
def carboxylate():
    """Return a flat cap whose oxygen atoms reach far to its sides."""
    return pm.BuildingBlock.from_atoms(
        ase.Atoms(
            "CO2X", [[0, 0, 0], [0.6, 0, 1.1], [0.6, 0, -1.1], [-0.75, 0, 0]]
        ),
        "carboxylate",
        [(0, 1), (0, 2), (0, 3)],
    )


def test_the_plane_of_a_cap_is_that_of_the_linker(database, carboxylate):
    """A formate in place of a carboxylate lies as the ring did."""
    linker = database.get_bb("E14")  # benzene in the plane of its hydrogens
    ring = linker.atoms.positions[linker.atoms.numbers > 0]
    normal = np.linalg.svd(ring - ring.mean(axis=0))[2][2]
    capped = cap_ends(linker, carboxylate, ends=[1])
    across = (capped.atoms.positions - linker.centroid) @ normal
    assert np.abs(across).max() < 0.05


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_an_isolated_cap_cannot_hide_a_clash_between_two_others(
    monkeypatch, order
):
    """Three atoms of unit radius. Only the middle one has to turn."""

    def turns(cap, block, end):
        """Give each cap a preferred position and a less favorable one."""
        positions = [[0, -1], [1, 2], [6, 7]][end]
        points = np.zeros((2, 1, 3))
        points[:, 0, 0] = positions
        return cap_places._Turned(
            points, np.array([0, 1.0 + (end == 0)]), np.ones(1)
        )

    monkeypatch.setattr(cap_places, "_turn", turns)
    placed = cap_places.place_caps([None] * 3, None, order, np.zeros((0, 3)))
    np.testing.assert_array_equal(
        np.array(placed)[np.argsort(order), 0, 0], [0, 2, 6]
    )


def test_caps_that_overlap_are_turned_together(database, carboxylate):
    """Two of them are too large for the place of a benzene ring in one plane.

    The oxygen atoms would be 1.6 angstrom apart there. One of the two is upright, so
    that they are as far from each other as they can be.
    """
    linker = database.get_bb("E14")
    alone = [cap_ends(linker, carboxylate, ends=[end]).atoms for end in (0, 1)]
    first, second = (each.positions[each.numbers == 8] for each in alone)
    in_plane = np.linalg.norm(first[:, None] - second, axis=2).min()
    assert in_plane == pytest.approx(1.6, abs=0.1)

    capped = cap_ends(linker, carboxylate)
    parts = capped.parts[capped.atoms.numbers == 8]
    oxygen = capped.atoms.positions[capped.atoms.numbers == 8]
    first, second = (oxygen[parts == part] for part in np.unique(parts))
    assert np.linalg.norm(first[:, None] - second, axis=2).min() > 2.1
    axis = np.subtract(*linker.connection_points)
    for each in (first, second):
        assert abs(np.subtract(*each) @ axis) < 0.05
    assert abs(np.subtract(*first) @ np.subtract(*second)) < 0.05


def test_caps_of_neighboring_periods_are_turned_together(database, carboxylate):
    """In a rod, the cap that is too close may be that of the next period."""
    linker = database.get_bb("E34")  # as above, but there is room in one period
    first, second = linker.connection_points
    [start, stop] = database.get_bb("E14").connection_points
    axis = second - first
    left = axis / np.linalg.norm(axis) * np.linalg.norm(stop - start)
    period = axis - left

    def closest(lattice):
        """Return how close oxygen atoms of different periods come."""
        placed = cap_places.place_caps(
            [carboxylate] * 2, linker, [0, 1], np.reshape(lattice, (-1, 3))
        )
        one, other = (each[carboxylate.atoms.numbers == 8] for each in placed)
        return np.linalg.norm(one[:, None] + period - other, axis=2).min()

    assert closest([]) < 1.9
    assert closest(period) > 2.1


def turn_normals(monkeypatch, block):
    """Give the normals of a block the other sign, which is one of rounding."""
    normals = cap_places.connection_normals
    monkeypatch.setattr(
        cap_places,
        "connection_normals",
        lambda bb: -normals(bb) if bb is block else normals(bb),
    )


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("end", [0, 1])
def test_a_flat_cap_is_not_turned_over(database, monkeypatch, end, turned):
    """The linker itself, on one end, lies where it was."""
    linker = database.get_bb("E_2-methylimidazolate")
    cap = with_one_end(linker)
    if turned:
        turn_normals(monkeypatch, linker)
    capped = cap_ends(linker, cap, ends=[end])
    heavy = capped.atoms.positions[capped.atoms.numbers > 1]
    old = linker.atoms.positions[linker.atoms.numbers > 1]
    distances = np.linalg.norm(heavy[:, None] - old, axis=2)
    assert len(heavy) == len(old) == 6
    assert distances.min(axis=1).max() < 0.02


@pytest.mark.parametrize("group", ["ring", "methyl"])
def test_equal_turns_of_a_cap_do_not_depend_on_rounding(
    database, monkeypatch, methyl, group
):
    """The atoms of a symmetric cap keep their order, too."""
    linker = database.get_bb("E14")
    cap = with_one_end(linker, "H") if group == "ring" else methyl
    expected = cap_ends(linker, cap, ends=[0]).atoms.positions
    turn_normals(monkeypatch, linker)
    found = cap_ends(linker, cap, ends=[0]).atoms.positions
    np.testing.assert_allclose(found, expected, atol=1e-6)


def test_caps_that_are_in_the_way_either_way_are_reported(database, builder):
    """Four chlorine atoms do not fit in the place of one zinc atom."""
    net = database.get_topo("sod")
    linker = database.get_bb("E_2-methylimidazolate")
    bbs = builder.make_bbs_by_type(
        net, {0: database.get_bb("N_tetrahedral_Zn")}, {(0, 0): linker}
    )
    bbs = remove_nodes(net, bbs, 0, with_one_end(linker, "Cl"))
    assert builder.build(net, bbs).info["min_contact"] < CLASH_FRACTION


def test_bonds_belong_to_the_right_copy_of_the_cap(database, methyl):
    capped = cap_ends(database.get_bb("N10"), methyl, ends=[0, 2])
    lengths = [
        round(float(capped.atoms.get_distance(*bond)), 2)
        for bond in capped.bonds
    ]
    assert sorted(lengths) == [0.75] * 2 + [1.09] * 6
    assert capped.open_ends.tolist() == [1]


@pytest.mark.parametrize(
    ("cap", "ends", "message"),
    [
        ("Xx", None, "not a chemical element"),
        ("X", None, "not a chemical element"),
        ("CH3", None, "not a chemical element"),
        ("H", (2,), "has ends 0 to 1"),
        ("H", (-1,), "has ends 0 to 1"),
    ],
)
def test_impossible_caps_are_refused(database, cap, ends, message):
    with pytest.raises(ValueError, match=message):
        cap_ends(database.get_bb("E14"), cap, ends)


def test_a_cap_has_one_connection_point(database):
    with pytest.raises(ValueError, match="E9 has 2 connection points"):
        cap_ends(database.get_bb("E14"), database.get_bb("E9"))


def test_a_linker_without_room_for_its_caps_is_refused(tmp_path):
    atoms = ase.Atoms("XOX", [[-0.66, 0, 0], [0, 0, 0], [0.66, 0, 0]])
    oxide = pm.BuildingBlock.from_atoms(atoms, "oxide", [(0, 1), (1, 2)])
    with pytest.raises(ValueError, match="oxide is too short"):
        cap_ends(oxide)
    assert cap_ends(oxide, ends=(0,)).open_ends.tolist() == [1]


@pytest.fixture
def one_removed(database, builder):
    """Return a function that removes a linker or a node of a pcu net."""
    net = database.get_topo("pcu") * (2, 1, 1)

    def make(linker, cap, node=None):
        bbs = builder.make_bbs_by_type(
            net, {0: database.get_bb("N16")}, {(0, 0): database.get_bb(linker)}
        )
        if node is None:
            return net, bbs, remove_linkers(net, bbs, net.edge_indices[0], cap)
        return net, bbs, remove_nodes(net, bbs, net.node_indices[node], cap)

    return make


@pytest.mark.parametrize(("linker", "distance"), [("E19", 1.55), ("E14", 3.16)])
@pytest.mark.parametrize("moved", [False, True])
def test_the_distance_between_two_caps_counts(
    builder, one_removed, caplog, monkeypatch, linker, distance, moved
):
    """They replace one linker, but nobody has put them together."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    net, _, bbs = one_removed(linker, "F")
    [slot] = [i for i, bb in enumerate(bbs) if bb and bb.name.endswith(" F")]
    if moved:
        bbs[slot].set_centroid(bbs[slot].centroid + 1.0)
        assert bbs[slot].replaces is None
    framework = builder.build(net, bbs, max_enlarged_atoms=0)
    a, b = np.flatnonzero(framework.atoms.numbers == 9)
    found = framework.atoms.get_distance(a, b, mic=True)
    assert found == pytest.approx(distance, abs=0.02)
    # The van der Waals radius of fluorine is 1.47 angstrom.
    overlaps = found / 2.94 < CLASH_FRACTION
    assert overlaps == (linker == "E19")
    assert ("Atoms overlap" in caplog.text) == overlaps
    if overlaps:
        assert framework.info["min_contact"] == pytest.approx(found / 2.94)
    else:
        assert framework.info["min_contact"] >= CLASH_FRACTION


def test_caps_of_several_atoms_are_told_apart(database, methyl):
    """The atoms of a methyl group are close to each other on purpose."""
    capped = cap_ends(database.get_bb("E14"), methyl)
    for block in (capped, capped.copy(), capped.make_chiral_building_block()):
        assert block.parts.tolist() == [0] * 4 + [1] * 4 + [0] * 2
    pair = database.get_bb("E_carboxylic_acid_pair")
    assert set(pair.parts) == {0}


def test_caps_in_the_place_of_a_node_are_told_apart(tbo, builder):
    net, bbs = tbo
    capped = remove_nodes(net, bbs, net.node_indices[-1], "Br")
    [block] = [bb for bb in capped if bb is not None and bb.caps]
    bromine = block.atoms.positions[block.atoms.numbers == 35]
    distances = np.linalg.norm(bromine[:, None] - bromine, axis=2)
    closest = distances[np.triu_indices(len(bromine), 1)].min()
    # The van der Waals radius of bromine is 1.85 angstrom.
    contact = builder.build(net, capped).info["min_contact"]
    assert contact <= closest / 3.7 + 1e-6


@pytest.mark.parametrize("linker", ["E14", "E_2-methylimidazolate"])
@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("optimize", [True, False])
def test_caps_are_at_the_nodes_that_are_there_for_given_permutations(
    builder, one_removed, caplog, monkeypatch, linker, which, optimize
):
    """A given permutation says how the linker lay, not where a node is."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    net, bbs, cut = one_removed(linker, "F", which)
    given = {int(i): [1, 0] for i in net.edge_indices}
    options = {
        "wrap": False,
        "optimize_orientation": optimize,
        "max_enlarged_atoms": 0,
    }
    whole = builder.build(net, bbs, given, **options)
    # Those of the nodes come from the whole framework, too.
    given = dict(enumerate(whole.info["permutations"]))
    caplog.clear()
    framework = builder.build(net, cut, given, **options)
    assert "bonded to nothing" not in caplog.text

    fluorine = framework.atoms.numbers == 9
    n_bonds = np.bincount(
        framework.bonds.ravel(), minlength=len(framework.atoms)
    )
    assert fluorine.sum() == 2
    assert set(n_bonds[fluorine]) == {1}
    for slot, permutation in given.items():
        assert list(framework.info["permutations"][slot]) == list(permutation)
        if cut[slot] is None or len(cut[slot].open_ends) != 1:
            continue
        own, other = (f.info["located_bbs"][slot] for f in (framework, whole))
        [end] = np.flatnonzero(own.anchors >= 0)
        # The cap lies in the bond of the linker.
        np.testing.assert_allclose(
            own.connection_points, other.connection_points, atol=1e-6
        )
        np.testing.assert_allclose(
            unit_bond(own, end), unit_bond(other, end), atol=1e-6
        )


def test_removing_linkers_leaves_the_given_list_alone(fcu):
    net, bbs = fcu
    before = list(bbs)
    slots = net.edge_indices[[0, 3]]
    changed = remove_linkers(net, bbs, [*slots, slots[0]])
    assert all(a is b for a, b in zip(bbs, before, strict=True))
    different = [
        i
        for i, (a, b) in enumerate(zip(bbs, changed, strict=True))
        if a is not b
    ]
    assert different == slots.tolist()
    assert all(changed[i].atoms.symbols.count("H") == 2 for i in slots)


def test_framework_with_missing_linkers(fcu, builder):
    """Each of them leaves two formates, and the cell stays the same."""
    net, bbs = fcu
    perfect = builder.build(net, bbs)
    slot = int(net.edge_indices[0])
    defective = builder.build(net, remove_linkers(net, bbs, slot))

    ring = {"C": 6, "H": 4}
    change = {
        s: perfect.atoms.symbols.count(s) - defective.atoms.symbols.count(s)
        for s in ("C", "H", "O", "Zr")
    }
    assert change == {"C": ring["C"], "H": ring["H"] - 2, "O": 0, "Zr": 0}
    np.testing.assert_allclose(
        defective.atoms.cell.cellpar(), perfect.atoms.cell.cellpar(), atol=0.02
    )


def ends_of(net, node):
    """Return the edges of a node."""
    return [n.index for n in net.neighbor_list[node]]


def test_a_removed_node_takes_its_linkers_along(database, fcu):
    net, _ = fcu
    net = net * (2, 1, 1)
    nodes = {0: database.get_bb("N419")}
    edges = {
        e: database.get_bb("E14") for e in map(tuple, net.unique_edge_types)
    }
    bbs = pm.Builder().make_bbs_by_type(net, nodes, edges)
    changed = remove_nodes(net, bbs, [0])

    assert changed[0].open_ends.size == 12
    assert changed[1] is bbs[1]
    for slot in net.edge_indices:
        first, second, _ = net.get_edge_ends(slot)
        # The first connection point is laid to the first node here.
        expected = [end for end, n in enumerate((first, second)) if n == 0]
        if expected:
            assert changed[slot].open_ends.tolist() == expected
            assert changed[slot].atoms.symbols.count("H") == 2 - len(expected)
        else:
            assert changed[slot] is bbs[slot]


def test_the_cap_is_on_the_side_of_the_neighbor(database):
    """The first connection point goes to the node of lower type."""
    net = database.get_topo("tbo")
    nodes = {0: database.get_bb("N10"), 1: database.get_bb("N409")}
    bbs = pm.Builder().make_bbs_by_type(
        net, nodes, {(0, 1): database.get_bb("E14")}
    )
    node = {t: int(np.flatnonzero(net.node_types == t)[0]) for t in (0, 1)}
    for t in (0, 1):
        changed = remove_nodes(net, bbs, node[t])
        for slot in ends_of(net, node[t]):
            assert changed[slot].open_ends.tolist() == [t]


def test_linkers_between_removed_nodes_become_empty(database):
    net = database.get_topo("pcu") * (2, 1, 1)
    linker = database.get_bb("E14")
    bbs = pm.Builder().make_bbs_by_type(
        net, {0: database.get_bb("N16")}, {(0, 0): linker}
    )
    changed = remove_nodes(net, bbs, 0)
    states = sorted(len(changed[s].open_ends) for s in ends_of(net, 0))
    # Along y and z the node is bonded to its own copies.
    assert states == [1, 1, 2, 2, 2, 2]


def test_nodes_can_be_removed_one_after_the_other(database):
    net = database.get_topo("pcu") * (3, 1, 1)
    bbs = pm.Builder().make_bbs_by_type(
        net, {0: database.get_bb("N16")}, {(0, 0): database.get_bb("E14")}
    )
    first, second, _ = net.node_indices
    at_once = remove_nodes(net, bbs, [first, second])
    in_turn = remove_nodes(net, remove_nodes(net, bbs, first), second)
    for a, b in zip(at_once, in_turn, strict=True):
        assert a.name == b.name
        assert list(a.atoms.symbols) == list(b.atoms.symbols)
        np.testing.assert_allclose(a.atoms.positions, b.atoms.positions)
    # Neither does it matter if a linker of a removed node is removed again.
    again = remove_linkers(net, at_once, ends_of(net, 0))
    for a, b in zip(at_once, again, strict=True):
        assert a.open_ends.tolist() == b.open_ends.tolist()


def test_neighbors_that_are_joined_directly_are_capped(tbo, builder):
    """Without linkers, the caps take the place of the node itself."""
    net, bbs = tbo
    node = int(net.node_indices[0])
    n = len(net.neighbor_list[node])
    changed = remove_nodes(net, bbs, node)
    assert changed[node].atoms.symbols.count("H") == n
    assert changed[node].open_ends.size == 0

    perfect, defective = builder.build(net, bbs), builder.build(net, changed)
    lost = bbs[node].atoms.symbols
    for s in ("C", "H", "Cu", "O"):
        assert perfect.atoms.symbols.count(s) - defective.atoms.symbols.count(
            s
        ) == lost.count(s) - (n if s == "H" else 0)


@pytest.mark.parametrize(
    ("function", "slots", "message"),
    [
        (remove_linkers, 0, "Slot 0 of fcu is a node, not an edge"),
        (remove_linkers, 99, "fcu has slots 0 to 27, not 99"),
        (remove_linkers, -1, "fcu has slots 0 to 27, not -1"),
        (remove_nodes, 4, "Slot 4 of fcu is an edge, not a node"),
        (remove_nodes, range(4), "every node of fcu"),
        (remove_nodes, 1.5, "whole numbers"),
    ],
)
def test_slots_that_cannot_be_removed(fcu, function, slots, message):
    net, bbs = fcu
    with pytest.raises(ValueError, match=message):
        function(net, bbs, slots)


def test_an_edge_without_linker_cannot_be_removed(tbo):
    net, bbs = tbo
    slot = int(net.edge_indices[0])
    with pytest.raises(ValueError, match=f"Edge slot {slot} of tbo is empty"):
        remove_linkers(net, bbs, slot)


def test_nodes_that_are_joined_directly_can_both_be_removed(tbo, builder):
    """Nothing is left of the bond between them, so no cap is needed there."""
    net, bbs = tbo
    node = int(net.node_indices[0])
    n = len(net.neighbor_list[node])
    other, *_ = {
        i for i in net.get_edge_ends(ends_of(net, node)[0])[:2] if i != node
    }
    m = len(net.neighbor_list[other])
    at_once = remove_nodes(net, bbs, [node, other])
    in_turn = remove_nodes(net, remove_nodes(net, bbs, node), other)
    whole = builder.build(net, bbs).atoms.symbols
    for changed in (at_once, in_turn):
        framework = builder.build(net, changed)
        lost = whole.count("H") - framework.atoms.symbols.count("H")
        own = sum(bbs[i].atoms.symbols.count("H") for i in (node, other))
        assert lost == own - (n - 1) - (m - 1)


def test_a_node_that_is_bonded_to_its_own_copy_can_be_removed(
    database, builder, caplog
):
    """Four of its six bonds lead to copies of itself, which go as well."""
    net = database.get_topo("pcu") * (2, 1, 1)
    bbs = pm.Builder().make_bbs_by_type(net, {0: database.get_bb("N16")})
    changed = remove_nodes(net, bbs, net.node_indices[0])
    framework = builder.build(net, changed, max_enlarged_atoms=0)
    assert framework.atoms.symbols.count("H") == 2
    # The carbon atoms of the cluster that is left are bonded to two oxygen
    # atoms and to a hydrogen atom, or to each other.
    n_bonds = np.bincount(framework.bonds.ravel())
    assert set(n_bonds[framework.atoms.symbols == "C"]) == {3}
    assert "bonded to nothing" not in caplog.text


def test_blocks_must_belong_to_the_net(fcu):
    net, bbs = fcu
    with pytest.raises(ValueError, match="27 building blocks"):
        remove_linkers(net, bbs[:-1], net.edge_indices[0])


def test_functions_are_public():
    for name in ("cap_ends", "vacancy", "remove_linkers", "remove_nodes"):
        assert name in pm.__all__
        assert getattr(pm, name) is getattr(pm.assembly.capping, name)


@pytest.fixture
def messages(caplog, monkeypatch):
    """Return a function that lists the warnings so far."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    caplog.set_level(logging.WARNING, logger="pormake")
    return lambda: [record.getMessage() for record in caplog.records]


def on_one_atom(database, metal, linker="E_bipyridine"):
    """Return a net of single metal atoms, and its blocks."""
    net = database.get_topo("pcu") * (2, 1, 1)
    node, edge = map(database.get_bb, (f"N_octahedral_{metal}", linker))
    return net, pm.Builder().make_bbs_by_type(net, {0: node}, {(0, 0): edge})


@pytest.mark.parametrize("metal", ["Zn", "Cu", "Co", "Ni", "Mg", "Fe"])
def test_water_caps_a_metal_atom(database, builder, messages, metal):
    """Crystals have 2.0 to 2.2 A between these metal atoms and water."""
    net, bbs = on_one_atom(database, metal)
    slot = int(net.edge_indices[0])
    water = database.get_bb("C_water")
    framework = builder.build(net, remove_linkers(net, bbs, slot, water))
    symbols = framework.atoms.symbols
    lengths = [
        framework.atoms.get_distance(i, j, mic=True)
        for i, j in framework.bonds.tolist()
        if {symbols[i], symbols[j]} == {metal, "O"}
    ]
    assert len(lengths) == 2
    assert 1.99 < min(lengths) <= max(lengths) < 2.2
    assert not any("hydride" in message for message in messages())


def test_hydrogen_on_a_metal_atom_is_reported(database, messages):
    net, bbs = on_one_atom(database, "Fe")
    remove_linkers(net, bbs, int(net.edge_indices[0]))
    [message] = messages()
    assert "not a usual cap for Fe" in message
    assert "C_water" in message
    remove_nodes(net, bbs, int(net.node_indices[0]))
    assert messages() == [message] * 2
    remove_linkers(net, bbs, int(net.edge_indices[0]), "Cl")
    assert len(messages()) == 2


def test_hydrogen_on_other_atoms_is_not_reported(database, fcu, messages):
    """Zirconium atoms are inside of the cluster, and silicon likes hydrogen."""
    net, bbs = fcu
    remove_linkers(net, bbs, int(net.edge_indices[0]))
    remove_nodes(net, bbs, 0)
    net, bbs = on_one_atom(database, "Si", "E14")
    remove_linkers(net, bbs, int(net.edge_indices[0]))
    assert messages() == []


def test_slots_can_be_a_set(fcu):
    net, bbs = fcu
    by_set, by_list = (
        remove_linkers(net, bbs, slots) for slots in ({7, 5}, [5, 7])
    )
    assert [bb.name for bb in by_set] == [bb.name for bb in by_list]


def test_a_block_knows_which_one_it_replaces(database):
    """Also if it is replaced once more, or if it is a mirror image."""
    linker = database.get_bb("E14")
    assert linker.replaces is None
    capped = cap_ends(linker)
    linker.atoms.positions += 1.0  # The original is remembered as it was.
    for block in (capped, vacancy(capped), capped.make_chiral_building_block()):
        assert block.replaces.name == "E14"
        np.testing.assert_allclose(
            block.replaces.connection_points, block.connection_points
        )


def test_a_block_that_was_moved_replaces_no_other_one(database):
    """How it lies to the other one is lost."""
    capped = cap_ends(database.get_bb("E14"))
    capped.set_centroid([1, 2, 3])
    assert capped.replaces is None
    assert vacancy(capped).replaces.atoms == capped.atoms


def test_a_sheet_is_capped_in_the_middle_of_the_cutout():
    """A cap needs the neighbors on both sides along both lattice vectors."""
    sheet = pm.load_periodic_block("Zn2-bdc2")
    cutout = _cut_out(sheet)
    # Every real atom, including each H, occurs in all nine copies.
    expected = 9 * np.bincount(sheet.atoms.numbers)
    expected[0] = sheet.n_connection_points
    np.testing.assert_array_equal(np.bincount(cutout.atoms.numbers), expected)
    np.testing.assert_allclose(
        cutout.connection_points,
        sheet.connection_points + sheet.lattice.sum(axis=0),
    )
