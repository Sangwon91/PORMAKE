import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake
from pormake.assembly import arranging
from pormake.assembly.choice import SAME_COST
from pormake.assembly.contacts import CLASH_FRACTION, total_overlap
from pormake.assembly.edge_ends import EdgeEnds, resolve_edge_ends
from pormake.assembly.laying_linkers import (
    _clash_function,
    _first_valley,
    find_surroundings,
    gather_crowd,
    lay_linkers,
    mount,
    stand_up,
)
from pormake.assembly.tests.ring_tools import TwoRings, make_block
from pormake.assembly.twist import (
    connection_groups,
)


def test_a_linker_stands_up_once_for_all_edges(database, monkeypatch):
    stood = []

    def counted(bb):
        stood.append(bb)
        return stand_up(bb)

    monkeypatch.setattr(arranging, "stand_up", counted)
    node = database.get_building_block("N_tetrahedral_Si")
    linker = database.get_building_block("E14")
    pormake.Builder().build_by_type(
        database.get_topology("dia"), {0: node}, {(0, 0): linker}
    )
    assert len(stood) == len({id(bb) for bb in stood})


def test_a_valley_is_found_and_not_its_edge():
    """The first valley that is as deep as others counts, down to its bottom."""
    costs = np.array([9, 5, 1.0001, 1.0, 4, 2, 4, 1.0 - 1e-6, 3, 0.0])
    assert _first_valley(costs) == 2
    # Both ends are only neighbors.
    assert _first_valley(np.array([0.0, 1.0, 2.0, 3.0])) == 0
    flat = 1.0 + 1e-6 * np.random.default_rng(0).normal(size=20)
    assert _first_valley(flat, SAME_COST) == 0


def test_linker_takes_the_twist_that_both_of_its_ends_prefer(tmp_path):
    rings = TwoRings(tmp_path)
    linker = rings.lay(rings.edge, rings.permutations)
    assert abs(rings.angle(linker, 0)) == pytest.approx(42, abs=4)


def test_linkers_turn_the_same_way_whichever_end_is_listed_first(tmp_path):
    """Both senses are equally good, so only a rule gives a regular crystal."""
    rings = TwoRings(tmp_path)
    linkers = [
        rings.lay(*ends)
        for ends in ((rings.edge, rings.permutations), rings.reversed())
    ]
    first, second = (rings.angle(linker, 0) for linker in linkers)
    assert first == pytest.approx(second, abs=0.1)


@pytest.mark.parametrize("name", ["E1", "E14", "E34", "E185", "E203"])
def test_linkers_stand_up_the_same_way_however_they_were_drawn(database, name):
    linker = database.get_bb(name)
    expected = stand_up(linker)
    start, stop = expected.connection_points
    np.testing.assert_allclose((stop - start)[1:], 0, atol=1e-9)
    np.testing.assert_allclose(
        expected.atoms.get_all_distances(),
        linker.atoms.get_all_distances(),
        atol=1e-9,
    )
    for seed in range(4):
        turned = linker.copy()
        turned.atoms.positions = Rotation.random(None, seed).apply(
            linker.atoms.positions
        )
        np.testing.assert_allclose(
            stand_up(turned).atoms.positions,
            expected.atoms.positions,
            atol=1e-6,
        )


# On the wrong side the bonds are bent by twice as much. For 2.5 degrees that costs
# less than the energies of two sides may differ by if their planes decide.
@pytest.mark.parametrize("bend", [20.0, 2.5])
@pytest.mark.parametrize("angle", [30, 100, 200])
def test_bent_linker_turns_so_that_its_bonds_are_straight(
    tmp_path, angle, bend
):
    """Only one of all twists continues the bonds of both neighbors."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    turn = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    # The bonds meet at the connection points, a little off the axis.
    x, y = np.cos(np.radians(bend)), np.sin(np.radians(bend))
    linker = make_block(
        tmp_path,
        "bent",
        [
            ("X", -3, 0, 0),
            ("N", -3 + x, y, 0),
            ("C", 0, 1.2, 0),
            ("N", 3 - x, y, 0),
            ("X", 3, 0, 0),
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4)],
    )
    nodes = []
    for side in (-1, 1):
        atoms = [("Zn", side * x, -y, 0), ("X", 0, 0, 0)]
        node = make_block(tmp_path, f"metal{side}", atoms, [(0, 1)])
        node.atoms.positions = node.atoms.positions @ turn + [side * 3, 0, 0]
        nodes.append(node)
    (laid,) = lay_linkers(
        [EdgeEnds(2, (0, 1), (0, 0), (0, 0, 0))],
        40 * np.eye(3),
        [*nodes, linker],
        [[0], [0], [0, 1]],
    ).values()
    for node, nitrogen, point in ((nodes[0], 1, 0), (nodes[1], 3, 4)):
        across = laid.atoms.positions[nitrogen] - node.atoms.positions[0]
        assert np.linalg.norm(across) == pytest.approx(2, abs=1e-3)
        np.testing.assert_allclose(
            laid.atoms.positions[point], node.atoms.positions[1], atol=1e-6
        )


@pytest.fixture(scope="module")
def crowded(database):
    """Linkers with two methyl groups between the nodes of a small net."""
    framework = pormake.Builder().build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N577")},
        {(0, 0): database.get_bb("E176")},
        wrap=False,
    )
    net, bbs, permutations = (
        framework.info[key]
        for key in ("topology", "located_bbs", "permutations")
    )
    cell = net.atoms.cell[:]
    groups = [connection_groups(bb) for bb in bbs]
    rods = mount(resolve_edge_ends(net), cell, bbs, groups, permutations)
    return rods, bbs, cell, framework


def test_overlap_is_not_traded_for_straighter_bonds(database):
    """The methyl groups in ZIF-8 touch where its bonds are straightest."""
    net = database.get_topo("sod")
    framework = pormake.Builder().build_by_type(
        net,
        {0: database.get_bb("N_tetrahedral_Zn")},
        {(0, 0): database.get_bb("E_2-methylimidazolate")},
        settle=False,
    )
    assert framework.info["min_contact"] >= CLASH_FRACTION


@pytest.mark.parametrize("squeeze", [1.0, 0.25])
def test_clash_function_counts_every_pair_except_bonds_and_angles(
    crowded, squeeze
):
    """Compare with the overlap that the framework gains by a linker.

    A squeezed cell brings linkers close to other images of the atoms they
    are bonded to.
    """
    rods, bbs, cell, framework = crowded
    cell = cell * [[1.0], [1.0], [squeeze]]
    crowd = gather_crowd(rods, [0.0] * len(rods), bbs)
    surroundings = find_surroundings(rods, crowd, cell)
    atoms = framework.atoms.copy()
    atoms.set_cell(cell)
    atoms.positions = crowd.positions

    def overlap(own):
        """Return the overlap of some atoms with others, not among them."""
        parts = []
        for chosen in (slice(None), own, ~own):
            index = np.full(len(atoms), -1)
            index[chosen] = np.arange(len(index[chosen]))
            kept = (index[framework.bonds] >= 0).all(axis=1)
            parts.append(
                total_overlap(
                    atoms[chosen],
                    index[framework.bonds[kept]],
                    framework.bond_images[kept],
                )
            )
        return parts[0] - parts[1] - parts[2]

    twists = np.radians(np.arange(0, 360, 20))
    for rod, around in zip(rods, surroundings, strict=True):
        own = np.zeros(len(atoms), dtype=bool)
        own[crowd.rows[rod.slot]] = True
        home = atoms.positions[own]
        expected = []
        for twist in twists:
            atoms.positions[own] = rod.positions(twist)[crowd.atoms[rod.slot]]
            expected.append(overlap(own))
        atoms.positions[own] = home

        assert max(expected) > 0
        np.testing.assert_allclose(
            _clash_function(rod, crowd, around)(twists), expected, atol=1e-9
        )


@pytest.mark.parametrize("name", ["E_bromanilate", "E30", "E185"])
def test_rounding_does_not_turn_a_linker_over(database, name):
    """The first one looks the same after half a turn about its axis."""
    linker = database.get_bb(name)
    expected = stand_up(linker).atoms.positions
    rng = np.random.default_rng(1)
    for _ in range(8):
        other = linker.copy()
        other.atoms.positions += 1e-12 * rng.normal(size=expected.shape)
        np.testing.assert_allclose(
            stand_up(other).atoms.positions, expected, atol=1e-6
        )
