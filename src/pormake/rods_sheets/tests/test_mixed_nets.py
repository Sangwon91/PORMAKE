"""Nets that hold rods or sheets next to finite blocks, or rods that cross."""

import numpy as np
import pytest

import pormake as pm
from pormake.assembly.capping import remove_linkers, remove_nodes
from pormake.nets.net import NetDescription, NetEdge, NetNode
from pormake.rods_sheets import mixed_nets
from pormake.rods_sheets.along_rods import AlongBlocks
from pormake.rods_sheets.block_net import PeriodicBuildError
from pormake.rods_sheets.mixed_nets import find_strands, list_strands
from pormake.rods_sheets.tests.test_block_net import (
    HALF,
    PERIOD,
    SPAN,
    rod,
    star,
)
from pormake.rods_sheets.tests.test_build_periodic import (
    MOF_74,
    TETRAGONAL,
    layer,
    same_bonds,
)


def net(name, cell, nodes, edges, periodicity):
    """Return a net without symmetry from fractional coordinates.

    ``edges`` holds the numbers of two nodes and the cell of the second one.
    """
    places = [np.array(place, dtype=float) for _, place in nodes]
    return pm.Topology.from_net(
        NetDescription(
            name=name,
            space_group="P1",
            cell=cell,
            nodes=tuple(
                NetNode(
                    f"V{k}",
                    sum((i == k) + (j == k) for i, j, _ in edges),
                    tuple(place),
                )
                for k, place in enumerate(places)
            ),
            edges=tuple(
                NetEdge(
                    tuple((places[i] + places[j] + image) / 2),
                    (tuple(places[i]), tuple(places[j] + image)),
                )
                for i, j, image in edges
            ),
            periodicity=periodicity,
        )
    )


def honeycomb():
    """Return the layer hcb with a node type for either kind of node."""
    return net(
        "hcb-b",
        (np.sqrt(3), np.sqrt(3), 1.0, 90.0, 90.0, 120.0),
        [("A", (1 / 3, 2 / 3, 0)), ("B", (2 / 3, 1 / 3, 0))],
        [(0, 1, (0, 0, 0)), (0, 1, (-1, 0, 0)), (0, 1, (0, 1, 0))],
        2,
    )


def crossing():
    """Return a net with strands along a and strands along b."""
    return net(
        "crossed",
        (1.0, 1.0, 2.0, 90.0, 90.0, 90.0),
        [("A", (0, 0, 0)), ("B", (0, 0, 0.5))],
        [
            (0, 0, (1, 0, 0)),
            (1, 1, (0, 1, 0)),
            (0, 1, (0, 0, 0)),
            (1, 0, (0, 0, 1)),
        ],
        3,
    )


@pytest.fixture(scope="module")
def database():
    """Return the bundled blocks and nets."""
    return pm.Database()


@pytest.fixture(scope="module")
def builder():
    """Return a builder of rods and sheets."""
    return pm.PeriodicBuilder()


def blocks_on(topology, nodes, edges=None):
    """Return the block of every slot."""
    return pm.Builder().make_bbs_by_type(topology, nodes, edges)


def n_partners(framework):
    """Return how many bonds each atom has, sorted by element."""
    counts = np.bincount(
        framework.bonds.ravel(), minlength=len(framework.atoms)
    )
    return sorted(zip(framework.atoms.symbols, counts.tolist(), strict=True))


def lengths(framework):
    """Return the lengths of all bonds."""
    first, second = framework.bonds.T
    images = framework.bond_images
    atoms = framework.atoms
    return np.linalg.norm(
        atoms.positions[second]
        + images @ atoms.cell.array
        - atoms.positions[first],
        axis=1,
    )


# --- Parallel rods with finite nodes ------------------------------------------


def test_rods_and_flat_nodes(builder):
    """The distance of rod and node, and so the cell, can be written down."""
    topology = honeycomb()
    built = builder.build_by_type(topology, {0: rod(3), 1: star(3)})

    side = np.sqrt(3) * (2.0 + HALF + 1.5 + HALF)
    assert built.atoms.cell.cellpar() == pytest.approx(
        [side, side, PERIOD, 90, 90, 120], abs=1e-3
    )
    assert built.info["max_gap"] < 1e-3
    # Six bonds in the rod, three in the node and three between them.
    assert len(built.bonds) == 12
    assert lengths(built).max() < 2.7
    assert built.info["located_bbs"][1].name == "star3"


def test_strain_of_each_rod_is_relative_to_its_own_period(builder):
    """Two rods 2% apart meet halfway, one stretched and one compressed."""
    topology = honeycomb() * (2, 1, 1)
    first, second = np.flatnonzero(topology.node_types == 0)
    bbs = blocks_on(topology, {0: rod(3), 1: star(3)})
    bbs[second] = rod(3, 1.02 * PERIOD)
    built = builder.build(topology, bbs)

    assert built.atoms.cell.lengths()[2] == pytest.approx(1.01 * PERIOD)
    assert built.info["strains"] == pytest.approx(
        {first: 0.01, second: 0.01 / 1.02}, abs=1e-6
    )


def test_linkers_between_rods_and_nodes(builder, database):
    linker = database.get_bb("E1")
    built = builder.build_by_type(
        honeycomb(), {0: rod(3), 1: star(3)}, {(0, 1): linker}
    )

    long = np.linalg.norm(np.diff(linker.connection_points, axis=0))
    side = np.sqrt(3) * (2.0 + HALF + long + 1.5 + HALF)
    assert built.atoms.cell.cellpar()[:3] == pytest.approx(
        [side, side, PERIOD], abs=0.02
    )
    assert built.info["min_contact"] > 0.75


@pytest.mark.parametrize("n_arms", [4, 6])
def test_nodes_are_copied_along_the_rod(builder, n_arms):
    """One finite node per period cannot serve all places of a long rod."""
    short = rod(n_arms // 2)
    double = short.fitted([2], 2 * short.lattice)
    topology = (
        honeycomb()
        if n_arms == 6
        else net(
            "chains",
            (1.0, 1.0, 1.0, 90.0, 90.0, 90.0),
            [("A", (0, 0, 0)), ("B", (0.5, 0, 0)), ("C", (0, 0.5, 0))],
            [
                (0, 1, (0, 0, 0)),
                (1, 0, (1, 0, 0)),
                (0, 2, (0, 0, 0)),
                (2, 0, (0, 1, 0)),
            ],
            2,
        )
    )
    if n_arms == 4:
        four = rod(4)
        double = four.fitted([2], 2 * four.lattice)
        blocks = {0: double, 1: star(2), 2: star(2)}
    else:
        blocks = {0: double, 1: star(3)}
    built = builder.build_by_type(topology, blocks)

    assert built.info["max_gap"] < 1e-3
    assert built.atoms.cell.lengths()[2] == pytest.approx(2 * PERIOD)
    assert len(built.info["located_bbs"][1]) == 2


def test_a_finite_node_with_two_ends_is_a_linker(builder, database):
    """The same crystal comes out if linkers are called nodes."""
    al = database.get_bb("Al-MIL-53")
    linker = database.get_bb("E1")
    sql = layer("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0))
    known = builder.build_by_type(sql, {0: al}, {(0, 0): linker})
    dense = net(
        "sql-e",
        (1.0, 1.0, 1.0, 90.0, 90.0, 90.0),
        [("A", (0, 0, 0)), ("B", (0.5, 0, 0)), ("C", (0, 0.5, 0))],
        [
            (0, 1, (0, 0, 0)),
            (1, 0, (1, 0, 0)),
            (0, 2, (0, 0, 0)),
            (2, 0, (0, 1, 0)),
        ],
        2,
    )
    found = builder.build_by_type(dense, {0: al, 1: linker, 2: linker})

    assert n_partners(found) == n_partners(known)
    assert found.atoms.cell.volume == pytest.approx(
        known.atoms.cell.volume, rel=0.02
    )


def test_a_repeated_net_has_the_same_crystal_and_can_have_defects(
    builder, database
):
    linker, small = database.get_bb("E1"), honeycomb()
    blocks = {0: rod(3), 1: star(3)}
    one = builder.build_by_type(small, blocks, {(0, 1): linker})
    topology = small * (2, 1, 3)
    bbs = blocks_on(topology, blocks, {(0, 1): linker})
    whole = builder.build(topology, bbs)

    assert len(whole.atoms) == 6 * len(one.atoms)
    assert len(whole.bonds) == 6 * len(one.bonds)
    assert whole.atoms.cell.volume == pytest.approx(6 * one.atoms.cell.volume)
    assert whole.info["min_contact"] == pytest.approx(
        one.info["min_contact"], abs=1e-6
    )

    linker_atoms = linker.n_atoms - 2
    edge = int(topology.edge_indices[0])
    capped = builder.build(topology, remove_linkers(topology, bbs, [edge]))
    assert len(capped.atoms) == len(whole.atoms) - linker_atoms + 2
    assert capped.atoms.cell.array == pytest.approx(whole.atoms.cell.array)

    types = topology.node_types
    node = next(i for i in topology.node_indices if types[i] == 1)
    without = builder.build(topology, remove_nodes(topology, bbs, [int(node)]))
    # The node has four atoms, and each of its linkers leaves a cap on a rod.
    assert len(without.atoms) == len(whole.atoms) - 4 - 3 * linker_atoms + 3

    axis = next(i for i in topology.node_indices if types[i] == 0)
    hollow = builder.build(topology, remove_nodes(topology, bbs, [int(axis)]))
    # A rod goes through all three layers.
    assert len(hollow.atoms) == len(whole.atoms) - 3 * (
        6 + 3 * linker_atoms - 3
    )
    for framework in (capped, without, hollow):
        assert lengths(framework).max() < 2.7


@pytest.mark.parametrize("linker", ["E201", "E1"])
def test_a_missing_rod_that_the_builder_has_repeated(builder, database, linker):
    """Its slot holds one period of it, but its neighbors are bonded to two."""
    topology = honeycomb() * (2, 1, 1)
    low, high = star(3).atoms, star(3).atoms
    low.positions[:, 2] -= PERIOD / 2
    high.positions[:, 2] += PERIOD / 2
    n, bonds = len(low), star(3).bonds
    ladder = pm.BuildingBlock.from_atoms(
        low + high, "ladder", [*bonds.tolist(), *(bonds + n).tolist(), (0, n)]
    )
    bbs = blocks_on(
        topology, {0: ladder, 1: rod(3)}, {(0, 1): database.get_bb(linker)}
    )
    whole = builder.build(topology, bbs)
    axis = int(np.flatnonzero(topology.node_types == 1)[0])
    changed = remove_nodes(topology, bbs, [axis])
    hollow = builder.build(topology, changed)

    # Every atom that is left has as many bonds as before.
    out = [i for i, bb in enumerate(changed) if bb is not bbs[i]]
    degrees = [
        np.bincount(each.bonds.ravel(), minlength=len(each.atoms))[
            ~np.isin(each.atom_slots, out)
        ]
        for each in (whole, hollow)
    ]
    np.testing.assert_array_equal(*degrees)
    # Three neighbors have two caps each.
    assert np.isin(hollow.atom_slots, out).sum() == 6


def test_the_same_twice(builder, database):
    """Nothing in the search depends on chance."""
    results = [
        builder.build_by_type(
            honeycomb(),
            {0: rod(3), 1: star(3)},
            {(0, 1): database.get_bb("E1")},
        )
        for _ in range(2)
    ]
    assert np.array_equal(
        results[0].atoms.positions, results[1].atoms.positions
    )


# --- Sheets with finite nodes ------------------------------------------------


def test_pillars_may_be_nodes(builder, database):
    """A stack with pillars on nodes is that with pillars on edges."""
    sheet, pillar = database.get_bb("Zn2-bdc2"), database.get_bb("dabco")
    known = builder.build_by_type(pm.stack(), {0: sheet}, {(0, 0): pillar})
    topology = net(
        "stack-e",
        (10.0, 10.0, 2.0, 90.0, 90.0, 90.0),
        [("A", (0, 0, 0)), ("B", (0, 0, 0.5))],
        [(0, 1, (0, 0, 0)), (1, 0, (0, 0, 1))],
        1,
    )
    found = builder.build_by_type(topology, {0: sheet, 1: pillar})

    assert n_partners(found) == n_partners(known)
    assert found.atoms.cell.cellpar() == pytest.approx(
        known.atoms.cell.cellpar(), abs=0.05
    )


# --- Rods on strands ---------------------------------------------------------


def test_rods_that_cross(builder):
    """The arms span the gap and carry the two perpendicular rod planes."""
    topology = crossing()
    blocks = {0: rod(2), 1: rod(2)}
    edges = {(0, 0): rod(2), (1, 1): rod(2)}
    built = builder.build_by_type(topology, blocks, edges)
    assert built.atoms.cell.cellpar() == pytest.approx(
        [PERIOD, PERIOD, 2 * SPAN, 90, 90, 90], abs=1e-3
    )
    assert built.info["max_bend"] < 0.1
    # Each straight arm leads back to a plane through the rod and the bond.
    twists = [joint.twist for joint in built.info["junctions"]]
    assert twists == pytest.approx([90] * 4, abs=0.1)

    big = builder.build_by_type(topology * (2, 2, 1), blocks, edges)
    assert len(big.atoms) == 4 * len(built.atoms)
    assert big.atoms.cell.volume == pytest.approx(4 * built.atoms.cell.volume)


def test_crossing_rods_have_periods_of_their_own(builder):
    """Two different rods cannot lie on one strand, so the edges are clear."""
    built = builder.build_by_type(crossing(), {0: rod(2), 1: rod(2, 5.0)})
    assert sorted(built.atoms.cell.lengths()) == pytest.approx(
        [PERIOD, 5.0, 2 * SPAN], abs=1e-3
    )


def test_al_mil_53_on_sra(builder, database):
    """The net of the literature gives the crystal that sql gives."""
    al, linker = database.get_bb("Al-MIL-53"), database.get_bb("E1")
    sra = database.get_topo("sra")
    known = builder.build_by_type(
        layer("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0)),
        {0: al},
        {(0, 0): linker},
    )
    found = builder.build_by_type(sra, {0: al}, {-3: linker, -1: al, -2: al})

    assert find_strands(sra)[-1, -2] == (4,)
    for periodicity in (0, 3, "rod"):
        with pytest.raises(ValueError, match="1 for rods or 2 for sheets"):
            find_strands(sra, periodicity=periodicity)
    ratio = len(found.atoms) / len(known.atoms)
    assert found.atoms.cell.volume == pytest.approx(
        ratio * known.atoms.cell.volume, rel=0.02
    )


def test_places_for_rods_are_listed_with_their_nodes(database):
    """Choices are found for any nodes, without unions and loose ends."""
    [choice] = list_strands(database.get_topo("etb"))
    assert (choice.classes, choice.node_types) == ((-2,), (0,))
    assert sorted(map(len, choice.strands)) == [3] * 6

    found = {c.classes: c.node_types for c in list_strands(crossing())}
    assert found == {(-1,): (0,), (-2,): (1,), (-3, -4): (0, 1)}
    assert (-1, -2) in find_strands(crossing())

    # In rad, some nodes are on no strand of a choice.
    rad = database.get_topo("rad")
    choices = list_strands(rad)
    assert {len(choice.node_types) for choice in choices} == {1, 2, 3}
    for choice in choices:
        known = find_strands(rad, choice.node_types)
        assert choice.classes in known
    assert list_strands(database.get_topo("pcu"), 2) == []


def test_mof_74_on_etb(builder, database):
    """Each linker holds on to a rod with two connection points."""
    etb, zn = database.get_topo("etb"), database.get_bb("Zn-MOF-74")
    built = builder.build_by_type(
        etb, {0: zn}, {-2: zn, -1: database.get_bb("dobdc-ring")}
    )
    # The crystal of test_mof_74_equals_the_experiment.
    assert built.atoms.cell.cellpar() == pytest.approx(
        [25.929, 25.929, 6.796, 90, 90, 120], rel=0.01
    )
    assert same_bonds(built.atoms, MOF_74)
    assert built.info["min_contact"] > 0.75
    # It is not turned against the net.
    turned = (
        etb.atoms.cell.array[[0, 2]] / etb.atoms.cell.lengths()[[0, 2], None]
    )
    found = built.atoms.cell.array[[0, 2]] / [[25.929], [6.796]]
    assert found == pytest.approx(turned, abs=0.01)


def test_a_rod_can_be_taken_from_its_strand(builder, database):
    al, linker = database.get_bb("Al-MIL-53"), database.get_bb("phenylene")
    topology = database.get_topo("sra")
    bbs = blocks_on(topology, {0: al}, {-3: linker, -1: al, -2: al})
    whole = builder.build(topology, bbs)
    hollow = builder.build(topology, remove_nodes(topology, bbs, [0]))

    # One of two rods is missing, and with it all linkers but their caps.
    n_rod = al.n_atoms - al.n_connection_points
    n_linker = linker.n_atoms - linker.n_connection_points
    n_linkers = (len(whole.atoms) - 2 * n_rod) // n_linker
    gone = len(whole.atoms) - len(hollow.atoms)
    assert gone == n_rod + n_linkers * (n_linker - 1)
    assert hollow.atoms.cell.array == pytest.approx(whole.atoms.cell.array)


def test_strands_that_are_not_clear_are_named(builder, database):
    al = database.get_bb("Al-MIL-53")
    with pytest.raises(PeriodicBuildError, match=r"\[-1, -2\] for 4"):
        builder.build_by_type(database.get_topo("sra"), {0: al}, {-3: None})
    with pytest.raises(PeriodicBuildError, match="no edges of this net"):
        builder.build_by_type(database.get_topo("pcu"), {0: al})


# --- What cannot be built ------------------------------------------------------


@pytest.mark.parametrize(
    ("blocks", "reason"),
    [
        ({0: rod(3), 1: star(5)}, "neighbors offer 3 per period"),
        ({0: rod(2), 1: star(3)}, "cannot point its 2 connection points"),
    ],
)
def test_numbers_that_do_not_agree(builder, blocks, reason):
    with pytest.raises(PeriodicBuildError, match=reason):
        builder.build_by_type(honeycomb(), blocks)


def test_the_worst_joint_is_named(builder):
    """Square nodes do not fit the angles of rods with three arms."""
    bent = star(3).copy()
    positions = bent.atoms.positions.copy()
    turn = np.radians(80)
    matrix = np.array(
        [
            [np.cos(turn), np.sin(turn), 0],
            [-np.sin(turn), np.cos(turn), 0],
            [0, 0, 1],
        ]
    )
    positions[[2, 5]] = positions[[1, 4]] @ matrix
    positions[[3, 6]] = positions[[1, 4]] @ matrix.T
    bent.atoms.set_positions(positions)
    with pytest.raises(PeriodicBuildError, match="away from its partner"):
        builder.build_by_type(honeycomb(), {0: rod(3), 1: bent})


def test_the_time_can_be_limited(builder):
    with pytest.raises(PeriodicBuildError, match="did not finish within"):
        builder.build_all(
            honeycomb(),
            blocks_on(honeycomb(), {0: rod(3), 1: star(3)}),
            seconds=0.0,
        )


def test_a_larger_cell_that_fails_does_not_undo_the_smaller_one(
    builder, monkeypatch
):
    """A repeated net is built in its smallest cell first, and where atoms overlap there
    also as it was given."""
    net = honeycomb() * (2, 1, 1)
    bbs = blocks_on(net, {0: rod(3), 1: star(3)})
    expected = builder.build(net, bbs)
    arrange, tried = AlongBlocks.arrangements, []

    def fail_in_larger_cells(self):
        tried.append(self)
        if len(tried) > 1:
            raise PeriodicBuildError("the blocks do not fit")
        return arrange(self)

    monkeypatch.setattr(AlongBlocks, "arrangements", fail_in_larger_cells)
    # Now all atoms overlap.
    monkeypatch.setattr(mixed_nets, "CLASH_FRACTION", np.inf)
    found = builder.build(net, bbs)
    assert len(tried) == 2
    np.testing.assert_allclose(found.atoms.positions, expected.atoms.positions)


def test_strand_error_describes_the_given_cell(builder, database):
    """A rod fits the count in rob, even if the smaller cell takes only four arms."""
    net = database.get_topo("rob")
    block = database.get_bb("R5")
    assert find_strands(net)[-1,] == (block.n_connection_points,) == (8,)
    with pytest.raises(PeriodicBuildError) as failure:
        builder.build_by_type(
            net, {0: block}, {-1: block, -2: database.get_bb("E14")}
        )
    assert "4 bonds per period" not in str(failure.value)


def test_sheet_needs_exactly_as_many_points_as_the_layer(builder, database):
    """A rod can repeat along a strand, but a sheet must fill its layer once."""
    net = database.get_topo("rob")
    block = database.get_bb("Zn2-bdc2")
    assert find_strands(net, periodicity=2)[-2,] == (4,)
    with pytest.raises(PeriodicBuildError, match=r"sheet.*exactly 4"):
        builder.build_by_type(
            net, {0: block}, {-2: block, -1: database.get_bb("dabco")}
        )


def test_text_cannot_allow_mirror_images(builder, database):
    """A nonempty string such as 'false' would allow a change of handedness."""
    with pytest.raises(TypeError, match="mirror=True or mirror=False"):
        builder.build_by_type(
            layer("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0)),
            {0: database.get_bb("Al-MIL-53")},
            {(0, 0): database.get_bb("E1")},
            mirror="false",
        )
