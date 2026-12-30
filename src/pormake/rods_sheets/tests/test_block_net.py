"""Nets of blocks made by hand, whose cells can be written down."""

import ase
import numpy as np
import pytest
from net_tools import TETRAGONAL, layer_net

import pormake as pm
from pormake.rods_sheets import block_net
from pormake.rods_sheets.along_rods import AlongBlocks
from pormake.rods_sheets.block_framework import (
    framework_of,
    net_of_slots,
    slots_of,
)
from pormake.rods_sheets.block_net import (
    BlockNet,
    PeriodicBuildError,
    Start,
    outward,
    regular_start,
    solve,
)
from pormake.rods_sheets.poses import find_poses
from pormake.rods_sheets.rod_patterns import _turns
from pormake.rods_sheets.small_net import SmallNet
from pormake.rods_sheets.wiring import Body, Puzzle, _State, divide

# Half a bond between two blocks, and the period of the rods (angstrom).
HALF, PERIOD = 0.75, 4.0


def rod(n_arms, period=PERIOD, height=0.0):
    """Return zinc atoms in a line with arms around one atom per period."""
    angles = 2 * np.pi * np.arange(n_arms) / n_arms
    out = np.column_stack([np.cos(angles), np.sin(angles), 0 * angles])
    carbon, ends = 2.0 * out, (2.0 + HALF) * out
    positions = np.vstack(
        [[0, 0, 0], [0, 0, period / 3], [0, 0, -period / 3], carbon, ends]
    )
    positions[3:, 2] += height
    atoms = ase.Atoms(
        ["Zn", "O", "O"] + ["C"] * n_arms + ["X"] * n_arms,
        positions,
        cell=[0, 0, period],
        pbc=[False, False, True],
    )
    bonds = [(0, 1), (0, 2), (1, 2)]
    bonds += [(0, 3 + k) for k in range(n_arms)]
    bonds += [(3 + k, 3 + n_arms + k) for k in range(n_arms)]
    return pm.PeriodicBlock.from_atoms(atoms, f"rod{n_arms}", bonds)


def star(n_arms, radius=1.5):
    """Return a flat finite block with arms like the spokes of a wheel."""
    angles = 2 * np.pi * np.arange(n_arms) / n_arms
    out = np.column_stack([np.cos(angles), np.sin(angles), 0 * angles])
    positions = np.vstack([[0, 0, 0], radius * out, (radius + HALF) * out])
    atoms = ase.Atoms(["B"] + ["C"] * n_arms + ["X"] * n_arms, positions)
    bonds = [(0, 1 + k) for k in range(n_arms)]
    bonds += [(1 + k, 1 + n_arms + k) for k in range(n_arms)]
    return pm.BuildingBlock.from_atoms(atoms, f"star{n_arms}", bonds)


def crossed(period=PERIOD):
    """Return rods along a and along b, one on top of the other.

    Each has an arm up and an arm down per period. A rod of one direction meets one
    of the other at every crossing.
    """
    return BlockNet(
        [rod(2, period), rod(2, PERIOD)],
        [np.array([[1, 0, 0]]), np.array([[0, 1, 0]])],
        np.array([[0, 0, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0, 1]]),
    )


# The distance between the axes of two rods that are bonded to each other.
SPAN = 2 * (2.0 + HALF)


def test_a_rod_and_a_linker_keep_their_reach_when_translated():
    """For a rod, height along the axis does not add to its radius."""
    net = layer_net("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0))
    node, linker = rod(4, height=0.75), star(2)
    blocks = [
        node if i in net.node_indices else linker for i in range(net.n_slots)
    ]
    small = SmallNet.of(net, blocks, False)
    arrangement = AlongBlocks(small, blocks, None, lambda: None)
    for shift in ([0, 0, 0], [3, 4, 5], [-2, 1, 0]):
        for block, radius in ((node, 2), (linker, 1.5)):
            block.atoms.translate(shift)
            assert arrangement.reach(block) == pytest.approx(radius + HALF)


def test_nearly_parallel_arms_follow_their_neighbors_in_any_order():
    """Two crosses 3 degrees apart can point all eight arms exactly."""
    cross = star(4)
    other = cross.atoms.copy()
    other.rotate(3, "z")
    other.translate([0, 0, 1.75])
    n = cross.n_atoms
    bonds = [*cross.bonds.tolist(), *(cross.bonds + n).tolist(), (0, n)]
    block = pm.BuildingBlock.from_atoms(cross.atoms + other, "pair", bonds)
    arms = (
        block.connection_points - block.atoms.positions[block.anchors]
    ) / HALF

    rng = np.random.default_rng(0)
    for _ in range(4):
        wanted = rng.permutation(arms)
        best = divide(block, [1] * 8, wanted)[0]
        order = np.ravel(best.parts)
        assert sorted(order) == list(range(8))
        np.testing.assert_allclose(arms[order] @ best.matrix, wanted, atol=1e-3)


def test_all_trial_cells_close_the_joints_of_a_straight_chain():
    """One collinear two-arm block per period spans its full diameter."""
    block = star(2)
    body = Body([block], np.empty((0, 3), int), np.zeros(3))
    cell = np.diag([5.0, 10, 10])
    puzzle = Puzzle([body], [], {}, cell, [np.empty((0, 3), int)])
    states = [
        _State(
            [0],
            np.eye(3)[None],
            np.zeros((1, 3)),
            np.diag([a, 10, 10]),
            [[0, 0, 0, 1, 1, 0, 0]],
            [],
            {},
        )
        for a in (6.0, 5.0, 4.0)
    ]
    for state in puzzle._relaxed(states, 1):
        assert np.linalg.norm(state.cell[0]) == pytest.approx(
            2 * (1.5 + HALF), abs=0.01
        )


@pytest.mark.parametrize("length", [0.25, 1.0, 4.0])
def test_turn_of_a_rod_depends_on_direction_alone(length):
    """The rod runs along a. Its arm can point to either side along c."""
    net = crossed()
    cell, centers = regular_start(net)
    start = Start(net, cell, centers, [None, None])
    for sign in (-1, 1):
        arm = np.array([[0.0, 1.0, 0.0]])
        target = np.array([[0.0, 0.0, sign]])
        rotation = start._best_turn(0, arm, length * target)
        np.testing.assert_allclose(arm @ rotation, target, atol=1e-12)
        np.testing.assert_allclose([0, 0, 1] @ rotation, [1, 0, 0], atol=1e-12)
        assert np.linalg.det(rotation) == pytest.approx(1)


@pytest.mark.parametrize("mirror", [False, True])
def test_nearly_parallel_arms_still_define_a_plane(mirror):
    """Two directions 10 degrees apart can be exchanged or kept."""
    angle = np.deg2rad(10)
    arms = np.array([[1, 0, 0], [np.cos(angle), np.sin(angle), 0]])
    turns = list(_turns(arms, arms, mirror, 0.08))
    assert len(turns) == (4 if mirror else 2)
    for turn in turns:
        np.testing.assert_allclose(turn.T @ turn, np.eye(3), atol=1e-12)
        places = arms @ turn
        assert np.allclose(places, arms) or np.allclose(places, arms[::-1])


@pytest.mark.parametrize("given", [(), (0,), (1,), (0, 1)])
def test_only_unspecified_turns_are_searched_again(given, monkeypatch):
    """An explicit starting orientation leaves the search of turns."""
    net = crossed()
    cell, centers = regular_start(net)
    turns = [np.eye(3) if k in given else None for k in range(2)]
    relax = block_net.relax

    def inspect(model, start, loose):
        """Record which blocks are free at the start of relaxation."""
        assert loose == [k for k in range(2) if k not in given]
        return relax(model, start, loose)

    monkeypatch.setattr(block_net, "relax", inspect)
    solve(net, cell, centers, turns)


def test_rods_across_each_other():
    wrong = [[4.6, 0.3, 0.0], [0.2, 3.5, 0.1], [0.3, 0.0, 9.5]]
    solution = solve(crossed(), wrong, [[0.0, 0.2, 0.0], [0.3, 0.0, 5.2]])
    assert solution.is_joined
    lengths = np.linalg.norm(solution.cell, axis=1)
    np.testing.assert_allclose(lengths, [PERIOD, PERIOD, 2 * SPAN], atol=0.01)
    # Rods run exactly along the lattice, along which they repeat.
    for block, axis in zip(solution.blocks, solution.cell[:2], strict=True):
        np.testing.assert_allclose(block.lattice, [axis], atol=1e-9)
    assert solution.gaps.max() < 1e-3
    assert solution.bends.max() < 0.1


def test_a_start_follows_from_the_bonds():
    """The cell is far off, but its axes are right and lead to the answer."""
    cell, centers = regular_start(crossed())
    lengths = np.linalg.norm(cell, axis=1)
    np.testing.assert_allclose(cell, np.diag(lengths), atol=1e-9)
    # The squares of all edges, and in each direction a third of them.
    size = (2 * PERIOD**2 + 2 * SPAN**2) / 3
    np.testing.assert_allclose(lengths**2, [size, size, 2 * size])
    np.testing.assert_allclose(centers[1] - centers[0], [0, 0, lengths[2] / 2])

    solution = solve(crossed(), cell, centers)
    assert solution.is_joined
    lengths = np.linalg.norm(solution.cell, axis=1)
    np.testing.assert_allclose(lengths, [PERIOD, PERIOD, 2 * SPAN], atol=0.01)


def test_blocks_in_a_layer_have_no_start():
    net = BlockNet(
        [star(4)],
        [np.zeros((0, 3), int)],
        np.array([[0, 0, 0, 2, 1, 0, 0], [0, 1, 0, 3, 0, 1, 0]]),
    )
    with pytest.raises(PeriodicBuildError, match="in three directions"):
        regular_start(net)


def test_rods_and_flat_nodes():
    """Three arms of a rod meet three arms of a flat node, as in hcb."""
    net = BlockNet(
        [rod(3), star(3)],
        [np.array([[0, 0, 1]]), np.zeros((0, 3), int)],
        np.array(
            [
                [0, 0, 1, 0, 0, 0, 0],
                [0, 1, 1, 1, -1, 0, 0],
                [0, 2, 1, 2, -1, -1, 0],
            ]
        ),
    )
    edge = 2.0 + 1.5 + 2 * HALF
    a = 3**0.5 * edge
    rough = np.array([[9.0, 0.5, 0.2], [-4.0, 8.0, 0.0], [0.0, 0.3, 4.3]])
    solution = solve(net, rough, [[0, 0, 0], [4.5, 2.5, 0.3]])
    assert solution.is_joined
    volume = abs(np.linalg.det(solution.cell))
    np.testing.assert_allclose(volume, a * a * 3**0.5 / 2 * PERIOD, rtol=1e-3)


def test_periods_that_do_not_agree_are_refused():
    """Both rods along one vector, but one has a period 5 % longer."""
    net = BlockNet(
        [rod(4), rod(4, 1.05 * PERIOD)],
        [np.array([[0, 0, 1]])] * 2,
        np.array(
            [
                [0, 0, 1, 2, 0, 0, 0],
                [1, 0, 0, 2, 1, 0, 0],
                [0, 1, 0, 3, 0, 1, 0],
                [1, 1, 1, 3, 0, 1, 0],
            ]
        ),
    )
    solution = solve(net, [[11, 0, 0], [0, 5.5, 0], [0, 0, 4]], np.eye(3)[:2])
    assert not solution.is_joined
    with pytest.raises(
        PeriodicBuildError, match=r"stretched by 2.*limit is 2%"
    ):
        solution.check("a square net")


def test_joints_that_do_not_close_are_refused():
    """The message says where the largest gap is, and how large."""
    # A chain of nodes of 7.5 angstrom next to a rod with a period of 4.
    net = BlockNet(
        [rod(4), star(4)],
        [np.array([[0, 0, 1]]), np.zeros((0, 3), int)],
        np.array(
            [
                [0, 0, 1, 0, 0, 0, 0],
                [0, 2, 1, 2, -1, 0, 1],
                [0, 1, 1, 1, 0, 1, 0],
                [0, 3, 1, 3, 0, -1, 1],
            ]
        ),
    )
    solution = solve(net, np.diag([9.0, 9.0, 4.0]), [[0, 0, 0], [4.5, 0, 0]])
    assert not solution.is_joined
    with pytest.raises(PeriodicBuildError, match=r"(is|be) .*angstrom away"):
        solution.check("this net")


def test_every_connection_point_needs_one_partner():
    blocks, periods = [star(2), star(2)], [np.zeros((0, 3), int)] * 2
    with pytest.raises(PeriodicBuildError, match="point 1 of star2 has 0"):
        BlockNet(blocks, periods, np.array([[0, 0, 1, 0, 0, 0, 0]]))
    joints = [[0, 0, 1, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0, 0]]
    joints += [[0, 1, 1, 1, 1, 0, 0]]
    with pytest.raises(PeriodicBuildError, match="has 2 partners, not 1"):
        BlockNet(blocks, periods, np.array(joints))


def test_a_rod_needs_a_lattice_vector():
    joints = np.array([[0, 0, 0, 1, 1, 0, 0]])
    with pytest.raises(PeriodicBuildError, match="repeats in 1 directions"):
        BlockNet([rod(2)], [np.zeros((0, 3), int)], joints)


def test_the_framework_has_all_atoms_and_bonds():
    net = crossed()
    solution = solve(net, np.diag([4.0, 4.0, 11.0]), [[0, 0, 0], [0, 0, 5.5]])
    slots = slots_of(net)
    # Two vertices, two joints and the two directions of the rods.
    assert len(slots.vertices) == 2
    assert len(slots.edges) == 4
    centers = np.array([b.connection_points.mean(0) for b in solution.blocks])
    topology = net_of_slots(slots, solution.cell, centers, "crossed")
    built = framework_of(solution, slots, topology)
    assert built.atoms.get_chemical_formula() == "C4O4Zn2"
    # Three along each rod, two to its arms, and the two new ones.
    assert len(built.bonds) == 2 * 5 + 2
    assert built.atom_slots.tolist() == [0] * 5 + [1] * 5
    assert built.info["min_contact"] <= 1.0
    assert len(built.info["junctions"]) == 4


def test_blocks_with_the_same_middle_have_nodes_of_their_own():
    """Two rods can wind around each other. Their nodes are moved, not they."""
    slots, cell = slots_of(crossed()), np.diag([4.0, 4.0, 11.0])
    centers = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 11.0]])
    topology = net_of_slots(slots, cell, centers, "crossed")
    nodes = topology.atoms.positions[topology.node_indices]
    np.testing.assert_allclose(nodes[0], centers[0], atol=1e-9)
    np.testing.assert_allclose(nodes[1] - centers[1], cell.sum(axis=0) / 100)
    assert topology.n_slots == 6


@pytest.mark.parametrize("angle", [0.0, 40.0, 130.0])
@pytest.mark.parametrize("is_turned_over", [False, True])
def test_a_rod_finds_its_place(angle, is_turned_over):
    """Its connection points are found again wherever and however it lies."""
    block = rod(3, height=1.0)
    turn = np.radians(angle)
    matrix = np.array(
        [
            [np.cos(turn), np.sin(turn), 0.0],
            [-np.sin(turn), np.cos(turn), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    if is_turned_over:
        matrix = np.diag([1.0, -1.0, -1.0]) @ matrix
    placed = block.transformed(matrix, np.array([3.0, -2.0, 1.7]))
    order = [2, 0, 1]
    pose = find_poses(
        block,
        placed.connection_points[order],
        outward(placed)[order],
        placed.lattice,
    )[0]
    assert pose.misfit < 0.02
    points = pose.block.connection_points
    laid = (points - points.mean(axis=0)) @ pose.turn + pose.center
    laid = laid[pose.points] - pose.steps @ placed.lattice
    gaps = laid - placed.connection_points[order]
    assert np.linalg.norm(gaps, axis=1).max() < 0.2
    assert len(set(pose.points)) == 3


def test_a_rod_with_other_connections_is_refused():
    block = rod(3)
    with pytest.raises(PeriodicBuildError, match="has 3 connection points"):
        find_poses(block, np.eye(3)[:2], np.eye(3)[:2], block.lattice)
