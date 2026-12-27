"""Neighboring rods that are turned in different ways need more than one cell."""

import itertools
import logging
import math

import numpy as np
import pytest
from net_tools import HEXAGONAL, TETRAGONAL, layer_net

from pormake.assembly.capping import cap_ends
from pormake.blocks.periodic_index import load_periodic_block
from pormake.rods_sheets import combining, larger_cells
from pormake.rods_sheets.block_net import PeriodicBuildError
from pormake.rods_sheets.pairings import Side, find_joints
from pormake.rods_sheets.parallel_task import make_task
from pormake.rods_sheets.periodic_builder import PeriodicBuilder, stack
from pormake.rods_sheets.shared import JointKey


@pytest.fixture(scope="module")
def sql():
    """Return the square net."""
    return layer_net("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0))


@pytest.fixture(scope="module")
def phenylene(database):
    """Return the linker of terephthalate without its carboxylates."""
    return database.get_bb("E14")


def fill(net, rod, linker):
    """Return the same rod for every node, and the same linker for every edge."""
    return [
        rod if i in net.node_indices else linker for i in range(net.n_slots)
    ]


# Cells of the crystals from which the rods were cut, a, b, c in angstrom and the angles in
# degrees (CSD). Each has two rods.
CRYSTALS = {
    "FIPJAR": ("R101", (7.0688, 11.4644, 16.4210, 82.92, 77.5706, 72.0436)),
    "ZUXPOZ": ("R344", (9.048, 9.465, 15.584, 90.0, 90.79, 90.0)),
}


def volume(cell):
    """Return the volume of a unit cell from its lengths and angles."""
    a, b, c, *angles = cell
    x, y, z = np.cos(np.radians(angles))
    return a * b * c * math.sqrt(1 - x * x - y * y - z * z + 2 * x * y * z)


@pytest.mark.parametrize(
    ("crystal", "cells"),
    [("FIPJAR", {(1, 2, 1), (2, 1, 1)}), ("ZUXPOZ", {(2, 2, 1)})],
    ids=["every-other-row", "chessboard"],
)
def test_rods_of_a_crystal_with_two_kinds_of_places_fit(
    sql, phenylene, crystal, cells
):
    """One cell of sql has a single rod, and the crystals have two that differ."""
    name, cell = CRYSTALS[crystal]
    bbs = fill(sql, load_periodic_block(name), phenylene)
    with pytest.raises(PeriodicBuildError, match="do not fit together on sql"):
        PeriodicBuilder().build(sql, bbs, max_enlarged_atoms=0)

    framework = PeriodicBuilder().build(sql, bbs)

    assert framework.info["supercell"] in cells
    assert framework.info["max_bend"] < 1.0
    assert framework.info["doubts"] == []
    n_rods = math.prod(framework.info["supercell"])
    assert len(framework.info["located_bbs"]) == sql.n_slots * n_rods
    assert framework.info["topology"].n_slots == sql.n_slots * n_rods
    # The linker of the database is a little shorter or longer than that of the crystal.
    assert framework.atoms.get_volume() / n_rods == pytest.approx(
        volume(cell) / 2, rel=0.06
    )


def test_squares_of_a_chessboard_differ(sql, phenylene):
    """Rods along the diagonals are the same, and those beside them mirror images."""
    rod = load_periodic_block("R344")
    framework = PeriodicBuilder().build(sql, fill(sql, rod, phenylene))
    net = framework.info["topology"]
    places = net.atoms.get_scaled_positions()[framework.info["mirrored"], :2]
    [first, second] = np.rint(2 * places).astype(int) % 2
    np.testing.assert_array_equal((first - second) % 2, [1, 1])


def test_a_bent_linker_of_a_crystal_is_not_bent_in_a_larger_cell(
    sql, phenylene, caplog
):
    """The builder says that it took a larger cell, and how to avoid it."""
    bbs = fill(sql, load_periodic_block("R1272"), phenylene)
    small = PeriodicBuilder().build(sql, bbs, max_enlarged_atoms=0)
    assert small.info["supercell"] == (1, 1, 1)
    assert small.info["max_bend"] > 20
    with caplog.at_level(logging.INFO):
        large = PeriodicBuilder().build(sql, bbs)
    assert large.info["max_bend"] < 5
    assert "max_enlarged_atoms=0" in caplog.text


def test_all_arrangements_begin_with_those_that_fit(sql, phenylene):
    """The larger cell comes first, and what one cell has is still there."""
    bbs = fill(sql, load_periodic_block("R1272"), phenylene)
    [best, *others] = PeriodicBuilder().build_all(sql, bbs)
    alone = PeriodicBuilder().build(sql, bbs)
    assert best.info["supercell"] != (1, 1, 1)
    np.testing.assert_allclose(best.atoms.positions, alone.atoms.positions)
    assert (1, 1, 1) in [f.info["supercell"] for f in others]
    # Only what is clearly better is worth the atoms.
    bent = min(
        f.info["relax_obj"] for f in others if f.info["supercell"] == (1, 1, 1)
    )
    for each in (best, *others):
        n_cells = math.prod(each.info["supercell"])
        if n_cells > 1:
            assert each.info["relax_obj"] / n_cells <= 0.5 * bent


def test_what_fits_in_one_cell_stays_there(sql, phenylene, monkeypatch):
    """No time is spent on larger cells then."""
    monkeypatch.setattr(larger_cells, "_best_larger", None)
    rod = load_periodic_block("Al-MIL-53")
    framework = PeriodicBuilder().build(sql, fill(sql, rod, phenylene))
    assert framework.info["supercell"] == (1, 1, 1)


def test_the_number_of_atoms_limits_the_cell(sql, phenylene):
    """Two cells of FIPJAR have 68 atoms."""
    bbs = fill(sql, load_periodic_block("R101"), phenylene)
    assert (
        len(PeriodicBuilder().build(sql, bbs, max_enlarged_atoms=68).atoms)
        == 68
    )
    with pytest.raises(PeriodicBuildError, match="do not fit together"):
        PeriodicBuilder().build(sql, bbs, max_enlarged_atoms=67)


def test_what_is_missing_is_missing_in_every_cell(sql, phenylene):
    """Both cells lose the same linkers, C6H4, and get two caps for each."""
    bbs = fill(sql, load_periodic_block("R101"), phenylene)
    whole = PeriodicBuilder().build(sql, bbs)
    e = int(sql.edge_indices[0])
    bbs[e] = cap_ends(phenylene)
    framework = PeriodicBuilder().build(sql, bbs)
    assert framework.info["supercell"] == whole.info["supercell"]
    lost = whole.atoms.symbols.formula.count()["C"]
    lost -= framework.atoms.symbols.formula.count()["C"]
    # One linker of each cell.
    assert lost == 2 * 6


@pytest.mark.parametrize(
    ("lattice", "a", "n", "position", "expected"),
    [
        (TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0), [(1, 2, 1), (2, 2, 1)]),
        (HEXAGONAL, 1.0, 6, (0.0, 0.0, 0.0), [(1, 2, 1)]),
        (HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0), [(1, 2, 1)]),
        (HEXAGONAL, 2.0, 4, (0.5, 0.0, 0.0), [(1, 2, 1)]),
    ],
    ids=["sql", "hxl", "hcb", "kgm"],
)
def test_cells_that_are_images_of_each_other_are_tried_once(
    lattice, a, n, position, expected
):
    """Rows along x and along y are the same on the square net."""
    net = layer_net("net", lattice, a, n, position)
    found = larger_cells._twice_as_large(net, [None] * net.n_slots, [0, 1])
    assert [cells for cells, _ in found] == expected


def test_blocks_can_make_the_cells_differ(sql, phenylene, database):
    """With another linker along y than along x, both kinds of rows are tried."""
    bbs = fill(sql, load_periodic_block("R101"), phenylene)
    bbs[int(sql.edge_indices[1])] = database.get_bb("E9")
    found = [
        cells for cells, _ in larger_cells._twice_as_large(sql, bbs, [0, 1])
    ]
    assert found == [(1, 2, 1), (2, 1, 1), (2, 2, 1)]


def test_a_stack_of_sheets_is_doubled_along_the_stack():
    """Sheets leave only one direction in which neighbors can differ."""
    net = stack()
    found = list(larger_cells._twice_as_large(net, [None] * net.n_slots, [2]))
    assert found == [((1, 1, 2), None)]
    assert list(larger_cells._doubled_everywhere(net, [], [2])) == []


def test_the_best_until_then_counts_if_the_time_is_over(
    sql, phenylene, monkeypatch
):
    """A bent structure is better than none."""
    bbs = fill(sql, load_periodic_block("R1272"), phenylene)
    is_over = False

    def check():
        if is_over:
            raise PeriodicBuildError("the time is over")

    def stop(task):
        nonlocal is_over
        is_over = True
        task.check_time()

    def with_clock(*args):
        task = make_task(*args)
        object.__setattr__(task, "check_time", check)
        return task

    monkeypatch.setattr(larger_cells, "make_task", with_clock)
    monkeypatch.setattr(larger_cells, "arrange_in_cell", stop)
    framework = PeriodicBuilder().build(sql, bbs, seconds=60)
    assert framework.info["supercell"] == (1, 1, 1)

    is_over = False
    bbs = fill(sql, load_periodic_block("R101"), phenylene)
    with pytest.raises(PeriodicBuildError, match="time is over"):
        PeriodicBuilder().build(sql, bbs, seconds=60)


def test_equal_edges_are_joined_only_once(sql, phenylene, monkeypatch):
    """All rods of a larger cell are alike, and so are their joints."""
    n_calls = 0

    def count(firsts, seconds, pairs, *args):
        nonlocal n_calls
        n_calls += len(pairs)
        return find_joints(firsts, seconds, pairs, *args)

    monkeypatch.setattr(combining, "find_joints", count)
    rod = load_periodic_block("R101")
    small = make_task(sql, fill(sql, rod, phenylene), None)
    n_starts = len(combining.search(small))
    n_small, n_calls = n_calls, 0
    # One rod meets copies of itself, so it is turned like them.
    n_turns = len(small.poses[small.nodes[0]])
    assert n_small == len(sql.edge_indices) * n_turns

    net = sql * (1, 2)
    large = make_task(net, fill(net, rod, phenylene), None)
    assert len(combining.search(large)) >= n_starts
    assert n_calls <= len(sql.edge_indices) * n_turns**2


def test_joints_that_are_shared_are_those_of_the_edge(sql, phenylene):
    """Whatever the first node and edge of a kind were, the result is the same."""
    net = sql * (2, 1)
    rod = load_periodic_block("R101")
    task = make_task(net, fill(net, rod, phenylene), None)
    combining.search(task)
    n_compared = 0
    for edge in task.edges:
        i, j = edge.nodes
        start, end = edge.ends
        turns = task.turns
        for one, two in itertools.product(range(len(task.poses[i])), repeat=2):
            key = JointKey(
                kinds=(turns[i].kind, turns[j].kind),
                poses=(one, two),
                ends=(turns[i].order[start], turns[j].order[end]),
                linker=id(phenylene),
                crosswise=False,
            )
            first, second = task.poses[i][one], task.poses[j][two]
            [own] = find_joints(
                [Side(first.sites, first.ports[start])],
                [Side(second.sites, second.ports[end])],
                [(0, 0)],
                task.linkers[edge.slot],
                task.lattice,
            )
            own = own[: combining.MAX_JOINTS]
            [shared] = task.shared.joints(
                [key], lambda keys: [[] for _ in keys]
            )
            if not shared:
                continue
            n_compared += 1
            assert [joint.cost for joint in own] == pytest.approx(
                [joint.cost for joint in shared], abs=1e-9
            )
    # There are more edges than kinds of joints.
    assert n_compared > len(task.shared._joints) > 0
