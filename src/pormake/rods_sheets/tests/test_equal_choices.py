"""Ties in the orientation and fit of rods and sheets."""

from types import SimpleNamespace

import numpy as np
import pytest

from pormake import PeriodicBuilder, Topology
from pormake.nets.net import NetDescription, NetNode
from pormake.rods_sheets import (
    arranger,
    block_net,
    junctions,
    larger_cells,
    making_room,
    overlays,
    poses,
    rod_patterns,
    wiring,
)
from pormake.rods_sheets.joint_doubts import LARGE_BEND


@pytest.mark.parametrize(
    ("rod", "linker"), [("R1006", "E14"), ("R1086", "E118"), ("R1752", "E19")]
)
def test_equal_edges_keep_the_linkers_in_order(database, rod, linker):
    """The same six neighbors must lead to the same bonds, even on a bend."""

    def build(a):
        """Vary a cell length by the error of the lattice calculation."""
        net = NetDescription(
            name="hxl",
            space_group="P6/mmm",
            cell=(a, 1, 10, 90, 90, 120),
            nodes=(NetNode("V1", 6, (0, 0, 0)),),
            edges=(),
            periodicity=2,
        )
        return PeriodicBuilder().build_by_type(
            Topology.from_net(net),
            {0: database.get_bb(rod)},
            {(0, 0): database.get_bb(linker)},
        )

    left, right = build(1 - 1e-12), build(1 + 1e-12)
    for result in left, right:
        assert result.info["max_bend"] < LARGE_BEND
    np.testing.assert_array_equal(left.bonds, right.bonds)
    np.testing.assert_allclose(
        left.atoms.positions, right.atoms.positions, rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        left.atoms.cell.array, right.atoms.cell.array, rtol=0, atol=1e-6
    )


def test_equally_perpendicular_bonds_give_the_same_frame():
    """Three right angles should always give the first pair of bonds."""

    def first(error):
        """The third bond is a little closer to normal than the second."""
        own = np.eye(3)
        own[1, 0] += error
        return next(rod_patterns._turns(own, np.eye(3), False, 0.002))

    np.testing.assert_allclose(first(0.0), first(1e-12), atol=1e-10)


@pytest.mark.parametrize("step", [1e-3, 1e-6])
def test_a_half_step_cannot_exchange_two_reference_axes(step):
    """Equal components can fall on either side of a rounding boundary."""

    def frame(error):
        """Make a unit vector with two equal smallest components."""
        x, y = 0.1 + step / 2 + error, 0.1 + step / 2 - error
        axis = np.array([[x, y, np.sqrt(1 - x * x - y * y)]])
        if step == 1e-3:
            return overlays.axis_frames(axis)
        return block_net.onto_lattice(axis, -axis)

    np.testing.assert_allclose(frame(1e-12), frame(-1e-12), atol=1e-10)


def test_mixed_blocks_keep_the_first_of_two_equal_strains():
    """A decimal half step does not mark a change in quality."""

    def choice(error):
        """Use distinct cells so that both arrangements are retained."""
        solution = SimpleNamespace(
            strain=0.125 + error,
            strangeness=0,
            changes=(0, 0),
            min_contact=0.9,
            cell=np.diag([2.0, 2.0, 2.0 + np.sign(error) * 0.01]),
        )
        return SimpleNamespace(solution=solution)

    first, other = choice(1e-12), choice(-1e-12)
    assert arranger.best_first([first, other])[0] is first
    first.solution.changes = (1, 0)
    assert arranger.best_first([first, other])[0] is other


def test_equal_partial_wirings_keep_their_order():
    """The search can discard a good wiring at the end of a short list."""

    def state(error):
        """A fit on the boundary between two rounded costs."""
        return SimpleNamespace(
            cell=np.eye(3),
            misfit=0.0125 + error,
            strangeness=0,
            changes=(0, 0),
            prior=0,
        )

    first, other = state(1e-12), state(-1e-12)
    task = SimpleNamespace(cell=np.eye(3))
    assert wiring.Puzzle._best(task, [first, other])[0] is first
    first.changes = (1, 0)
    assert wiring.Puzzle._best(task, [first, other])[0] is other


@pytest.mark.parametrize("bend,strain", [(5 - 1e-12, 0.5), (4, 1 - 1e-12)])
def test_another_turn_must_improve_both_bend_and_strain(
    monkeypatch, bend, strain
):
    """A little more room cannot break a tie in either other measure."""
    first = SimpleNamespace(bend=5, strain=1, room=0.8)
    other = SimpleNamespace(bend=bend, strain=strain, room=0.9)
    monkeypatch.setattr(making_room, "largest_bend", lambda _, s: s.bend)
    monkeypatch.setattr(making_room, "find_contact", lambda _, s: s.room)
    monkeypatch.setattr(making_room, "_strain", lambda _, s: s.strain)
    monkeypatch.setattr(making_room, "without_overlap", lambda _, s: s)
    monkeypatch.setattr(making_room, "is_joined", lambda *_: True)
    assert making_room.better_turn(None, first, [other]) is None


def test_roundoff_alone_cannot_call_for_a_larger_cell():
    """Halving a negligible misfit saves no measurable strain."""
    one = SimpleNamespace(misfit=1e-14)
    twice = larger_cells.Arranged(None, [one], [], (2, 1, 1))
    assert not twice.only_better_than(2e-14).free


def _from_last(solve):
    """Give an assignment solver the same rows in reverse order."""

    def other(costs):
        """Choose the other optimum when two rows are identical."""
        rows, columns = solve(costs[::-1])
        return rows, columns[::-1]

    return other


def test_two_bonds_to_one_strand_keep_their_partners(database, monkeypatch):
    """Each linker of MOF-74 has two bonds at each end on the strand."""

    def build():
        """Build the crystal using the edges of etb as its strands."""
        rod = database.get_bb("Zn-MOF-74")
        return PeriodicBuilder().build_by_type(
            database.get_topo("etb"),
            {0: rod},
            {-2: rod, -1: database.get_bb("dobdc-ring")},
        )

    first = build()
    monkeypatch.setattr(
        poses, "linear_sum_assignment", _from_last(poses.linear_sum_assignment)
    )
    second = build()
    np.testing.assert_array_equal(first.bonds, second.bonds)
    np.testing.assert_allclose(
        first.atoms.positions, second.atoms.positions, rtol=0, atol=1e-6
    )


def test_equal_directions_keep_the_order_of_the_bonds(monkeypatch):
    """A finite block can have several bonds to the same neighbor."""
    out = np.repeat(np.eye(3), 3, axis=0)
    block = SimpleNamespace(connection_points=out)
    first = wiring._orders(block, out, out, None)
    monkeypatch.setattr(
        wiring,
        "linear_sum_assignment",
        _from_last(wiring.linear_sum_assignment),
    )
    assert wiring._orders(block, out, out, None) == first


@pytest.mark.parametrize("on_strand", [True, False])
def test_nearly_equal_bonds_across_a_half_step(on_strand):
    """Two bond costs can differ only in which side of a half step they lie."""
    out = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    places = np.zeros((2, 3))

    def partners(error):
        """Move the two cosines either side of the same value."""
        # The cost is a squared distance (2 - 2 cos) on a strand and
        # minus the cosine for a finite block.
        middle = 0.1 + (1e-9 / 4 if on_strand else 1e-6 / 2)
        x = middle + np.array([error, -error])
        y = np.sqrt(1 - x**2) * [1, -1]
        wanted = np.column_stack([x, y, np.zeros(2)])
        if on_strand:
            pairs = poses._pair(
                places,
                wanted,
                np.array([[0.0, 0, 1]]),
                places[None],
                out[None],
                1.0,
                lambda: None,
            )
            return next(pairs)[1].points
        return wiring._nearest_order(out, wanted, np.eye(3)).tolist()

    assert partners(1e-12) == partners(-1e-12) == [0, 1]
    assert partners(-0.01) == [1, 0]


@pytest.mark.parametrize("scale", [0.5, 2.0, 10.0])
def test_equivalent_wirings_need_both_volume_and_misfit(scale):
    """Volume differences are relative, misfit differences absolute."""

    def state(relative, misfit):
        """Stretch the third direction only."""
        return SimpleNamespace(
            cell=scale * np.diag([1, 1, relative]), misfit=misfit, strangeness=0
        )

    first = state(1, 0.0009)
    for relative in (0.991, 1.009):
        assert len(wiring._distinct([first, state(relative, 0.0018)])) == 1
    for relative in (0.989, 1.011):
        assert len(wiring._distinct([first, state(relative, 0.0018)])) == 2
    assert len(wiring._distinct([first, state(1, 0.002)])) == 2


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_squashed_cell_loses_to_a_similar_one(axis):
    """An isotropic scaling is preferable at equal volume and energy."""
    task = SimpleNamespace(cell=np.diag([2.0, 3.0, 4.0]))

    def state(stretch):
        """Give both cells the same joints and the same strain."""
        return SimpleNamespace(
            cell=task.cell * stretch,
            misfit=0,
            strangeness=0,
            changes=(0, 0),
            prior=0,
        )

    squashed = state(np.roll([1, 2, 2], axis))
    similar = state(4 ** (1 / 3))
    assert wiring.Puzzle._best(task, [squashed, similar])[0] is similar


@pytest.mark.parametrize(("excess", "worst"), [(1.5, 2), (2.5, 1)])
def test_report_the_joint_farthest_beyond_its_own_limit(
    excess, worst, monkeypatch
):
    """Compare the gap and bend as fractions of the respective limits."""
    task = SimpleNamespace(
        blocks={0: SimpleNamespace(name="rod")},
        topology=SimpleNamespace(name="sql"),
        linker_bbs={1: None, 2: None},
    )
    ends = [
        SimpleNamespace(
            edge=1,
            node=0,
            connection_point=0,
            gap=excess * junctions.MAX_GAP,
            bend=0.0,
        ),
        SimpleNamespace(
            edge=2,
            node=0,
            connection_point=1,
            gap=0.0,
            bend=2 * junctions.MAX_BEND,
        ),
    ]
    monkeypatch.setattr(junctions, "measure", lambda task, solution: ends)
    with pytest.raises(
        block_net.PeriodicBuildError, match=f"edge slot {worst} "
    ):
        junctions.refuse(task, None)
