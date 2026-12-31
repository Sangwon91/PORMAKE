"""Places for the ends of linkers, and ways to join two blocks."""

import itertools

import numpy as np
import pytest
from net_tools import HEXAGONAL, TETRAGONAL, layer_net

from pormake.blocks.periodic_index import load_periodic_block
from pormake.rods_sheets import pairings
from pormake.rods_sheets.joint_lengths import Arm
from pormake.rods_sheets.overlays import Ends, lay_apart
from pormake.rods_sheets.pairings import (
    PORT_TOLERANCE,
    Side,
    _Ports,
    find_joints,
)
from pormake.rods_sheets.parallel_task import make_task
from pormake.rods_sheets.periodic_joints import Linker
from pormake.rods_sheets.sites import Sites

ROUNDING = 1e-12
# One end of a block. What it is does not matter here.
CARBON = (Arm(6, 1.0, True),)


def sites(points):
    """Return connection points at some places, directions do not matter."""
    n = len(points)
    zeros = np.zeros((n, 3))
    return Sites(points, zeros, zeros, zeros, np.ones(n), CARBON * n)


@pytest.mark.parametrize("error", [0.0, ROUNDING])
def test_symmetric_bent_linker_can_be_turned(error):
    """The line between its ends does not say how it is turned."""
    points = np.array([[-1.0, 0.0, 0.0], [1.0, error, 0.0]])
    directions = np.array([[-0.8, 0.0, 0.6], [0.8, 0.0, 0.6]])
    planes = np.array([[0.0, 1.0, 0.0]] * 2)
    rest = np.arange(2), np.ones(2), CARBON * 2
    linker = Linker(Sites(points, directions, planes, *rest))
    for shift in ([0, 0, 0], [2, -1, 4]):
        moved = Linker(Sites(points + shift, directions, planes, *rest))
        assert moved.has_equal_ends
        assert moved.splits == [((0,), (1,))]
    assert linker.has_offset
    own = Ends(points[np.newaxis], directions[np.newaxis], planes[np.newaxis])
    targets = own._replace(directions=-own.directions)
    for along in np.eye(3):
        places, matrices = lay_apart(own, targets, along, linker.has_offset)
        assert len(places) == len(matrices) > 0
        for matrix in matrices:
            np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_every_place_for_an_end_is_found(seed):
    """Compare with a search through all combinations."""
    rng = np.random.default_rng(seed)
    lattice = np.array([[0.0, 0.0, 3.0]])
    points = rng.uniform(0, 3, size=(5, 3))
    ports = [3, 0, 4, 1]
    # One end of the linker fits to three of the ports, two in other periods.
    end = points[[4, 3, 0]] + np.array([[0], [1], [-1]]) @ lattice
    linker = Linker(sites(np.vstack([end, end + 9.0])))

    ways = _Ports(Side(sites(points), ports), lattice).ways(linker, (0, 1, 2))
    found = [
        (tuple(chosen), tuple(map(tuple, shifts)))
        for chosen, shifts in zip(
            ways.ports.tolist(), ways.shifts.tolist(), strict=True
        )
    ]

    def misfit(chosen, shifts):
        """Return the errors of the distances to the first, and of the last."""
        places = points[list(chosen)] + np.array(shifts) @ lattice
        return [
            abs(
                np.linalg.norm(places[a] - places[b])
                - np.linalg.norm(end[a] - end[b])
            )
            for a, b in ((0, 1), (0, 2), (1, 2))
        ]

    expected = []
    for chosen in itertools.permutations(ports, 3):
        for shifts in itertools.product(((0,), (-1,), (1,)), repeat=2):
            one, two, across = misfit(chosen, ((0,), *shifts))
            if max(one, two, across / 2) < PORT_TOLERANCE:
                expected.append((chosen, ((0,), *shifts)))
    assert found == expected
    assert ((4, 3, 0), ((0,), (1,), (-1,))) in found


NETS = {
    "sql": (TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0)),
    "hcb": (HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0)),
}
# One connection point at each end, several of them, and no linker at all.
QUESTIONS = [
    ("sql", "R101", "E14"),
    ("hcb", "Zn-MOF-74", "dobdc-ring"),
    ("sql", "R101", None),
]


@pytest.fixture(params=QUESTIONS, ids=lambda names: f"{names[1]}-{names[2]}")
def edge(request, database):
    """Return all that decides about the joints of one edge of a net."""
    name, rod, linker = request.param
    net = layer_net(name, *NETS[name])
    node = load_periodic_block(rod)
    block = linker and database.get_bb(linker)
    bbs = [
        node if slot in net.node_indices else block
        for slot in range(net.n_slots)
    ]
    task = make_task(net, bbs, None)
    one = task.edges[0]
    poses = task.poses[one.nodes[0]]
    firsts, seconds = (
        [Side(pose.sites, pose.ports[end]) for pose in poses]
        for end in one.ends
    )
    return firsts, seconds, task.linkers[one.slot], task.lattice


@pytest.mark.parametrize("n_at_once", [1, 50, 10_000])
def test_many_questions_have_the_answers_of_each(edge, n_at_once, monkeypatch):
    """How many linkers are laid at a time does not matter either."""
    firsts, seconds, linker, lattice = edge
    pairs = list(itertools.product(range(len(firsts)), repeat=2))[::7]
    monkeypatch.setattr(pairings, "LINKERS_AT_ONCE", n_at_once)
    together = find_joints(firsts, seconds, pairs, linker, lattice)
    assert len(together) == len(pairs)
    assert any(together)
    for (one, two), joints in zip(pairs, together, strict=True):
        [alone] = find_joints(
            [firsts[one]], [seconds[two]], [(0, 0)], linker, lattice
        )
        assert [joint.links for joint in alone] == [
            joint.links for joint in joints
        ]
        for joint, other in zip(joints, alone, strict=True):
            assert joint.cost == pytest.approx(other.cost, abs=1e-9)
            np.testing.assert_allclose(
                joint.displacement, other.displacement, atol=1e-8
            )


def test_every_connection_point_is_joined_once(edge):
    firsts, seconds, linker, lattice = edge
    pairs = list(itertools.product(range(len(firsts)), repeat=2))[::7]
    found = find_joints(firsts, seconds, pairs, linker, lattice)
    for (one, two), joints in zip(pairs, found, strict=True):
        assert [joint.cost for joint in joints] == pytest.approx(
            sorted(joint.cost for joint in joints), abs=1e-5
        )
        for joint in joints:
            for side, chosen in (
                (firsts[one], [link.first for link in joint.links]),
                (seconds[two], [link.second for link in joint.links]),
            ):
                assert sorted(sum(chosen, ())) == sorted(side.ports)


def test_blocks_with_other_numbers_of_points_are_not_joined(edge):
    firsts, seconds, linker, lattice = edge
    fewer = [seconds[0]._replace(ports=seconds[0].ports[:-1])]
    assert find_joints(firsts, fewer, [(0, 0)], linker, lattice) == [[]]


def test_the_search_for_joints_ends_when_the_time_is_over(edge):
    def stop():
        raise TimeoutError

    firsts, seconds, linker, lattice = edge
    with pytest.raises(TimeoutError):
        find_joints(firsts, seconds, [(0, 0)], linker, lattice, check=stop)


def test_only_possible_ends_are_kept_when_splitting_a_linker():
    """Four nearby points form each end. Both orders fit the same ports."""
    points = np.array(
        [[0.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 7.0], [0.0, -4.0, 11.0]]
    )
    # Alternate the ends so neither is the first half of the list.
    across = np.array([20.0, 0.0, 0.0])
    own = sites(np.stack([points, points + across], axis=1).reshape(-1, 3))
    own.directions[:, 0] = [-1.0, 1.0] * 4
    linker = Linker(own)
    left, right = (Side(sites(points), list(range(4))) for _ in range(2))
    left.sites.directions[:, 0] = 1.0
    right.sites.directions[:, 0] = -1.0
    lattice = np.array([[0.0, 0.0, 100.0]])
    [joints] = find_joints([left], [right], [(0, 0)], linker, lattice)

    first, second = (0, 2, 4, 6), (1, 3, 5, 7)
    assert [joint.links[0].order for joint in joints] == [
        first + second,
        second + first,
    ]
    np.testing.assert_allclose(
        [j.displacement for j in joints], [across, -across], atol=1e-9
    )
    # There are 70 balanced splits, but no mixed end can span 20 angstrom.
    assert len(linker.known_ways) <= 2


def test_second_orientation_fits_across_a_period():
    """Only one orientation has a neighbour within the distance tolerance."""
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    own = sites(np.vstack([points, points + np.array([20.0, 0.0, 0.0])]))
    own.directions[:, 0] = [-1.0, -1.0, 1.0, 1.0]
    right = Side(sites(points), [0, 1])
    right.sites.directions[:, 0] = -1.0
    lattice = np.array([[0.0, 0.0, 10.0]])
    lefts = []
    for error in (1e-5, -1e-5):
        side = sites(points.copy())
        side.directions[:, 0] = 1.0
        side.points[1, 2] += PORT_TOLERANCE + error - 10.0
        lefts.append(Side(side, [0, 1]))

    missed, found = find_joints(
        lefts, [right], [(0, 0), (1, 0)], Linker(own), lattice
    )
    assert not missed
    assert found
    for joint in found:
        [link] = joint.links
        assert sorted(abs(n) for (n,) in link.first_shifts) == [0, 1]
