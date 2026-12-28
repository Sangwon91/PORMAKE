"""Bonds decide which of several equally good fits to use."""

import ase
import numpy as np
import pytest
from net_tools import TETRAGONAL, layer_net

import pormake as pm
from pormake.blocks.partners import remember

SQUARE = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
OCTAHEDRON = np.vstack([np.eye(3), -np.eye(3)])
TETRAHEDRON = np.array(
    [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
) / np.sqrt(3)


def node(center, donors, wanted, directions):
    n = len(donors)
    atoms = ase.Atoms(
        [center, *donors, *(["X"] * n)],
        np.vstack([np.zeros(3), 2 * directions, 2.75 * directions]),
    )
    remember(
        atoms,
        (
            (i, s, t)
            for i, (s, t) in enumerate(zip(donors, wanted, strict=True))
        ),
    )
    bonds = [(0, i + 1) for i in range(n)] + [
        (i + 1, n + i + 1) for i in range(n)
    ]
    return pm.BuildingBlock.from_atoms(atoms, "node", bonds)


def bridge(first, second):
    return pm.BuildingBlock.from_atoms(
        ase.Atoms(
            [first, second, "X", "X"],
            [[x, 0, 0] for x in (0, 1.5, -0.75, 2.25)],
        ),
        "bridge",
        [(0, 1), (0, 2), (1, 3)],
    )


def changes(result):
    return [s for s in pm.find_doubts(result) if "partner" in s]


@pytest.mark.parametrize("weak", [False, True])
def test_adjacent_arms_stay_adjacent(weak):
    net = layer_net("sql", TETRAGONAL, 1.0, 4, (0, 0, 0))
    if weak:
        square = node("Zn", "NNNN", ["C.C", "C.C", "C.N", "C.N"], SQUARE)
        other = pm.BuildingBlock.from_atoms(
            ase.Atoms("CNCXX", [[x, 0, 0] for x in (0, 1.5, 3, -0.75, 3.75)]),
            "other",
            [(0, 1), (1, 2), (0, 3), (2, 4)],
        )
    else:
        square = node("Zn", "NNOO", "CCBB", SQUARE)
        other = bridge("B", "B")
    result = pm.Builder().build(net, [square, bridge("C", "C"), other])
    assert result.info["max_rmsd"] < 1e-6
    assert bool(changes(result)) != weak


def test_octahedron_keeps_its_shape(database):
    octahedron = node("Zr", "NNONOO", "CCBCBB", OCTAHEDRON)
    result = pm.Builder().build_by_type(
        database.get_topo("pcu"), {0: octahedron}, {(0, 0): bridge("C", "B")}
    )
    assert result.info["max_rmsd"] < 1e-6
    assert not changes(result)


def test_two_hands_keep_the_donors(database):
    net = database.get_topo("dia")
    tetrahedron = node(
        "Zn", ["N", "O", "S", "Cl"], ["C", "B", "P", "Si"], TETRAHEDRON
    )
    linkers = [bridge(s, s) for s in ("C", "B", "P", "Si")]
    blocks = [tetrahedron] * net.n_slots
    for i in net.edge_indices:
        vector = net.neighbor_list[i][0].distance_vector
        blocks[i] = linkers[np.argmax(np.abs(TETRAHEDRON @ vector))]
    for mirror in (True, None, False):
        result = pm.Builder().build(net, blocks, mirror=mirror)
        assert result.info["max_rmsd"] < 1e-6
        assert bool(changes(result)) == (mirror is False)


def test_roundoff_does_not_order_partner_patterns():
    from pormake.assembly.bond_partners import points_of
    from pormake.assembly.fits import Fit
    from pormake.assembly.partner_orders import _groups

    points = points_of(bridge("C", "B"))
    for noise in (1e-10, -1e-10):
        fits = [
            Fit(np.array([0, 1]), False, 0.1000005 + noise),
            Fit(np.array([1, 0]), False, 0.1000005 - noise),
        ]
        choices = _groups(fits, points)
        assert next(iter(choices)) == tuple(points)


def test_geometry_decides_between_equal_bond_counts(monkeypatch):
    from types import SimpleNamespace

    from pormake.assembly import partner_orders
    from pormake.assembly.bond_partners import points_of
    from pormake.assembly.fits import Fit

    points = tuple(points_of(bridge("C", "B")))
    first = Fit(np.arange(2), False, 0.0)
    second = Fit(np.array([1, 0]), False, 0.0)
    task = SimpleNamespace(edges=[], bbs=[], permutations=[])
    groups = {0: {points: [first], points[::-1]: [second]}}
    choice = SimpleNamespace(fits={0: second})
    monkeypatch.setattr(
        partner_orders,
        "NodeOrientations",
        lambda *args: SimpleNamespace(choices=lambda net: [[choice]]),
    )
    problem = SimpleNamespace(
        solve=lambda: ([((0,), 0)], None), costs=lambda states: [0]
    )
    assert partner_orders._choose(task, None, groups, problem) == (1,)


def test_bond_counts_alone_leave_the_geometry_search_free():
    """Two Fe-O joints, one single and one double, keep every element."""
    from types import SimpleNamespace

    from pormake.assembly.bond_partners import End, Point
    from pormake.assembly.edge_ends import EdgeEnds
    from pormake.assembly.fits import Fit
    from pormake.assembly.partner_orders import choose_orders

    def points(a, b):
        end = End(a, b)
        return [Point((end,), (1,)), Point((end, end), (1, 1))]

    task = SimpleNamespace(
        edges=[EdgeEnds(2 + i, (0, 1), (i, i), (i, 0, 0)) for i in range(2)],
        points={0: points("Fe", "O"), 1: points("O", "Fe")},
        permutations=[None] * 4,
    )
    fits = [Fit(np.arange(2), False, 0), Fit(np.array([1, 0]), False, 0.4)]
    assert choose_orders(task, None, {0: fits, 1: fits}) is None
