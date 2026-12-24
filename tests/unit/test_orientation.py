from itertools import permutations, product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake
from pormake.edge_ends import resolve_edge_ends
from pormake.orientation import (
    NodeOrientations,
    _Joint,
    _Problem,
    good_fits,
    is_achiral,
)

OCTAHEDRON = np.vstack([np.eye(3), -np.eye(3)])
TETRAHEDRON = (
    np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 3**0.5
)
SQUARE = OCTAHEDRON[[0, 1, 3, 4]]
TRIANGLE = np.array(
    [[np.cos(a), np.sin(a), 0] for a in np.radians([0, 120, 240])]
)
PRISM = np.vstack([np.add(TRIANGLE, [0, 0, h]) for h in (0.8, -0.8)])
PRISM /= np.linalg.norm(PRISM, axis=1, keepdims=True)
SHAPES = {
    "triangle": TRIANGLE,
    "tetrahedron": TETRAHEDRON,
    "square": SQUARE,
    "octahedron": OCTAHEDRON,
    "prism": PRISM,
}


def brute_force_fits(target, points):
    """Return the RMSD of every permutation, best rotation included."""
    rmsds = {}
    for order in permutations(range(len(points))):
        _, rssd = Rotation.align_vectors(target, points[list(order)])
        rmsds[order] = rssd / np.sqrt(len(points))
    return rmsds


@pytest.mark.filterwarnings("ignore:Optimal rotation")
@pytest.mark.parametrize("noise", [0.0, 0.05])
@pytest.mark.parametrize("shape", SHAPES)
def test_good_fits_finds_all_that_brute_force_finds(shape, noise):
    rng = np.random.default_rng(1)
    target = SHAPES[shape]
    points = target + noise * rng.normal(size=target.shape)
    points = Rotation.random(None, 2).apply(points)[
        rng.permutation(len(target))
    ]

    rmsds = brute_force_fits(target, points)
    best = min(rmsds.values())
    limit = max(1.01 * best, best + 1e-3)
    expected = {order for order, rmsd in rmsds.items() if rmsd < limit}

    fits = good_fits(target, points)
    assert {tuple(fit.permutation) for fit in fits} == expected
    for fit in fits:
        assert fit.rmsd == pytest.approx(
            rmsds[tuple(fit.permutation)], abs=1e-6
        )


def test_good_fits_puts_the_mirror_image_last_and_only_on_request():
    assert not any(fit.mirrored for fit in good_fits(PRISM, PRISM))
    hands = [f.mirrored for f in good_fits(PRISM, PRISM, mirror=True)]
    assert hands == [False] * 6 + [True] * 6


def test_good_fits_drops_the_hand_that_fits_worse():
    """Four directions without any symmetry fit in one hand only."""
    points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.8, 0.6, 0]])
    for target, hand in ((points, False), (-points, True)):
        (fit,) = good_fits(target, points, mirror=True)
        assert tuple(fit.permutation) == (0, 1, 2, 3)
        assert fit.mirrored == hand


def test_ideal_cluster_equals_its_mirror_image(database):
    assert is_achiral(database.get_bb("N16"))


def test_ring_with_rotated_groups_equals_its_mirror_image(database):
    assert is_achiral(database.get_bb("N10"))


def test_propeller_differs_from_its_mirror_image(tmp_path):
    """Three arms with a hand each: C3 symmetric without mirror plane."""
    atoms, bonds = ["C 0 0 0"], []
    for angle in np.radians([0, 120, 240]):
        out = np.array([np.cos(angle), np.sin(angle), 0])
        side = np.array([-np.sin(angle), np.cos(angle), 0])
        n = len(atoms)
        up = np.array([0, 0, 1.0])
        for symbol, r in (
            ("C", 1.4 * out),
            ("X", 2.2 * out),
            ("O", 1.7 * out + side + 0.7 * up),
            ("N", 1.7 * out - side - 0.7 * up),
        ):
            atoms.append(" ".join([symbol, *map(str, r)]))
        bonds += [
            f"0 {n} S",
            f"{n} {n + 1} S",
            f"{n} {n + 2} S",
            f"{n} {n + 3} S",
        ]
    path = tmp_path / "propeller.xyz"
    path.write_text("\n".join([str(len(atoms)), "propeller", *atoms, *bonds]))
    assert not is_achiral(pormake.BuildingBlock(path))


def make_joint(i, j, energies, image=(0, 0, 0), starts=None, stops=None):
    """Return a joint that does not strain the net unless told otherwise."""
    energies = np.asarray(energies, dtype=float)
    n, m = energies.shape
    return _Joint(
        i,
        j,
        image,
        energies,
        np.zeros_like(energies),
        np.zeros((n, 3)) if starts is None else starts,
        np.zeros((m, 3)) if stops is None else stops,
    )


# Four nodes and enough edges to form rings within the cell and across it.
SIZES = [3, 2, 4, 3]
PAIRS = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 1), (2, 0), (3, 1)]
IMAGES = [(0, 0, 0)] * 4 + [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, 1)]


def frustrated_net(seed, shape_weight=1.0):
    """Return a problem where not all joints can be satisfied at once."""
    rng = np.random.default_rng(seed)
    joints = [
        make_joint(
            i,
            j,
            rng.uniform(0, 1, (SIZES[i], SIZES[j])),
            image,
            rng.normal(scale=0.4, size=(SIZES[i], 3)),
            rng.normal(scale=0.4, size=(SIZES[j], 3)),
        )
        for (i, j), image in zip(PAIRS, IMAGES, strict=True)
    ]
    return _Problem(SIZES, joints, shape_weight)


def slow_cost(problem, states):
    """Return the cost of a choice from its definition.

    The strain is what a least-squares fit of the positions of all nodes and
    of the cell leaves of the vectors that the blocks want for the edges.
    """
    energy, rows, wanted = 0.0, [], []
    for joint in problem.joints:
        s, t = states[joint.first], states[joint.second]
        energy += joint.energies[s, t]
        row = np.zeros(len(problem.sizes) + 3)
        row[joint.second] += 1
        row[joint.first] -= 1
        row[-3:] = joint.image
        rows.append(row)
        wanted.append(joint.starts[s] - joint.stops[t])
    net, *_ = np.linalg.lstsq(np.array(rows), np.array(wanted))
    strain = np.sum((np.array(rows) @ net - wanted) ** 2)
    return energy + problem.shape_weight * strain


def test_cost_is_energy_plus_what_no_net_can_absorb():
    problem = frustrated_net(0, shape_weight=3.0)
    choices = list(product(*map(range, SIZES)))
    np.testing.assert_allclose(
        problem.costs(choices), [slow_cost(problem, c) for c in choices]
    )


def test_cost_of_a_repeated_arrangement_is_a_multiple():
    problem = frustrated_net(1)
    states = (2, 1, 3, 0)
    larger = problem.repeated((2, 1, 3))
    np.testing.assert_allclose(
        larger.costs([states * 6]), 6 * problem.costs([states])
    )


@pytest.mark.parametrize("shape_weight", [0.0, 1.0, 10.0])
def test_search_finds_the_optimum_of_small_nets(shape_weight):
    for seed in range(20):
        problem = frustrated_net(seed, shape_weight)
        choices = list(product(*map(range, SIZES)))
        lowest = min(slow_cost(problem, choice) for choice in choices)
        states, cost, is_optimal = problem.solve()
        assert is_optimal
        assert cost == pytest.approx(lowest)
        assert slow_cost(problem, states) == pytest.approx(lowest)


def test_search_mostly_finds_the_optimum_of_larger_nets(monkeypatch):
    """It is not proven then, and forced moves beat the quick search."""
    monkeypatch.setattr("pormake.orientation.MAX_LISTED_CHOICES", 0)
    n_quick = n_forced = 0
    for seed in range(100):
        problem = frustrated_net(seed)
        lowest = problem.costs(list(product(*map(range, SIZES)))).min()
        _, cost, is_optimal = problem.solve()
        assert not is_optimal
        n_forced += cost < lowest + 0.011
        n_quick += problem.solve_quickly()[1] < lowest + 0.011
    assert n_forced > 97 > n_quick


def test_forced_moves_let_the_neighbors_settle():
    """The larger the net, the more depends on holding the forced node."""
    n = 24
    gains = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        sizes = rng.integers(2, 9, n).tolist()
        joints = [
            make_joint(
                i,
                (i + step) % n,
                rng.uniform(0, 1, (sizes[i], sizes[(i + step) % n]))
                * rng.integers(0, 3),
            )
            for i in range(n)
            for step in (1, 3, n // 2)
        ]
        problem = _Problem(sizes, joints, 0.0)
        gains.append(problem.solve_quickly()[1] - problem.solve()[1])
    # It is 0.43 if the node may turn back at once.
    assert np.mean(gains) > 0.55


@pytest.mark.parametrize("seed", range(10))
def test_search_satisfies_all_joints_when_that_is_possible(seed):
    """Hide a perfect choice in the ratings and look for it."""
    rng = np.random.default_rng(seed)
    n_states, n_nodes = 4, 12
    turns = [rng.permutation(n_states) for _ in range(n_nodes)]
    pairs = [(k, (k + 1) % n_nodes) for k in range(n_nodes)]
    pairs += [(k, (k + 5) % n_nodes) for k in range(n_nodes)]
    joints = []
    for i, j in pairs:
        fits = np.zeros((n_states, n_states), dtype=bool)
        fits[turns[i], turns[j]] = True
        joints.append(
            make_joint(
                i, j, np.where(fits, 0.0, rng.uniform(0.5, 2, fits.shape))
            )
        )

    _, cost, is_optimal = _Problem([n_states] * n_nodes, joints, 1.0).solve()
    assert cost == 0
    assert is_optimal


def test_search_keeps_the_current_orientations_without_a_real_gain():
    table = [[0.004, 0.0], [0.0, 0.004]]
    problem = _Problem([2, 2], [make_joint(0, 1, table)], 1.0)
    assert problem.solve()[0] == (0, 0)


def test_work_of_the_search_is_limited(monkeypatch):
    monkeypatch.setattr("pormake.orientation.MAX_LISTED_CHOICES", 0)
    problem = frustrated_net(0)
    n_calls = 0
    improve = _Problem._improve

    def count(*args, **kwargs):
        nonlocal n_calls
        n_calls += 1
        return improve(*args, **kwargs)

    monkeypatch.setattr(_Problem, "_improve", count)
    monkeypatch.setattr("pormake.orientation.MAX_FORCED_MOVES", 5)
    problem.solve()
    # One for every start, and two for every forced move.
    assert n_calls <= 1 + SIZES[0] + 2 * 5


class ClustersOnPcu:
    """MOF-5 on a repeated ``pcu`` net, before its nodes are chosen."""

    def __init__(self, database, repeats):
        self.topology = database.get_topo("pcu") * repeats
        self.cluster = database.get_bb("N16")
        self.nodes = [int(i) for i in self.topology.node_indices]
        self.blocks = [database.get_bb("E14")] * self.topology.n_slots
        self.permutations = [[0, 1]] * self.topology.n_slots
        for i in self.nodes:
            self.blocks[i] = self.cluster
            self.permutations[i] = good_fits(
                self.topology.local_structure(i).positions,
                self.cluster.local_structure().positions,
            )[0].permutation

    def orientations(self, **kwargs):
        return NodeOrientations(
            self.topology,
            self.topology,
            resolve_edge_ends(self.topology),
            self.blocks,
            self.permutations,
            **kwargs,
        )

    def pointing(self, choice):
        """Return for every node which way the Zn4 tetrahedron points.

        It has its corners at (1, 1, 1), (1, -1, -1), ... or at the
        opposite places. The product of the coordinates tells which.
        """
        zinc = self.cluster.atoms[self.cluster.atoms.symbols == "Zn"]
        zinc = zinc.positions - self.cluster.centroid
        points = self.cluster.local_structure().positions
        result = {}
        for i in self.nodes:
            fit = choice.fits.get(i)
            order = self.permutations[i] if fit is None else fit.permutation
            hand = -1 if fit is not None and fit.mirrored else 1
            rotation, _ = Rotation.align_vectors(
                self.topology.local_structure(i).positions,
                hand * points[order],
            )
            corners = rotation.apply(hand * zinc)
            (result[i],) = {*np.sign(np.prod(corners, axis=1))}
        return result


def test_neighboring_clusters_point_opposite_ways(database):
    clusters = ClustersOnPcu(database, 2)
    # Both estimates agree, and the same choice is not offered twice.
    (choice,) = clusters.orientations().choices()
    assert choice.is_optimal
    pointing = clusters.pointing(choice)
    for edge in resolve_edge_ends(clusters.topology):
        i, j = edge.nodes
        assert pointing[i] == -pointing[j]


def test_orientations_that_look_the_same_are_listed_once(database):
    """N16 fits an octahedron in 48 ways, of which its core tells two apart."""
    orientations = ClustersOnPcu(database, 1).orientations()
    assert [len(fits) for fits in orientations.fits] == [2]


def test_single_cell_names_the_supercell_that_would_help(database):
    orientations = ClustersOnPcu(database, 1).orientations()
    assert list(orientations.choices()) == []
    assert orientations.find_better_supercell(0.5) == (2, 2, 2)
    # Three edges cannot save more than 2 each.
    assert orientations.find_better_supercell(6.5) is None


def test_supercell_is_no_larger_than_needed(database):
    orientations = ClustersOnPcu(database, (2, 2, 1)).orientations()
    assert orientations.find_better_supercell(0.5) == (1, 1, 2)


def test_no_supercell_is_better_than_an_ideal_arrangement(database):
    orientations = ClustersOnPcu(database, 2).orientations()
    assert orientations.find_better_supercell(0.5) is None


def test_fixed_nodes_are_not_turned(database):
    clusters = ClustersOnPcu(database, 2)
    (choice,) = clusters.orientations().choices()
    turned = set(choice.fits)
    (choice,) = clusters.orientations(fixed=turned).choices()
    assert not turned & set(choice.fits)
    # The others can turn instead, with the same result.
    pointing = clusters.pointing(choice)
    assert sorted(pointing.values()) == [-1] * 4 + [1] * 4


def test_without_a_choice_there_is_nothing_to_do(database):
    clusters = ClustersOnPcu(database, 1)
    orientations = clusters.orientations(fixed=clusters.nodes)
    assert list(orientations.choices()) == []
    assert orientations.find_better_supercell(0.5) is None
