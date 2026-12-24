from itertools import permutations, product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake
from pormake.edge_ends import resolve_edge_ends
from pormake.orientation import (
    _improve,
    _Joint,
    _settle,
    choose_node_fits,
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


def random_joints(rng, sizes, pairs):
    joints = []
    for i, j in pairs:
        table = rng.uniform(0, 1, (sizes[i], sizes[j]))
        joints.append(_Joint(i, j, (0, 0, 0), table, table))
    return joints


def cost_of(states, joints):
    return sum(j.costs[states[j.first], states[j.second]] for j in joints)


@pytest.mark.parametrize("seed", range(10))
def test_settle_satisfies_all_joints_when_that_is_possible(seed):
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
        table = np.where(fits, 0.0, rng.uniform(0.5, 2, fits.shape))
        joints.append(_Joint(i, j, (0, 0, 0), table, table))

    assert cost_of(_settle([n_states] * n_nodes, joints), joints) == 0


def test_settle_mostly_finds_the_optimum_of_frustrated_nets():
    """It is a heuristic, but it must beat the start and rarely miss."""
    sizes = [3, 2, 4, 3, 2, 3]
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4)]
    pairs.append((2, 2))
    n_optimal = 0
    for seed in range(40):
        joints = random_joints(np.random.default_rng(seed), sizes, pairs)
        found = cost_of(_settle(sizes, joints), joints)
        assert found <= cost_of([0] * 6, joints)
        lowest = min(cost_of(s, joints) for s in product(*map(range, sizes)))
        n_optimal += found < lowest + 0.01
    assert n_optimal >= 32


def test_settle_keeps_the_current_orientations_without_a_real_gain():
    table = np.array([[0.004, 0.0], [0.0, 0.004]])
    assert _settle([2, 2], [_Joint(0, 1, (0, 0, 0), table, table)]) == [0, 0]


def test_improve_stops_at_a_choice_no_single_node_can_better():
    table = np.array([[1.0, 0.0], [0.0, 1.0]])
    neighbors = [[(1, table)], [(0, table.T)]]
    states = _improve({0: 0, 1: 0}, [np.zeros(2)] * 2, neighbors)
    assert states[0] != states[1]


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

    def choose(self, **kwargs):
        return choose_node_fits(
            self.topology,
            self.topology,
            resolve_edge_ends(self.topology),
            self.blocks,
            self.permutations,
            bend_weight=10.0,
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
    choice = clusters.choose()
    pointing = clusters.pointing(choice)
    for edge in resolve_edge_ends(clusters.topology):
        i, j = edge.nodes
        assert pointing[i] == -pointing[j]
    assert choice.supercell is None


def test_single_cell_names_the_supercell_that_would_help(database):
    choice = ClustersOnPcu(database, 1).choose()
    assert choice.fits == {}
    assert choice.supercell == (2, 2, 2)


def test_supercell_is_no_larger_than_needed(database):
    choice = ClustersOnPcu(database, (2, 2, 1)).choose()
    assert choice.supercell == (1, 1, 2)


def test_fixed_nodes_are_not_turned(database):
    clusters = ClustersOnPcu(database, 2)
    turned = set(clusters.choose().fits)
    choice = clusters.choose(fixed=turned)
    assert not turned & set(choice.fits)
    # The others can turn instead, with the same result.
    pointing = clusters.pointing(choice)
    assert sorted(pointing.values()) == [-1] * 4 + [1] * 4
