from itertools import chain
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pormake.assembly import orientation
from pormake.assembly.edge_ends import resolve_edge_ends
from pormake.assembly.fits import good_fits, superimpose
from pormake.assembly.orientation import (
    N_CHOICES,
    NodeOrientations,
    _find_firsts,
)


class ClustersOnPcu:
    """MOF-5 on a repeated ``pcu`` net, before its nodes are chosen."""

    def __init__(self, database, repeats):
        self.topology = database.get_topo("pcu") * repeats
        self.cluster = database.get_bb("N16")
        self.nodes = [int(i) for i in self.topology.node_indices]
        self.blocks = [database.get_bb("E14")] * self.topology.n_slots
        self.permutations = [[0, 1]] * self.topology.n_slots
        self.fits = {}
        for i in self.nodes:
            self.blocks[i] = self.cluster
            self.permutations[i] = None
            self.fits[i] = good_fits(
                self.topology.local_structure(i).positions,
                self.cluster.local_structure().positions,
                gain=0,
            )

    def orientations(self, fixed=None):
        """List the orientations, of some nodes only a given one."""
        fixed = {i: [fit] for i, fit in (fixed or {}).items()}
        return NodeOrientations(
            self.topology,
            resolve_edge_ends(self.topology),
            self.blocks,
            self.permutations,
            {**self.fits, **fixed},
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
            fit = choice.fits[i]
            hand = -1 if fit.mirrored else 1
            rotation, _ = superimpose(
                self.topology.local_structure(i).positions,
                hand * points[fit.permutation],
            )
            corners = hand * zinc @ rotation
            (result[i],) = {*np.sign(np.prod(corners, axis=1))}
        return result

    def alternate(self, choice):
        """Return whether all neighbors point opposite ways."""
        pointing = self.pointing(choice)
        return all(
            pointing[i] == -pointing[j]
            for i, j in (
                edge.nodes for edge in resolve_edge_ends(self.topology)
            )
        )


def list_choices(orientations, *args):
    """Return the choices of both estimates as one list."""
    return [*chain.from_iterable(orientations.choices(*args))]


def test_neighboring_clusters_point_opposite_ways(database):
    clusters = ClustersOnPcu(database, 2)
    choices = list_choices(clusters.orientations(), clusters.topology)
    assert choices[0].is_optimal
    assert clusters.alternate(choices[0])
    # The others are worse, and none is offered twice.
    assert not any(map(clusters.alternate, choices[1:]))
    assert len({choice.states for choice in choices}) == len(choices)
    assert len(choices) <= 2 * N_CHOICES


def test_only_better_choices_are_offered_later(database):
    clusters = ClustersOnPcu(database, 2)
    orientations = clusters.orientations()
    net = clusters.topology
    first, *others = list_choices(orientations, net)
    assert list_choices(orientations, net, first.states) == []
    again = list_choices(orientations, net, others[-1].states)
    assert again[0].states == first.states


def test_orientations_that_look_the_same_are_listed_once(database):
    """N16 fits an octahedron in 48 ways, of which its core tells two apart."""
    orientations = ClustersOnPcu(database, 1).orientations()
    assert [len(fits) for fits in orientations.fits] == [2]


def test_large_tables_keep_every_pair_of_orientations(database, monkeypatch):
    """Compare the tables with and without a linker, including every atom."""
    clusters = ClustersOnPcu(database, 1)
    for linked in (True, False):
        if not linked:
            for slot in clusters.topology.edge_indices:
                clusters.blocks[slot] = None
                clusters.permutations[slot] = None
        nodes = clusters.orientations()
        direct = nodes._rate_edges(clusters.topology)
        with monkeypatch.context() as patch:
            patch.setattr(orientation, "MAX_ATOM_PAIRS", 1)
            sliced = nodes._rate_edges(clusters.topology)
        for expected, found in zip(direct, sliced, strict=True):
            assert found.energies.shape == (2, 2)
            np.testing.assert_allclose(
                found.energies, expected.energies, atol=1e-12
            )


@pytest.mark.parametrize(
    ("net", "node"), [("pcu", "N16"), ("dia", "N156"), ("dia", "N27")]
)
def test_order_does_not_depend_on_how_the_block_was_drawn(database, net, node):
    topology = database.get_topo(net)
    slot = int(topology.node_indices[0])
    target = topology.local_structure(slot).positions
    edges = resolve_edge_ends(topology)

    def list_arms(block):
        """Return the arms on the net for every orientation of the node."""
        points = block.local_structure().positions
        blocks = [None] * topology.n_slots
        fits = {}
        for i in map(int, topology.node_indices):
            blocks[i] = block
            slot_points = topology.local_structure(i).positions
            fits[i] = good_fits(slot_points, points, gain=0)
        orientations = NodeOrientations(
            topology, edges, blocks, [None] * topology.n_slots, fits
        )
        arms = []
        for fit in orientations.fits[0]:
            hand = -1 if fit.mirrored else 1
            rotation, _ = superimpose(target, hand * points[fit.permutation])
            own = block.connection_points - block.centroid
            arms.append(hand * own[fit.permutation] @ rotation)
        return np.array(arms)

    block = database.get_bb(node)
    expected = list_arms(block)
    for seed in range(3):
        turned = block.copy()
        rotation = Rotation.random(None, seed)
        turned.atoms.positions = rotation.apply(block.atoms.positions)
        np.testing.assert_allclose(list_arms(turned), expected, atol=0.02)


@pytest.mark.parametrize("limit", [7, 8, 9])
def test_alternating_pcu_needs_room_for_eight_nodes(
    database, monkeypatch, limit
):
    """A node must alternate with its neighbor along each of three axes."""
    monkeypatch.setattr(orientation, "MAX_SUPERCELL_NODES", limit)
    clusters = ClustersOnPcu(database, 1)
    repeats = clusters.orientations().find_better_supercell(
        clusters.topology, 0.5
    )
    assert repeats == (None if limit < 8 else (2, 2, 2))


def test_single_cell_names_the_supercell_that_would_help(database):
    clusters = ClustersOnPcu(database, 1)
    net, orientations = clusters.topology, clusters.orientations()
    (choice,) = list_choices(orientations, net)
    assert list_choices(orientations, net, choice.states) == []
    assert orientations.find_better_supercell(net, 0.5) == (2, 2, 2)
    # Three edges cannot save more than 2 each.
    assert orientations.find_better_supercell(net, 6.5) is None


def test_supercell_is_no_larger_than_needed(database):
    clusters = ClustersOnPcu(database, (2, 2, 1))
    orientations = clusters.orientations()
    repeats = orientations.find_better_supercell(clusters.topology, 0.5)
    assert repeats == (1, 1, 2)


def test_no_supercell_is_better_than_an_ideal_arrangement(database):
    clusters = ClustersOnPcu(database, 2)
    orientations = clusters.orientations()
    assert orientations.find_better_supercell(clusters.topology, 0.5) is None


def test_fixed_nodes_are_not_turned(database):
    """The others turn instead, with the same result."""
    clusters = ClustersOnPcu(database, 2)
    free = clusters.orientations()
    choice = list_choices(free, clusters.topology)[0]
    node = clusters.nodes[0]
    (other,) = (fit for fit in free.fits[0] if fit is not choice.fits[node])

    choice = list_choices(
        clusters.orientations({node: other}), clusters.topology
    )[0]
    assert choice.fits[node] is other
    assert clusters.alternate(choice)


def test_without_a_choice_there_is_nothing_to_do(database):
    clusters = ClustersOnPcu(database, 1)
    net, fixed = clusters.topology, {i: f[0] for i, f in clusters.fits.items()}
    orientations = clusters.orientations(fixed)
    (choice,) = list_choices(orientations, net)
    assert choice.fits == fixed
    assert list_choices(orientations, net, choice.states) == []
    assert orientations.find_better_supercell(net, 0.5) is None


def test_equal_parts_of_a_net_are_found_beside_a_border_of_rounding():
    """Coordinates of 0.00005 would round to 0 or to 0.0001."""
    rng = np.random.default_rng(0)
    first, other = np.full((2, 3), 5e-5), np.full((2, 3), 0.1)
    vectors = [
        vectors + 1e-7 * rng.normal(size=(2, 3))
        for vectors in (first, other, first, first, other, first)
    ]
    kinds = ["a", "a", "a", "b", "a", "a"]
    assert _find_firsts(kinds, vectors) == [0, 1, 0, 3, 1, 0]


@pytest.mark.parametrize("scale", [0.1, 1, 10])
def test_third_moments_distinguish_inverted_tetrahedra(scale):
    """The four corners have xyz positive and radius sqrt(3) before scaling."""
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    center = np.array([3.0, 4.0, -1.0])
    atoms = SimpleNamespace(
        positions=center + scale * corners, numbers=np.full(4, 6)
    )
    block = SimpleNamespace(atoms=atoms, centroid=center)
    moments = orientation._describe_atoms(
        block, np.array([np.eye(3), -np.eye(3)])
    )
    for sign, tensor in zip([1, -1], moments, strict=True):
        for indices, value in np.ndenumerate(tensor.reshape(3, 3, 3)):
            expected = sign / 3**1.5 if len(set(indices)) == 3 else 0
            assert value == pytest.approx(expected, abs=1e-12)
