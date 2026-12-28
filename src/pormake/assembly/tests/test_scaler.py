from pathlib import Path

import numpy as np
import pytest

from pormake import Builder, Scaler, Topology
from pormake.assembly.edge_ends import resize, resolve_edge_ends
from pormake.assembly.scaler import (
    _collect_spokes,
    _pair_spokes,
    _strain,
)
from pormake.nets.net import NetDescription, NetNode


def place(topology, locator, node_bbs, linker=None):
    """Return blocks and permutations for every slot of a topology."""
    blocks = [linker] * topology.n_slots
    permutations = [np.array([0, 1])] * topology.n_slots
    for i in topology.node_indices:
        blocks[i], permutations[i], _ = locator.locate(
            topology.local_structure(i), node_bbs[topology.node_types[i]]
        )
    return blocks, permutations


@pytest.fixture(scope="module")
def hkust1(database, locator):
    topology = database.get_topo("tbo")
    nodes = {0: database.get_bb("N10"), 1: database.get_bb("N409")}
    return topology, *place(topology, locator, nodes, database.get_bb("E14"))


def test_gradient_agrees_with_finite_differences(hkust1):
    topology, blocks, permutations = hkust1
    spokes = _collect_spokes(
        topology, resolve_edge_ends(topology), blocks, permutations
    )
    a, b = _pair_spokes(spokes)
    rng = np.random.default_rng(0)
    x = np.concatenate(
        [
            topology.atoms.get_scaled_positions().reshape(-1),
            topology.atoms.cell[:].reshape(-1) + rng.normal(0, 0.1, 9),
        ]
    )
    targets = np.sum(spokes.wanted[a] * spokes.wanted[b], axis=1)
    weights = Scaler(length_weight=1.7)._weigh_pairs(spokes, (a, b))
    args = (spokes, (a, b), targets, weights)

    value, gradient = _strain(x, *args)
    assert value > 0
    picked = [*rng.choice(np.flatnonzero(gradient[:-9]), 12), *range(-9, 0)]
    for k in picked:
        step = np.zeros_like(x)
        step[k] = 1e-5
        slope = (_strain(x + step, *args)[0] - _strain(x - step, *args)[0]) / (
            2e-5
        )
        assert gradient[k] == pytest.approx(
            slope, rel=1e-5, abs=1e-6 * np.abs(gradient).max()
        )


def test_cell_of_pcu_is_as_long_as_its_blocks(database, locator):
    """One octahedral node: the cell edge is node plus linker."""
    topology = database.get_topo("pcu")
    node, linker = database.get_bb("N16"), database.get_bb("E14")
    blocks, permutations = place(topology, locator, {0: node}, linker)
    scaled, result = Scaler().scale(
        topology, blocks, permutations, return_result=True
    )

    ends = linker.connection_points
    length = 2 * node.lengths.mean() + np.linalg.norm(ends[0] - ends[1])
    np.testing.assert_allclose(
        scaled.atoms.cell.cellpar(), [length] * 3 + [90] * 3, rtol=1e-4
    )
    assert result.fun < 1e-8


def test_edges_get_the_lengths_the_blocks_ask_for(hkust1):
    topology, blocks, permutations = hkust1
    scaled = Scaler().scale(topology, blocks, permutations)
    for edge in resolve_edge_ends(scaled):
        reach = sum(
            blocks[node].lengths[permutations[node][connection]]
            for node, connection in zip(
                edge.nodes, edge.connections, strict=True
            )
        )
        wanted = reach + 2 * blocks[edge.slot].lengths[0]
        first, second = scaled.neighbor_list[edge.slot]
        span = second.distance_vector - first.distance_vector
        assert np.linalg.norm(span) == pytest.approx(wanted, rel=1e-2)


def test_scaling_keeps_connections_and_leaves_the_input_alone(hkust1):
    topology, blocks, permutations = hkust1
    cell = topology.atoms.cell[:].copy()
    positions = topology.atoms.positions.copy()
    vectors = [n.distance_vector.copy() for n in topology.neighbor_list[0]]

    scaled = Scaler().scale(topology, blocks, permutations)

    assert resolve_edge_ends(scaled) == resolve_edge_ends(topology)
    np.testing.assert_array_equal(topology.atoms.cell[:], cell)
    np.testing.assert_array_equal(topology.atoms.positions, positions)
    np.testing.assert_array_equal(
        [n.distance_vector for n in topology.neighbor_list[0]], vectors
    )


@pytest.mark.parametrize("size", [0.05, 13.0])
def test_size_of_the_net_does_not_matter(hkust1, size):
    """Nets of crystals are in angstrom, those of RCSR have edges of 1."""
    topology, blocks, permutations = hkust1
    expected = Scaler().scale(topology, blocks, permutations)
    resized = resize(
        topology,
        resolve_edge_ends(topology),
        topology.atoms.get_scaled_positions(wrap=False),
        topology.atoms.cell[:] * size,
    )
    scaled = Scaler().scale(resized, blocks, permutations)
    np.testing.assert_allclose(
        scaled.atoms.cell[:], expected.atoms.cell[:], atol=1e-3
    )


def test_edge_slots_lie_halfway_between_their_nodes(hkust1):
    scaled = Scaler().scale(*hkust1)
    for edge in resolve_edge_ends(scaled):
        first, second = scaled.neighbor_list[edge.slot]
        np.testing.assert_allclose(
            first.distance_vector, -second.distance_vector, atol=1e-9
        )
        # The slot itself may be any periodic image of the midpoint.
        node = scaled.atoms.positions[first.index]
        offset = scaled.atoms.positions[edge.slot] + first.distance_vector
        images = (offset - node) @ np.linalg.inv(scaled.atoms.cell[:])
        np.testing.assert_allclose(images, np.rint(images), atol=1e-4)


@pytest.mark.parametrize("weight", [-1.0, np.nan, np.inf])
def test_a_weight_without_a_meaning_is_refused(weight):
    """The search did not end with it, or in an error of SciPy."""
    with pytest.raises(ValueError, match=r"length_weight must be .* not"):
        Scaler(length_weight=weight)


def test_length_weight_favors_lengths_over_angles(database, locator):
    """A tetrahedral block on square slots cannot have both."""
    topology = database.get_topo("nbo")
    blocks, permutations = place(
        topology, locator, {0: database.get_bb("N693")}, database.get_bb("E14")
    )
    edges = resolve_edge_ends(topology)
    wanted = _collect_spokes(topology, edges, blocks, permutations).wanted

    def length_error(weight):
        scaled = Scaler(length_weight=weight).scale(
            topology, blocks, permutations
        )
        spans = [
            scaled.neighbor_list[edge.slot][1].distance_vector * 2
            for edge in edges
        ]
        return np.mean(
            np.abs(
                np.linalg.norm(spans, axis=1)
                - np.linalg.norm(wanted[::2], axis=1)
            )
        )

    assert length_error(100.0) < 0.5 * length_error(1.0)


def test_noise_at_the_cell_face_does_not_move_a_node(database, locator):
    """A coordinate of -1e-12 is 0, not 1.

    Folding it into the cell would move the node by a whole cell while its
    edges still lead to where it was.
    """
    topology = database.get_topo("ggl")
    nodes = {0: database.get_bb("N164"), 1: database.get_bb("N285")}
    blocks, permutations = place(topology, locator, nodes)

    def misfit(value):
        noisy = topology.copy()
        scaled = noisy.atoms.get_scaled_positions(wrap=False).round(9)
        assert (scaled[topology.node_indices] == 0).any()
        scaled[scaled % 1 == 0] = value
        noisy.atoms.set_scaled_positions(scaled)
        return (
            Scaler()
            .scale(noisy, blocks, permutations, return_result=True)[1]
            .fun
        )

    assert misfit(-1e-12) == pytest.approx(misfit(0.0), rel=1e-3)


def test_every_angle_and_length_counts_once(hkust1):
    """The pairs come in both orders, which must not favor the angles."""
    topology, blocks, permutations = hkust1
    spokes = _collect_spokes(
        topology, resolve_edge_ends(topology), blocks, permutations
    )
    pairs = _pair_spokes(spokes)
    weights = Scaler()._weigh_pairs(spokes, pairs)
    x = np.concatenate(
        [
            topology.atoms.get_scaled_positions(wrap=False).reshape(-1),
            topology.atoms.cell[:].reshape(-1),
        ]
    )
    value, _ = _strain(x, spokes, pairs, np.zeros(len(weights)), weights)

    starts, stops = topology.atoms.positions[[spokes.start, spokes.stop]]
    vectors = stops - starts + spokes.image @ topology.atoms.cell[:]
    products = [
        vectors[a] @ vectors[b]
        for a in range(len(vectors))
        for b in range(a + 1)
        if spokes.start[a] == spokes.start[b]
    ]
    assert value == pytest.approx(
        2 * np.sum(np.square(products)) / len(weights)
    )


def scale(database, net, names, linker=None):
    """Return a net and what a build without any extras says about it."""
    topology = database.get_topo(net)
    nodes = {t: database.get_bb(name) for t, name in enumerate(names)}
    edges = {
        tuple(t): linker and database.get_bb(linker)
        for t in topology.unique_edge_types
    }
    return topology, Builder().build_by_type(
        topology, nodes, edges, optimize_orientation=False
    ).info


def test_nodes_may_cross_the_faces_of_the_cell(database):
    """Where the cell begins is arbitrary, so it must not hold them back."""
    _, info = scale(database, "cor", ["N237", "N214"])
    assert info["relax_obj"] < 0.2
    assert info["loose_cell"] is None


@pytest.mark.parametrize(
    ("net", "nodes", "linker"),
    [("twt", ["N10"], "E142"), ("gwg", ["N211", "N196"], None)],
)
def test_net_that_can_fold_up_freely_stays_open(database, net, nodes, linker):
    """These fit their blocks exactly at any volume down to zero."""
    topology, info = scale(database, net, nodes, linker)
    scaled = info["topology"]
    lengths = [
        np.mean([t.get_edge_length(i) for i in t.edge_indices])
        for t in (topology, scaled)
    ]
    natural = topology.atoms.cell.volume * (lengths[1] / lengths[0]) ** 3
    assert scaled.atoms.cell.volume > 0.4 * natural
    assert info["relax_obj"] < 0.01
    assert info["loose_cell"] == "volume"


@pytest.mark.parametrize(
    ("net", "names", "linker", "angles", "loose"),
    [
        # Rings of tetrahedra that turn against each other at no cost. The
        # hexagonal net is as good as any other shape.
        ("tfp", ("N10", "irregular", "N10"), "E14", (90, 90, 120), "shape"),
        # The net is cubic, but these blocks are not regular at all.
        ("srs-a", ("N411",), "E1", (111, 90, 90), "volume"),
    ],
)
def test_flexible_net_gets_a_defined_shape(
    database, skewed_block, locator, net, names, linker, angles, loose
):
    """Among equally good shapes the one closest to the regular net counts.

    Rounding errors decided before, and moving the net was enough to change
    the cell by 10 angstrom.
    """
    topology = database.get_topo(net)
    nodes = {
        t: skewed_block("N409")
        if name == "irregular"
        else database.get_bb(name)
        for t, name in enumerate(names)
    }
    blocks, permutations = place(
        topology, locator, nodes, database.get_bb(linker)
    )
    cells = []
    for shift in (0.0, 1e-12, 0.3):
        moved = topology.copy()
        rng = np.random.default_rng(1)
        moved.atoms.positions += shift * rng.normal(size=3)
        moved.atoms.positions += 1e-12 * rng.normal(
            size=moved.atoms.positions.shape
        )
        scaled, result = Scaler().scale(
            moved, blocks, permutations, return_result=True
        )
        cells.append(scaled.atoms.cell.cellpar())
        assert result.loose_cell == loose
    np.testing.assert_allclose(cells[1:], cells[:1] * 2, atol=0.05)
    np.testing.assert_allclose(cells[0][3:], angles, atol=1.0)


def test_layer_determines_its_cell(database):
    """That it does not repeat upwards is no matter of its blocks."""
    layer = Topology.from_net(
        NetDescription(
            name="hcb",
            space_group="P6/mmm",
            cell=(3**0.5, 3**0.5, 10.0, 90.0, 90.0, 120.0),
            nodes=(NetNode("V1", 3, (1 / 3, 2 / 3, 0.0)),),
            edges=(),
            periodicity=2,
        )
    )
    blocks = [database.get_bb("N10")] * 2 + [None] * 3
    order = [np.arange(3)] * 2 + [None] * 3
    _, result = Scaler().scale(layer, blocks, order, return_result=True)
    assert result.loose_cell is None


def test_net_is_not_turned_into_its_mirror_image(database):
    """Scalar products do not notice it, but the blocks do not fit any more.

    The search passes through a flat cell for this net, silicalite, with
    whatever blocks.
    """
    nets = Path(__file__).parent / "data" / "nets"
    topology = Topology(nets / "mfi.cgd")
    node = database.get_bb("N115")
    info = (
        Builder()
        .build_by_type(
            topology,
            dict.fromkeys(topology.unique_node_types.tolist(), node),
            optimize_orientation=False,
        )
        .info
    )
    before, after = (
        np.linalg.det(net.atoms.cell[:]) for net in (topology, info["topology"])
    )
    assert before * after > 0
    assert info["max_rmsd"] < 0.3
