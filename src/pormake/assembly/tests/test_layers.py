"""Two honeycomb layers in one cell, on both sides of its face."""

import numpy as np
import pytest

import pormake
from pormake.assembly.layers import gather, pack
from pormake.nets.net import NetDescription, NetNode


@pytest.fixture
def pair():
    """Return a net of two separate layers 2 angstrom apart."""
    return pormake.Topology.from_net(
        NetDescription(
            name="pair",
            space_group="P6/mmm",
            cell=(3**0.5, 3**0.5, 10.0, 90.0, 90.0, 120.0),
            nodes=(NetNode("V1", 3, (1 / 3, 2 / 3, 0.1)),),
            edges=(),
            periodicity=2,
        )
    )


def test_layers_that_may_interlock_are_brought_together(pair):
    np.testing.assert_allclose(np.ptp(pair.atoms.positions[:, 2]), 8)
    gathered = gather(pair)
    np.testing.assert_allclose(np.ptp(gathered.atoms.positions[:, 2]), 2)
    assert gathered.check_validity()
    # The original is left alone.
    np.testing.assert_allclose(np.ptp(pair.atoms.positions[:, 2]), 8)


@pytest.mark.parametrize(
    ("lower", "upper", "distance"),
    [
        # Benzene rings in the plane of the layers.
        ("N10", "N10", 3.0),
        # Zinc clusters, which reach into the other layer.
        ("N16", "N16", 2.0),
        ("N16", "N10", 2.0),
    ],
)
def test_layers_are_moved_unless_they_interlock(pair, lower, upper, distance):
    net = gather(pair)
    nodes = net.node_indices
    heights = net.atoms.positions[:, 2]
    database = pormake.Database()
    bbs = [None] * net.n_slots
    for i in nodes:
        is_upper = heights[i] > heights.mean()
        bbs[i] = database.get_bb(upper if is_upper else lower)
        bbs[i].set_centroid(net.atoms.positions[i])
    pack(net, bbs, gap=3.0, regular_cell=net.atoms.cell[:].copy())

    centers = np.array([bbs[i].centroid[2] for i in nodes])
    assert np.ptp(centers) == pytest.approx(distance)
    np.testing.assert_allclose(net.atoms.positions[nodes, 2], centers)
    # Connection points do not count.
    atoms = np.concatenate(
        [bbs[i].atoms.positions[bbs[i].atoms.numbers > 0, 2] for i in nodes]
    )
    assert atoms.min() == pytest.approx(1.5)
    np.testing.assert_allclose(
        net.atoms.cell[2], [0, 0, np.ptp(atoms) + 3.0], atol=1e-6
    )


@pytest.mark.parametrize("noise", [-1e-9, 1e-9])
def test_layers_in_one_plane_stay_there(pair, noise):
    """Rounding errors must not pull interlaced flat layers apart."""
    database = pormake.Database()
    net = gather(pair)
    nodes = net.node_indices
    heights = net.atoms.positions[:, 2]
    is_upper = heights > heights.mean()
    net.atoms.positions[:, 2] = np.where(is_upper, noise, 0.0)
    bbs = [None] * net.n_slots
    for i in nodes:
        bbs[i] = database.get_bb("N19")
        positions = bbs[i].atoms.positions
        positions[:, 2] = 0.0
        bbs[i].atoms.set_positions(positions)
        bbs[i].set_centroid(net.atoms.positions[i])
    pack(net, bbs, gap=3.0, regular_cell=net.atoms.cell[:].copy())
    np.testing.assert_allclose(net.atoms.cell[2], [0, 0, 3.0], atol=1e-6)


def test_layers_half_a_cell_apart_are_gathered_the_same_way(pair):
    tops = set()
    for noise in (-1e-12, 1e-12):
        halved = pair.copy()
        heights = halved.atoms.positions[:, 2]
        halved.atoms.positions[:, 2] = np.where(heights > 5, 6 + noise, 1.0)
        tops.add(gather(halved).atoms.positions[:, 2].max().round(6))
    assert len(tops) == 1
