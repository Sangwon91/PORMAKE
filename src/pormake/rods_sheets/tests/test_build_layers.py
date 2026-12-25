"""Layers and rods repeat in fewer directions than their cell."""

import numpy as np
import pytest

import pormake
from pormake.nets.net import NetDescription, NetEdge, NetNode


def layer(name, group, cell, coordination, position):
    """Return a layer net with one kind of node and edges of unit length."""
    return pormake.Topology.from_net(
        NetDescription(
            name=name,
            space_group=group,
            cell=cell,
            nodes=(NetNode("V1", coordination, position),),
            edges=(),
            periodicity=2,
        )
    )


@pytest.fixture(scope="module")
def database():
    """Return the bundled building blocks."""
    return pormake.Database()


@pytest.fixture(scope="module")
def hcb():
    """Return the honeycomb net."""
    cell = (3**0.5, 3**0.5, 10.0, 90.0, 90.0, 120.0)
    return layer("hcb", "P6/mmm", cell, 3, (1 / 3, 2 / 3, 0.0))


@pytest.fixture(scope="module")
def bilayer():
    """Return two square nets with pillars across the face of the cell."""
    cell = (1.0, 1.0, 10.0, 90.0, 90.0, 90.0)
    return layer("bilayer", "P4/mmm", cell, 5, (0.0, 0.0, 0.05))


def tube(name, group, c, angle):
    """Return a tube around the edge of the cell, as RCSR describes it."""
    return pormake.Topology.from_net(
        NetDescription(
            name=name,
            space_group=group,
            cell=(4.0, 4.0, c, 90.0, 90.0, angle),
            nodes=(NetNode("V1", 4, (0.4, 0.0, 0.0)),),
            edges=(NetEdge((0.4, 0.0, 0.5)), NetEdge((0.2, 0.2, 0.0))),
            periodicity=1,
        )
    )


def build(database, net, node, linker=None, **kwargs):
    """Build a framework from one kind of node and linker."""
    edges = linker and {(0, 0): database.get_bb(linker)}
    return pormake.Builder().build_by_type(
        net, {0: database.get_bb(node)}, edges, **kwargs
    )


def check_whole(framework, axes, longest_joint=2):
    """Assert that the cell does not cut the atoms along some axes."""
    scaled = framework.atoms.get_scaled_positions(wrap=False)[:, axes]
    assert scaled.min() > 0
    assert scaled.max() < 1
    assert not framework.bond_images[:, axes].any()
    assert framework.info["max_joint_length"] < longest_joint


def test_a_flat_layer_gets_the_spacing_of_eclipsed_layers(hcb, database):
    """Triazine and phenylene rings, all in one plane."""
    framework = build(database, hcb, "N19", "E14")
    check_whole(framework, [2])
    np.testing.assert_allclose(
        framework.atoms.cell.cellpar()[2:], [3.4, 90, 90, 120], atol=0.1
    )
    assert np.ptp(framework.atoms.positions[:, 2]) < 0.1


def test_blocks_that_fit_perfectly_have_no_strain(hcb, database):
    """Rounding errors must not push it below zero, which nothing can beat."""
    info = build(database, hcb, "N10", "E14").info
    assert info["max_rmsd"] < 1e-3
    assert info["max_twist"] < 0.1
    np.testing.assert_allclose(
        info["topology"].atoms.cell.cellpar()[:3],
        [14.89, 14.89, 6.18],
        atol=0.05,
    )


@pytest.mark.parametrize("gap", [3.4, 8.0])
def test_the_gap_separates_the_atoms_of_layers(bilayer, database, gap):
    framework = build(database, bilayer, "N482", "E14", gap=gap)
    check_whole(framework, [2])
    thickness = np.ptp(framework.atoms.positions[:, 2])
    assert thickness > 6
    a, b, c = framework.atoms.cell[:]
    assert c[2] == pytest.approx(thickness + gap)
    np.testing.assert_allclose([a @ c, b @ c], 0, atol=1e-6)


@pytest.mark.parametrize(
    "net",
    [
        tube("qba", "P4/mmm", 2.236, 90.0),
        tube("qbb", "P-62m", 2.77, 120.0),
    ],
    ids=["square", "triangle"],
)
def test_the_gap_separates_the_atoms_of_rods(net, database):
    framework = build(database, net, "N388", "E14", gap=5.0)
    # This block does not suit the triangle at all, with an RMSD of 0.95. Its
    # atoms would overlap much more if the joints were shorter.
    check_whole(framework, [0, 1], longest_joint=3)
    cell = framework.atoms.cell
    np.testing.assert_allclose(cell.angles(), net.atoms.cell.angles(), atol=1.5)
    normals = cell.reciprocal()[:2]
    spacings = 1 / np.linalg.norm(normals, axis=1)
    heights = framework.atoms.positions @ normals.T * spacings
    np.testing.assert_allclose(spacings, np.ptp(heights, axis=0) + 5.0)


def test_layers_of_a_supercell_are_equally_far_apart(hcb, database):
    single, double = (
        build(database, net, "N19", "E14") for net in (hcb, hcb * (1, 1, 2))
    )
    assert len(double.atoms) == 2 * len(single.atoms)
    np.testing.assert_allclose(
        double.atoms.cell[2], 2 * single.atoms.cell[2], atol=1e-3
    )
    heights = double.atoms.positions[:, 2]
    np.testing.assert_allclose(np.unique(heights.round(1)), [1.7, 5.1])


def test_the_scaled_net_follows_the_atoms(bilayer, database):
    info = build(database, bilayer, "N482", "E14", wrap=False).info
    net = info["topology"]
    for i in net.node_indices:
        np.testing.assert_allclose(
            net.atoms.positions[i], info["located_bbs"][i].centroid, atol=0.2
        )
    assert net.check_validity()
    for edge in net.edge_indices:
        *_, image = net.get_edge_ends(edge)
        assert image[2] == 0


def test_nets_ignore_the_gap(database):
    net = database.get_topo("pcu")
    volumes = [
        build(database, net, "N16", "E14", gap=gap).atoms.cell.volume
        for gap in (1.0, 10.0)
    ]
    assert volumes[0] == pytest.approx(volumes[1])


@pytest.mark.parametrize("gap", [0, -3.4, float("nan")])
def test_the_gap_must_be_positive(hcb, database, gap):
    with pytest.raises(ValueError, match="gap"):
        build(database, hcb, "N19", "E14", gap=gap)
