"""Blocks in two pieces: hydrogen-bonded pairs and caps for defects."""

import logging

import numpy as np
import pytest

import pormake
from pormake.assembly.contacts import CLASH_FRACTION
from pormake.nets.net import NetDescription, NetNode

CARBON, HYDROGEN = 0.76, 0.31  # Covalent radii in angstrom.


@pytest.fixture(scope="module")
def database():
    """Return the bundled building blocks and nets."""
    return pormake.Database()


def write_block(folder, name, atoms, bonds):
    """Return a building block made of symbols with positions."""
    lines = [str(len(atoms)), name]
    lines += [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in atoms]
    lines += [f"{i} {j} S" for i, j in bonds]
    path = folder / f"{name}.xyz"
    path.write_text("\n".join(lines) + "\n")
    return pormake.BuildingBlock(path)


@pytest.fixture(scope="module")
def acids(tmp_path_factory):
    """Return two carboxylic acids that hold each other by hydrogen bonds."""
    carbon = np.array([-1.93, 0, 0])
    angles = np.radians([58, -64])
    ways = np.column_stack([np.cos(angles), np.sin(angles), [0, 0]])
    oxygen, hydroxyl = carbon + 1.23 * ways[0], carbon + 1.31 * ways[1]
    along = -oxygen - hydroxyl
    hydrogen = hydroxyl + 0.98 * along / np.linalg.norm(along)
    end = carbon - [CARBON, 0, 0]
    half = [
        ("C", carbon),
        ("O", oxygen),
        ("O", hydroxyl),
        ("H", hydrogen),
        ("X", end),
    ]
    atoms = half + [(symbol, -position) for symbol, position in half]
    bonds = [(0, 1), (0, 2), (2, 3), (0, 4)]
    bonds += [(i + 5, j + 5) for i, j in bonds]
    folder = tmp_path_factory.mktemp("acids")
    return write_block(folder, "acids", atoms, bonds)


def cap(folder, name, points):
    """Return a hydrogen atom for every connection point, and nothing else."""
    lengths = np.linalg.norm(points, axis=1, keepdims=True)
    atoms = [("H", p) for p in points * (1 - HYDROGEN / lengths)]
    atoms += [("X", p) for p in points]
    n = len(points)
    return write_block(folder, name, atoms, [(k, k + n) for k in range(n)])


def test_pair_of_acids_is_a_flat_linker(database, acids, caplog):
    """The hydrogen bond inside the block is no overlap, H...O is 1.66."""
    hcb = pormake.Topology.from_net(
        NetDescription(
            name="hcb",
            space_group="P6/mmm",
            cell=(3**0.5, 3**0.5, 10.0, 90.0, 90.0, 120.0),
            nodes=(NetNode("V1", 3, (1 / 3, 2 / 3, 0.0)),),
            edges=(),
            periodicity=2,
        )
    )
    with caplog.at_level(logging.WARNING):
        framework = pormake.Builder().build_by_type(
            hcb, {0: database.get_bb("N10")}, {(0, 0): acids}
        )
    assert caplog.records == []
    assert framework.info["min_contact"] >= CLASH_FRACTION
    # Both halves lie in the plane of the rings.
    assert np.ptp(framework.atoms.positions[:, 2]) < 0.05
    assert framework.info["max_twist"] < 1
    assert framework.info["max_joint_length"] == pytest.approx(1.5, abs=0.05)


def test_defects_made_of_caps_leave_the_rest_as_it_is(
    database, tmp_path, caplog
):
    """UiO-66 with a missing linker, and with a missing cluster."""
    fcu = database.get_topo("fcu")
    cluster, linker = database.get_bb("N419"), database.get_bb("E14")
    no_linker = cap(
        tmp_path,
        "no_linker",
        linker.connection_points - linker.connection_points.mean(axis=0),
    )
    no_cluster = cap(
        tmp_path, "no_cluster", cluster.connection_points - cluster.centroid
    )
    builder = pormake.Builder()
    perfect = builder.make_bbs_by_type(fcu, {0: cluster}, {(0, 0): linker})
    missing_linker, missing_cluster = list(perfect), list(perfect)
    missing_linker[fcu.edge_indices[0]] = no_linker
    missing_cluster[fcu.node_indices[0]] = no_cluster

    with caplog.at_level(logging.WARNING):
        frameworks = [
            builder.build(fcu, bbs)
            for bbs in (perfect, missing_linker, missing_cluster)
        ]
    assert caplog.records == []
    cells = [framework.atoms.cell.cellpar() for framework in frameworks]
    np.testing.assert_allclose(cells[1:], cells[:1] * 2, atol=0.05)
    for framework in frameworks:
        assert framework.info["min_contact"] >= CLASH_FRACTION
        assert framework.info["max_joint_length"] < 1.6
