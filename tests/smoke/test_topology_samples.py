"""Every bundled net loads, and is the net that its name stands for."""

from pathlib import Path

import numpy as np
import pytest

import pormake
from pormake.connectivity import ExpandedNet, coordination_sequences

TD10 = Path(__file__).parents[1] / "data" / "td10.txt"

SAMPLE_TOPOLOGIES = [
    "tbo",
    "pcu",
    "acs",
    "ith",
    "pts",
    "dia",
    "nbo",
    "srs",
    "ths",
    "qom",
    "bcu",
    "fcu",
    "lvt",
    "soc",
    "rht",
    "bnn",
    "lon",
    "hxg",
    "hms",
    "mtn",
]


@pytest.mark.parametrize("name", SAMPLE_TOPOLOGIES)
def test_topology_loads(database, name):
    topo = database.get_topo(name)
    assert isinstance(topo, pormake.Topology)
    assert topo.n_slots > 0


@pytest.mark.parametrize("name", SAMPLE_TOPOLOGIES)
def test_topology_has_unique_local_structures(database, name):
    topo = database.get_topo(name)
    locals_ = topo.unique_local_structures
    assert len(locals_) > 0, f"Topology {name} has no unique local structures"


def td10(topology):
    """Count the nodes within ten steps of each type of node, sorted."""
    ends = [topology.get_edge_ends(e) for e in topology.edge_indices]
    net = ExpandedNet(
        cell=topology.atoms.cell.array,
        positions=topology.atoms.positions[topology.node_indices],
        node_types=topology.node_types[topology.node_indices],
        coordination_numbers=np.array(topology.cn)[topology.node_indices],
        ends=np.array([(i, j) for i, j, _ in ends]),
        images=np.array([image for *_, image in ends]),
        edge_types=topology.node_types[topology.edge_indices],
    )
    shells = coordination_sequences(net, 10)
    return sorted((1 + shells.sum(axis=1)).tolist())


# The nets are split so that parallel test runs share the work.
@pytest.mark.parametrize("part", range(8))
def test_all_bundled_nets_are_those_of_rcsr(database, part):
    """TD10 tells apart nets even if they agree in coordination numbers."""
    lines = TD10.read_text().splitlines()
    published = {
        name: list(map(int, values))
        for name, *values in (row.split() for row in lines if row[0] != "#")
    }
    names = sorted(path.stem for path in database.topo_dir.glob("*.cgd"))
    assert names == sorted(published)
    wrong = {}
    for name in names[part::8]:
        path = database.topo_dir / f"{name}.cgd"
        found = td10(pormake.Topology(path))
        if found != published[name]:
            wrong[name] = (found, published[name])
    assert not wrong
