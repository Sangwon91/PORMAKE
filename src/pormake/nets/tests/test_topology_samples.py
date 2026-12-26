"""Every bundled net loads, and is the net that its name stands for."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from net_tools import DATA

import pormake
from pormake.nets.cgd import read_cgd_nets
from pormake.nets.connectivity import expand
from pormake.nets.expanded_net import ExpandedNet, coordination_sequences

TD10 = DATA / "td10.txt"
SLOT_HASHES = Path(__file__).with_name("data") / "slot_hashes.txt"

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


def slot_hash(path):
    """Hash the order of the nodes and edges of a net, and what they join."""
    (net,) = read_cgd_nets(path)
    expanded = expand(net)
    # No coordinate in a file comes near half a step of this odd width, so
    # rounding cannot change the hash.
    steps = np.rint(expanded.positions * 3141.592653589793)
    content = [
        expanded.node_types,
        steps,
        expanded.ends,
        expanded.images,
        expanded.edge_types,
    ]
    digest = hashlib.blake2b(digest_size=8)
    for array in content:
        digest.update(array.astype("<i8").tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("part", range(4))
def test_slots_of_all_bundled_nets(database, part):
    """Scripts address slots by number, so their order must never change."""
    recorded = dict(
        line.split()
        for line in SLOT_HASHES.read_text().splitlines()
        if line[0] != "#"
    )
    assert sorted(recorded) == database.topology_list
    changed = [
        name
        for name in database.topology_list[part::4]
        if slot_hash(database.topo_dir / f"{name}.cgd") != recorded[name]
    ]
    assert not changed
