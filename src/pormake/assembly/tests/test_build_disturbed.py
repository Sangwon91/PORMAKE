"""The same input gives the same framework, however it was calculated.

Libraries for linear algebra differ in the last digits, and so do builds that
let such digits choose between equal fits. Tiny errors in the input have the
same effect and can be tested on any computer. Neither does it matter how a
block lies in its file or in which order its connection points are listed.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pormake.nets.neighbor_list import NeighborList

ERROR = 1e-12

# Nets and blocks where equal fits lead to different structures.
CASES = [
    # A distorted tetrahedron, with one that is even farther from regular.
    ("dia", ["N305"], "E14"),
    ("dia", ["N27"], "E1"),
    # Clusters of high symmetry whose surroundings decide.
    ("bcu", ["N337"], "E14"),
    ("sxb", ["N106"], None),
    # Two kinds of nodes.
    ("fsc", ["N100", "N465"], "E17"),
    ("fsd", ["N503", "N180"], "E203"),
    ("stu", ["N610", "N409"], None),
    # The blocks leave the shape of the cell open.
    ("tfp", ["N137", "N581", "N713"], "E34"),
    ("srs-a", ["N411"], "E1"),
    # Linkers whose two sides differ.
    ("kew", ["N421", "N506", "N713"], "E1"),
]


def disturb_net(topology, rng):
    """Return a net with errors in the cell and all positions."""

    def noise(*shape):
        return ERROR * rng.normal(size=shape)

    net = topology.copy()
    net.atoms.positions += noise(net.n_slots, 3)
    net.atoms.set_cell(net.atoms.cell[:] + noise(3, 3))
    net.neighbor_list = NeighborList(
        [
            [(end.index, end.distance_vector + noise(3)) for end in ends]
            for ends in net.neighbor_list
        ]
    )
    return net


def redraw(block, rng):
    """Return a block that is turned and lists its atoms differently."""
    block = block.copy()
    block.atoms.positions = Rotation.random(None, rng).apply(
        block.atoms.positions
    )
    block.atoms.positions += ERROR * rng.normal(size=(block.n_atoms, 3))
    # Which end of a linker is the first one does have a meaning.
    if block.n_connection_points > 2:
        block.connection_point_indices = rng.permutation(
            block.connection_point_indices
        )
    return block


def judge(framework):
    """Return what a user would compare, all on a similar scale."""
    info = framework.info
    return {
        "max_rmsd": info["max_rmsd"],
        "misfit": info["relax_obj"],
        "max_joint_length": info["max_joint_length"],
        "min_contact": info["min_contact"],
        "size": framework.atoms.cell.volume ** (1 / 3) / 10,
    }


@pytest.mark.parametrize(("net", "nodes", "linker"), CASES)
def test_disturbed_input_gives_the_same_quality(
    builder, database, net, nodes, linker
):
    topology = database.get_topo(net)
    node_bbs = {t: database.get_bb(name) for t, name in enumerate(nodes)}
    linker = linker and database.get_bb(linker)

    def build(topology, node_bbs, linker):
        types = topology.unique_edge_types
        edge_bbs = {tuple(t.tolist()): linker for t in types}
        return builder.build_by_type(topology, node_bbs, edge_bbs)

    expected = judge(build(topology, node_bbs, linker))
    for seed in range(2):
        rng = np.random.default_rng(seed)
        found = build(
            disturb_net(topology, rng),
            {t: redraw(bb, rng) for t, bb in node_bbs.items()},
            linker and redraw(linker, rng),
        )
        assert judge(found) == pytest.approx(expected, abs=2e-3)
