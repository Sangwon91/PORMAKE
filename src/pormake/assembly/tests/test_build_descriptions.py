"""Two sources that describe a net differently lead to the same framework.

RCSR lists the nodes that differ and a space group. A crystal that was taken
apart, or a file of another program, lists every node by itself, in an order and
with lattice vectors of its own.
"""

import numpy as np
import pytest
import spglib
from ase.geometry import cell_to_cellpar

import pormake as pm
from pormake.assembly.edge_ends import resolve_edge_ends
from pormake.assembly.equivalence import typed_by_blocks
from pormake.assembly.net_symmetry import symmetry_of
from pormake.nets.net import plain_net

from .settling_tools import IRREGULAR_WHEEL, read_block


def describe_differently(topology, rng):
    """Return the same net without symmetry and with other lattice vectors.

    Returns
    -------
    Topology
        The net. Every node has a type of its own.
    list of int
        Which type each node had before.
    """
    old = [int(i) for i in topology.node_indices]
    number = {slot: n for n, slot in enumerate(old)}
    edges = resolve_edge_ends(topology)
    ends = np.array([[number[i] for i in edge.nodes] for edge in edges])
    images = np.array([edge.image for edge in edges])
    positions = topology.atoms.get_scaled_positions(wrap=False)[old]

    while True:
        basis = rng.integers(-1, 2, size=(3, 3))
        if round(np.linalg.det(basis)) == 1:
            break
    to_new = np.rint(np.linalg.inv(basis)).astype(int)
    images, positions = images @ to_new, positions @ to_new
    order = rng.permutation(len(old))
    ends, positions = np.argsort(order)[ends], positions[order]
    cells = np.floor(positions + 1e-6).astype(int)
    images += cells[ends[:, 1]] - cells[ends[:, 0]]
    listed = rng.permutation(len(edges))
    net = plain_net(
        topology.name,
        cell_to_cellpar(basis @ topology.atoms.cell[:]),
        positions - cells,
        ends[listed],
        images[listed],
        3,
    )
    types = [int(topology.node_types[old[n]]) for n in order]
    return pm.Topology.from_net(net), types


def summary(framework):
    """Return strain, volume and the number of operations within 0.05 Å."""
    atoms = framework.atoms[framework.atoms.numbers > 1]
    crystal = atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers
    symmetry = spglib.get_symmetry_dataset(crystal, 0.05)
    # A cell that repeats a smaller one has more operations.
    n_cells = len(np.unique(symmetry.mapping_to_primitive))
    return (
        framework.info["strain"],
        framework.atoms.get_volume(),
        len(symmetry.rotations) * n_cells / len(atoms),
    )


@pytest.mark.parametrize(
    ("net", "nodes", "linker"),
    [
        # An exact square and one from a crystal.
        ("nbo", ["N409"], "E14"),
        ("nbo", [IRREGULAR_WHEEL], "E14"),
        # Its volume was between 26,731 and 27,740 cubic angstrom.
        ("nbo", ["N409"], "E6"),
        # Its volume was between 17,261 and 18,812 cubic angstrom.
        ("nbo", [IRREGULAR_WHEEL], "E6"),
        ("tbo", ["N10", IRREGULAR_WHEEL], None),
        ("crs", ["N6"], None),
        ("sod", ["N_tetrahedral_Zn"], "E_imidazolate"),
    ],
)
def test_names_do_not_matter(database, net, nodes, linker):
    """The symmetry is the same, and so is the structure but for little."""

    def build(topology, types):
        blocks = [read_block(name) for name in nodes]
        edges = {
            tuple(t): database.get_bb(linker)
            for t in topology.unique_edge_types.tolist()
            if linker
        }
        return pm.Builder().build_by_type(
            topology, {i: blocks[k] for i, k in enumerate(types)}, edges
        )

    topology = database.get_topo(net)
    strain, volume, order = summary(build(topology, range(len(nodes))))
    for seed in range(2):
        rng = np.random.default_rng(seed)
        found = summary(build(*describe_differently(topology, rng)))
        # Irregular blocks fit in several ways that are not quite the same.
        assert found[0] == pytest.approx(strain, abs=0.02)
        assert found[1] == pytest.approx(volume, rel=1e-3)
        assert found[2] == pytest.approx(order)


class TestTypes:
    @pytest.fixture(scope="class")
    def plain_nbo(self, database):
        rng = np.random.default_rng(3)
        return describe_differently(database.get_topo("nbo"), rng)[0]

    def test_equal_blocks_make_slots_equivalent(self, database, plain_nbo):
        nbo = database.get_topo("nbo")
        bbs = [None] * nbo.n_slots
        assert symmetry_of(plain_nbo).group.order < 96
        assert symmetry_of(nbo).group.order == 96
        for net in (nbo, plain_nbo):
            assert symmetry_of(typed_by_blocks(net, bbs)).group.order == 96

    def test_different_blocks_do_not(self, database, plain_nbo):
        one, other = database.get_bb("N409"), database.get_bb("N153")
        bbs = [None] * plain_nbo.n_slots
        for slot in plain_nbo.node_indices:
            bbs[slot] = one
        bbs[plain_nbo.node_indices[0]] = other
        net = typed_by_blocks(plain_nbo, bbs)
        assert len(net.unique_node_types) == 2
        assert 1 < symmetry_of(net).group.order < 96

    def test_linkers_count(self, database):
        nbo = database.get_topo("nbo")
        bbs = [None] * nbo.n_slots
        bbs[nbo.edge_indices[0]] = database.get_bb("E14")
        net = typed_by_blocks(nbo, bbs)
        assert 1 < symmetry_of(net).group.order < 96

    def test_the_net_stays_as_it_is(self, plain_nbo):
        before = plain_nbo.node_types.copy()
        typed_by_blocks(plain_nbo, [None] * plain_nbo.n_slots)
        assert np.array_equal(plain_nbo.node_types, before)
