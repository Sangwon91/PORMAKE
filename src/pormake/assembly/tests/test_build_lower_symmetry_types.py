"""Frameworks built from a net whose symmetry was lowered."""

from collections import Counter

import pytest

import pormake
from pormake.nets.subgroups import lower_symmetry, maximal_subgroups


@pytest.fixture(scope="module")
def pcu(database):
    """Return the primitive cubic net."""
    return pormake.Topology(database.topo_dir / "pcu.cgd")


def composition(*blocks):
    """Count the atoms of blocks, without their connection points."""
    symbols = Counter()
    for count, block in blocks:
        for symbol in block.atoms.get_chemical_symbols():
            symbols[symbol] += count
    del symbols["X"]
    return symbols


def test_two_blocks_alternate_on_the_mof5_net(pcu, database, builder):
    """The types of Fm-3m place two node blocks in a checkerboard."""
    topology = pcu * 2
    checkerboard = next(
        r
        for r in maximal_subgroups(topology)
        if r.space_group == "Fm-3m" and r.splits
    )
    lowered = lower_symmetry(topology, checkerboard)
    zinc, other = database.get_bb("N16"), database.get_bb("N101")
    linker = database.get_bb("E1")

    mof = builder.build_by_type(lowered, {0: zinc, 1: other}, {(0, 1): linker})

    found = Counter(mof.atoms.get_chemical_symbols())
    assert found == composition((4, zinc), (4, other), (24, linker))


def test_pillars_differ_from_layers_in_a_tetragonal_net(pcu, database, builder):
    """Edge classes assign linkers that share their pair of node types."""
    tetragonal = next(
        r for r in maximal_subgroups(pcu) if r.space_group == "P4/mmm"
    )
    lowered = lower_symmetry(pcu, tetragonal)
    node, linker = database.get_bb("N16"), database.get_bb("E1")
    classes = lowered.node_types[lowered.edge_indices].tolist()
    (pillar,) = [c for c in set(classes) if classes.count(c) == 1]

    bbs = builder.make_bbs_by_type(lowered, {0: node})
    for i in lowered.edge_indices:
        if lowered.node_types[i] == pillar:
            bbs[i] = linker.copy()
    mof = builder.build(lowered, bbs, max_enlarged_atoms=0)

    found = Counter(mof.atoms.get_chemical_symbols())
    assert found == composition((1, node), (1, linker))
    # Only the axis with the pillar is stretched by the linker.
    a, b, c = sorted(mof.atoms.cell.lengths())
    assert a == pytest.approx(b, rel=0.05)
    assert c > 1.2 * b
