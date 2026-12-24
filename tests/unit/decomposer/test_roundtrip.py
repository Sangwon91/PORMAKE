"""Random blocks on random nets, in random cells, must come back.

The cases were drawn at random from the bundled blocks. Structures in which atoms of
different blocks lie on top of each other were left out, because their bonds cannot
be told from the positions.
"""

from collections import Counter

import numpy as np
import pytest

import pormake as pm

# Net, block for every node type, linker (empty for none).
CASES = [
    "lvt N335 E73",
    "lvt N557 E112",
    "lvt N539 E157",
    "reo N212 E15",
    "srs N320 E215",
    "pto N20 N420 -",
    "ths N60 E67",
    "sod N307 E27",
]


def disguise(atoms, rng):
    """Return the same crystal with another cell, order and origin."""
    whole = np.eye(3, dtype=int)
    for _ in range(3):
        i, j = rng.permutation(3)[:2]
        whole[i] += int(rng.integers(-1, 2)) * whole[j]
    atoms = atoms[rng.permutation(len(atoms))]
    atoms.info.clear()
    atoms.set_cell(whole @ atoms.cell.array)
    atoms.positions += rng.normal(size=3) * 5
    atoms.wrap()
    return atoms


@pytest.mark.parametrize("case", CASES)
def test_random_frameworks_come_back(case):
    database = pm.Database()
    net, *nodes, linker = case.split()
    topology = database.get_topo(net)
    nodes = {
        int(t): name
        for t, name in zip(topology.unique_node_types, nodes, strict=True)
    }
    linkers = {
        tuple(int(t) for t in types): linker
        for types in topology.unique_edge_types
        if linker != "-"
    }
    framework = pm.Builder().build_by_type(
        topology,
        {t: database.get_bb(name) for t, name in nodes.items()},
        {t: database.get_bb(name) for t, name in linkers.items()},
    )
    expected = Counter(
        nodes[int(topology.node_types[i])] for i in topology.node_indices
    )
    if linker != "-":
        expected[linker] = len(topology.edge_indices)

    atoms = disguise(framework.atoms, np.random.default_rng(len(case)))
    parts = pm.decompose(atoms)
    assert Counter({u.known_as: u.count for u in parts.units}) == expected
    assert net in parts.net.names
    proof = parts.verify()
    assert proof.is_complete
    # Its own net has the lengths and angles of the crystal.
    assert proof.cell_change < 1e-6
    # What is left are turns of the linkers and a few degrees of the nodes.
    assert proof.without_twist < 0.4
