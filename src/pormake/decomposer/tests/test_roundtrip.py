"""Random blocks on random nets, in random cells, must come back.

The cases were drawn at random from the bundled blocks. Structures in which atoms of
different blocks lie on top of each other were left out, because their bonds cannot
be told from the positions.
"""

from collections import Counter

import numpy as np
import pytest
from net_tools import DATA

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


def random_cell(rng):
    """Return the vectors of another cell in units of the present ones."""
    whole = np.eye(3, dtype=int)
    for _ in range(3):
        i, j = rng.permutation(3)[:2]
        whole[i] += int(rng.integers(-1, 2)) * whole[j]
    return whole


@pytest.mark.parametrize("case", CASES)
def test_random_frameworks_come_back(disguise, case):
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
        # Blocks that have settled are not where the net puts them.
        settle=False,
    )
    expected = Counter(
        nodes[int(topology.node_types[i])] for i in topology.node_indices
    )
    if linker != "-":
        expected[linker] = len(topology.edge_indices)

    atoms = disguise(
        framework.atoms, random_cell(np.random.default_rng(len(case)))
    )
    parts = pm.decompose(atoms)
    assert Counter({u.known_as: u.count for u in parts.units}) == expected
    assert net in parts.net.names
    proof = parts.verify()
    assert proof.is_complete
    # Its own net has the lengths and angles of the crystal.
    assert proof.cell_change < 1e-5
    # What is left are turns of the linkers and a few degrees of the nodes.
    assert proof.without_twist < 0.6


def test_pyrazine_keeps_its_six_aromatic_bonds(database, tmp_path):
    """Each of six rings has six aromatic bonds, including the two nitrogens."""
    built = pm.Builder().build_by_type(
        database.get_topo("qzd"),
        {0: database.get_bb("N_square_Pt")},
        {(0, 0): database.get_bb("E_pyrazine")},
    )
    path = tmp_path / "pyrazine.cif"
    built.write_cif(path)
    parts = pm.decompose(path, bonds="file")
    assert parts.linkers[0].block.bond_types.count("A") == 6
    assert parts.build().bond_types.count("A") == 36


def test_each_copy_keeps_its_own_bond_types(database):
    """Even symmetry-related copies may have different labels on individual bonds."""
    built = pm.Builder().build_by_type(
        database.get_topo("qzd"),
        {0: database.get_bb("N_square_Pt")},
        {(0, 0): database.get_bb("E_pyrazine")},
    )
    rng = np.random.default_rng(308)
    built.bond_types[:] = rng.choice(list("SDTA"), len(built.bonds)).tolist()
    parts = pm.decompose(built, bonds="file")
    rebuilt = parts.build()
    # Compare the actual atom pairs in the original unit cell, across any
    # permutation and wrapping of the atoms made by the decomposition.
    delta = (
        rebuilt.atoms.get_scaled_positions()[:, None]
        - built.atoms.get_scaled_positions()
    )
    distance = np.linalg.norm(delta - np.rint(delta), axis=2)
    assert np.max(distance.min(axis=1)) < 1e-6
    original = distance.argmin(axis=1)
    expected = {
        tuple(sorted(pair)): t
        for pair, t in zip(built.bonds, built.bond_types, strict=True)
    }
    assert len(expected) == len(rebuilt.bonds)
    for pair, kind in zip(rebuilt.bonds, rebuilt.bond_types, strict=True):
        assert expected[tuple(sorted(original[pair]))] == kind


def test_two_bonds_to_one_metal_can_have_different_types():
    """A chelating oxalate uses one connection point for two distinct Pr–O bonds."""
    source = pm.decompose(DATA / "core_mof_2019" / "DUQCAU.cif")
    crystal = source.crystal
    joint = next(j for j in source.net.network.part.joints if len(j.bonds) > 1)
    fragment = source.net.network.part.fragments[joint.fragments[0]]
    first = fragment.ends[joint.bonds[0][0]].bond
    crystal.bond_types = ["S"] * len(crystal.bonds)
    crystal.bond_types[first] = "D"
    parts = pm.decompose(crystal)
    assert parts.build().bond_types.count("D") == 1
