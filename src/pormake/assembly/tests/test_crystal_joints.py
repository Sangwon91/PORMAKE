"""Build from a net in the geometry of a crystal."""

from collections import Counter

import ase
import numpy as np
from net_tools import DATA

import pormake as pm
from pormake.nets.subgroups import lower_symmetry, maximal_subgroups


def test_parallel_connections():
    """Keep every measured bond, including both arms of a chelate."""
    parts = pm.decompose(DATA / "core_mof_2019" / "DUQCAU.cif")
    choice = parts.net.blocks_by_type
    built = pm.Builder().build_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    crystal = parts.net.crystal

    def degrees(structure):
        neighbors = Counter(structure.bonds.ravel())
        return sorted(
            (atom.symbol, neighbors[atom.index]) for atom in structure.atoms
        )

    assert degrees(built) == degrees(crystal)


def test_the_two_bonds_decide_which_way_round_a_linker_goes(database):
    """The second metal takes two oxygen atoms, the first one nitrogen."""
    cube = database.get_topology("pcu") * 2
    checkerboard = next(
        g
        for g in maximal_subgroups(cube)
        if g.space_group == "Fm-3m" and g.splits
    )
    topology = lower_symmetry(cube, checkerboard)
    points = 1.5 * np.vstack([np.eye(3), -np.eye(3)])
    metal = ase.Atoms("FeX6", np.vstack([np.zeros(3), points]))
    bonds = [(0, i) for i in range(1, 7)]
    single = pm.BuildingBlock.from_atoms(metal, "single", bonds)
    double = pm.BuildingBlock.from_atoms(
        metal, "double", bonds * 2, joint_bonds=True
    )
    linker = pm.BuildingBlock.from_atoms(
        ase.Atoms(
            "O2C2NX2",
            [
                (-1.3, 1, 0),
                (-1.3, -1, 0),
                (-0.7, 0, 0),
                (0.7, 0, 0),
                (1.9, 0, 0),
                (-1.8, 0, 0),
                (2.4, 0, 0),
            ],
        ),
        "unequal",
        [(0, 2), (1, 2), (2, 3), (3, 4), (0, 5), (1, 5), (4, 6)],
        joint_bonds=True,
    )
    blocks = pm.Builder().make_bbs_by_type(
        topology, {0: single, 1: double}, {(0, 1): linker}
    )
    result = pm.Builder().build(topology, blocks)
    degrees = np.bincount(result.bonds.ravel())
    assert Counter(degrees[result.atoms.numbers == 26]) == {6: 4, 12: 4}


def test_only_matching_ends_give_a_multiple_bond(database):
    """Four points on one atom can carry four different instructions."""
    node = database.get_bb("N_square_Pt").copy()
    linker = database.get_bb("E_pyrazine").copy()
    node.bond_types[:] = ["S", "D", "T", "D"]
    linker.bond_types[-2:] = ["D", "D"]
    built = pm.Builder().build_by_type(
        database.get_topo("qzd"), {0: node}, {(0, 0): linker}
    )
    # Each of the three Pt atoms has two matching points.
    assert built.bond_types.count("D") == 6
    assert "T" not in built.bond_types
