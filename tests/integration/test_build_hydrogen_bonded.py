"""Hydrogen-bonded frameworks: their linkers are pairs of molecules.

The crystals are from the Crystallography Open Database.
"""

from pathlib import Path

import ase.io
import numpy as np
import pytest
from ase.neighborlist import neighbor_list
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import pormake as pm

DATA = Path(__file__).parent.parent / "data" / "hydrogen_bonded"
ACIDS = "E_carboxylic_acid_pair"


@pytest.fixture
def trimesic_acid(layers, builder):
    """Return a layer of trimesic acid on the honeycomb net."""
    database = pm.Database()
    return builder.build_by_type(
        database.get_topo("hcb"),
        {0: database.get_bb("N10")},
        {(0, 0): database.get_bb(ACIDS)},
    )


def test_layer_of_trimesic_acid(trimesic_acid):
    """COD 1555266: Cui et al., Chem. Sci. 2019, 10, 9988, at 200 K.

    Its flat layers lie across the unit cell. In a layer, molecules repeat
    after 16.484 A along b and 16.582 A along (a + b) / 2 + 3c or 4c, with 118.59
    square angstrom for each.
    """
    cell = trimesic_acid.atoms.cell
    a, b, _, _, _, gamma = cell.cellpar()
    assert (a, b, gamma) == pytest.approx((16.55, 16.55, 120), rel=0.01)
    area = np.linalg.norm(np.cross(cell[0], cell[1]))
    assert area / 2 == pytest.approx(118.59, rel=0.015)
    assert trimesic_acid.atoms.get_chemical_formula() == "C18H12O12"


def test_net_of_a_tetrahedral_acid(database, builder):
    """COD 4518592 consists of six interpenetrating dia nets.

    One of them has 12760 cubic angstrom per molecule, and the centers of
    neighbors are 20.48 A from each other. The other nets press it a little
    flatter than it is on its own.
    """
    dia = database.get_topo("dia")
    node = pm.BuildingBlock(DATA / "zju-node.xyz")
    framework = builder.build_by_type(
        dia, {0: node}, {(0, 0): database.get_bb(ACIDS)}
    )
    volume = framework.atoms.get_volume() / dia.n_nodes
    assert volume == pytest.approx(12760, rel=0.025)
    assert framework.info["max_rmsd"] < 0.1

    net = framework.info["topology"]
    lengths = [
        2 * np.linalg.norm(net.neighbor_list[slot][0].distance_vector)
        for slot in net.edge_indices
    ]
    assert lengths == pytest.approx([20.48] * len(lengths), rel=0.005)


def test_hydrogen_bonds_are_no_bonds(trimesic_acid, tmp_path):
    """Programs for simulations would take a listed bond for a covalent one.

    They would then leave out the very forces that make the hydrogen bond.
    """
    atoms, bonds = trimesic_acid.atoms, trimesic_acid.bonds
    contacts = [
        distance
        for distance in neighbor_list("d", atoms, {("H", "O"): 2.0})
        if distance > 1.2
    ]
    # Two hydrogen bonds per linker, listed for both of their atoms.
    assert contacts == pytest.approx([1.63] * 12, abs=0.02)

    links = coo_matrix((np.ones(len(bonds)), bonds.T), shape=(len(atoms),) * 2)
    n_molecules, _ = connected_components(links, directed=False)
    assert n_molecules == 2

    path = tmp_path / "acid.cif"
    trimesic_acid.write_cif(path)
    listed = [
        line.split()
        for line in path.read_text().splitlines()
        if line.split()[-1] in set("SDTA") and len(line.split()) == 5
    ]
    assert len(listed) == len(bonds)
    assert max(float(line[2]) for line in listed) < 1.6
    assert len(ase.io.read(path)) == len(atoms)
