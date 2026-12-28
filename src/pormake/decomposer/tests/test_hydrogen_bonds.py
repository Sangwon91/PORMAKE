"""Molecules that hydrogen bonds join to a framework."""

from collections import Counter

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.decomposer import DecompositionError
from pormake.decomposer.graph import BondGraph
from pormake.decomposer.hydrogen_bonds import _accepts, is_hydrogen_bonded
from pormake.decomposer.ligands import Framework

# The dimer of a carboxylic acid along x, from one carbon atom next to the acid
# to the other one. Distances as in terephthalic acid.
ACID = 1.49, 3.86


def acid_dimer():
    """Return (COOH)2 as a building block with a connection point at each end."""
    symbols, positions = [], []
    half = ACID[1] / 2
    for sign in (1, -1):
        carbon = np.array([sign * half, 0.0])
        # The donor of one side faces the acceptor of the other one.
        donor = np.array([sign * 1.32, sign * 1.14])
        acceptor = np.array([sign * 1.31, -sign * 1.08])
        hydrogen = np.add(donor, [-sign * 0.98, 0.0])
        for symbol, place in zip(
            "COOH", (carbon, donor, acceptor, hydrogen), strict=True
        ):
            symbols.append(symbol)
            positions.append([*place, 0.0])
    for sign in (1, -1):
        symbols.append("X")
        positions.append([sign * (half + ACID[0] / 2), 0.0, 0.0])
    bonds = [(0, 1), (0, 2), (1, 3), (4, 5), (4, 6), (5, 7), (0, 8), (4, 9)]
    # Two parts would not be a building block.
    bonds += [(3, 6), (7, 2)]
    return pm.BuildingBlock.from_atoms(
        ase.Atoms(symbols, positions), "acid-dimer", bonds, ["S"] * len(bonds)
    )


@pytest.fixture(scope="module")
def framework():
    """Return tetrahedral tetraacids that are joined by hydrogen bonds."""
    database = pm.Database()
    built = pm.Builder().build_by_type(
        database.get_topo("dia"),
        {0: database.get_bb("N600")},
        {(0, 0): acid_dimer()},
    )
    atoms = built.atoms.copy()
    atoms.info.clear()
    return atoms


def test_molecules_are_refused_with_a_hint(framework):
    with pytest.raises(DecompositionError) as info:
        pm.decompose(framework)
    text = str(info.value)
    assert "it consists of molecules: 8 C29H20O8" in text
    assert "linked in 3 directions by hydrogen bonds" in text
    assert "hydrogen_bonds=True" in text
    assert info.value.options == {"hydrogen_bonds": True}
    assert info.value.reason == text.removesuffix(
        " Pass hydrogen_bonds=True to take them as connections."
    )


def test_pairs_of_acids_are_linkers(framework):
    parts = pm.decompose(framework, hydrogen_bonds=True)
    units = Counter({u.known_as or u.formula: u.count for u in parts.units})
    assert units == {"N600": 8, "C2H2O4": 16}
    assert parts.linkers[0].n_connection_points == 2
    assert parts.net.name == "dia"
    assert any("32 hydrogen bonds" in note for note in parts.crystal.notes)
    proof = parts.verify()
    assert proof.is_complete
    assert proof.without_twist < 0.1
    # The acids can be exchanged for a covalent linker.
    built = parts.replace({"linker1": pm.Database().get_bb("E14")}).build()
    assert pm.decompose(built).net.name == "dia"


def test_a_framework_needs_no_hydrogen_bonds():
    database = pm.Database()
    built = pm.Builder().build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N16")},
        {(0, 0): database.get_bb("E14")},
    )
    parts = pm.decompose(built, hydrogen_bonds=True)
    assert {u.known_as for u in parts.units} == {"N16", "E14"}


@pytest.mark.parametrize(
    ("number", "neighbors", "accepts"),
    [(8, 2, True), (7, 2, True), (7, 3, False), (7, 4, False)],
)
def test_hydrogen_bond_acceptors_depend_on_their_own_neighbors(
    number, neighbors, accepts
):
    """Pyridine nitrogen accepts, while three-coordinate nitrogen is excluded."""
    atoms = [6] * neighbors + [number]
    graph = BondGraph(
        len(atoms),
        [(i, neighbors) for i in range(neighbors)],
        [(0, 0, 0)] * neighbors,
    )
    assert _accepts(graph, atoms, neighbors) == accepts


@pytest.mark.parametrize(
    "symbols, bridge",
    [
        ("OHO", True),
        ("OHN", True),
        ("OHZn", False),
        ("ZnHZn", False),
        ("COC", False),
    ],
)
def test_only_hydrogen_between_nonmetals_separates_ligands(symbols, bridge):
    """Metal coordination does not give a hydrogen bond between molecules."""
    graph = BondGraph(3, [(0, 1), (1, 2)], [(0, 0, 0)] * 2)
    assert is_hydrogen_bonded(graph, ase.Atoms(symbols).numbers, 1) == bridge


def test_a_ligand_formula_counts_atoms_and_omits_ones():
    """Formic acid has one carbon, two hydrogens and two oxygens."""
    atoms = ase.Atoms("HOCOH")
    graph = BondGraph(5, [(0, 1), (1, 2), (2, 3), (2, 4)], [(0, 0, 0)] * 4)
    framework = Framework(graph, atoms.numbers, graph.pieces()[0])
    assert framework.formula(reversed(range(5))) == "CH2O2"
    assert framework.formula([2, 3]) == "CO"
    assert framework.formula([0, 1, 3]) == "HO2"
