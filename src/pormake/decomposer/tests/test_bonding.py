"""Bonds from distances, and what must not be taken for a bond."""

import ase
import numpy as np
import pytest

from pormake.decomposer.bonding import find_bonds
from pormake.decomposer.crystal import read_crystal

CELL = np.eye(3) * 15.0


def bonded(symbols, positions, cell=CELL):
    """Return the bonds as pairs of symbols with their numbers."""
    found = find_bonds(ase.Atoms(symbols).numbers, positions, cell)
    names = [f"{s}{k}" for k, s in enumerate(ase.Atoms(symbols).symbols)]
    return {(names[i], names[j]) for i, j in found.ends}, found


def test_carbon_behind_a_chelating_carboxylate():
    # La-O 2.5 and La-C 2.9 Å, which is below 1.2 times the radii.
    pairs, _ = bonded(
        "LaOOC", [(0, 0, 0), (2.25, 1.1, 0), (2.25, -1.1, 0), (2.85, 0, 0)]
    )

    assert pairs == {("La0", "O1"), ("La0", "O2"), ("O1", "C3"), ("O2", "C3")}


def test_ring_bonded_with_its_face_keeps_all_bonds():
    angles = 2 * np.pi * np.arange(5) / 5
    ring = [(1.2 * np.cos(a), 1.2 * np.sin(a), 1.66) for a in angles]
    pairs, _ = bonded("FeC5", [(0, 0, 0), *ring])

    assert sum("Fe0" in pair for pair in pairs) == 5


def test_unequal_bonds_to_a_ferrocene_ring():
    # One ring of BUCSEY. Fe-C distances vary from 1.92 to 2.11 Å.
    ring = [
        (-0.747, 0.445, 1.845),
        (-1.318, 1.169, 0.763),
        (-0.281, 1.898, 0.126),
        (0.933, 1.627, 0.814),
        (0.643, 0.728, 1.875),
    ]
    pairs, _ = bonded("FeC5", [(0, 0, 0), *ring])

    assert {("Fe0", f"C{i}") for i in range(1, 6)} <= pairs


def test_copper_beside_an_alkyne_and_beyond_its_end():
    # WAKTOS. The projection of Cu onto the alkyne lies between the carbons.
    alkyne = [(0, 0, 0), (0.849, -0.833, -0.391)]
    pairs, _ = bonded("C2Cu", [*alkyne, (-0.838, -1.447, -1.305)])
    assert {("C0", "Cu2"), ("C1", "Cu2")} <= pairs

    # Moving beyond the first carbon puts the second behind it, although
    # it is still just within the search radius of Cu.
    pairs, _ = bonded("C2Cu", [(0, 0, 0), (1.25, 0, 0), (-0.2, 2, 0)])
    assert pairs == {("C0", "C1"), ("C0", "Cu2")}


def test_hydrogen_has_one_bond():
    pairs, _ = bonded("OHO", [(0, 0, 0), (1.05, 0, 0), (2.2, 0, 0)])
    assert pairs == {("O0", "H1")}

    pairs, _ = bonded("ZnOH", [(0, 0, 0), (1.9, 0, 0), (1.5, 0.85, 0)])
    assert pairs == {("Zn0", "O1"), ("O1", "H2")}


def test_hydride_between_metal_atoms_keeps_both():
    pairs, _ = bonded("ZrHZr", [(0, 0, 0), (1.7, 0.8, 0), (3.4, 0, 0)])

    assert {("Zr0", "H1"), ("H1", "Zr2")} <= pairs


def test_metal_atoms_of_an_oxide_cluster_are_not_bonded():
    pairs, _ = bonded("ZrOZr", [(0, 0, 0), (1.75, 1.2, 0), (3.5, 0, 0)])
    assert pairs == {("Zr0", "O1"), ("O1", "Zr2")}

    pairs, _ = bonded("CuCu", [(0, 0, 0), (2.63, 0, 0)])
    assert pairs == {("Cu0", "Cu1")}


def test_long_contact_is_reported_but_not_that_of_a_chelate():
    _, found = bonded("CuO", [(0, 0, 0), (2.6, 0, 0)])
    assert [(i, j) for i, j, *_ in found.contacts] == [(0, 1)]
    assert len(found.ends) == 0

    symbols = "CuOCO"
    positions = [(0, 0, 0), (1.95, 0, 0), (2.4, 1.2, 0), (1.55, 2.1, 0)]
    _, found = bonded(symbols, positions)
    assert not found.contacts


def test_stretched_bonds_without_metal_atoms_are_reported_once():
    _, found = bonded("CC", [(0, 0, 0), (1.85, 0, 0)])
    assert [(i, j) for i, j, *_ in found.contacts] == [(0, 1)]
    assert len(found.ends) == 0

    _, found = bonded("CC", [(0, 0, 0), (2.2, 0, 0)])
    assert not found.contacts

    # The atoms across a ring of four, and hydrogen atoms of neighbors.
    square = [(0, 0, 0), (1.45, 0, 0), (1.45, 1.45, 0), (0, 1.45, 0)]
    assert not bonded("CCCC", square)[1].contacts
    assert not bonded("CH", [(0, 0, 0), (1.4, 0, 0)])[1].contacts


def test_bonds_through_different_images_are_all_found():
    found = find_bonds([30, 8], [(0, 0, 0), (2.0, 0, 0)], np.diag([4, 15, 15]))

    images = {
        (int(i), int(j), *image)
        for (i, j), image in zip(found.ends, found.images.tolist(), strict=True)
    }
    assert images == {(0, 1, 0, 0, 0), (0, 1, -1, 0, 0)}


def test_atom_bonded_to_its_own_image():
    found = find_bonds([30], [(1.0, 0, 0)], np.diag([2.6, 15, 15]))

    assert found.images.tolist() == [[1, 0, 0]]


def test_bond_vectors_follow_the_images():
    atoms = ase.Atoms("CO", [(0.5, 0, 0), (14.4, 0, 0)], cell=CELL, pbc=True)
    crystal = read_crystal(atoms)

    np.testing.assert_allclose(crystal.bond_vectors, [[-1.1, 0, 0]])


@pytest.mark.parametrize(
    "metal, distance, is_bond",
    [("Cd", 2.65, True), ("Cd", 2.75, False), ("La", 3.4, False)],
)
def test_long_bonds_to_donors(metal, distance, is_bond):
    pairs, found = bonded([metal, "O"], [(0, 0, 0), (distance, 0, 0)])
    assert bool(pairs) == is_bond
    assert bool(found.contacts) != is_bond
