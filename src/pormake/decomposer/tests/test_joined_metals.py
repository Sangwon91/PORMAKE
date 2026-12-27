"""Crystals whose metal atoms are joined through single atoms in all directions."""

from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

import pormake as pm

CRYSTALS = Path(__file__).parents[4] / "tests" / "data" / "core_mof_2019"


@pytest.fixture(scope="module")
def phosphate():
    """Return a gallium phosphate with oxalate, taken apart."""
    return pm.decompose(CRYSTALS / "TIQFIJ.cif")


def test_an_aluminophosphate_has_the_net_of_its_zeolite():
    parts = pm.decompose(CRYSTALS / "YULBAJ.cif")

    assert parts.net.names[0] == "gis"
    assert {unit.formula: unit.count for unit in parts.units} == {
        "O4P": 16,
        "Al": 16,
    }
    assert any("Every metal atom became a unit" in w for w in parts.warnings)
    built = parts.build()
    assert built.info["strain"] < 1e-6
    assert not pm.find_doubts(built)


def test_zinc_blende_is_proven_to_be_diamond():
    parts = pm.decompose(bulk("ZnS", "zincblende", a=5.41), name="ZnS")

    proof = parts.verify()

    assert parts.net.names[0] == "dia"
    assert str(proof).startswith("The blocks and the net are right")


def test_the_ligands_of_a_phosphate_are_units(phosphate):
    (oxalate,) = [unit for unit in phosphate.units if "C" in unit.formula]

    assert oxalate.formula == "C2O4"
    assert oxalate.n_connection_points == 2
    assert [len(atoms) for atoms in oxalate.block.holders] == [2, 2]
    built = phosphate.build()
    assert len(built.atoms) == len(phosphate.crystal.atoms)
    assert not pm.find_doubts(built)


def test_a_ligand_of_a_phosphate_is_exchanged(phosphate):
    (oxalate,) = [unit for unit in phosphate.units if "C" in unit.formula]
    # Sulfur atoms that hold gallium where the oxygen atoms did.
    tetrathiooxalate = oxalate.block.copy()
    symbols = tetrathiooxalate.atoms.get_chemical_symbols()
    tetrathiooxalate.atoms.symbols = [
        "S" if symbol == "O" else symbol for symbol in symbols
    ]

    built = phosphate.replace({oxalate.name: tetrathiooxalate}).build()

    count = built.atoms.symbols.formula.count()
    assert (count["S"], count["C"]) == (4, 2)
    before = phosphate.crystal.atoms.cell.cellpar()
    assert np.abs(built.atoms.cell.cellpar() / before - 1.0).max() < 0.1


def test_oxalate_has_longer_relatives(phosphate):
    [linker] = phosphate.linkers
    assert linker.known_as == "E_oxalate"
    fits = phosphate.rank_blocks("E_oxalate", n_built=0)
    assert {
        "E_dioxidobenzoquinone",
        "E_fluoranilate",
        "E_chloranilate",
        "E_bromanilate",
        "E_bipyrimidine",
    } <= {fit.name for fit in fits}


@pytest.mark.parametrize("linker", ["E_dioxidobenzoquinone", "E_chloranilate"])
def test_praseodymium_keeps_its_coordination_distance(database, linker):
    # Pr-O around 2.53 A in DUQCAU, including the chelating oxalates.
    parts = pm.decompose(CRYSTALS / "DUQCAU.cif")
    built = parts.replace({"E_oxalate": database.get_bb(linker)}).build()
    atoms = built.atoms
    i, j = built.bonds.T
    vectors = atoms.positions[j] - atoms.positions[i]
    lengths = np.linalg.norm(
        vectors + built.bond_images @ atoms.cell[:], axis=1
    )
    pr = atoms.symbols == "Pr"
    bonds = lengths[pr[i] | pr[j]]
    assert len(bonds) == 28
    np.testing.assert_allclose(bonds, 2.53, atol=0.12)


def test_the_point_of_a_new_chelate_does_not_change_the_bonds(database):
    """Linkers of other crystals and of users have it somewhere else."""
    parts = pm.decompose(CRYSTALS / "DUQCAU.cif")
    linker = database.get_bb("E_dioxidobenzoquinone")
    farther = linker.copy()
    points = linker.connection_point_indices
    farther.atoms.positions[points] *= 1.1
    expected, built = (
        parts.replace({"E_oxalate": block}).build().atoms.cell.cellpar()
        for block in (linker, farther)
    )
    np.testing.assert_allclose(built, expected, atol=0.01)


def test_copper_bipyrimidine_bonds_match_another_crystal(database):
    """DEQFOU has 2.052 to 2.071 Å between Cu and bipyrimidine N."""
    parts = pm.decompose(CRYSTALS / "KIRFIA.cif")
    linker = database.get_bb("E_bipyrimidine")
    built = parts.replace({"E_oxalate": linker}).build()
    assert not pm.find_doubts(built)
    atoms = built.atoms
    i, j = built.bonds.T
    copper = atoms.symbols == "Cu"
    nitrogen = atoms.symbols == "N"
    pairs = (copper[i] & nitrogen[j]) | (nitrogen[i] & copper[j])
    assert pairs.sum() == 6 * copper.sum() > 0
    steps = (
        atoms.positions[j]
        - atoms.positions[i]
        + built.bond_images @ atoms.cell[:]
    )
    lengths = np.linalg.norm(steps[pairs], axis=1)
    np.testing.assert_allclose(lengths, 2.06, atol=0.08)
