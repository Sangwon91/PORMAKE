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
