"""Crystals from the literature consist of the units that were published."""

from collections import Counter

import numpy as np
import pytest
from ase.data import atomic_numbers
from ase.formula import Formula

import pormake as pm
from pormake.decomposer.elements import is_metal

from .reference_crystals import (
    ANSWERS,
    FOLDER,
    crystals,
    taken_apart,
    units_by_neighbors,
)

_COLUMNS = (
    "adeninate belongs to columns of zinc in the paper; here it goes with the "
    "zinc atoms that it holds best, and the others are nodes of their own"
)


@pytest.mark.parametrize(
    "name", crystals(expected_failures={"bio-MOF-1": _COLUMNS})
)
def test_units_and_their_connections(name):
    parts = taken_apart(name)
    if not any(unit.is_periodic for unit in parts.units):
        # The answers count whole ligands, however many branches they have.
        parts = taken_apart(name, "single-node")
    expected = Counter()
    for unit in ANSWERS[name]["nodes"] + ANSWERS[name]["linkers"]:
        expected[unit["connections"]] += unit["per_cell"]

    assert units_by_neighbors(parts) == expected


@pytest.mark.parametrize("name", crystals())
def test_metal_atoms_of_the_units(name):
    expected, found = Counter(), Counter()
    for unit in ANSWERS[name]["nodes"] + ANSWERS[name]["linkers"]:
        composition = Formula(unit["composition"].replace(" ", ""))
        for symbol, n in composition.count().items():
            symbol = {"D": "H"}.get(symbol, symbol)
            expected[symbol] += n * unit["per_cell"]
    for unit in taken_apart(name).units:
        for symbol in unit.block.atoms.symbols:
            found[symbol] += unit.count
    metals = [s for s in expected if is_metal(atomic_numbers[s])]

    assert {s: found[s] for s in metals} == {s: expected[s] for s in metals}
    assert found["C"] >= expected["C"]


@pytest.mark.parametrize("name", crystals())
def test_every_atom_belongs_to_something(name):
    parts = taken_apart(name)
    found = Counter()
    for content in parts.contents:
        found[content.kind] += 1
    units = sum(
        unit.count * int((unit.block.atoms.numbers > 0).sum())
        for unit in parts.units
    )

    assert found["framework"] == len(parts.frameworks)
    assert units <= len(parts.crystal.atoms)


def test_only_disorder_that_the_file_does_not_resolve_is_refused():
    # An amine group with an occupancy of 0.40 at one of three carbon atoms.
    path = FOLDER / "MOF-177-NH2.cif"
    with pytest.raises(pm.decomposer.DecompositionError, match="positions"):
        pm.decompose(path)

    parts = taken_apart("MOF-177-NH2")
    assert parts.doubts
    assert parts.warnings[: len(parts.doubts)] == parts.doubts


@pytest.mark.parametrize(
    "name", ["CFA-7", "MIL-88B-4CH3", "DUT-148", "PCN-223"]
)
def test_disorder_with_a_clear_answer_is_accepted(name):
    assert not pm.decompose(FOLDER / f"{name}.cif").doubts


@pytest.mark.parametrize("name", ["STA-12-Ni", "MIL-53-Cr", "MOF-801"])
def test_the_order_of_the_atoms_does_not_matter(name):
    """In STA-12, a tie leads from nickel atoms to their own copies."""
    parts = taken_apart(name)
    atoms = parts.crystal.atoms
    expected = [(unit.name, unit.formula, unit.count) for unit in parts.units]
    rng = np.random.default_rng(1)
    for _ in range(4):
        other = pm.decompose(atoms[rng.permutation(len(atoms))])
        found = [(unit.name, unit.formula, unit.count) for unit in other.units]
        assert found == expected
        assert other.net.names == parts.net.names
