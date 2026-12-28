"""Results that change are noticed, whether the change was wanted or not.

The record proves nothing about the structures. Other tests compare them with
crystals, but no crystal tells that an atom moved by a tenth of an angstrom.
"""

import json

import numpy as np
import pytest
import results

import pormake as pm

ADVICE = (
    "If this is an improvement, say so in CHANGELOG.md with the evidence, and "
    "run `make data-results`."
)


@pytest.fixture(scope="module")
def record():
    """Return the recorded results by the names of their cases."""
    return json.loads(results.RECORD.read_text("utf-8"))


@pytest.mark.parametrize("name", results.CASES)
def test_the_result_is_the_recorded_one(record, name):
    """The same input gives the same structure as before."""
    change = results.find_change(record[name], results.find_result(name))
    assert not change, ADVICE


def test_the_record_has_all_cases_and_no_others(record):
    """An entry without a case would never be compared."""
    assert list(record) == list(results.CASES)


def move_an_atom(framework):
    """Shift one atom by a hundredth of an angstrom."""
    framework.atoms.positions[7, 1] += 0.01
    return framework


def exchange_atoms(framework):
    """Exchange two hydrogen atoms, and with them the ends of their bonds."""
    a, b = np.flatnonzero(framework.atoms.numbers == 1)[:2]
    framework.atoms.positions[[a, b]] = framework.atoms.positions[[b, a]]
    return framework


def change_a_bond(framework):
    """Give one bond another type."""
    types = ["D", *framework.bond_types[1:]]
    return pm.Framework(framework.atoms, framework.bonds, types, framework.info)


def stretch(framework):
    """Make the cell longer by a hundredth of an angstrom."""
    cell = framework.atoms.cell.array
    cell[2] *= 1 + 0.01 / np.linalg.norm(cell[2])
    framework.atoms.set_cell(cell, scale_atoms=True)
    return framework


@pytest.mark.parametrize(
    "change", [move_an_atom, exchange_atoms, change_a_bond, stretch]
)
def test_a_small_change_is_noticed(change):
    """The few numbers of an entry stand for every atom and bond."""
    database = pm.Database()

    def build():
        """Return a new structure every time."""
        return pm.Builder().build_by_type(
            database.get_topo("pcu"),
            {0: database.get_bb("N16")},
            {(0, 0): database.get_bb("E14")},
        )

    before = results.as_written(results.describe(build()))
    again = results.as_written(results.describe(build()))
    after = results.as_written(results.describe(change(build())))
    assert not results.find_change(before, again)
    assert results.find_change(before, after)
