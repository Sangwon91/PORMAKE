"""The answer must be the same on a computer with other hashes.

In a web browser, Python and the integers of NumPy have 32 bits. Hashes differ from those
with 64 bits there, and so does their order, and two of them are equal more often.
"""

import builtins
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pormake as pm
from pormake.decomposer.comparison import _landmarks
from pormake.decomposer.contents import _fingerprint

CRYSTALS = Path(__file__).parents[2] / "data" / "crystals"


def short(value, _hash=hash):
    """Return a hash of 32 bits."""
    low = _hash(value) & 0xFFFFFFFF
    return low - (1 << 32) if low >> 31 else low


def equal(value):
    """Return the same hash for everything."""
    return 0


@pytest.mark.parametrize("name", ["Cd-CN2", "Co-BDP"])
def test_the_same_atoms_are_compared_first(monkeypatch, name):
    atoms = pm.decompose(CRYSTALS / f"{name}.cif").net.crystal.atoms
    structure = SimpleNamespace(
        numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell.array
    )
    expected = _landmarks(structure, structure)[0]
    for other in (short, equal):
        monkeypatch.setattr(builtins, "hash", other)
        found = _landmarks(structure, structure)[0]
        monkeypatch.undo()
        np.testing.assert_array_equal(found, expected)


def test_isomers_are_different_molecules(equal_hashes):
    names = {}
    marks = [
        _fingerprint([6] * 4, bonds, [1.5] * 3, names)
        for bonds in (
            [(0, 1), (1, 2), (2, 3)],
            [(0, 1), (0, 2), (0, 3)],
            [(1, 3), (0, 2), (3, 0)],
        )
    ]

    assert marks[0] != marks[1]
    assert marks[0] == marks[2]
