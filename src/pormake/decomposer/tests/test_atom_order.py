"""Equivalent positions must keep their numbers when calculations differ."""

import numpy as np
import pytest

import pormake as pm
from pormake.decomposer import cif_file
from pormake.decomposer.selection import Problem, merge, select

from .reference_crystals import FOLDER


def rebuilt(name):
    """Build the crystal with all its own blocks."""
    return pm.decompose(FOLDER / f"{name}.cif", ambiguous="accept").build()


def same_order(left, right):
    """Compare by number, including bonds between copies of a block."""
    np.testing.assert_array_equal(left.atoms.numbers, right.atoms.numbers)
    np.testing.assert_allclose(
        left.atoms.positions, right.atoms.positions, rtol=0, atol=1e-6
    )
    np.testing.assert_array_equal(left.bonds, right.bonds)
    np.testing.assert_array_equal(left.bond_images, right.bond_images)


@pytest.mark.parametrize("name", ["SCU-100", "UiO-66", "bio-MOF-1"])
def test_anchor_distances_use_the_same_arithmetic(name, monkeypatch):
    """Dot products of a single vector can differ by one last bit."""
    norm = np.linalg.norm

    def shifted(vector, *args, **kwargs):
        """Model the two roundings of a length computed by a dot product."""
        value = norm(vector, *args, **kwargs)
        if np.shape(vector) == (3,) and not args and "axis" not in kwargs:
            return np.nextafter(value, toward)
        return value

    monkeypatch.setattr(np.linalg, "norm", shifted)
    toward = np.inf
    left = rebuilt(name)
    toward = -np.inf
    same_order(left, rebuilt(name))


@pytest.mark.parametrize(
    "name", ["CFA-7", "MIL-88B-4CH3", "NU-1000", "MOF-177-NH2"]
)
def test_hexagonal_cell_keeps_the_order(name, monkeypatch):
    """The last bit of cos(120 degrees) can change with the math library."""
    convert = cif_file.cellpar_to_cell

    def shifted(values):
        """Change the projection of the second vector by roundoff."""
        cell = convert(values)
        cell[1, 0] += _error
        return cell

    monkeypatch.setattr(cif_file, "cellpar_to_cell", shifted)
    _error = 0.0
    left = rebuilt(name)
    for _error in (1e-14, -1e-14, 1e-12):
        same_order(left, rebuilt(name))


def test_equivalent_zinc_sites_keep_their_priority():
    """One axial site and three off the axis together, as in MOF-177-NH2."""
    problem = Problem(
        np.ones(8),
        clashes=[(0, 1), (0, 2), (1, 5), (2, 5)],
    )
    # The choices are 0 with 5,6,7 or 1 with 2,3,4. The latter has the
    # earlier sites overall, even if we renumber the four orbits.
    for orbits in (
        np.array([0, 1, 2, 2, 2, 3, 3, 3]),
        np.array([0, 2, 3, 3, 3, 1, 1, 1]),
    ):
        chosen, best = select(merge(problem, orbits))
        assert best
        assert np.flatnonzero(chosen[orbits]).tolist() == [1, 2, 3, 4]
