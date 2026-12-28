"""What describes no structure is named in the message."""

import numpy as np
import pytest

from pormake.platform.input_checks import (
    check_positions,
    check_type,
    read_bonds,
    read_turn,
)


def test_a_long_argument_does_not_fill_the_screen():
    """Someone may pass thousands of numbers."""
    with pytest.raises(TypeError) as caught:
        check_type([*range(10_000)], str, "a net")
    assert str(caught.value).startswith("pass a net, not list [0, 1, 2")
    assert len(str(caught.value)) < 100


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_the_atom_without_a_position_is_named(value):
    """One bad coordinate of one atom is enough."""
    positions = np.zeros((4, 3))
    check_positions(positions, "block")
    positions[2, 1] = value
    with pytest.raises(ValueError, match="block: atom 2 has no position"):
        check_positions(positions, "block")


def test_nothing_consists_of_no_atoms():
    """A search among them would end in an error of NumPy."""
    with pytest.raises(ValueError, match="block has no atoms"):
        check_positions(np.zeros((0, 3)), "block")


@pytest.mark.parametrize("pair", [(0, 4), (4, 0), (-1, 2), (2, -4)])
def test_the_bond_of_an_atom_that_does_not_exist_is_named(pair):
    """NumPy would count a negative number from the end."""
    with pytest.raises(ValueError, match=r"bond 1 joins .*from 0 to 3\. Do x"):
        read_bonds([(0, 3), pair], 4, "block", "Do x")


@pytest.mark.parametrize("bonds", [[0, 1], [[0, 1, 2]], [[0.0, 1.0]], ["ab"]])
def test_bonds_that_are_no_pairs_of_integers_are_refused(bonds):
    """Six numbers in rows of three are not three bonds."""
    with pytest.raises(ValueError, match="pairs of atom indices"):
        read_bonds(bonds, 4, "block")


@pytest.mark.parametrize(
    "matrix",
    [2.0, "turn", [None], np.eye(2), 2 * np.eye(3), np.full((3, 3), np.nan)],
)
def test_a_matrix_that_would_stretch_a_block_is_no_turn(matrix):
    """The bonds of the block would have other lengths afterwards."""
    with pytest.raises(ValueError, match="must be an orthogonal matrix"):
        read_turn(matrix)


def test_rotations_and_reflections_are_turns():
    """Nested lists do as well as an array."""
    mirror = [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
    assert read_turn(mirror).tolist() == mirror


def test_bonds_come_back_as_an_array_of_pairs():
    """An empty list has no type and no second dimension of its own."""
    assert read_bonds([], 0, "block").shape == (0, 2)
    found = read_bonds([(0, 1), (1, 1)], 2, "block")
    assert found.tolist() == [[0, 1], [1, 1]]
    assert np.issubdtype(found.dtype, np.integer)
