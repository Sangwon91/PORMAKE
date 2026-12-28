"""Shared helpers: bond search and the building-block reader."""

import ase
import numpy as np
import pytest

from pormake import utils

WATER = ase.Atoms(
    "OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
)


def bonded_pairs(**kwargs):
    """Return the bonds found in a water molecule as index pairs."""
    first, second, _ = utils.covalent_neighbor_list(WATER, **kwargs)
    return {(int(i), int(j)) for i, j in zip(first, second, strict=True)}


def test_covalent_neighbor_list_finds_each_bond_in_both_directions():
    """Only the two O-H bonds are within the scaled radii."""
    assert bonded_pairs() == {(0, 1), (1, 0), (0, 2), (2, 0)}


@pytest.mark.parametrize(
    ("neglected", "expected"),
    [
        pytest.param({"neglected_indices": [1]}, {(0, 2), (2, 0)}, id="index"),
        pytest.param({"neglected_species": ["H"]}, set(), id="species"),
        pytest.param(
            {"neglected_species": ["O"], "neglected_indices": [1]},
            set(),
            id="both",
        ),
    ],
)
def test_neglected_atoms_form_no_bond(neglected, expected):
    """Indices and species can be excluded, alone or together."""
    assert bonded_pairs(**neglected) == expected


@pytest.mark.parametrize(
    "neglected", [{"neglected_indices": [2]}, {"neglected_species": ["X"]}]
)
def test_a_neglected_atom_inside_the_radius_of_another_has_no_bond(neglected):
    """A connection point is 0.75 angstrom from its carbon atom."""
    atoms = ase.Atoms("OCX", [(-1.2, 0, 0), (0, 0, 0), (0.75, 0, 0)])
    first, second, _ = utils.covalent_neighbor_list(atoms, **neglected)
    assert {*zip(first.tolist(), second.tolist(), strict=True)} == {
        (0, 1),
        (1, 0),
    }


def test_bound_values_moves_only_values_on_the_boundary():
    """Interior coordinates are not touched."""
    np.testing.assert_allclose(
        utils.bound_values(np.array([0.0, 0.5, 1.0])), [1e-4, 0.5, 1 - 1e-4]
    )
    # Whole numbers are coordinates as well.
    np.testing.assert_allclose(
        utils.bound_values(np.array([0, 1])), [1e-4, 1 - 1e-4]
    )


def test_building_block_reader_keeps_its_old_misspelled_name(tmp_path):
    """The typo was public; both names read the same file."""
    path = tmp_path / "CX.xyz"
    path.write_text("2\n\nC 0 0 0 0.5\nX 0.75 0 0\n0 1 S\n")

    atoms = utils.read_building_block_xyz(path)

    assert utils.read_budiling_block_xyz is utils.read_building_block_xyz
    assert atoms.info["name"] == "CX"
    assert atoms.info["cpi"] == [1]
    assert atoms.info["bonds"].tolist() == [[0, 1]]
    assert atoms.info["bond_types"] == ["S"]
    assert atoms.get_initial_charges().tolist() == [0.5, 0.0]
