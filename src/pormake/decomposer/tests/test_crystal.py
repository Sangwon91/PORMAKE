"""Atoms and bonds as they are read from files and structures."""

import re
import tempfile

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.decomposer import DecompositionError, decompose
from pormake.decomposer.crystal import read_crystal

BOND_TYPES = "_ccdc_geom_bond_type"


@pytest.fixture(scope="module")
def framework():
    """A cubic net of zinc oxide clusters and biphenyl linkers."""
    database = pm.Database(download=False)
    return pm.Builder().build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N16")},
        {(0, 0): database.get_bb("E1")},
        max_enlarged_atoms=0,
    )


@pytest.fixture
def edited(framework, tmp_path):
    """Write the framework with some lines of its list of bonds changed."""

    def write(change):
        path = tmp_path / "built.cif"
        framework.write_cif(path)
        head, bonds = path.read_text().split(BOND_TYPES + "\n")
        lines = [line for line in bonds.splitlines() if line.strip()]
        path.write_text(
            head + BOND_TYPES + "\n" + "\n".join(change(lines)) + "\n"
        )
        return path

    return write


def elements(line):
    """Return the elements at the two ends of a bond in a file."""
    return tuple(sorted(re.sub(r"\d", "", x) for x in line.split()[:2]))


def without_first(pair):
    """Leave out the first bond between two elements."""

    def change(lines):
        k = next(k for k, x in enumerate(lines) if elements(x) == pair)
        return lines[:k] + lines[k + 1 :]

    return change


# --- Bonds of a file ----------------------------------------------------------


def test_complete_list_of_bonds_is_taken_without_a_word(edited):
    crystal = read_crystal(edited(lambda lines: lines))

    assert crystal.bond_types is not None
    assert crystal.warnings == []


@pytest.mark.parametrize("pair", [("C", "C"), ("O", "Zn"), ("C", "H")])
def test_bond_that_a_list_lacks_is_added(edited, framework, pair):
    parts = decompose(edited(without_first(pair)))

    assert len(parts.crystal.bonds) == len(framework.bonds)
    assert [(u.known_as, u.count) for u in parts.units] == [
        ("N16", 1),
        ("E1", 3),
    ]
    assert parts.net.name == "pcu"
    (warning,) = parts.crystal.warnings
    a, b = re.search(
        r"no bond between ([A-Za-z]+)\d+ and ([A-Za-z]+)\d+", warning
    ).groups()
    assert {a, b} == set(pair)


def test_list_that_was_asked_for_is_used_as_it_is(edited, framework):
    path = edited(without_first(("C", "C")))
    crystal = read_crystal(path, bonds="file")

    assert len(crystal.bonds) == len(framework.bonds) - 1
    assert "no bond between" in crystal.warnings[0]


def test_bond_that_is_too_long_is_kept_with_a_warning(edited, framework):
    """Joints of a structure that was built can be stretched."""
    atoms = framework.atoms
    carbon = np.flatnonzero(atoms.numbers == 6)
    gaps = atoms.get_all_distances()[np.ix_(carbon, carbon)]
    a, b = np.argwhere((gaps > 2.7) & (gaps < 3.0))[0]
    length = gaps[a, b]
    names = f"C{carbon[a]}", f"C{carbon[b]}"
    line = f"{names[0]} {names[1]} {length:.3f} . S"
    crystal = read_crystal(edited(lambda lines: [*lines, line]))

    assert len(crystal.bonds) == len(framework.bonds) + 1
    (warning,) = crystal.warnings
    assert all(name in warning for name in names)


def test_atoms_that_collide_are_not_bonded():
    """The other oxygen atoms of this block touch the linkers on this net."""
    database = pm.Database(download=False)
    framework = pm.Builder().build_by_type(
        database.get_topo("bcu"),
        {0: database.get_bb("N138")},
        {(0, 0): database.get_bb("E15")},
        settle=False,
        max_enlarged_atoms=0,
    )
    with tempfile.TemporaryDirectory() as folder:
        framework.write_cif(f"{folder}/built.cif")
        parts = decompose(f"{folder}/built.cif")

    assert [u.known_as for u in parts.units] == ["N138", "E15"]
    (warning,) = parts.crystal.warnings
    assert "not treated as bonded" in warning


# --- Atoms that cannot be there together --------------------------------------


def test_atom_given_twice_counts_once(framework):
    atoms = framework.atoms.copy()
    k = int(np.flatnonzero(atoms.numbers == 6)[-1])
    twin = ase.Atoms("C", positions=[atoms.positions[k] + (0.05, 0, 0)])
    parts = decompose(atoms + twin)

    assert len(parts.crystal.atoms) == len(atoms)
    assert [u.known_as for u in parts.units] == ["N16", "E1"]
    (left_out,) = parts.set_aside
    assert "same place" in left_out.reason


def test_structure_given_twice_counts_once(framework):
    atoms = framework.atoms
    parts = decompose(atoms + atoms)

    assert len(parts.crystal.atoms) == len(atoms)
    assert [u.known_as for u in parts.units] == ["N16", "E1"]


def test_one_of_two_linkers_in_one_place_is_left_out(framework):
    """As in a file that lists both positions of a ring in full."""
    atoms = framework.atoms.copy()
    first = next(
        list(fragment.atoms)
        for fragment in decompose(atoms).net.network.part.fragments
        if len(fragment.atoms) == 30
    )
    copy = atoms[first]
    copy.positions = atoms.get_distances(first[0], first, mic=True, vector=True)
    copy.positions += atoms.positions[first[0]]
    axis = np.linalg.svd(copy.positions - copy.positions.mean(axis=0))[2][0]
    copy.rotate(50, axis, center=copy.positions.mean(axis=0))

    parts = decompose(atoms + copy)
    assert [(u.known_as, u.count) for u in parts.units] == [
        ("N16", 1),
        ("E1", 3),
    ]
    assert any("both positions" in warning for warning in parts.warnings)


def test_atoms_that_cannot_be_there_together_are_refused(framework):
    atoms = framework.atoms.copy()
    k = int(np.flatnonzero(atoms.numbers == 6)[-1])
    strays = ase.Atoms(
        "CNO", positions=atoms.positions[k] + 0.75 * np.eye(3), pbc=True
    )

    with pytest.raises(DecompositionError, match="does not tell which atoms"):
        decompose(atoms + strays)


def test_atoms_stay_where_they_are(framework):
    atoms = framework.atoms.copy()
    atoms.positions += atoms.cell[0] * 3
    crystal = read_crystal(atoms)

    np.testing.assert_allclose(crystal.atoms.positions, atoms.positions)
    assert crystal.warnings == []


@pytest.mark.parametrize("source", [None, 5, [ase.Atoms("H")]])
def test_what_is_no_crystal_is_refused(source):
    text = f"a crystal is read from .* not from {type(source).__name__}"
    with pytest.raises(TypeError, match=text):
        read_crystal(source)


def test_a_cell_without_atoms_is_refused():
    """What is left of a crystal after a wrong selection of its atoms."""
    with pytest.raises(DecompositionError, match="has no atoms"):
        read_crystal(ase.Atoms(cell=[5.0] * 3, pbc=True))


def test_a_wrong_choice_of_bonds_is_refused():
    with pytest.raises(ValueError, match="bonds must be one of"):
        read_crystal(ase.Atoms("H"), bonds="none")
