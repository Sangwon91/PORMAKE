"""The operations of placed atoms, compared with those that spglib finds."""

import numpy as np
import pytest
import spglib
from ase.spacegroup import crystal

from pormake.assembly.atom_symmetry import PlacedAtoms, atom_kinds

GENERAL = [(0.11, 0.23, 0.37), (0.31, 0.07, 0.19)]


def placed(atoms):
    return PlacedAtoms(atoms.positions, atoms.cell[:], atoms.numbers)


def make(space_group, cell, basis=GENERAL):
    return crystal(["C", "N"], basis, spacegroup=space_group, cellpar=cell)


CRYSTALS = [
    (1, (9, 10, 11, 80, 95, 103)),
    (2, (9, 10, 11, 80, 95, 103)),
    (15, (15, 14, 16, 90, 105, 90)),
    (76, (12, 12, 15, 90, 90, 90)),
    (163, (15, 15, 17, 90, 90, 120)),
    (167, (22, 22, 24, 90, 90, 120)),
    (217, (24, 24, 24, 90, 90, 90)),
]


@pytest.mark.parametrize(("space_group", "cell"), CRYSTALS)
def test_the_group_is_that_of_the_crystal(space_group, cell):
    atoms = make(space_group, cell)
    group = placed(atoms).symmetry(np.arange(len(atoms)))
    data = spglib.get_symmetry(
        (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers), 1e-3
    )
    assert group.order == len(data["rotations"])
    # Every operation leads each atom to where another one is.
    ops = group.operations
    x = atoms.get_scaled_positions()
    for element, images in enumerate(group.slot_permutations):
        p, t = divmod(element, group.n_t)
        moved = x @ ops.rotations[p].T + ops.offsets[p] + ops.translations[t]
        away = moved - x[images]
        np.testing.assert_allclose(away, np.rint(away), atol=1e-6)


def test_atoms_that_stay_tell_how_many_are_different():
    """Some are on axes and planes here."""
    basis = [(0.0, 0.0, 0.0), (0.12, 0.12, 0.3)]
    atoms = make(217, (20, 20, 20, 90, 90, 90), basis)
    atoms_placed = placed(atoms)
    group = atoms_placed.symmetry(np.arange(len(atoms)))
    n_different = len(np.unique(group.slot_permutations.min(axis=0)))
    assert atoms_placed.count_fixed(group).mean() == n_different == 2


def test_the_smallest_cell():
    """It has threefold axes that a long cell does not have."""
    atoms = make(217, (24, 24, 24, 90, 90, 90))
    long = atoms.repeat((1, 1, 3))
    everything = np.arange(len(long))
    # The point group is -42m, and there are six lattice points.
    assert placed(long).symmetry(everything).order == 8 * 6
    cell, first = placed(long).primitive()
    assert abs(np.linalg.det(cell)) == pytest.approx(24**3 / 2)
    kept = np.unique(first)
    assert len(kept) == len(atoms) / 2
    small = PlacedAtoms(long.positions[kept], cell, long.numbers[kept])
    assert small.symmetry(np.arange(len(kept))).order == 24


@pytest.mark.parametrize(("error", "order"), [(0.02, 48), (0.3, 1)])
def test_small_errors_are_tolerated(error, order):
    atoms = make(217, (24, 24, 24, 90, 90, 90))
    rng = np.random.default_rng(0)
    steps = rng.normal(size=atoms.positions.shape)
    steps /= np.linalg.norm(steps, axis=1)[:, None]
    atoms.positions += error * steps
    found = placed(atoms).symmetry(np.arange(len(atoms)))
    assert found.order == order


@pytest.mark.parametrize("apart", [0.001, 0.01, 0.05, 0.09, 0.15])
def test_two_atoms_in_almost_one_place(apart):
    """A metal site that is split in two. The search for translations did not end."""
    atoms = make(215, (24, 24, 24, 90, 90, 90))
    pair = [[0, 0, 0], [apart, 0, 0]]
    positions = np.concatenate([atoms.positions, pair])
    numbers = np.append(atoms.numbers, [30, 30])
    split = PlacedAtoms(positions, atoms.cell[:], numbers)
    cell, _ = split.primitive()
    assert abs(np.linalg.det(cell)) == pytest.approx(24**3)
    # The twofold axes and mirror planes of the line through both.
    assert split.symmetry(np.arange(len(positions))).order == 4


def test_one_kind_of_atom_is_not_mapped_to_another():
    cell = 5 * np.eye(3)
    positions = np.array([[0.0, 0.0, 0.0], [2.5, 2.5, 2.5]])
    one = np.array([0])
    for kinds, n_cells in (([6, 6], 2), ([6, 7], 1)):
        atoms = PlacedAtoms(positions, cell, np.array(kinds))
        kept = np.unique(atoms.primitive().first)
        assert len(kept) == 2 / n_cells
    assert atoms.symmetry(one).order == 48


def test_kinds_of_atoms_follow_the_bonds(database):
    """They are the same in two blocks, and for equivalent atoms of one."""
    names = "E_2-methylimidazolate", "E_imidazolate"
    methyl, plain = blocks = [database.get_bb(name) for name in names]
    kinds = atom_kinds(blocks)
    assert [len(kind) for kind in kinds] == [methyl.n_atoms, plain.n_atoms]
    hydrogen = kinds[0][[8, 9, 10]]
    assert len(set(hydrogen)) == 1
    # Those of the ring are others.
    ring = np.flatnonzero(methyl.atoms.numbers == 1)[:-3]
    assert not set(kinds[0][ring]) & set(hydrogen)
    alone = atom_kinds([plain])[0]
    for kind in (kinds[1], alone):
        same = kind[:, None] == kind
        np.testing.assert_array_equal(same, alone[:, None] == alone)
