"""Finished frameworks in a larger cell."""

import functools

import numpy as np
import pytest
from net_tools import DATA

import pormake as pm
from pormake.assembly.doubts import measure_contact
from pormake.assembly.framework import bond_images_of
from pormake.assembly.owners import blocks_of


@pytest.fixture(scope="module")
def crystal():
    """Return a function that builds a published crystal from its parts."""

    @functools.cache
    def build(name):
        return pm.decompose(DATA / "crystals" / f"{name}.cif").build()

    return build


def lengths(framework):
    """Return the lengths of all bonds."""
    i, j = framework.bonds.T
    images = bond_images_of(framework) @ framework.atoms.cell.array
    positions = framework.atoms.positions
    return np.linalg.norm(positions[j] + images - positions[i], axis=1)


def away_from(atoms, places):
    """Return how far each atom is from its place, whatever cell that is in."""
    cell = atoms.cell.array
    moves = np.linalg.solve(cell.T, (atoms.positions - places).T).T
    return np.linalg.norm((moves - np.rint(moves)) @ cell, axis=1)


@pytest.mark.parametrize("name", ["ZIF-8", "CPO-27-Mg", "Co-BDP", "COF-320"])
@pytest.mark.parametrize("repeats", [(2, 1, 1), (1, 3, 2), 2])
def test_every_atom_is_there_in_every_cell(crystal, name, repeats):
    """Atoms, bonds and slots are those of the small cell, moved by its vectors."""
    small = crystal(name)
    large = pm.make_supercell(small, repeats)
    n_cells = np.prod(np.broadcast_to(repeats, 3))
    n, n_slots = len(small.atoms), small.info["topology"].n_slots

    # The atoms of a slot are listed as they were, in every cell.
    cells, slots = np.divmod(large.atom_slots, n_slots)
    order = np.lexsort([slots, cells])
    np.testing.assert_array_equal(np.bincount(cells), [n] * n_cells)
    before = np.argsort(small.atom_slots, kind="stable")
    folded = large.atoms[order]
    folded.set_cell(small.atoms.cell)
    expected = np.tile(small.atoms.positions[before], (n_cells, 1))
    assert away_from(folded, expected).max() < 1e-6
    # No two of them lie on the same place, and each is where its block is.
    placed = [
        block.atoms.positions[block.atoms.numbers != 0]
        for entry in large.info["located_bbs"]
        for block in blocks_of(entry)
    ]
    listed = large.atoms[np.argsort(large.atom_slots, kind="stable")]
    assert away_from(listed, np.concatenate(placed)).max() < 1e-6

    np.testing.assert_allclose(
        np.sort(lengths(large)),
        np.sort(np.tile(lengths(small), n_cells)),
        atol=1e-6,
    )
    assert large.info["units"] == small.info["units"] * n_cells
    assert large.info["min_contact"] == pytest.approx(measure_contact(large))


def test_slots_are_those_of_the_larger_net(database, builder):
    """The atoms are listed as if they had been built on ``topology * repeats``.

    A builder moves edges by whole cells, so a slot may lie in another cell.
    """
    net = database.get_topo("fcu")
    bbs = {0: database.get_bb("N419")}
    linkers = {(0, 0): database.get_bb("E14")}
    small = builder.build_by_type(net, bbs, linkers)
    expected = builder.build_by_type(net * (1, 2, 1), bbs, linkers)
    large = pm.make_supercell(small, (1, 2, 1))
    np.testing.assert_array_equal(large.atom_slots, expected.atom_slots)
    for found, wanted in [
        (large.atoms, expected.atoms),
        (large.info["topology"].atoms, expected.info["topology"].atoms),
    ]:
        assert found.numbers.tolist() == wanted.numbers.tolist()
        folded = found.copy()
        folded.set_cell(small.atoms.cell)
        assert away_from(folded, wanted.positions).max() < 1e-3


def test_the_number_of_cells_of_the_net_is_known(database, builder):
    """MOF-5 has eight of them already."""
    small = builder.build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N16")},
        {(0, 0): database.get_bb("E14")},
    )
    assert small.info["supercell"] == (2, 2, 2)
    large = pm.make_supercell(small, (1, 3, 2))
    assert large.info["supercell"] == (2, 6, 4)
    assert large.info["topology"].n_slots == 6 * small.info["topology"].n_slots


def test_blocks_are_known_in_a_larger_cell(crystal):
    """All periods of a rod go together, and only those of one rod."""
    large = pm.make_supercell(crystal("CPO-27-Mg"), (2, 1, 3))
    slot = large.info["units"].index("node1")
    left = pm.remove_blocks(large, slot, None)
    gone = np.setdiff1d(large.atom_slots, left.atom_slots)
    rods = [k for k, u in enumerate(large.info["units"]) if u == "node1"]
    # Two rods in each of the two cells beside each other.
    assert len(rods) == 12
    assert len(gone) == 3
    positions = large.info["topology"].atoms.get_scaled_positions()[gone]
    np.testing.assert_allclose(np.ptp(positions[:, :2], axis=0), 0, atol=1e-6)


def test_constraints_and_the_given_framework(crystal):
    """Numbers of atoms mean something else afterwards."""
    from ase.constraints import FixAtoms

    small = crystal("ZIF-8")
    fixed = pm.make_supercell(small, 1)
    fixed.atoms.set_constraint(FixAtoms([0]))
    before = fixed.atoms.positions.copy()
    large = pm.make_supercell(fixed, (2, 1, 1))
    assert not large.atoms.constraints
    assert fixed.atoms.constraints
    np.testing.assert_array_equal(fixed.atoms.positions, before)
    assert fixed.info["topology"].n_slots == small.info["topology"].n_slots


@pytest.mark.parametrize("repeats", [0, -1, 1.5, (1, 2), (1, 0, 1), "2"])
def test_what_is_no_number_of_cells_is_refused(crystal, repeats):
    with pytest.raises(ValueError, match="repeats must be a whole number"):
        pm.make_supercell(crystal("ZIF-8"), repeats)


def test_atoms_without_a_net_can_be_repeated(crystal, tmp_path):
    """Nobody has to know which block an atom belongs to."""
    known = crystal("ZIF-8")
    stranger = pm.Framework(known.atoms, known.bonds, known.bond_types, {})
    large = pm.make_supercell(stranger, (2, 1, 1))
    assert len(large.atoms) == 2 * len(known.atoms)
    np.testing.assert_allclose(
        np.sort(lengths(large)), np.sort(np.tile(lengths(known), 2)), atol=1e-6
    )
    large.write_cif(tmp_path / "large.cif")
