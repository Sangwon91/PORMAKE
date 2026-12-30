import tracemalloc

import ase
import numpy as np
import pytest
from ase.neighborlist import neighbor_list

from pormake.assembly.contacts import (
    CLASH_FRACTION,
    clash_radii,
    closest_contact,
    has_room,
    row_codes,
    total_overlap,
    touching_batches,
    touching_pairs,
)


def test_radii_of_two_atoms_add_up_to_the_smallest_tolerated_distance():
    # Bondi radii: H 1.20, O 1.52 angstrom.
    radii = clash_radii(np.array([1, 8]))
    assert radii.sum() == pytest.approx(CLASH_FRACTION * (1.20 + 1.52))


def test_metals_without_tabulated_radius_still_get_one():
    assert np.isfinite(clash_radii(np.array([40, 72]))).all()


def test_total_overlap_ignores_bonds_and_angles_but_not_further_atoms():
    # A chain 0-1-2-3 whose last atom is bent back over the first one.
    atoms = ase.Atoms(
        "C4", [[1.5 * n, 0, 0] for n in range(4)], cell=[20] * 3, pbc=True
    )
    atoms.positions[3] = [0.5, 1.0, 0.0]
    chain = np.array([[0, 1], [1, 2], [2, 3]])

    limit = 2 * CLASH_FRACTION * 1.70
    expected = (1 - np.hypot(0.5, 1.0) / limit) ** 2
    home = np.zeros((3, 3), dtype=int)
    assert total_overlap(atoms, chain, home) == pytest.approx(expected)
    # Once 0 and 3 are bonded as well, every pair is a bond or an angle.
    ring = np.vstack([chain, [[0, 3]]])
    assert total_overlap(atoms, ring, np.zeros((4, 3), dtype=int)) == 0


def test_total_overlap_sees_periodic_images():
    atoms = ase.Atoms(
        "He2", [[0.2, 5, 5], [9.8, 5, 5]], cell=[10] * 3, pbc=True
    )
    limit = 2 * CLASH_FRACTION * 1.40
    expected = (1 - 0.4 / limit) ** 2
    no_bonds = np.zeros((0, 2), dtype=int)
    no_images = np.zeros((0, 3), dtype=int)
    assert total_overlap(atoms, no_bonds, no_images) == pytest.approx(expected)


@pytest.mark.parametrize("repeats", [1, 2, 3])
def test_total_overlap_per_cell_does_not_depend_on_the_cell(repeats):
    """Bonded atoms may still touch other images of each other.

    Each F2 molecule lies along the chain, 1.4 angstrom from the next one.
    """
    atoms = ase.Atoms(
        "F2", [[0, 0, 0], [1.42, 0, 0]], cell=[2.82, 9, 9], pbc=True
    ).repeat((repeats, 1, 1))
    bonds = np.arange(2 * repeats).reshape(-1, 2)
    images = np.zeros((repeats, 3), dtype=int)

    limit = 2 * CLASH_FRACTION * 1.47
    expected = (1 - 1.40 / limit) ** 2
    overlap = total_overlap(atoms, bonds, images)
    assert overlap / repeats == pytest.approx(expected)

    # Bonded across the face as well, all contacts are bonds or angles.
    chain = np.arange(2 * repeats)
    bonds = np.stack([chain, np.roll(chain, -1)], axis=1)
    images = np.zeros((2 * repeats, 3), dtype=int)
    images[-1, 0] = 1
    assert total_overlap(atoms, bonds, images) == 0


def test_total_overlap_knows_the_image_at_the_end_of_a_bond():
    """The angle at an atom on the face of the cell spans two images."""
    atoms = ase.Atoms(
        "CO2", [[0, 0, 0], [1.1, 0, 0], [8.9, 0, 0]], cell=[10] * 3, pbc=True
    )
    bonds = np.array([[0, 1], [2, 0]])
    assert total_overlap(atoms, bonds, [[0, 0, 0], [1, 0, 0]]) == 0
    assert total_overlap(atoms, bonds, [[0, 0, 0], [0, 0, 0]]) > 0

    # The same molecule in one piece, partly outside the cell.
    atoms.positions[2, 0] -= 10
    assert total_overlap(atoms, bonds, [[0, 0, 0], [0, 0, 0]]) == 0


@pytest.mark.parametrize(
    ("cell", "n_atoms", "enough"),
    [
        (np.diag([10.0, 10.0, 10.0]), 100, True),
        # Diamond, primitive cell: planes 2.06 angstrom apart.
        (3.567 / 2 * (1 - np.eye(3)), 2, True),
        (np.diag([10.0, 10.0, 10.0]), 400, False),
        (np.diag([30.0, 30.0, 1.7]), 10, False),
        # Long vectors do not help if they lie in one plane.
        (np.array([[20.0, 0, 0], [0, 20.0, 0], [10.0, 10.0, 0.5]]), 10, False),
        (np.zeros((3, 3)), 1, False),
    ],
)
def test_room_in_a_cell(cell, n_atoms, enough):
    assert has_room(n_atoms, cell) == enough


def test_the_description_of_a_lattice_says_nothing_about_its_room():
    """The planes of a skewed cell are close to each other, but its atoms are not."""
    atoms = ase.Atoms("HeO", [[0, 0, 0], [2.0, 0, 0]], cell=[8] * 3, pbc=True)
    expected = closest_contact(atoms, NO_BONDS, NO_IMAGES)
    skewed = np.array([[1, 0, 0], [7, 1, 0], [5, -9, 1]]) @ atoms.cell.array
    assert has_room(len(atoms), skewed)
    atoms.set_cell(skewed)
    contact = closest_contact(atoms, NO_BONDS, NO_IMAGES)
    assert contact == pytest.approx(expected) == pytest.approx(2.0 / 2.92)


def test_collapsed_cell_is_not_searched(monkeypatch):
    """The number of neighbors is unlimited there, and so is the memory."""

    def search(*args, **kwargs):
        pytest.fail("searched for contacts")

    monkeypatch.setattr("pormake.assembly.contacts.cKDTree", search)
    atoms = ase.Atoms("C2", np.zeros((2, 3)), cell=[9, 9, 0.24], pbc=True)
    assert total_overlap(atoms, [[0, 1]], [[0, 0, 0]]) == np.inf


@pytest.mark.parametrize("seed", range(5))
def test_all_contacts_are_found_in_skewed_cells(seed):
    """Atoms may lie outside the cell and touch several images of others."""
    rng = np.random.default_rng(seed)
    cell = 4 * np.eye(3) + rng.uniform(-1.5, 1.5, (3, 3))
    atoms = ase.Atoms(
        "CCuHOZn", rng.uniform(-9, 9, (5, 3)), cell=cell, pbc=True
    )
    assert has_room(5, cell)
    radii = clash_radii(atoms.numbers)
    first, second, distances = neighbor_list("ijd", atoms, radii)
    expected = (1 - distances / (radii[first] + radii[second])) ** 2
    overlap = total_overlap(
        atoms, np.zeros((0, 2), dtype=int), np.zeros((0, 3), dtype=int)
    )
    assert len(first) > 5
    assert overlap == pytest.approx(expected.sum() / 2)


@pytest.mark.parametrize("once", [False, True])
def test_batches_keep_every_image_in_a_skew_cell(once):
    """Compare with ASE, including the images of atoms outside the cell."""
    rng = np.random.default_rng(48)
    for _ in range(5):
        cell = 4 * np.eye(3) + rng.uniform(-1, 1, (3, 3))
        atoms = ase.Atoms(
            "CCuHOZn", rng.uniform(-9, 9, (5, 3)), cell=cell, pbc=True
        )
        radii = clash_radii(atoms.numbers)
        expected = np.column_stack(neighbor_list("ijS", atoms, radii))
        found = []
        for i, j, _, shifts in touching_batches(
            atoms.positions, cell, radii, once=once, max_images=13, max_pairs=23
        ):
            found.extend(np.column_stack([i, j, shifts]).tolist())
            if once:
                found.extend(np.column_stack([j, i, -shifts]).tolist())
        assert sorted(found) == sorted(expected.tolist())


@pytest.mark.parametrize("seed", range(8))
def test_each_contact_can_be_listed_once(seed):
    rng = np.random.default_rng(seed)
    cell = 4 * np.eye(3) + rng.normal(size=(3, 3))
    positions = 6 * rng.normal(size=(12, 3))
    radii = rng.uniform(0.5, 1.6, size=12)

    def pairs(**options):
        first, second, _, images = touching_pairs(
            positions, cell, radii, **options
        )
        return [*map(tuple, np.column_stack([first, second, images]).tolist())]

    once = pairs(once=True)
    back = [(j, i, -a, -b, -c) for i, j, a, b, c in once]
    assert once
    assert sorted(once + back) == sorted(pairs())


def test_one_axis_can_exceed_the_range_of_browser_indices(monkeypatch):
    # A cubic lattice described by an extremely skew basis. Only ask for
    # the first batch, which includes the two coincident centers.
    cell = 8 * np.eye(3)
    cell[2, 0] = 8 * 2**34
    positions = np.array([[0.0, 0, 0], [8 * 2**32, 0, 0]])
    arange = np.arange

    def bounded(*args, **kwargs):
        assert abs(args[1] - args[0] if len(args) > 1 else args[0]) <= 8
        return arange(*args, **kwargs)

    monkeypatch.setattr(np, "arange", bounded)
    batches = touching_batches(
        positions, cell, np.ones(2), max_images=8, max_pairs=16
    )
    first, second, distances, images = next(batches)
    rows = sorted(zip(first, second, distances, images.tolist(), strict=True))
    assert rows == [(0, 1, 0, [-(2**32), 0, 0]), (1, 0, 0, [2**32, 0, 0])]


@pytest.mark.parametrize(
    "distance", [np.nextafter(2.0, 0), 2.0, np.nextafter(2.0, 3)]
)
def test_only_strict_overlap_counts_in_batches(distance):
    positions = np.array([[0.0, 0, 0], [distance, 0, 0]])
    batches = touching_batches(
        positions, 8 * np.eye(3), np.ones(2), max_images=1, max_pairs=1
    )
    found = sorted(
        (i, j, d)
        for first, second, distances, _ in batches
        for i, j, d in zip(first, second, distances, strict=True)
    )
    expected = [(0, 1, distance), (1, 0, distance)] if distance < 2 else []
    assert found == expected


def test_contacts_in_a_large_cell_include_neighbors_across_a_face():
    """One pair lies inside, another straddles a periodic face."""
    cell = 50 * np.eye(3)
    positions = np.array(
        [[10, 10, 10], [11, 10, 10], [0.5, 20, 25], [49.5, 20, 25]]
    )
    i, j, distances, images = touching_pairs(
        positions, cell, np.ones(4), once=True
    )
    assert sorted(zip(i, j, strict=True)) == [(0, 1), (3, 2)]
    np.testing.assert_allclose(distances, 1.0)
    np.testing.assert_allclose(
        positions[j] - positions[i] + images @ cell, [[1, 0, 0], [1, 0, 0]]
    )


def test_empty_space_costs_no_memory():
    """Large frameworks have few atoms in much space."""
    pair = ase.Atoms("C2", [[0, 0, 0], [0, 0, 2]], cell=[300] * 3, pbc=True)
    tracemalloc.start()
    try:
        overlap = total_overlap(
            pair, np.zeros((0, 2), dtype=int), np.zeros((0, 3), dtype=int)
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert overlap > 0
    assert peak < 10e6


NO_BONDS = np.zeros((0, 2), dtype=int)
NO_IMAGES = np.zeros((0, 3), dtype=int)


def test_closest_contact_is_a_fraction_of_the_van_der_waals_distance():
    # Bondi radii: He 1.40, O 1.52 angstrom.
    atoms = ase.Atoms(
        "HeOHe", [[0, 0, 0], [2.0, 0, 0], [6, 0, 0]], cell=[20] * 3, pbc=True
    )
    contact = closest_contact(atoms, NO_BONDS, NO_IMAGES)
    assert contact == pytest.approx(2.0 / 2.92)
    # Atoms at most two bonds apart do not count.
    contact = closest_contact(atoms, [[0, 1]], [[0, 0, 0]])
    assert contact == 1.0


def test_atoms_of_one_block_are_no_contacts_but_its_copies_are():
    """A block can be two molecules that touch, like a pair of acids."""
    atoms = ase.Atoms(
        "He2", [[0, 5, 5], [1.6, 5, 5]], cell=[3.0, 20, 20], pbc=True
    )
    arguments = atoms, NO_BONDS, NO_IMAGES
    assert closest_contact(*arguments, blocks=[0, 1]) == pytest.approx(
        1.4 / 2.8
    )
    # What remains is each atom with the next copy of the other one.
    assert closest_contact(*arguments, blocks=[0, 0]) == pytest.approx(
        1.4 / 2.8
    )
    atoms.set_cell([20, 20, 20])
    assert closest_contact(*arguments, blocks=[0, 1]) == pytest.approx(
        1.6 / 2.8
    )
    assert closest_contact(*arguments, blocks=[0, 0]) == 1.0
    assert total_overlap(*arguments, blocks=[0, 1]) > 0
    assert total_overlap(*arguments, blocks=[0, 0]) == 0


def test_crushed_cell_has_no_contact_to_measure():
    atoms = ase.Atoms("He2", [[0, 0, 0], [0.5, 0, 0]], cell=[1] * 3, pbc=True)
    assert closest_contact(atoms, NO_BONDS, NO_IMAGES) == 0.0


def test_blocks_without_any_contact_are_as_far_apart_as_can_be():
    """Nothing is left to compare if all atoms belong to one block."""
    atoms = ase.Atoms("CO", [[5, 5, 5], [5, 5, 7]], cell=[30] * 3, pbc=True)
    no_bonds = np.empty((0, 2), dtype=int), np.empty((0, 3), dtype=int)
    assert closest_contact(atoms, *no_bonds) < 1
    assert closest_contact(atoms, *no_bonds, blocks=[0, 0]) == 1
    assert total_overlap(atoms, *no_bonds, blocks=[0, 0]) == 0


def test_single_atom_has_no_contact():
    atoms = ase.Atoms("Ar", cell=[20.0] * 3, pbc=True)
    assert total_overlap(atoms, [], []) == 0.0
    assert closest_contact(atoms, [], []) == 1.0


def test_rows_have_distinct_codes_with_short_integers():
    # Two atoms out of 100,000 and a lattice translation.
    rows = np.array(
        [[0, 0, 0, 0, 0], [99_999, 99_999, 2, 2, 2], [99_999, 99_998, 2, 2, 2]]
    )

    codes = row_codes(rows)

    assert len(set(codes.tolist())) == len(rows)
    # The default integers of a web browser have 32 bits.
    np.testing.assert_array_equal(row_codes(rows.astype(np.int32)), codes)
