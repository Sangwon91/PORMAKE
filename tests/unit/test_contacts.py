import ase
import numpy as np
import pytest

from pormake.contacts import (
    CLASH_FRACTION,
    atoms_within,
    clash_radii,
    overlap,
    total_overlap,
)

SKEWED_CELL = np.array([[6.0, 0.0, 0.0], [2.5, 5.0, 0.0], [-1.0, 1.5, 7.0]])


def test_radii_of_two_atoms_add_up_to_the_smallest_tolerated_distance():
    # Bondi radii: H 1.20, O 1.52 angstrom.
    radii = clash_radii(np.array([1, 8]))
    assert radii.sum() == pytest.approx(CLASH_FRACTION * (1.20 + 1.52))


def test_metals_without_tabulated_radius_still_get_one():
    assert np.isfinite(clash_radii(np.array([40, 72]))).all()


@pytest.mark.parametrize("radius", [2.0, 6.0, 11.0])
def test_atoms_within_finds_every_periodic_image(radius):
    rng = np.random.default_rng(0)
    positions = rng.uniform(-1, 2, (12, 3)) @ SKEWED_CELL
    center = np.array([3.0, -8.0, 1.0])

    indices, images = atoms_within(center, radius, positions, SKEWED_CELL)

    shifts = np.stack(np.meshgrid(*[np.arange(-7, 8)] * 3), -1).reshape(-1, 3)
    everything = positions + (shifts @ SKEWED_CELL)[:, np.newaxis]
    distances = np.linalg.norm(everything - center, axis=-1)
    expected = np.sort(distances[distances < radius])
    np.testing.assert_allclose(
        np.sort(np.linalg.norm(images - center, axis=1)), expected
    )
    # Every hit is an image of the atom it claims to be.
    offsets = (images - positions[indices]) @ np.linalg.inv(SKEWED_CELL)
    np.testing.assert_allclose(offsets, np.rint(offsets), atol=1e-9)


def test_overlap_grows_with_penetration_and_vanishes_at_the_limit():
    others, radii = np.zeros((1, 3)), np.array([1.0])
    points = np.array([[[d, 0.0, 0.0]] for d in (2.5, 2.0, 1.5, 0.5)])
    values = overlap(points, radii, others, radii)
    np.testing.assert_allclose(values, [0, 0, 0.25**2, 0.75**2])


def test_overlap_skips_ignored_pairs():
    points = np.zeros((1, 3))
    others = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
    radii, other_radii = np.array([1.0]), np.array([1.0, 1.0])
    ignored = np.array([[True, False]])
    one = overlap(points, radii, others[1:], other_radii[1:])
    assert overlap(points, radii, others, other_radii, ignored) == one


def test_total_overlap_ignores_bonds_and_angles_but_not_further_atoms():
    # A chain 0-1-2-3 whose last atom is bent back over the first one.
    atoms = ase.Atoms(
        "C4", [[1.5 * n, 0, 0] for n in range(4)], cell=[20] * 3, pbc=True
    )
    atoms.positions[3] = [0.5, 1.0, 0.0]
    chain = np.array([[0, 1], [1, 2], [2, 3]])

    limit = 2 * CLASH_FRACTION * 1.70
    expected = (1 - np.hypot(0.5, 1.0) / limit) ** 2
    assert total_overlap(atoms, chain) == pytest.approx(expected)
    # Once 0 and 3 are bonded as well, every pair is a bond or an angle.
    ring = np.vstack([chain, [[0, 3]]])
    assert total_overlap(atoms, ring) == 0


def test_total_overlap_sees_periodic_images():
    atoms = ase.Atoms(
        "He2", [[0.2, 5, 5], [9.8, 5, 5]], cell=[10] * 3, pbc=True
    )
    limit = 2 * CLASH_FRACTION * 1.40
    expected = (1 - 0.4 / limit) ** 2
    no_bonds = np.zeros((0, 2), dtype=int)
    assert total_overlap(atoms, no_bonds) == pytest.approx(expected)
