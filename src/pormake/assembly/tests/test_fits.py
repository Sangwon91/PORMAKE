from itertools import permutations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake
from pormake.assembly.fits import (
    MIN_MIRROR_GAIN,
    good_fits,
    is_achiral,
    mirror_gain,
)

OCTAHEDRON = np.vstack([np.eye(3), -np.eye(3)])
TETRAHEDRON = (
    np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 3**0.5
)
SQUARE = OCTAHEDRON[[0, 1, 3, 4]]
TRIANGLE = np.array(
    [[np.cos(a), np.sin(a), 0] for a in np.radians([0, 120, 240])]
)
PRISM = np.vstack([np.add(TRIANGLE, [0, 0, h]) for h in (0.8, -0.8)])
PRISM /= np.linalg.norm(PRISM, axis=1, keepdims=True)
SHAPES = {
    "triangle": TRIANGLE,
    "tetrahedron": TETRAHEDRON,
    "square": SQUARE,
    "octahedron": OCTAHEDRON,
    "prism": PRISM,
}


def brute_force_fits(target, points):
    """Return the RMSD of every permutation, best rotation included."""
    rmsds = {}
    for order in permutations(range(len(points))):
        _, rssd = Rotation.align_vectors(target, points[list(order)])
        rmsds[order] = rssd / np.sqrt(len(points))
    return rmsds


@pytest.mark.filterwarnings("ignore:Optimal rotation")
@pytest.mark.parametrize("noise", [0.0, 0.05])
@pytest.mark.parametrize("shape", SHAPES)
def test_good_fits_finds_all_that_brute_force_finds(shape, noise):
    rng = np.random.default_rng(1)
    target = SHAPES[shape]
    points = target + noise * rng.normal(size=target.shape)
    points = Rotation.random(None, 2).apply(points)[
        rng.permutation(len(target))
    ]

    rmsds = brute_force_fits(target, points)
    best = min(rmsds.values())
    limit = max(1.01 * best, best + 1e-3)
    expected = {order for order, rmsd in rmsds.items() if rmsd < limit}

    fits = good_fits(target, points)
    assert {tuple(fit.permutation) for fit in fits} == expected
    for fit in fits:
        assert fit.rmsd == pytest.approx(
            rmsds[tuple(fit.permutation)], abs=1e-6
        )


def test_good_fits_puts_the_mirror_image_last_and_only_on_request():
    assert not any(fit.mirrored for fit in good_fits(PRISM, PRISM))
    hands = [f.mirrored for f in good_fits(PRISM, PRISM, gain=0)]
    assert hands == [False] * 6 + [True] * 6


def test_good_fits_drops_the_hand_that_fits_worse():
    """Four directions without any symmetry fit in one hand only."""
    points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.8, 0.6, 0]])
    for target, hand in ((points, False), (-points, True)):
        (fit,) = good_fits(target, points, gain=0)
        assert tuple(fit.permutation) == (0, 1, 2, 3)
        assert fit.mirrored == hand


def test_ideal_cluster_equals_its_mirror_image(database):
    assert is_achiral(database.get_bb("N16"))


def test_ring_with_rotated_groups_equals_its_mirror_image(database):
    assert is_achiral(database.get_bb("N10"))


@pytest.fixture
def propeller(tmp_path):
    """Three arms with a hand each: C3 symmetric without mirror plane."""
    atoms, bonds = ["C 0 0 0"], []
    for angle in np.radians([0, 120, 240]):
        out = np.array([np.cos(angle), np.sin(angle), 0])
        side = np.array([-np.sin(angle), np.cos(angle), 0])
        n = len(atoms)
        up = np.array([0, 0, 1.0])
        for symbol, r in (
            ("C", 1.4 * out),
            ("X", 2.2 * out),
            ("O", 1.7 * out + side + 0.7 * up),
            ("N", 1.7 * out - side - 0.7 * up),
        ):
            atoms.append(" ".join([symbol, *map(str, r)]))
        bonds += [
            f"0 {n} S",
            f"{n} {n + 1} S",
            f"{n} {n + 2} S",
            f"{n} {n + 3} S",
        ]
    path = tmp_path / "propeller.xyz"
    path.write_text("\n".join([str(len(atoms)), "propeller", *atoms, *bonds]))
    return pormake.BuildingBlock(path)


def test_propeller_differs_from_its_mirror_image(propeller):
    assert not is_achiral(propeller)


def test_hand_is_kept_unless_the_other_one_fits_clearly_better():
    rng = np.random.default_rng(0)
    for noise, mirrored in ((0.01, False), (0.2, True)):
        points = TETRAHEDRON + noise * rng.normal(size=(4, 3))
        own = good_fits(-points, points)[0].rmsd
        assert (own > MIN_MIRROR_GAIN) == mirrored
        fits = good_fits(-points, points, gain=MIN_MIRROR_GAIN)
        assert {fit.mirrored for fit in fits} == {mirrored}
        # Without a threshold the better one is taken in any case.
        fits = good_fits(-points, points, gain=0)
        assert {fit.mirrored for fit in fits} == {True}


def test_given_permutation_is_the_only_one_considered():
    order = np.array([1, 0, 2, 3, 4, 5])
    (fit,) = good_fits(OCTAHEDRON, OCTAHEDRON, permutation=order)
    np.testing.assert_array_equal(fit.permutation, order)
    assert fit.rmsd > 0.3


def test_mirror_image_must_be_worth_it(database, propeller):
    """N16 is achiral, N337 only differs in how its rings are turned."""
    achiral, conformer = database.get_bb("N16"), database.get_bb("N337")
    assert mirror_gain(achiral) == 0
    assert mirror_gain(conformer) == MIN_MIRROR_GAIN
    # Every arm of the propeller has a stereocenter.
    assert mirror_gain(propeller) == np.inf


def test_mirror_images_can_be_allowed_and_forbidden(database, propeller):
    for block in (database.get_bb("N337"), propeller):
        assert mirror_gain(block, mirror=True) == 0
        assert mirror_gain(block, mirror=False) == np.inf
    # An achiral block is its own mirror image.
    assert mirror_gain(database.get_bb("N16"), mirror=False) == 0


@pytest.mark.parametrize("name", ["N60", "N579"])
def test_a_slight_twist_counts_if_mirror_images_are_forbidden(database, name):
    """By default, the two hands of such a block are taken for the same."""
    twisted = database.get_bb(name)
    assert mirror_gain(twisted) == 0
    assert mirror_gain(twisted, mirror=False) == np.inf


def test_a_shared_point_can_face_each_neighbour_of_a_distorted_slot():
    """An exact geometric fit can put the chelate on the wrong neighbour."""
    points = TETRAHEDRON.copy()
    points[0] += [0.08, 0.15, -0.12]
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    widths = np.array([2, 1, 1, 1])
    fits = good_fits(points, points, widths=widths)
    assert {list(fit.permutation).index(0) for fit in fits} == set(range(4))
