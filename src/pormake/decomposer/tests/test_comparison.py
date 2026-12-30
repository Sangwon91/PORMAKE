import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake
from pormake.decomposer.comparison import (
    Periodic,
    _assign,
    _nearest_pairs,
    _short_basis,
    compare,
    composition_difference,
    equals_mirror_image,
)


@pytest.mark.parametrize("rank", [2, 3])
def test_short_vectors_of_a_sheared_square_or_cube(rank):
    """Adding whole copies of a shorter axis preserves the unit lattice."""
    basis = np.eye(rank, 3)
    basis[-1] += 7 * basis[0]
    reduced = _short_basis(basis)
    np.testing.assert_allclose(reduced @ reduced.T, np.eye(rank))
    np.testing.assert_array_equal(reduced, np.rint(reduced))


def build(net, node, linker=None):
    database = pormake.Database()
    topology = database.get_topo(net)
    linkers = {} if linker is None else {(0, 0): database.get_bb(linker)}
    framework = pormake.Builder().build_by_type(
        topology, {0: database.get_bb(node)}, linkers
    )
    rank = topology.periodicity
    return Periodic(
        framework.atoms.numbers,
        framework.atoms.positions,
        framework.atoms.cell.array[:rank],
    )


@pytest.fixture(scope="module")
def mof5():
    return build("pcu", "N16", "E14")


@pytest.fixture(scope="module")
def low_symmetry():
    """A crystal without any symmetry apart from its translations."""
    rng = np.random.default_rng(5)
    lattice = np.array([[9.0, 0, 0], [1.5, 11.0, 0], [-2.0, 3.0, 12.5]])
    fractional = rng.random((24, 3))
    numbers = np.repeat([30, 8, 6, 1], [2, 6, 10, 6])
    return Periodic(numbers, fractional @ lattice, lattice)


def disguised(structure, whole, seed=1, mirrored=False, noise=0.0):
    """Return the same crystal in another cell, setting and order of atoms."""
    rng = np.random.default_rng(seed)
    k = len(structure.lattice)
    larger, _ = structure.repeated(np.array(whole)[:k, :k])
    turn = Rotation.random(random_state=seed).as_matrix()
    if mirrored:
        turn = -turn
    order = rng.permutation(len(larger.numbers))
    positions = larger.positions[order]
    positions = positions + noise * rng.standard_normal(positions.shape)
    positions += rng.integers(-2, 3, (len(order), k)) @ larger.lattice
    return Periodic(
        larger.numbers[order],
        positions @ turn + rng.random(3) * 10,
        larger.lattice @ turn,
    )


ONE = np.eye(3, dtype=int)
SHEARED = np.array([[1, 1, 0], [0, 1, 0], [2, -1, 1]])
DOUBLED = np.array([[1, 1, 0], [1, -1, 0], [0, 0, 1]])


@pytest.mark.parametrize("whole", [ONE, SHEARED, DOUBLED])
@pytest.mark.parametrize("mirrored", [False, True])
def test_the_same_crystal_in_another_setting(low_symmetry, whole, mirrored):
    other = disguised(low_symmetry, whole, mirrored=mirrored)
    result = compare(low_symmetry, other)
    assert result.max_displacement < 1e-6
    assert result.cell_change < 1e-6
    assert result.is_mirrored == mirrored
    # The same with exchanged roles.
    result = compare(other, low_symmetry)
    assert result.max_displacement < 1e-6
    assert result.offsets.shape == (
        round(abs(np.linalg.det(whole))),
        len(low_symmetry.numbers),
        3,
    )


def test_only_symmetric_crystals_equal_their_mirror_images(low_symmetry, mof5):
    assert equals_mirror_image(mof5)
    assert not equals_mirror_image(low_symmetry)
    other = disguised(low_symmetry, ONE, mirrored=True)
    result = compare(low_symmetry, other, may_mirror=False)
    assert result is None or result.max_displacement > 0.5
    other = disguised(mof5, SHEARED, mirrored=True)
    result = compare(mof5, other, may_mirror=False)
    assert result.max_displacement < 0.01 and not result.is_mirrored


@pytest.mark.parametrize("seed", range(3))
def test_mirror_images_are_told_like_spglib_does(seed):
    """Blocks of atoms with and without a mirror, in cells of their own shape."""
    random = np.random.default_rng(seed)
    half = random.random((6, 3)) * [9, 10, 5]
    numbers = np.array([6, 6, 7, 8, 8, 30])
    lattice = np.array([[9.0, 0, 0], [1.5, 10, 0], [0, 0, 11]])
    chiral = Periodic(numbers, half, lattice)
    images = {
        "mirror": half * [1, 1, -1],
        "inversion": -half,
        # Glide planes have no point that stays in place.
        "glide": half * [1, 1, -1] + lattice[0] / 2,
    }
    for name, image in images.items():
        whole = Periodic(
            np.tile(numbers, 2), np.concatenate([half, image]), lattice
        )
        for structure in (whole, disguised(whole, SHEARED, seed=seed)):
            assert equals_mirror_image(structure), name
            # Hydrogen does not count.
            numbers_h = np.append(structure.numbers, 1)
            place = structure.positions.mean(axis=0) + np.array([0.3, 0.1, 0.2])
            positions = np.vstack([structure.positions, place])
            assert equals_mirror_image(
                Periodic(numbers_h, positions, structure.lattice)
            )
        whole.positions[0] += [0, 0, 0.3]
        assert not equals_mirror_image(whole), name
    # A screw axis alone turns, and mirrors nothing.
    turned = Periodic(
        np.tile(numbers, 2),
        np.concatenate([half, half * [-1, -1, 1] + lattice[2] / 2]),
        lattice,
    )
    assert not equals_mirror_image(turned)
    assert not equals_mirror_image(chiral)


def test_cells_that_are_no_multiples_of_each_other(low_symmetry):
    first = disguised(low_symmetry, np.diag([2, 1, 1]))
    second = disguised(low_symmetry, np.diag([1, 3, 1]), seed=2)
    result = compare(first, second)
    assert result.max_displacement < 1e-6
    assert len(result.steps) == 2


def test_symmetric_frameworks(mof5):
    other = disguised(mof5, SHEARED)
    assert compare(mof5, other).max_displacement < 0.01


def test_displacements_are_those_that_were_made(low_symmetry):
    other = disguised(low_symmetry, SHEARED)
    other.positions[5] += [0.3, 0, 0]
    result = compare(low_symmetry, other)
    # The mean over all atoms follows by a small part.
    assert result.displacements[5] == pytest.approx(0.3, abs=0.02)
    assert np.delete(result.displacements, 5).max() < 0.02
    assert result.max_displacement == result.displacements[5]


def test_positions_include_the_same_translation_as_the_offsets(low_symmetry):
    """An isolated displacement shifts the best alignment by its share of the mean."""
    crystal = low_symmetry
    n = len(crystal.numbers)
    change = np.zeros_like(crystal.positions)
    change[0, 0] = 0.012
    expected = change - change.mean(axis=0)
    rng = np.random.default_rng(29)
    for _ in range(5):
        order = rng.permutation(n)
        images = rng.integers(-2, 3, (n, 3)) @ crystal.lattice
        moved = (crystal.positions + change)[order] + images + rng.random(3)
        rebuilt = Periodic(crystal.numbers[order], moved, crystal.lattice)
        result = compare(rebuilt, crystal, order)

        np.testing.assert_allclose(
            result.offsets[0], expected, atol=1e-6, rtol=0
        )
        # The returned positions follow the rebuilt order, up to whole cells.
        residual = result.positions - (crystal.positions + expected)[order]
        cells = residual @ np.linalg.inv(crystal.lattice)
        np.testing.assert_allclose(cells, np.rint(cells), atol=1e-8, rtol=0)


def test_strain_of_the_cell(low_symmetry):
    larger = Periodic(
        low_symmetry.numbers,
        low_symmetry.positions * 1.02,
        low_symmetry.lattice * 1.02,
    )
    result = compare(larger, disguised(low_symmetry, ONE))
    np.testing.assert_allclose(result.strains, 0.02, atol=1e-6)
    assert result.cell_change == pytest.approx(0.02, abs=1e-6)
    assert result.max_displacement < 1e-6


def test_noise_is_measured(low_symmetry):
    other = disguised(low_symmetry, DOUBLED, noise=0.05)
    result = compare(low_symmetry, other)
    assert 0.05 < result.rms_displacement < 0.12


def test_different_structures_do_not_match(low_symmetry):
    rng = np.random.default_rng(9)
    other = Periodic(
        low_symmetry.numbers,
        rng.random((24, 3)) @ low_symmetry.lattice,
        low_symmetry.lattice,
    )
    result = compare(low_symmetry, other)
    assert result is None or result.max_displacement > 0.5


def test_other_elements_do_not_match(low_symmetry):
    numbers = np.where(low_symmetry.numbers == 30, 29, low_symmetry.numbers)
    other = Periodic(numbers, low_symmetry.positions, low_symmetry.lattice)
    assert compare(low_symmetry, other) is None
    difference = composition_difference(low_symmetry.numbers, numbers)
    assert difference == (
        "Cu: 0.0 % instead of 8.3 %, Zn: 8.3 % instead of 0.0 %"
    )
    assert composition_difference(numbers, numbers) == ""


@pytest.mark.parametrize("mirrored", [False, True])
def test_layers(low_symmetry, mirrored):
    layer = Periodic(
        low_symmetry.numbers,
        low_symmetry.positions * [1, 1, 0.2],
        low_symmetry.lattice[:2],
    )
    other = disguised(layer, DOUBLED, mirrored=mirrored)
    result = compare(layer, other)
    assert result.max_displacement < 1e-6
    assert compare(other, layer).max_displacement < 1e-6


def test_offsets_of_copies(low_symmetry):
    other = disguised(low_symmetry, np.diag([2, 1, 1]))
    other.positions[0] += [0.4, 0, 0]
    result = compare(other, low_symmetry)
    lengths = [
        np.linalg.norm(
            result.offsets_at(range(24), np.tile([a, b, 0], (24, 1))), axis=1
        ).max()
        for a in range(2)
        for b in range(2)
    ]
    # One of the two cells along the first vector holds the moved atom.
    assert lengths[0] == lengths[1]
    assert lengths[2] == lengths[3]
    assert max(lengths) == pytest.approx(0.4, abs=0.02)
    assert min(lengths) < 0.02


def test_known_partners(mof5):
    n = len(mof5.numbers)
    order = np.random.default_rng(3).permutation(n)
    other = Periodic(
        mof5.numbers[order],
        mof5.positions[order] + mof5.lattice[1] + 0.7,
        mof5.lattice,
    )
    result = compare(mof5, other, np.argsort(order))
    assert result.max_displacement < 1e-6
    assert not result.is_mirrored


def test_known_partners_in_different_cells(low_symmetry):
    """One half of the atoms was written down almost a cell away."""
    n = len(low_symmetry.numbers)
    cells = np.zeros((n, 3))
    cells[: n // 2, 0] = 0.98
    shifted = Periodic(
        low_symmetry.numbers,
        low_symmetry.positions + cells @ low_symmetry.lattice + 2,
        low_symmetry.lattice,
    )
    result = compare(shifted, low_symmetry, np.arange(n))
    assert result.max_displacement == pytest.approx(0.09, abs=0.001)


def test_atoms_between_two_places_get_partners():
    """Every atom is as close to four partners as to any other."""
    square = np.stack(np.meshgrid(range(12), range(12), [0.0]), -1)
    places = 1.5 * square.reshape(-1, 3)
    lattice = np.diag([18.0, 18.0, 9.0])
    numbers = np.ones(len(places), dtype=int)
    crystal = Periodic(numbers, places, lattice)
    shifted = Periodic(numbers, places + np.array([0.75, 0.75, 0.0]), lattice)
    result = compare(shifted, crystal)
    assert result.max_displacement < 1e-6
    assert sorted(result.partners[0].tolist()) == list(range(len(places)))


def test_partners_are_those_with_the_smallest_displacements():
    """A chain of pairs can only be resolved as a whole."""
    n, step = 40, 0.5
    crystal = np.zeros((n, 3))
    crystal[:, 0] = step * np.arange(n)
    ours = crystal[::-1] + np.array([0.4 * step, 0.0, 0.0])
    first, second = (np.repeat(np.arange(n), n), np.tile(np.arange(n), n))
    distances = np.linalg.norm(crystal[first] - ours[second], axis=1)
    near = distances < 3 * step
    chosen = _assign(n, first[near], second[near], distances[near] ** 2)
    assert (second[near][chosen] == np.arange(n)[::-1]).all()


def test_assignment_without_a_solution():
    first, second = np.array([0, 1, 2]), np.array([0, 0, 1])
    assert _assign(3, first, second, np.ones(3)) is None
    # Everything has a neighbor, but two compete for one.
    first, second = np.array([0, 1, 2, 2]), np.array([0, 0, 1, 2])
    assert _assign(3, first, second, np.ones(4)) is None


@pytest.mark.parametrize("step", [1, -1, 3])
def test_each_pair_of_like_atoms_keeps_its_closest_image(step):
    """Several images fit inside the search sphere, even for the same pair."""
    cell = np.diag([2.0, 8.0, 8.0])
    numbers = np.array([6, 6, 8])
    positions = np.array([[0.0, 0, 0], [0.75, 0, 0], [0.0, 1, 0]])
    crystal = Periodic(numbers, positions, cell)
    moved = positions + step * cell[0]
    first, second, distances, images = _nearest_pairs(
        crystal, numbers, moved, cell, 2.1
    )
    np.testing.assert_array_equal(first, [0, 0, 1, 1, 2])
    np.testing.assert_array_equal(second, [0, 1, 0, 1, 2])
    np.testing.assert_allclose(distances, [0, 0.75, 0.75, 0, 0], atol=1e-12)
    np.testing.assert_array_equal(images[:, 0], np.full(5, -step))
    assert not images[:, 1:].any()
