"""The point group that a block nearly has, and blocks that have it exactly."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake as pm
from pormake.blocks import block_symmetry
from pormake.blocks.block_symmetry import find_point_group

TURN = Rotation.from_rotvec([0.3, -0.7, 0.4]).as_matrix()


def about(axis, n):
    """Return the turn by a full circle over ``n`` about an axis."""
    axis = np.array(axis, dtype=float)
    return Rotation.from_rotvec(
        2 * np.pi / n * axis / np.linalg.norm(axis)
    ).as_matrix()


INVERSION = -np.eye(3)
Z = (0, 0, 1)
ACROSS = np.diag([1.0, 1.0, -1.0])
ALONG = np.diag([1.0, -1.0, 1.0])
GOLDEN = (1 + 5**0.5) / 2


def test_rounding_at_zero_and_half_a_turn_preserves_the_twofold_axis():
    """Fitting can put the cosine just outside either end of its range."""
    large = np.nextafter(1.0, 2.0)
    identity = np.eye(3) * large
    half_turn = np.diag([-large, -large, 1.0])
    with np.errstate(invalid="raise"):
        assert block_symmetry.name_of(np.array([identity, half_turn])) == "C2"


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_symmetry_averaging_stops_at_the_round_limit(monkeypatch, limit):
    """Even an unattainable accuracy cannot require an extra round."""
    monkeypatch.setattr(block_symmetry, "CONVERGED", 0)
    monkeypatch.setattr(block_symmetry, "MAX_ROUNDS", limit)
    turn = block_symmetry._turn_onto
    calls = 0

    def counted(*args):
        """One operation per round, the identity of an asymmetric block."""
        nonlocal calls
        calls += 1
        assert calls <= limit
        return turn(*args)

    monkeypatch.setattr(block_symmetry, "_turn_onto", counted)
    positions = np.diag([1.0, 2.0, 3.0])
    _, averaged = block_symmetry._average(
        positions, np.array([[0, 1, 2]]), np.array([1])
    )
    assert calls == limit
    np.testing.assert_allclose(averaged, positions)


# Operations that generate each group, and how many it has.
GROUPS = {
    "C1": ([], 1),
    "Ci": ([INVERSION], 2),
    "Cs": ([ACROSS], 2),
    "C2": ([about(Z, 2)], 2),
    "C3": ([about(Z, 3)], 3),
    "S4": ([about(Z, 4) @ ACROSS], 4),
    "S6": ([about(Z, 6) @ ACROSS], 6),
    "C2v": ([about(Z, 2), ALONG], 4),
    "C3v": ([about(Z, 3), ALONG], 6),
    "C2h": ([about(Z, 2), ACROSS], 4),
    "C3h": ([about(Z, 3), ACROSS], 6),
    "D2": ([about(Z, 2), about((1, 0, 0), 2)], 4),
    "D3": ([about(Z, 3), about((1, 0, 0), 2)], 6),
    "D2d": ([about(Z, 4) @ ACROSS, ALONG], 8),
    "D3d": ([about(Z, 6) @ ACROSS, ALONG], 12),
    "D2h": ([about(Z, 2), ALONG, ACROSS], 8),
    "D3h": ([about(Z, 3), ALONG, ACROSS], 12),
    "D4h": ([about(Z, 4), ALONG, ACROSS], 16),
    "D6h": ([about(Z, 6), ALONG, ACROSS], 24),
    "T": ([about(Z, 2), about((1, 1, 1), 3)], 12),
    "Th": ([about(Z, 2), about((1, 1, 1), 3), INVERSION], 24),
    "Td": ([about(Z, 4) @ ACROSS, about((1, 1, 1), 3)], 24),
    "O": ([about(Z, 4), about((1, 1, 1), 3)], 24),
    "Oh": ([about(Z, 4), about((1, 1, 1), 3), INVERSION], 48),
    "Ih": ([about((0, 1, GOLDEN), 5), about((1, 1, 1), 3), INVERSION], 120),
}


def generate(generators):
    """Return all products of some operations."""
    group = [np.eye(3)]
    for one in group:
        for other in generators:
            product = one @ other
            if all(np.abs(product - known).max() > 1e-6 for known in group):
                group.append(product)
    return np.array(group)


def molecule(name):
    """Return atoms whose point group is the given one.

    Four atoms on no special place, of different elements, and their images.
    """
    operations = generate(GROUPS[name][0])
    seeds = np.array(
        [[1.9, 0.5, 1.1], [3.0, 1.3, 0.6], [0.7, 2.9, 2.0], [2.4, 1.0, 2.6]]
    )
    positions = np.concatenate([seeds @ turn for turn in operations])
    numbers = np.tile([6, 8, 0, 7], len(operations))
    first = 4 * np.arange(len(operations))
    bonds = np.concatenate(
        [np.stack([first, first + k], axis=1) for k in (1, 2, 3)]
    )
    return numbers, positions @ TURN, bonds


@pytest.mark.parametrize("name", GROUPS)
def test_groups_are_found(name):
    numbers, positions, bonds = molecule(name)
    group = find_point_group(numbers, positions, bonds)
    assert (group.symbol, group.order) == (name, GROUPS[name][1])
    assert group.largest_shift < 1e-9


@pytest.mark.parametrize("name", GROUPS)
def test_noise_is_averaged_out(name):
    """The averaged atoms are closer to the true ones than the noisy ones."""
    numbers, positions, bonds = molecule(name)
    noise = np.random.default_rng(1).normal(scale=0.02, size=positions.shape)
    group = find_point_group(numbers, positions + noise, bonds, 0.15)
    assert group.symbol == name
    noisy, averaged = (
        misfit(atoms, positions)
        for atoms in (positions + noise, group.positions)
    )
    assert averaged < noisy + 1e-9
    if group.order >= 6:
        assert averaged < 0.6 * noisy


def misfit(atoms, target):
    """Return the root mean square distance of superimposed atoms."""
    atoms = atoms - atoms.mean(axis=0)
    target = target - target.mean(axis=0)
    _, distance = Rotation.align_vectors(target, atoms)
    return distance / np.sqrt(len(atoms))


@pytest.mark.parametrize("name", ["D4h", "Td", "D3", "C2h"])
def test_operations_hold_exactly(name):
    numbers, positions, bonds = molecule(name)
    noise = np.random.default_rng(2).normal(scale=0.02, size=positions.shape)
    group = find_point_group(numbers, positions + noise, bonds, 0.15)
    center = group.positions.mean(axis=0)
    atoms = group.positions - center
    np.testing.assert_allclose(center, (positions + noise).mean(axis=0))
    for turn, image in zip(group.turns, group.images, strict=True):
        np.testing.assert_allclose(atoms @ turn, atoms[image], atol=1e-9)
    np.testing.assert_allclose(
        group.shifts,
        np.linalg.norm(group.positions - positions - noise, axis=1),
        atol=1e-12,
    )


def test_no_atom_moves_farther_than_allowed():
    """One atom of a square is off, so that only a part of the group is left."""
    numbers, positions, bonds = molecule("D4h")
    positions[4] += [0.3, 0.0, 0.0]
    for max_shift in (0.02, 0.1, 0.4):
        group = find_point_group(numbers, positions, bonds, max_shift)
        assert group.largest_shift <= max_shift
    assert find_point_group(numbers, positions, bonds, 0.02).order < 16
    assert find_point_group(numbers, positions, bonds, 0.4).symbol == "D4h"


def test_elements_count():
    numbers, positions, bonds = molecule("D4h")
    numbers[0] = 14
    assert find_point_group(numbers, positions, bonds).symbol == "C1"


def test_bonds_count():
    numbers, positions, bonds = molecule("C2")
    assert find_point_group(numbers, positions, bonds[:-1]).symbol == "C1"


@pytest.mark.parametrize(
    ("numbers", "symbol", "order"),
    [([0, 6, 6, 0], "Dinfh", 2), ([0, 6, 7, 0], "Cinfv", 1)],
)
def test_atoms_on_a_line(numbers, symbol, order):
    """Of infinitely many operations only the exchange of atoms is listed."""
    positions = np.outer([-2.0, -0.6, 0.61, 2.0], [1.0, 2.0, 2.0]) / 3
    positions[1] += [0.02, -0.01, 0.0]
    group = find_point_group(
        np.array(numbers), positions, np.array([[0, 1], [1, 2], [2, 3]])
    )
    assert (group.symbol, group.order) == (symbol, order)
    assert 0.01 < group.largest_shift < 0.03
    centered = group.positions - positions.mean(axis=0)
    for turn, image in zip(group.turns, group.images, strict=True):
        np.testing.assert_allclose(turn.T @ turn, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(centered @ turn, centered[image], atol=1e-12)
    assert (
        np.linalg.matrix_rank(group.positions - group.positions[0], 1e-9) == 1
    )


def test_one_atom_is_no_problem():
    group = find_point_group(
        np.array([8]), np.ones((1, 3)), np.empty((0, 2), dtype=int)
    )
    assert group.largest_shift == 0
    np.testing.assert_array_equal(group.positions, np.ones((1, 3)))


def biphenyl(twist):
    """Return two rings of carbon that are turned by some degrees."""
    angles = np.radians(np.arange(0, 360, 60))
    ring = 1.4 * np.column_stack([np.cos(angles), np.sin(angles), np.zeros(6)])
    ring = np.vstack([ring, [2.15, 0.0, 0.0]])
    ring[:, 0] += 2.15
    first = ring @ Rotation.from_euler("x", twist / 2, degrees=True).as_matrix()
    second = first @ about(Z, 2)
    ring_bonds = np.array([[i, (i + 1) % 6] for i in range(6)] + [[0, 6]])
    bonds = np.vstack([ring_bonds, ring_bonds + 7, [[3, 10]]])
    numbers = np.tile([6] * 6 + [0], 2)
    return numbers, np.vstack([first, second]), bonds


@pytest.mark.parametrize(
    ("twist", "symbol"), [(0, "D2h"), (3, "D2h"), (20, "D2"), (40, "D2")]
)
def test_a_real_twist_stays(twist, symbol):
    numbers, positions, bonds = biphenyl(twist)
    group = find_point_group(numbers, positions, bonds)
    assert group.symbol == symbol
    assert (group.largest_shift > 1e-6) == (twist == 3)


class TestBlocks:
    def test_the_paddle_wheel_is_a_square(self, database, skewed_block):
        """It was cut from a crystal, where nothing in it was mirrored."""
        assert database.get_bb("N409").find_symmetry(1e-3).symbol == "D4h"
        before = skewed_block("N409")
        assert before.find_symmetry(0.01).symbol == "Ci"
        found = before.find_symmetry(0.1)
        assert found.symbol == "D4h"
        assert found.order == 16
        assert 0.05 < found.largest_shift < 0.1

    def test_symmetrized_makes_a_copy(self, skewed_block):
        block = skewed_block("N409")
        before = block.atoms.positions.copy()
        copy = block.symmetrized()
        assert np.array_equal(block.atoms.positions, before)
        assert copy.find_symmetry(1e-6).symbol == "D4h"
        assert np.array_equal(copy.bonds, block.bonds)
        assert np.array_equal(copy.atoms.numbers, block.atoms.numbers)
        shifts = np.linalg.norm(copy.atoms.positions - before, axis=1)
        assert shifts.max() == pytest.approx(
            block.find_symmetry().largest_shift
        )
        # What depends on the atoms is that of the new ones.
        reaches = np.linalg.norm(copy.connection_points - copy.centroid, axis=1)
        assert np.ptp(reaches) < 1e-9
        assert np.ptp(np.linalg.norm(before[-4:], axis=1)) > 0

    def test_a_large_limit_does_not_squeeze_a_block(self, database):
        """The connection points are 0.93 angstrom from the copper atom."""
        square = database.get_bb("N_square_Cu")
        assert square.find_symmetry(0.5).symbol == "D4h"
        assert square.find_symmetry(0.5).largest_shift < 1e-6
        for limit in (-0.1, 0.6, np.nan):
            with pytest.raises(ValueError, match=r"by 0 to 0\.5 angstrom"):
                square.find_symmetry(limit)

    def test_a_cap_keeps_fitting_its_place(self, database, skewed_block):
        net = database.get_topo("nbo")
        bbs = pm.Builder().make_bbs_by_type(
            net, {0: skewed_block("N409")}, {(0, 0): database.get_bb("E205")}
        )
        slot = int(net.edge_indices[0])
        cap = pm.remove_linkers(net, bbs, [slot])[slot]
        assert cap.find_symmetry().largest_shift > 1e-6
        copy = cap.symmetrized()
        assert cap.replaces is not None and copy.replaces is not None
        assert np.array_equal(copy.atoms.positions, cap.atoms.positions)

    @pytest.mark.parametrize("name", ["N10", "N16", "E14", "N_octahedral_Fe"])
    def test_exact_blocks_stay(self, database, name):
        block = database.get_bb(name)
        np.testing.assert_allclose(
            block.symmetrized().atoms.positions,
            block.atoms.positions,
            atol=1e-3,
        )
