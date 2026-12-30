import itertools

import numpy as np
import pytest

from pormake.assembly import joint_net
from pormake.assembly.block_images import Action
from pormake.assembly.group_elements import (
    inverse_of,
    product_table,
    subset_elements,
)
from pormake.assembly.joint_net import (
    STEPS,
    JointNet,
    _place_codes,
    kinds_of,
    standard_frame,
)
from pormake.assembly.joint_symmetry import symmetric_motions
from pormake.nets.operations import NetGroup, Operations

from .settling_tools import build, joined_blocks

QUARTZ = ("qtz", "N_tetrahedral_Si", "E_oxide")


def test_places_have_distinct_codes_with_short_integers():
    kinds, steps = np.arange(5), np.full((5, 3), STEPS - 1)
    codes = _place_codes(kinds, steps)
    # The default integers of a web browser have 32 bits.
    short = _place_codes(kinds.astype(np.int32), steps.astype(np.int32))

    assert (np.diff(codes) > 0).all()
    np.testing.assert_array_equal(short, codes)


def test_a_chain_with_two_sites_is_centered_between_them():
    """Each site sits halfway between the two images of its neighbor."""
    joints = np.array([[0, 0, 1, 0, 0, 0, 0], [1, 1, 0, 1, 1, 0, 0]])
    chain = JointNet(np.arange(2), joints, np.zeros((2, 3)))
    np.testing.assert_allclose(
        chain.x, [[-0.25, 0, 0], [0.25, 0, 0]], rtol=0, atol=1e-12
    )


def test_a_closed_ring_has_no_periodic_direction():
    joints = np.array(
        [[0, 0, 1, 0, 0, 0, 0], [1, 1, 2, 0, 0, 0, 0], [2, 1, 0, 1, 0, 0, 0]]
    )
    ring = JointNet(np.arange(3), joints, np.eye(3) / 4)
    assert len(ring.connected) == 0
    assert np.linalg.matrix_rank(ring.layers) == 3


class TestParts:
    """Four atoms in two chains along the first vector, one above the other."""

    JOINTS = np.array(
        [
            [0, 0, 1, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 0, 0],
            [2, 0, 3, 0, 0, 0, 0],
            [3, 1, 2, 1, 1, 0, 0],
        ]
    )

    def net(self, shift):
        placed = np.array([[0.0, 0, 0], [0.5, 0, 0]])
        return JointNet(
            np.zeros(4, dtype=int),
            self.JOINTS,
            np.vstack([placed, placed + shift]),
        )

    def test_each_one_is_where_it_was_put(self):
        net = self.net([0.13, 0.21, 0.32])
        np.testing.assert_allclose(net.x[2] - net.x[0], [0.13, 0.21, 0.32])

    def test_a_symmetry_that_is_nearly_there_is_made_exact(self):
        net = self.net([0.2502, 0.4998, 0.3])
        shift = (net.x[2] - net.x[0]) % 1.0
        np.testing.assert_allclose(shift[:2], [0.25, 0.5], atol=1e-9)


@pytest.mark.parametrize("n", [1, 2])
def test_two_blocks_at_one_place_are_not_told_apart(n):
    """Two linkers side by side have the same mean of their neighbors.

    Rounding errors depend on the numbers of the blocks. They must not
    decide whether the blocks have places of their own.
    """
    kinds, joints = [0] * n, []

    def link(i, j, image):
        k = len(kinds)
        kinds.append(1)
        joints.append([i, 0, k, 0, 0, 0, 0])
        joints.append([k, 1, j, 1, *image])

    for i in range(n):
        link(i, (i + 1) % n, (int(i == n - 1), 0, 0))
        link(i, (i + 1) % n, (int(i == n - 1), 0, 0))
        link(i, i, (0, 1, 0))
        link(i, i, (0, 0, 1))
    placed = np.zeros((len(kinds), 3))
    for seed in range(20):
        order = np.random.default_rng(seed).permutation(len(kinds))
        renamed = np.array(joints)
        renamed[:, [0, 2]] = np.argsort(order)[renamed[:, [0, 2]]]
        net = JointNet(np.array(kinds)[order], renamed, placed)
        assert net.permutation(np.eye(3, dtype=int), np.zeros(3)) is None


class TestStandardFrame:
    def test_reading_the_joints_backwards_preserves_the_frame(self):
        """The midpoint of a bond belongs to both ends, also across a face."""
        blocks, joints, cell = joined_blocks(build(*QUARTZ))
        backwards = np.array(joints)[:, [2, 3, 0, 1, 4, 5, 6]]
        backwards[:, 4:] *= -1
        first = standard_frame(blocks, joints, cell)
        second = standard_frame(blocks, backwards, cell)
        np.testing.assert_array_equal(first.basis, second.basis)
        np.testing.assert_array_equal(first.order, second.order)

    def test_blocks_stay_where_they_are(self):
        blocks, joints, cell = joined_blocks(build(*QUARTZ))
        frame = standard_frame(blocks, joints, cell)
        assert np.linalg.det(frame.basis) == pytest.approx(1)
        np.testing.assert_allclose(
            frame.turn @ frame.turn.T, np.eye(3), atol=1e-12
        )

        def lengths(blocks, joints, cell):
            centers = np.array([block.centroid for block in blocks])
            vectors = centers[joints[:, 2]] - centers[joints[:, 0]]
            vectors += joints[:, 4:] @ cell
            return np.sort(np.linalg.norm(vectors, axis=1))

        np.testing.assert_allclose(
            lengths(
                [blocks[i] for i in frame.order],
                frame.joints,
                frame.basis @ cell,
            ),
            lengths(blocks, joints, cell),
        )

    def test_names_do_not_change_without_reason(self):
        """All axes of a cubic net are equivalent."""
        case = ("sod", "N_tetrahedral_Zn", "E_imidazolate")
        frame = standard_frame(*joined_blocks(build(*case)))
        np.testing.assert_array_equal(frame.basis, np.eye(3))
        np.testing.assert_allclose(frame.turn, np.eye(3), atol=1e-3)

    @pytest.mark.parametrize(
        "case", [("bct", "N663", "E185"), ("lvt", "N_square_Cu", "E14")]
    )
    def test_equally_short_vectors_are_not_named_by_rounding(
        self, monkeypatch, case
    ):
        """The two long axes of a tetragonal cell can have either name.

        Which of them a reduction returns first depends on the last digits of
        their lengths, and so on the computer.
        """
        joined = joined_blocks(build(*case))
        reduce = joint_net.minkowski_reduce
        found = set()
        for signs in itertools.product((1, -1), repeat=3):
            for names in itertools.permutations(range(3)):
                change = np.diag(signs)[list(names)]

                def renamed(cell, change=change):
                    basis, to_basis = reduce(cell)
                    return change @ basis, change @ to_basis

                monkeypatch.setattr(joint_net, "minkowski_reduce", renamed)
                frame = standard_frame(*joined)
                found.add((frame.basis.tobytes(), frame.order.tobytes()))
        assert len(found) == 1

    def test_only_the_net_decides(self):
        """Any names of the lattice vectors lead to the same new ones."""
        blocks, joints, cell = joined_blocks(build(*QUARTZ))
        kinds = kinds_of(blocks)
        rng = np.random.default_rng(1)
        found = []
        for _ in range(8):
            basis = np.eye(3, dtype=int)
            for _ in range(4):
                i, j = rng.permutation(3)[:2]
                basis[i] += rng.choice([-1, 1]) * basis[j]
            order = rng.permutation(len(blocks))
            changed = joints.copy()
            changed[:, [0, 2]] = np.argsort(order)[joints[:, [0, 2]]]
            changed[:, 4:] = np.rint(joints[:, 4:] @ np.linalg.inv(basis))
            frame = standard_frame(
                [blocks[i] for i in order], changed, basis @ cell
            )
            placed = np.array([blocks[i].centroid for i in order])[frame.order]
            net = JointNet(
                kinds[order][frame.order],
                frame.joints,
                placed @ np.linalg.inv(frame.basis @ basis @ cell),
            )
            places = np.round((net.x - net.x[0] + 1e-4) % 1.0, 3)
            found.append(np.hstack([net.node_types[:, None], places]))
        for other in found[1:]:
            np.testing.assert_allclose(other, found[0], atol=2e-3)


@pytest.mark.parametrize("inverted", [True, False])
def test_equivalent_blocks_move_together(inverted):
    """Inversion reverses a shift but preserves the sense of a spin."""
    sign = -1 if inverted else 1
    operations = np.array([np.eye(3), sign * np.eye(3)])
    swap = np.array([[0, 1], [1, 0]])
    action = Action(
        operations.astype(int),
        operations,
        np.array([1, sign]),
        swap,
        swap,
        np.eye(3),
        None,
        np.arange(2),
    )
    for normals, strains in [(np.empty((0, 3)), 6), (np.eye(3)[2:], 3)]:
        basis = symmetric_motions(action, normals).toarray()
        assert basis.shape == (18, 6 + strains)
        np.testing.assert_allclose(
            basis.T @ basis, np.eye(6 + strains), atol=1e-12
        )
        np.testing.assert_allclose(basis[:3], sign * basis[3:6])
        np.testing.assert_allclose(basis[6:9], basis[9:12])
        if len(normals):
            np.testing.assert_allclose(basis[14], 0, atol=1e-12)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_translations_of_a_repeated_cell(n):
    """Shifts add modulo the cell, and their mean moves all copies alike."""
    orders = np.arange(n)
    translations = np.outer(orders / n, [1, 0, 0])
    images = (orders[:, None] + orders) % n
    unit = np.eye(3, dtype=int)[None]
    ops = Operations(unit, np.zeros((1, 3)), translations)
    group = NetGroup(ops, None, (orders[None], images))
    np.testing.assert_array_equal(product_table(group, orders, orders), images)
    np.testing.assert_array_equal(subset_elements(group, orders), orders)
    for k in range(n):
        assert inverse_of(group, k) == -k % n
    turns = np.repeat(unit, n, axis=0)
    action = Action(
        turns, turns, np.ones(n), images, images, np.eye(3), group, orders
    )
    shifts = action.mean(translations, images, turns)
    np.testing.assert_allclose(shifts[:, 0], (n - 1) / (2 * n))
    np.testing.assert_allclose(shifts[:, 1:], 0)
