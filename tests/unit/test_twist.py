import numpy as np
import pytest

import pormake
from pormake.twist import (
    connection_normals,
    linker_twists,
    mismatch,
    twist_about,
)

X_AXIS = np.array([1.0, 0.0, 0.0])


def make_block(tmp_path, name, atoms, bonds):
    lines = [f"{s} {x} {y} {z}" for s, x, y, z in atoms]
    lines += [f"{i} {j} S" for i, j in bonds]
    path = tmp_path / f"{name}.xyz"
    path.write_text("\n".join([str(len(atoms)), name, *lines]) + "\n")
    return pormake.BuildingBlock(path)


def normal_at(degrees):
    """Return the normal of a plane through the x axis at a given twist."""
    angle = np.radians(degrees)
    return np.array([0.0, np.cos(angle), np.sin(angle)])


def test_normals_of_an_aromatic_ring_are_perpendicular_to_it(database):
    ring = database.get_bb("E14")
    normals = connection_normals(ring)
    offsets = ring.atoms.positions - ring.centroid
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
    np.testing.assert_allclose(offsets @ normals.T, 0, atol=1e-2)


def test_normals_of_a_carboxylate_contain_no_bond_of_it(database):
    cluster = database.get_bb("N16")
    normals = connection_normals(cluster)
    positions = cluster.atoms.positions
    bonds = cluster.bonds
    for point, normal in zip(
        cluster.connection_point_indices, normals, strict=True
    ):
        (carbon,) = {*bonds[(bonds == point).any(axis=1)].flat} - {point}
        around = {*bonds[(bonds == carbon).any(axis=1)].flat} - {carbon}
        assert len(around) == 3
        offsets = positions[sorted(around)] - positions[carbon]
        np.testing.assert_allclose(offsets @ normal, 0, atol=1e-3)


def test_saturated_carbon_has_no_plane(tmp_path):
    h = 0.63
    ch2 = make_block(
        tmp_path,
        "ch2",
        [
            ("X", h, h, h),
            ("X", -h, -h, h),
            ("H", h, -h, -h),
            ("H", -h, h, -h),
            ("C", 0, 0, 0),
        ],
        [(0, 4), (1, 4), (2, 4), (3, 4)],
    )
    np.testing.assert_array_equal(connection_normals(ch2), np.zeros((2, 3)))


def test_plane_is_that_of_the_atom_the_neighbor_is_bonded_to(database):
    """N484 also lists a bond between a connection point and a hydrogen.

    The carbon next to both is a CH2 group and has no plane, while the
    hydrogen, its carbon and the connection point span one.
    """
    block = database.get_bb("N484")
    k = list(block.connection_point_indices).index(29)
    np.testing.assert_array_equal(connection_normals(block)[k], np.zeros(3))


def test_alkyne_passes_on_the_plane_behind_it(tmp_path):
    # X-C#C-CH=X: the plane belongs to the last carbon.
    block = make_block(
        tmp_path,
        "propynyl",
        [
            ("X", 0, 0, 0),
            ("C", 0.7, 0, 0),
            ("C", 1.9, 0, 0),
            ("C", 3.3, 0, 0),
            ("H", 3.8, 0, 0.9),
            ("X", 3.7, 0, -0.7),
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5)],
    )
    normals = connection_normals(block)
    np.testing.assert_allclose(np.abs(normals), [[0, 1, 0]] * 2, atol=1e-9)


def test_twist_doubles_the_angle_and_forgets_the_sign_of_the_normal():
    normals = np.array([normal_at(a) for a in (10, 40, 190)])
    twists = twist_about(X_AXIS, normals)
    np.testing.assert_allclose(np.abs(twists), 1)
    turned = np.degrees(np.angle(twists[1:] / twists[0]))
    np.testing.assert_allclose(turned, [2 * 30, 0], atol=1e-9)


def test_plane_across_the_axis_has_no_twist():
    assert abs(twist_about(X_AXIS, X_AXIS)) == pytest.approx(0)
    assert twist_about(X_AXIS, np.zeros(3)) == 0


@pytest.mark.parametrize("angle", [0, 25, 90])
def test_mismatch_without_linker_is_that_of_the_nodes(angle):
    first, second = twist_about(
        X_AXIS, np.array([normal_at(0), normal_at(angle)])
    )
    expected = 1 - np.cos(2 * np.radians(angle))
    assert mismatch(first, second, None) == pytest.approx(expected)


@pytest.mark.parametrize("own", [0, 35, 90])
def test_mismatch_with_linker_is_what_the_best_rotation_leaves(own):
    """Compare with trying all rotations of a linker whose ends differ."""
    nodes = twist_about(X_AXIS, np.array([normal_at(5), normal_at(75)]))
    ends = twist_about(X_AXIS, np.array([normal_at(0), normal_at(own)]))

    turn = np.exp(2j * np.radians(np.arange(0, 180, 0.1)))
    total = sum(
        1 - np.real(np.conj(end * turn) * node)
        for node, end in zip(nodes, ends, strict=True)
    )
    assert mismatch(*nodes, tuple(ends)) == pytest.approx(total.min(), abs=1e-4)


def test_twist_between_the_ends_is_the_same_from_either_side(database):
    # The two ends of E121 are 56 degrees apart. Like the handedness of a
    # screw, that does not depend on the side one looks from.
    linker = database.get_bb("E121")
    first, second = linker_twists(linker, [0, 1])
    assert np.degrees(np.angle(second / first)) / 2 == pytest.approx(56, abs=1)
    first, second = linker_twists(linker, [1, 0])
    assert np.degrees(np.angle(second / first)) / 2 == pytest.approx(56, abs=1)


def test_straight_linker_has_no_twist_of_its_own(database):
    assert linker_twists(database.get_bb("E41"), [0, 1]) is None
    assert linker_twists(None, [0, 1]) is None
