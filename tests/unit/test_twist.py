import numpy as np
import pytest

import pormake
from pormake.contacts import total_overlap
from pormake.edge_ends import resolve_edge_ends
from pormake.twist import (
    _bonded,
    _clash_function,
    _find_neighbors,
    _gather,
    _mount,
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
    # The two ends of E121 are 58 degrees apart. Like the handedness of a
    # screw, that does not depend on the side one looks from.
    linker = database.get_bb("E121")
    first, second = linker_twists(linker, [0, 1])
    assert np.degrees(np.angle(second / first)) / 2 == pytest.approx(
        58.4, abs=0.5
    )
    first, second = linker_twists(linker, [1, 0])
    assert np.degrees(np.angle(second / first)) / 2 == pytest.approx(
        58.4, abs=0.5
    )


def test_straight_linker_has_no_twist_of_its_own(database):
    assert linker_twists(database.get_bb("E41"), [0, 1]) is None
    assert linker_twists(None, [0, 1]) is None


@pytest.fixture(scope="module")
def crowded(database):
    """Linkers with two methyl groups between the nodes of a small net."""
    framework = pormake.Builder().build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N577")},
        {(0, 0): database.get_bb("E176")},
        wrap=False,
    )
    net, bbs, permutations = (
        framework.info[key]
        for key in ("topology", "located_bbs", "permutations")
    )
    cell = net.atoms.cell[:]
    bonded = [_bonded(bb) for bb in bbs]
    rods = [
        _mount(edge, cell, bbs, bonded, permutations)
        for edge in resolve_edge_ends(net)
    ]
    return rods, bbs, cell, framework


@pytest.mark.parametrize("squeeze", [1.0, 0.25])
def test_clash_function_counts_every_pair_except_bonds_and_angles(
    crowded, squeeze
):
    """Compare with the overlap that the framework gains by a linker.

    A squeezed cell brings linkers close to other images of the atoms they
    are bonded to.
    """
    rods, bbs, cell, framework = crowded
    cell = cell * [[1.0], [1.0], [squeeze]]
    crowd = _gather(rods, [0.0] * len(rods), bbs)
    neighbors = _find_neighbors(rods, crowd, cell)
    atoms = framework.atoms.copy()
    atoms.set_cell(cell)
    first = np.cumsum([0] + [len(crowd.atoms[slot]) for slot in crowd.atoms])
    atoms.positions = np.concatenate(list(crowd.positions.values()))

    def overlap(own):
        """Return the overlap of some atoms with others, not among them."""
        parts = []
        for chosen in (slice(None), own, ~own):
            index = np.full(len(atoms), -1)
            index[chosen] = np.arange(len(index[chosen]))
            kept = (index[framework.bonds] >= 0).all(axis=1)
            parts.append(
                total_overlap(
                    atoms[chosen],
                    index[framework.bonds[kept]],
                    framework.bond_images[kept],
                )
            )
        return parts[0] - parts[1] - parts[2]

    twists = np.radians(np.arange(0, 360, 20))
    for rod, near in zip(rods, neighbors, strict=True):
        slot = list(crowd.atoms).index(rod.slot)
        own = np.zeros(len(atoms), dtype=bool)
        own[first[slot] : first[slot + 1]] = True
        home = atoms.positions[own]
        expected = []
        for twist in twists:
            atoms.positions[own] = rod.positions(twist)[crowd.atoms[rod.slot]]
            expected.append(overlap(own))
        atoms.positions[own] = home

        assert max(expected) > 0
        np.testing.assert_allclose(
            _clash_function(rod, crowd, near, cell)(twists), expected, atol=1e-9
        )


def test_linker_is_turned_out_of_the_way_of_an_atom(database):
    """Two planes at right angles are better than two atoms in one place."""
    topology = database.get_topo("tbo")
    nodes = {0: database.get_bb("N10"), 1: database.get_bb("N409")}

    def twist(linker):
        framework = pormake.Builder().build_by_type(
            topology, nodes, {(0, 1): database.get_bb(linker)}
        )
        return framework.info["mean_twist"]

    assert twist("E14") < 5
    assert twist("E176") > 20
