import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake
from pormake.assembly.locator import find_best_orientation


def make_topology(database, name):
    # Direct cgd construction avoids the .pickle side effect of database.get_topo().
    return pormake.Topology(database.topo_dir / f"{name}.cgd")


def test_rmsd_low_for_matching_node(database, locator):
    # acs node type 0 is a triangular prism; N198 is a triangular-prism
    # metal cluster, so the RMSD should be near zero.
    acs = make_topology(database, "acs")
    n198 = database.get_bb("N198")
    rmsd = locator.calculate_rmsd(acs.unique_local_structures[0], n198)
    assert rmsd == pytest.approx(0.02, abs=0.02)


def test_rmsd_high_for_mismatching_node(database, locator):
    # pcu node type 0 is an octahedron; N198 (triangular prism) fits poorly.
    pcu = make_topology(database, "pcu")
    n198 = database.get_bb("N198")
    rmsd = locator.calculate_rmsd(pcu.unique_local_structures[0], n198)
    assert rmsd == pytest.approx(0.42, rel=0.1)


def test_matching_node_has_lower_rmsd_than_mismatching(database, locator):
    n198 = database.get_bb("N198")
    acs = make_topology(database, "acs")
    pcu = make_topology(database, "pcu")
    rmsd_acs = locator.calculate_rmsd(acs.unique_local_structures[0], n198)
    rmsd_pcu = locator.calculate_rmsd(pcu.unique_local_structures[0], n198)
    assert rmsd_acs < rmsd_pcu


@pytest.mark.parametrize("name", ["N10", "N409", "N16", "N198"])
def test_locate_undoes_a_random_rotation(database, locator, name):
    """The block itself, rotated and shuffled, is a slot it fits exactly."""
    bb = database.get_bb(name)
    rng = np.random.default_rng(3)
    order = rng.permutation(bb.n_connection_points)
    turned = Rotation.random(None, rng).apply(bb.connection_points)[order]
    target = pormake.platform.local_structure.LocalStructure(turned, order)

    located, permutation, rmsd = locator.locate(target, bb)

    assert rmsd == pytest.approx(0, abs=1e-4)
    np.testing.assert_allclose(
        located.local_structure().positions[permutation],
        target.positions,
        atol=1e-3,
    )
    # The block is rotated as a whole, about its centroid.
    np.testing.assert_allclose(located.centroid, bb.centroid, atol=1e-9)
    np.testing.assert_allclose(
        located.atoms.get_all_distances(),
        bb.atoms.get_all_distances(),
        atol=1e-9,
    )


@pytest.mark.parametrize(("net", "name"), [("nbo", "N601"), ("acs", "N16")])
def test_reported_rmsd_is_that_of_the_located_block(
    database, locator, net, name
):
    target = make_topology(database, net).unique_local_structures[0]
    bb = database.get_bb(name)
    located, permutation, rmsd = locator.locate(target, bb)
    offsets = (
        located.local_structure().positions[permutation] - target.positions
    )
    assert rmsd > 0.1
    assert rmsd == pytest.approx(
        np.sqrt(np.mean(np.sum(offsets**2, axis=1))), rel=1e-6
    )
    again, same_rmsd = locator.locate_with_permutation(target, bb, permutation)
    assert same_rmsd == pytest.approx(rmsd)
    np.testing.assert_allclose(again.atoms.positions, located.atoms.positions)


def test_finer_search_never_fits_worse(database, locator):
    target = make_topology(database, "bcu").unique_local_structures[0]
    bb = database.get_bb("N362")
    rmsds = [locator.locate(target, bb, n)[2] for n in (2, 4, 6)]
    assert rmsds[2] <= min(rmsds[:2]) + 1e-9


@pytest.mark.filterwarnings("error::UserWarning")
def test_fitting_a_linker_does_not_warn(database, locator):
    """Its rotation about its own axis is open, which is no surprise."""
    linker = database.get_bb("E14")
    target = pormake.platform.local_structure.LocalStructure(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]]), [0, 1]
    )
    located, rmsd = locator.locate_with_permutation(target, linker, [0, 1])
    assert rmsd == pytest.approx(0, abs=1e-6)
    axis = located.connection_points[1] - located.connection_points[0]
    np.testing.assert_allclose(axis[:2], 0, atol=1e-6)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("target", [[0.6, 0.8, 0], [1, 0, 0], [-1, 0, 0]])
def test_two_points_are_rotated_as_little_as_possible(target):
    """Nothing else defines how a linker is turned about its axis."""
    points = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    target = np.array([target, np.negative(target)], dtype=float)
    rotation, rmsd = find_best_orientation(target, points)
    assert rmsd == pytest.approx(0, abs=1e-9)
    np.testing.assert_allclose(points @ rotation, target, atol=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1)
    angle = np.arccos(np.clip(points[0] @ target[0], -1, 1))
    assert Rotation.from_matrix(rotation).magnitude() == pytest.approx(angle)


def test_first_of_equal_fits_is_kept(database, locator):
    """A cube fits in 24 ways. Tiny errors must not choose among them."""
    target = make_topology(database, "bcu").unique_local_structures[0]
    block = database.get_bb("N337")
    _, expected, _ = locator.locate(target, block)
    rng = np.random.default_rng(0)
    for _ in range(5):
        noisy = block.copy()
        noisy.atoms.positions += 1e-12 * rng.normal(size=(block.n_atoms, 3))
        np.testing.assert_array_equal(
            locator.locate(target, noisy)[1], expected
        )


@pytest.mark.parametrize("n_points", [2, 3, 4, 5, 6, 8, 12, 24])
def test_many_blocks_get_the_numbers_of_each_alone(database, locator, n_points):
    """Perfect fits, poor ones, and directions with many equal distances."""
    fitting = [
        bb
        for bb in map(database.get_bb, database.building_block_list)
        if isinstance(bb, pormake.BuildingBlock)
        and bb.n_connection_points == n_points
    ]
    blocks = fitting[:: max(1, len(fitting) // 12)]
    rng = np.random.default_rng(n_points)
    points = [
        blocks[0].connection_points,
        blocks[-1].connection_points @ Rotation.random(None, rng).as_matrix(),
        rng.normal(size=(n_points, 3)),
    ]
    # A regular polygon has many assignments that are equally good.
    angles = 2 * np.pi * np.arange(n_points) / n_points
    points.append(np.column_stack([np.cos(angles), np.sin(angles), 0 * angles]))
    targets = [
        pormake.platform.local_structure.LocalStructure(p, range(n_points))
        for p in points
    ]
    rmsds = locator.calculate_rmsds(targets, blocks)
    alone = [[locator.calculate_rmsd(t, bb) for bb in blocks] for t in targets]
    assert rmsds.shape == (len(targets), len(blocks))
    np.testing.assert_allclose(rmsds, alone, rtol=0, atol=1e-6)
    coarse = locator.calculate_rmsds(targets[2], blocks, max_n_slices=5)
    alone = [locator.calculate_rmsd(targets[2], bb, 5) for bb in blocks]
    np.testing.assert_allclose(coarse, alone, rtol=0, atol=1e-6)


def test_blocks_of_another_size_have_no_rmsd(database, locator):
    pcu = make_topology(database, "pcu").unique_local_structures[0]
    acs = make_topology(database, "acs").unique_local_structures[0]
    tbo = make_topology(database, "tbo").unique_local_structures[0]
    blocks = [database.get_bb(name) for name in ("N10", "N198", "N16")]
    one = locator.calculate_rmsds(pcu, blocks)
    assert np.isnan(one).tolist() == [True, False, False]
    assert np.nanargmin(one) == 2
    several = locator.calculate_rmsds([tbo, acs, pcu], blocks)
    assert np.isnan(several).tolist() == [
        [False, True, True],
        [True, False, False],
        [True, False, False],
    ]
    assert np.nanargmin(several[1]) == 1
    np.testing.assert_array_equal(several[2], one)
    assert locator.calculate_rmsds([], blocks).shape == (0, 3)
    assert locator.calculate_rmsds([pcu, acs], []).shape == (2, 0)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_cap_among_all_blocks_has_no_rmsd(database, locator):
    """Its only connection point has no direction, and nobody has to hear of it."""
    pcu = make_topology(database, "pcu").unique_local_structures[0]
    blocks = [database.get_bb(name) for name in ("C_water", "N16")]
    rmsds = locator.calculate_rmsds(pcu, blocks)
    assert np.isnan(rmsds).tolist() == [True, False]


def test_a_locator_with_ideas_of_its_own_is_asked(database):
    """Programs may replace the search for the best orientation."""

    class Picky(pormake.Locator):
        def locate(self, target, bb, max_n_slices=4):
            return bb, np.arange(bb.n_connection_points), 7.0

    pcu = make_topology(database, "pcu").unique_local_structures[0]
    blocks = [database.get_bb(name) for name in ("N10", "N16")]
    rmsds = Picky().calculate_rmsds(pcu, blocks)
    np.testing.assert_array_equal(rmsds, [np.nan, 7.0])


def test_a_block_with_another_number_of_arms_is_refused(database):
    """The message names the block and both numbers."""
    target = database.get_topo("pcu").unique_local_structures[0]
    block = database.get_bb("N10")
    locator = pormake.Locator()
    message = "N10 has 3 connection points, but the slot has 6 neighbors"
    with pytest.raises(ValueError, match=message):
        locator.calculate_rmsd(target, block)
    with pytest.raises(ValueError, match=message):
        locator.locate_with_permutation(target, block, [0, 1, 2])


@pytest.mark.parametrize(("net", "block"), [("srs", "N10"), ("dia", "N3")])
@pytest.mark.parametrize("n_slices", [1, 2])
def test_the_coarsest_search_tries_one_orientation(
    database, locator, net, block, n_slices
):
    """Few points get fewer trial orientations than others, but not none."""
    target = make_topology(database, net).unique_local_structures[0]
    bb = database.get_bb(block)
    _, permutation, rmsd = locator.locate(target, bb, n_slices)
    assert sorted(permutation) == list(range(bb.n_connection_points))
    assert np.isfinite(rmsd)
    together = locator.calculate_rmsds(target, [bb], n_slices)
    assert together == pytest.approx([rmsd])


@pytest.mark.parametrize("n_slices", [0, -1, np.nan])
def test_a_search_without_orientations_is_refused(database, locator, n_slices):
    target = make_topology(database, "pcu").unique_local_structures[0]
    bb = database.get_bb("N16")
    message = f"at least one value for every angle, not {n_slices}"
    with pytest.raises(ValueError, match=message):
        locator.locate(target, bb, n_slices)
    with pytest.raises(ValueError, match=message):
        locator.calculate_rmsds(target, [bb], n_slices)
