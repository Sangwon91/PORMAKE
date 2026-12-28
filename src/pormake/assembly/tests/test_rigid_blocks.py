import numpy as np
import pytest
import scipy.sparse

from pormake.assembly import relaxation
from pormake.assembly.atom_pairs import SKIN, AtomPairs
from pormake.assembly.contacts import CLASH_FRACTION, clash_radii, total_overlap
from pormake.assembly.edge_ends import resolve_edge_ends
from pormake.assembly.moving_vectors import Arrangement, Ends
from pormake.assembly.relaxation import PACE_STEPS
from pormake.assembly.rigid_blocks import MIN_BEND, RigidBlocks
from pormake.assembly.twist import (
    CLASH_WEIGHT,
    connection_groups,
    measure_joints,
    unit,
)

from .settling_tools import DATA, bonds_and_angles, build, joined_blocks
from .test_linker_states import cyanide

# Planar linkers with and without neighbors on the ring, no linker, a large
# and a single atom as bent linkers.
MOF5 = ("pcu", "N16", "E14")
BIPHENYL = ("pcu", "N16", "E34")
UIO66 = ("fcu", "N419", "E14")
HKUST1 = ("tbo", ("N10", "N409"))
ZIF8 = ("sod", "N_tetrahedral_Zn", "E_2-methylimidazolate")
SODALITE = ("sod", "N_tetrahedral_Si", "E_oxide")
# A single atom between planar groups. The bend at sulfur is so sharp that the
# atom is far from the line between its connection points.
ETHER = ("srs", "N10", "E_oxide")
ETHER_WITHOUT_HYDROGEN = ("nbo", "N409", "E_oxide")
THIOETHER = ("srs", "N10", str(DATA / "thioether.xyz"))


def model_of(case):
    return RigidBlocks(*joined_blocks(build(*case)))


def disturbed(model, size, seed=1):
    """Return the given arrangement after a random step."""
    step = np.random.default_rng(seed).normal(size=model.n_motions)
    step[-6:] /= 10
    return model.moved(model.placed, size * step)


@pytest.mark.parametrize("case", [MOF5, BIPHENYL, UIO66, ZIF8])
def test_strain_equals_that_of_the_builder(case):
    """In these cases the best twist of a joint has no energy of its own."""
    framework = build(*case)
    topology = framework.info["topology"]
    joints = measure_joints(
        topology,
        resolve_edge_ends(topology),
        framework.info["located_bbs"],
        framework.info["permutations"],
    )
    overlap = total_overlap(
        framework.atoms, framework.bonds, framework.bond_images
    )
    model = model_of(case)
    assert model.strain(model.placed) == pytest.approx(
        joints.strain + CLASH_WEIGHT * overlap, abs=1e-6
    )


@pytest.mark.parametrize("case", [BIPHENYL, UIO66, ("stu", ("N610", "N409"))])
def test_closest_atoms_are_those_of_the_builder(case):
    framework, model = build(*case), model_of(case)
    contact = framework.info["min_contact"] / CLASH_FRACTION
    closest = model.closest(model.placed)
    # Farther ones are not listed.
    assert closest == pytest.approx(contact) or min(closest, contact) > 1.1


def test_overlap_is_what_atoms_add_to_the_strain():
    model = model_of(ZIF8)
    start = disturbed(model, 0.1)
    overlaps = []
    for steps in (0, 1, 3):
        end = model.descend(start, None, steps).arrangement
        overlaps.append(model.overlap(end))
        with_atoms = model.strain(end)
        model.clearance = 0.0
        assert model.overlap(model.descend(end, None, 0).arrangement) == 0
        without = model.strain(end)
        assert overlaps[-1] == pytest.approx(with_atoms - without)
        model.clearance = 1.0
    assert overlaps[0] > 1


def test_clearance_keeps_atoms_farther_apart():
    model = model_of(BIPHENYL)
    limit = 1.05 * model.closest(model.placed)
    before = model.strain(model.placed)
    model.clearance = limit
    assert model.strain(model.placed) > before
    relaxed, _ = model.relax(model.placed)
    assert model.closest(relaxed) > model.closest(model.placed) * 1.02


@pytest.mark.parametrize(
    "case", [BIPHENYL, HKUST1, ZIF8, SODALITE, ETHER, THIOETHER]
)
def test_derivative_agrees_with_finite_differences(case):
    model = model_of(case)
    start = disturbed(model, 0.05)
    model.min_volume = 1.1 * abs(np.linalg.det(start.cell))
    model.find_pairs(start)
    residuals, jacobian = model.residuals(start)
    assert residuals @ residuals > 1
    rng = np.random.default_rng(2)
    for _ in range(3):
        step = rng.normal(size=model.n_motions)
        ahead, behind = (
            model.residuals(model.moved(start, sign * 1e-5 * step))[0]
            for sign in (1, -1)
        )
        slope = (ahead - behind) / 2e-5
        np.testing.assert_allclose(
            jacobian @ step, slope, atol=1e-6 * np.abs(slope).max()
        )


@pytest.mark.parametrize("clearance", [1.0, 1.08])
def test_lists_of_close_atoms_hold_until_they_are_outdated(clearance):
    """A model that kept its lists sees the same overlap as a new one."""
    model = model_of(BIPHENYL)
    model.clearance = clearance
    rng = np.random.default_rng(5)
    arrangement, kept = model.placed, []
    model.find_pairs(arrangement)
    for size in [0.02] * 8 + [0.4] * 2 + [0.02] * 8:
        step = size * rng.normal(size=model.n_motions)
        step[-6:] /= 10
        arrangement = model.moved(arrangement, step)
        kept.append(not model._is_outdated(arrangement))
        if not kept[-1]:
            model.find_pairs(arrangement)
        residuals, _ = model.residuals(arrangement)
        new = model_of(BIPHENYL)
        new.clearance = clearance
        assert residuals @ residuals == pytest.approx(new.strain(arrangement))
    assert 0 < sum(kept) < len(kept)


def test_only_the_shape_counts():
    """Turning everything, or shifting it, changes no strain and no step."""
    model = model_of(ZIF8)
    start = disturbed(model, 0.3)
    turn = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    turn *= np.linalg.det(turn)
    turned = start._replace(
        centers=start.centers @ turn + [1.0, 2.0, 3.0],
        rotations=start.rotations @ turn,
        cell=start.cell @ turn,
    )
    assert model.strain(turned) == pytest.approx(model.strain(start), rel=1e-9)
    strains = [model.relax(a, steps=5)[1] for a in (start, turned)]
    assert strains[1] == pytest.approx(strains[0], rel=1e-6)


@pytest.mark.parametrize("case", [ZIF8, SODALITE])
def test_relaxed_blocks_stay_rigid(case):
    model = model_of(case)
    start = disturbed(model, 0.05)
    arrangement, strain = model.relax(start)
    assert strain < 0.1 * model.strain(start)
    for before, after in zip(
        model.blocks, model.placed_blocks(arrangement), strict=True
    ):
        old, new = before.atoms.positions, after.atoms.positions
        assert np.array_equal(before.atoms.numbers, after.atoms.numbers)
        np.testing.assert_allclose(
            np.linalg.norm(new[:, None] - new, axis=2),
            np.linalg.norm(old[:, None] - old, axis=2),
            atol=1e-9,
        )
    np.testing.assert_allclose(
        np.linalg.det(arrangement.rotations), 1.0, atol=1e-9
    )


def measured_again(model, arrangement):
    """Return the strain of the blocks as they are placed."""
    again = RigidBlocks(
        model.placed_blocks(arrangement),
        np.hstack([model.first, model.second, model.images]),
        arrangement.cell,
    )
    return again.strain(again.placed)


def test_strain_of_the_placed_blocks_is_the_reported_one():
    model = model_of(ZIF8)
    arrangement, strain = model.relax(disturbed(model, 0.05), steps=3)
    assert measured_again(model, arrangement) == pytest.approx(strain, rel=1e-9)


def test_relaxing_never_adds_strain():
    model = model_of(HKUST1)
    strains = [model.strain(model.placed)]
    for steps in range(1, 6):
        strains.append(model.relax(model.placed, steps=steps)[1])
    assert strains == sorted(strains, reverse=True)


def test_relaxing_ends_where_no_step_helps():
    """Steps that went well for long are too long for where atoms touch."""
    model = model_of(("fee", "N572", "E203"))
    model.min_volume = abs(np.linalg.det(model.placed.cell))
    relaxed, strain = model.relax(model.placed, steps=500)
    _, again = model.relax(relaxed, steps=500)
    assert again == pytest.approx(strain, rel=1e-6)


def test_motions_restrict_the_relaxation():
    """Here only the volume of the cell may change."""
    model = model_of(MOF5)
    grown = model.placed.cell * 1.02
    start = model.placed._replace(
        centers=model.placed.centers * 1.02, cell=grown
    )
    swelling = np.zeros((model.n_motions, 1))
    swelling[-6:-3] = 3**-0.5
    arrangement, _ = model.relax(start, scipy.sparse.csr_matrix(swelling))
    np.testing.assert_array_equal(arrangement.rotations, start.rotations)
    np.testing.assert_allclose(arrangement.cell, model.placed.cell, atol=1e-6)


def test_how_motions_are_stored_does_not_matter(monkeypatch):
    model = model_of(ZIF8)
    start = disturbed(model, 0.1)
    motions = scipy.sparse.identity(model.n_motions, format="csr")[:, :60]
    full = model.descend(start, motions, 5)
    monkeypatch.setattr(relaxation, "MAX_FULL", 0)
    sparse = model.descend(start, motions, 5)
    assert full.strains[-1] < full.strains[0]
    np.testing.assert_allclose(sparse.strains, full.strains, rtol=1e-6)


def test_hinges_keep_the_order_of_individual_motions(monkeypatch):
    model = model_of(SODALITE)
    start = disturbed(model, 0.1)
    monkeypatch.setattr(relaxation, "MAX_DENSE", 0)
    expected = model.descend(start, None, 5)
    monkeypatch.setattr(relaxation, "MIN_BLOCKS_FOR_ORDER", 0)
    actual = model.descend(start, None, 5)
    np.testing.assert_array_equal(actual.strains, expected.strains)
    np.testing.assert_array_equal(
        actual.arrangement.centers, expected.arrangement.centers
    )


def test_block_order_solves_the_same_damped_equations(monkeypatch):
    """Every step, including a shorter retry, balances the forces."""
    model = model_of(ZIF8)
    start = disturbed(model, 0.1)
    model.find_pairs(start)
    residuals, jacobian = model.residuals(start)
    normal = jacobian.T @ jacobian
    gradient = jacobian.T @ residuals
    monkeypatch.setattr(relaxation, "MAX_DENSE", 0)
    monkeypatch.setattr(relaxation, "MIN_BLOCKS_FOR_ORDER", 0)
    order = relaxation._BlockOrder(model.n_motions)
    diagonal = scipy.sparse.identity(model.n_motions, format="csc")
    for matrix in (normal, 2 * normal, diagonal, normal):
        solve = relaxation._damped_solver(matrix, gradient, order)
        for damping in (0.01, 0.06):
            step = solve(damping)
            np.testing.assert_allclose(
                matrix @ step + damping * step, gradient, rtol=1e-9, atol=1e-9
            )


def test_a_cell_is_held_at_its_smallest_volume():
    model = model_of(MOF5)
    volume = abs(np.linalg.det(model.placed.cell))
    assert model.strain(model.placed) == pytest.approx(6.0, abs=1e-6)
    model.min_volume = 1.05 * volume
    expected = 6.0 + 6 * CLASH_WEIGHT * np.log(1.05) ** 2
    assert model.strain(model.placed) == pytest.approx(expected, rel=1e-6)
    relaxed, _ = model.relax(model.placed)
    assert abs(np.linalg.det(relaxed.cell)) > 1.03 * volume


def test_rounding_does_not_decide_whether_a_cell_is_at_its_smallest_volume():
    """A search often starts there, and its first step depends on it."""
    model = model_of(ZIF8)
    volume = abs(np.linalg.det(model.placed.cell))
    steps = []
    for error in (1e-12, -1e-12):
        model.min_volume = volume * (1 + error)
        path = model.descend(model.placed, None, 1)
        steps.append(path.arrangement.cell)
    np.testing.assert_allclose(*steps, atol=1e-6)


@pytest.mark.parametrize("size", [3, 40])
def test_the_basis_of_a_subspace_does_not_depend_on_rounding(size):
    """The images of all axes are equally long here."""
    rng = np.random.default_rng(2)
    projector = np.eye(size) - np.full((size, size), 1 / size)
    basis = relaxation.basis_of(projector)
    np.testing.assert_allclose(basis @ basis.T, np.eye(size - 1), atol=1e-9)
    np.testing.assert_allclose(basis.T @ basis, projector, atol=1e-9)
    for _ in range(5):
        error = 1e-13 * rng.normal(size=projector.shape)
        np.testing.assert_allclose(
            relaxation.basis_of(projector + error), basis, atol=1e-9
        )


def test_no_room_is_infinite_strain():
    model = model_of(ZIF8)
    tiny = model.placed._replace(cell=0.3 * model.placed.cell)
    assert model.strain(tiny) == np.inf


class TestLinkers:
    def test_a_straight_linker_spans_its_whole_length(self, database):
        """The two half bonds and C-N cover 0.75 + 1.15 + 0.75 Å."""
        node = database.get_bb("N_octahedral_Fe")
        blocks = [node, cyanide(), node.copy()]
        joints = [(0, 0, 1, 0, 0, 0, 0), (1, 1, 2, 0, 0, 0, 0)]
        model = RigidBlocks(blocks, joints, 15 * np.eye(3))
        (pair,) = model._facing()
        first, last, axis, span = pair
        assert (first, last, axis) == ((0, 0), (2, 0), 1)
        np.testing.assert_allclose(span, [0, 0, 2.65])

    def test_each_bent_hinge_sees_both_neighboring_planes(self):
        """Each sulfur in the thioether joins two planar groups."""
        model = model_of(THIOETHER)
        indices, _ = model._planes_beside
        count = model.hinges.sum()
        assert count > 1
        np.testing.assert_array_equal(np.bincount(indices), np.full(count, 2))

    @pytest.mark.parametrize(
        ("case", "bent", "hinge"),
        [(MOF5, False, False), (ZIF8, True, False), (SODALITE, True, True)],
    )
    def test_kinds(self, case, bent, hinge):
        model = model_of(case)
        assert model.linkers.sum() == len(model.first) / 2
        assert (model.bent[model.linkers] == bent).all()
        assert (model.hinges[model.linkers] == hinge).all()
        assert not (model.bent | model.hinges)[~model.linkers].any()

    @pytest.mark.parametrize(
        ("linker", "stepped"), [("E14", False), ("E6", True), ("E1", False)]
    )
    def test_parallel_connections_side_by_side(self, linker, stepped):
        model = model_of(("pcu", "N16", linker))
        assert not model.bent.any()
        assert (model.stepped[model.linkers] == stepped).all()
        assert not model.stepped[~model.linkers].any()

    def test_a_soft_angle_takes_up_the_strain(self):
        """Bonds and tetrahedra hardly change, the angles at oxygen do."""
        model = model_of(SODALITE)
        relaxed, _ = model.relax(disturbed(model, 0.05))
        blocks = model.placed_blocks(model.lay_hinges(relaxed))
        joints = np.hstack([model.first, model.second, model.images])
        lengths, at_silicon = bonds_and_angles(
            blocks, joints, relaxed.cell, "Si"
        )
        _, at_oxygen = bonds_and_angles(blocks, joints, relaxed.cell, "O")
        np.testing.assert_allclose(lengths, 1.61, atol=0.02)
        assert np.ptp(at_silicon) < 0.5 * np.ptp(at_oxygen)

    def test_hinges_point_to_their_neighbors(self):
        model = model_of(SODALITE)
        relaxed, _ = model.relax(disturbed(model, 0.05))
        laid = model.lay_hinges(relaxed)
        blocks = model.placed_blocks(laid)
        for (a, p), (b, q), image in zip(
            model.first, model.second, model.images, strict=True
        ):
            shift = image @ laid.cell
            gap = blocks[b].connection_points[q] + shift
            gap -= blocks[a].connection_points[p]
            assert np.linalg.norm(gap) < 0.1

    @pytest.mark.parametrize(
        "case", [SODALITE, ETHER, ETHER_WITHOUT_HYDROGEN, THIOETHER]
    )
    def test_strain_does_not_depend_on_how_a_hinge_is_turned(self, case):
        """Planar groups next to a single atom have a twist and contacts."""
        model = model_of(case)
        start = disturbed(model, 0.05)
        arrangement, strain = model.relax(start, steps=5)
        laid = model.lay_hinges(arrangement)

        assert model.strain(laid) == pytest.approx(strain, rel=1e-9)
        assert measured_again(model, laid) == pytest.approx(strain, rel=1e-9)
        assert measured_again(model, arrangement) == pytest.approx(strain)
        assert np.ptp([strain, model.strain(start)]) > 0.1

    @pytest.mark.parametrize("case", [ETHER, ETHER_WITHOUT_HYDROGEN])
    def test_a_twist_is_seen_across_a_single_atom(self, case):
        """It is the one between the planes of the two neighbors."""
        model = model_of(case)
        relaxed, strain = model.relax(model.placed)
        blocks = model.placed_blocks(model.lay_hinges(relaxed))
        groups = [connection_groups(block) for block in blocks]
        hinges = np.flatnonzero(model.hinges)
        joints = np.vstack(
            [
                np.hstack([model.first, model.second]),
                np.hstack([model.second, model.first]),
            ]
        )
        loss = 0.0
        for hinge in hinges:
            near = joints[joints[:, 0] == hinge]
            normals = [groups[b].normals[p] for b, p in near[:, 2:]]
            first, second = blocks[hinge].connection_points
            loss += 2 * np.dot(np.cross(*normals), unit(second - first)) ** 2
        assert loss > 1
        assert strain > 0.99 * loss

    def test_minimum_bend(self):
        """An angle of 165 degrees and more counts as straight."""
        model = model_of(ZIF8)
        first, second = model.directions[int(np.flatnonzero(model.bent)[0])]
        angle = np.degrees(np.arccos(first @ second))
        assert angle < 180 - MIN_BEND


def test_pairs_of_atoms_have_distinct_codes_with_short_integers():
    model = model_of(MOF5)
    n = len(model.numbers)
    first, second = np.divmod(np.arange(0, n * n, 97), n)
    images = np.stack([first % 3, second % 3, first % 2], axis=1) - 1

    codes = model._pairs._pair_codes(first, second, images)
    # The default integers of a web browser have 32 bits.
    short = model._pairs._pair_codes(
        *(v.astype(np.int32) for v in (first, second, images))
    )

    assert len(np.unique(codes)) == len(codes)
    np.testing.assert_array_equal(short, codes)

    # Adjacent digits in the code cannot overlap within the image limit.
    images = np.array(
        [
            [1, 0, 0],
            [0, 512 - 1, 0],
            [0, -1, 0],
            [1, -1, 0],
            [0, 1, 0],
            [0, 0, 511],
            [0, 0, -511],
        ]
    )
    first = np.zeros(len(images), int)
    codes = model._pairs._pair_codes(first, first + 1, images)
    assert len(set(codes)) == len(images)


def test_curvature_along_one_translation_is_the_second_derivative():
    """Displace one block along x. Its displacement is also the step length."""
    model = model_of(MOF5)
    at = model.placed
    axis = np.eye(model.n_motions)[:, :1]
    step, curvature = model.softest_motion(at, scipy.sparse.csr_matrix(axis))
    np.testing.assert_allclose(abs(step), axis[:, 0])
    h = 1e-4
    above, below = [model.strain(model.moved(at, s * step)) for s in (h, -h)]
    expected = (above + below - 2 * model.strain(at)) / h**2
    assert expected > 0
    assert curvature == pytest.approx(expected, rel=1e-4)


class TestDescent:
    """A search that is one of many ends where going on is not worth it."""

    @pytest.fixture(scope="class")
    def model(self):
        # The last of its 26 steps change next to nothing.
        return model_of(ETHER)

    def descend(self, model, **options):
        motions = scipy.sparse.identity(model.n_motions, format="csr")
        return model.descend(disturbed(model, 0.1), motions, 60, **options)

    def test_a_translation_of_all_blocks_cannot_release_strain(self, model):
        """Moving the origin leaves every bond and contact unchanged."""
        shifts = np.zeros((model.n_motions, 3))
        shifts[: 3 * model.n] = np.tile(np.eye(3), (model.n, 1))
        start = disturbed(model, 0.1)
        path = model.descend(start, scipy.sparse.csr_matrix(shifts), 1)
        assert path.is_done
        assert len(path.strains) == 1
        np.testing.assert_array_equal(path.arrangement.centers, start.centers)

    def test_without_a_goal_it_is_a_relaxation(self, model):
        path = self.descend(model)
        relaxed, strain = model.relax(disturbed(model, 0.1))
        assert path.strains[-1] == pytest.approx(strain, rel=1e-9)
        np.testing.assert_allclose(
            path.arrangement.cell, relaxed.cell, atol=1e-6
        )
        assert (np.diff(path.strains) <= 0).all()

    def test_it_ends_where_little_changes(self, model):
        exact, rough = self.descend(model), self.descend(model, goal=np.inf)
        assert rough.is_done
        assert len(rough.strains) < len(exact.strains)
        assert rough.strains[-1] == pytest.approx(exact.strains[-1], rel=1e-3)

    def test_it_is_exact_as_long_as_it_is_the_best(self, model):
        exact = self.descend(model)
        goals = 0.5 * exact.strains[-1], 2 * exact.strains[-1]
        worse, best = (self.descend(model, goal=goal) for goal in goals)
        assert len(worse.strains) <= len(best.strains) <= len(exact.strains)
        assert worse.strains[-1] == pytest.approx(best.strains[-1], rel=1e-3)

    def test_it_ends_far_from_a_goal(self, model):
        """How long it goes on depends on steps and never on time."""
        rough = self.descend(model, goal=np.inf)
        hopeless = self.descend(model, goal=-1e9)
        assert hopeless.is_done
        assert PACE_STEPS < len(hopeless.strains) < len(rough.strains)


@pytest.mark.parametrize("clearance", [1.0, 1.08, 1.15])
def test_motion_and_clearance_share_the_neighbor_list_margin(clearance):
    """Two carbons approach by the sum of their individual displacements."""
    numbers = np.array([6, 6])
    atoms = Ends(np.arange(2), np.zeros((2, 3)))
    pairs = AtomPairs(
        atoms, numbers, np.empty((0, 5), int), [np.empty((0, 3), int)] * 2
    )
    start = Arrangement(
        np.array([[0.0, 0, 0], [4, 0, 0]]),
        np.tile(np.eye(3), (2, 1, 1)),
        20 * np.eye(3),
    )
    assert pairs.find(start, clearance)
    remaining = SKIN - (clearance - 1) * clash_radii(numbers).sum()
    for extra in (-0.01, 0.01):
        move = (remaining + extra) / 2 * np.array([[1, 0, 0], [-1, 0, 0]])
        for shift in (0.0, 2.0):
            moved = start._replace(centers=start.centers + move + shift)
            assert pairs.is_outdated(moved, clearance) == (extra > 0)
