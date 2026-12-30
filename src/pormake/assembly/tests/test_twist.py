import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake
from pormake.assembly.tests.ring_tools import TwoRings, make_block, ring
from pormake.assembly.twist import (
    CONTACT_WEIGHT,
    REFERENCE,
    TWISTS,
    VDW_RADII,
    Tips,
    axis_frame,
    connection_groups,
    connection_normals,
    coplanar_twist,
    joint_energy,
    measure_joints,
    preferred_twist,
    turning_energy,
)


@pytest.mark.parametrize("number", [1, 6, 7, 8, 9, 10, 16, 17])
@pytest.mark.parametrize("bonds", [1, 2])
def test_hydrogen_contacts_across_a_joint(number, bonds):
    """Only H with N, O or F is exempt beyond the third bond."""

    def tip(element, distance):
        """One atom, half an angstrom behind the cut, with no plane."""
        return Tips(
            np.array(0j),
            np.array([0.5]),
            np.array([0j]),
            np.array([distance]),
            np.array([element]),
        )

    one, other = tip(1, 1), tip(number, bonds)
    overlap = VDW_RADII[1] + VDW_RADII[number] - 1
    cost = (
        0 if bonds == 1 or number in (7, 8, 9) else CONTACT_WEIGHT * overlap**2
    )
    for a, b in ((one, other), (other, one)):
        assert joint_energy(a, b) == pytest.approx(cost)
        assert joint_energy(a, b, gap=5) == 0


def test_off_axis_atoms_can_touch_only_near_alignment():
    """Two carbon atoms sweep circles of radii 2 and 1, 3.2 Å apart axially."""

    def carbon(radius):
        return Tips(
            planes=np.array(0j),
            depths=np.array([1.1]),
            offsets=np.array([complex(radius)]),
            bonds=np.array([2]),
            numbers=np.array([6]),
        )

    # At alignment their radial separation is 1 Å. A quarter turn
    # increases it to sqrt(5) Å and the spheres no longer overlap.
    overlap = 2 * VDW_RADII[6] - np.hypot(3.2, 1.0)
    assert overlap > 0
    for inner, outer in [(1, 2), (2, 1)]:
        energy = turning_energy(carbon(inner), carbon(outer), gap=1.0)
        np.testing.assert_allclose(
            energy(np.radians([0, 90, 180])),
            [CONTACT_WEIGHT * overlap**2, 0, 0],
            rtol=1e-12,
            atol=1e-14,
        )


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


def test_plane_is_that_of_the_atom_the_neighbor_is_bonded_to(tmp_path):
    """A file may list a bond from a connection point to a hydrogen as well.

    The carbon next to both is a CH2 group and has no plane, while the
    hydrogen, its carbon and the connection point span one.
    """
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
        [(0, 2), (0, 4), (1, 4), (2, 4), (3, 4)],
    )
    np.testing.assert_array_equal(connection_normals(ch2)[0], np.zeros(3))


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


def facing(first, second):
    """Return what two blocks see of each other across a joint.

    Both use their first connection point, and the second one is turned so
    that the planes at the joint coincide.
    """
    tips = []
    for bb, side in ((first, 1), (second, -1)):
        atom = bb.atoms.positions[bb.attached_atoms[0]]
        outward = bb.connection_points[0] - atom
        tips.append(
            connection_groups(bb).tips(0, axis_frame(side * outward), side)
        )
    here, there = tips
    start = coplanar_twist(here, there) or 0.0
    return here, there.turned([start]), there.turned(start + TWISTS)


def preferred_angle(first, second):
    """Return the angle between the planes that two blocks prefer."""
    here, _, there = facing(first, second)
    angle = np.degrees(preferred_twist(joint_energy(here, there))) % 180
    return min(angle, 180 - angle)


class TestPreferredTwist:
    """Compare with what is known about small molecules."""

    def test_benzoate_is_planar(self, tmp_path, database):
        carboxylate = database.get_bb("N16")
        angle = preferred_angle(carboxylate, ring(tmp_path, "phenylene"))
        assert angle == pytest.approx(0, abs=0.5)

    def test_biphenyl_is_not(self, tmp_path):
        """Electron diffraction gives 44 degrees."""
        phenylene = ring(tmp_path, "phenylene")
        assert preferred_angle(phenylene, phenylene) == pytest.approx(42, abs=4)

    def test_nitrogen_leaves_more_room_than_ch(self, tmp_path):
        """2-Phenylpyridine is flatter than biphenyl, but not planar."""
        phenylene = ring(tmp_path, "phenylene")
        pyridine = ring(tmp_path, "pyridine", nitrogen=(1,))
        assert 15 < preferred_angle(phenylene, pyridine) < 38

    @pytest.mark.parametrize(
        ("others", "least"), [("CCl CCl CH CH", 50), ("CBr CBr CH CH", 60)]
    )
    def test_bulky_neighbors_turn_a_carboxylate(
        self, tmp_path, database, others, least
    ):
        """2,6-Dihalobenzoic acids are far from planar."""
        crowded = ring(tmp_path, "crowded", others)
        assert preferred_angle(database.get_bb("N16"), crowded) > least

    def test_alkyne_keeps_the_groups_behind_it_apart(self, tmp_path):
        """Without contacts, conjugation alone decides."""
        phenylene = ring(tmp_path, "phenylene")
        here, _, there = facing(phenylene, phenylene)
        energy = joint_energy(here, there, gap=4.0)
        assert np.degrees(preferred_twist(energy)) == pytest.approx(0, abs=0.5)
        np.testing.assert_allclose(energy, 1 - np.cos(2 * TWISTS), atol=1e-6)


def test_energy_does_not_depend_on_which_block_comes_first(tmp_path, database):
    first = ring(tmp_path, "one", "CCl CH CH CH")
    second = database.get_bb("N16")
    here, aligned, _ = facing(first, second)
    there, back, _ = facing(second, first)
    assert joint_energy(here, aligned) == pytest.approx(
        joint_energy(there, back), abs=1e-6
    )


def random_tips(rng):
    """Return a side of a joint with atoms up to 4 angstrom from its axis."""
    n = rng.integers(1, 9)
    return Tips(
        planes=rng.uniform(0, 1) * np.exp(1j * rng.uniform(0, 2 * np.pi)),
        depths=rng.uniform(-0.5, 2, n),
        offsets=rng.uniform(0, 4, n) * np.exp(1j * rng.uniform(0, 7, n)),
        bonds=rng.integers(0, 3, n),
        numbers=rng.choice([1, 6, 7, 8, 17], n),
    )


@pytest.mark.parametrize("seed", range(20))
def test_a_turning_group_has_the_energy_of_each_position(seed):
    """Atoms that never touch are left out, and nothing else is."""
    rng = np.random.default_rng(seed)
    here, there = random_tips(rng), random_tips(rng)
    gap = rng.choice([0.0, 1.0])
    np.testing.assert_allclose(
        turning_energy(here, there, gap)(TWISTS),
        joint_energy(here, there.turned(TWISTS), gap),
        atol=1e-9,
    )


def test_block_of_a_single_atom_has_no_preference(tmp_path):
    atom = make_block(
        tmp_path, "atom", [("X", 1, 0, 0), ("Zn", 0, 0, 0)], [(0, 1)]
    )
    here, _, there = facing(atom, ring(tmp_path, "phenylene"))
    np.testing.assert_array_equal(joint_energy(here, there), 0)


def test_preferred_twist_lies_between_the_samples():
    for angle in (0.0, 40.4, 121.7, 359.2):
        energy = 1 - np.cos(TWISTS - np.radians(angle))
        found = np.degrees(preferred_twist(energy)) % 360
        # Energies are rounded so that noise does not decide between equals.
        assert found == pytest.approx(angle, abs=0.4)


def test_noise_does_not_decide_between_equal_twists():
    """The second minimum is slightly lower, and there is a high one."""
    energy = 1 - np.cos(3 * (TWISTS - np.radians(42)))
    n = len(TWISTS) // 3
    energy[:n] += 0.2
    assert np.degrees(preferred_twist(energy)) == pytest.approx(42, abs=0.1)
    energy[:n] += 0.2
    assert np.degrees(preferred_twist(energy)) == pytest.approx(162, abs=0.1)


@pytest.mark.parametrize("height", [0.01, 0.3, 2.0])
def test_preferred_twist_moves_as_little_as_the_energy(height):
    """Rounding the energy made steps of up to 0.3 degrees out of an error."""
    energy = height * (1 - np.cos(2 * (TWISTS - 0.5)))
    expected = np.degrees(preferred_twist(energy))
    for seed in range(20):
        error = 1e-6 * np.random.default_rng(seed).normal(size=energy.shape)
        found = np.degrees(preferred_twist(energy + error))
        assert found == pytest.approx(expected, abs=0.1 * 0.01 / height)


def test_preferred_twist_is_the_first_of_equal_ones():
    twist = preferred_twist(1 - np.cos(4 * TWISTS))
    assert twist == pytest.approx(0, abs=1e-9)
    assert preferred_twist(np.zeros(len(TWISTS))) == 0


class TestMeasureJoints:
    """The numbers that decide which of two structures is better."""

    def measure(self, tmp_path, twist, change=lambda linker: None):
        rings = TwoRings(tmp_path)
        linker = rings.bbs[2].copy()
        c, s = np.cos(np.radians(twist)), np.sin(np.radians(twist))
        linker.atoms.positions = linker.atoms.positions @ np.array(
            [[1, 0, 0], [0, c, s], [0, -s, c]]
        ) + [10, 10, 10]
        change(linker)
        topology = pormake.Database().get_topo("pcu").copy()
        topology.atoms = topology.atoms[:3]
        topology.atoms.set_cell(rings.cell)
        return measure_joints(
            topology, [rings.edge], [*rings.bbs[:2], linker], rings.permutations
        )

    def test_residuals_count_from_the_preferred_angle(self, tmp_path):
        flat = self.measure(tmp_path, 0).residuals[2]
        best = self.measure(tmp_path, 42).residuals[2]
        perpendicular = self.measure(tmp_path, 90).residuals[2]
        np.testing.assert_allclose(flat, 42, atol=4)
        np.testing.assert_allclose(best, 0, atol=4)
        np.testing.assert_allclose(perpendicular, 48, atol=4)
        np.testing.assert_allclose(flat + perpendicular, 90, atol=0.1)

    def test_nodes_have_no_residuals(self, tmp_path):
        assert np.isnan(self.measure(tmp_path, 0).residuals[:2]).all()

    def test_strain_vanishes_for_a_perfect_joint(self, tmp_path):
        angle = 42 + self.measure(tmp_path, 42).residuals[2, 0]
        perfect = min(
            self.measure(tmp_path, a).strain for a in (angle, 84 - angle)
        )
        assert perfect == pytest.approx(0, abs=0.03)

    def test_strain_counts_gaps_and_bends(self, tmp_path):
        reference = self.measure(tmp_path, 42).strain

        def shift(linker):
            linker.atoms.positions += [0, 0, 0.3]

        # 0.3 angstrom at both ends, 100 per square angstrom.
        gap = self.measure(tmp_path, 42, shift).strain - reference
        assert gap == pytest.approx(2 * 100 * 0.3**2, rel=0.05)

        def tilt(linker):
            # The connection points stay, the atoms they belong to move.
            offsets = linker.atoms.positions - linker.centroid
            bent = np.tan(np.radians(10)) * 0.75
            for k, atom in enumerate(linker.attached_atoms):
                offsets[atom] += [0, 0, bent * (-1) ** k]
            linker.atoms.positions = offsets + linker.centroid

        bend = self.measure(tmp_path, 42, tilt).strain - reference
        assert bend == pytest.approx(2 * 15 * np.radians(10) ** 2, rel=0.4)


@pytest.mark.parametrize("name", ["N16", "N10", "N337", "E14", "E1", "E185"])
def test_groups_can_be_moved_with_their_block(database, name):
    """The shortcut gives what a new search on the moved block finds."""
    bb = database.get_bb(name)
    moved = bb.copy()
    rotation = Rotation.from_rotvec([0.4, -1.9, 0.7]).as_matrix()
    moved.atoms.positions = bb.atoms.positions @ rotation + [3.0, 1.0, -2.0]
    groups, expected = (
        connection_groups(bb).moved(moved),
        connection_groups(moved),
    )
    np.testing.assert_allclose(groups.vectors, expected.vectors, atol=1e-9)
    # The sign of a normal is arbitrary.
    np.testing.assert_allclose(
        np.einsum("ni,nj->nij", groups.normals, groups.normals),
        np.einsum("ni,nj->nij", expected.normals, expected.normals),
        atol=1e-9,
    )


def test_only_a_linker_in_one_piece_joins_its_nodes(database, tmp_path):
    """Two caps on the same axis pass on no plane."""
    ethyne = database.get_bb("E44")
    assert connection_groups(ethyne).joins_nodes
    caps = pormake.cap_ends(ethyne, ends=[0])
    groups = connection_groups(caps)
    assert groups.is_straight and not groups.joins_nodes
    assert groups.attached == [0, -1]
    atoms = [("H", 0.33, 0, 0), ("X", 0, 0, 0)]
    atoms += [("H", 4.67, 0, 0), ("X", 5, 0, 0)]
    two = make_block(tmp_path, "two", atoms, [(0, 1), (2, 3)])
    assert connection_groups(two).is_straight
    assert not connection_groups(two).joins_nodes


def test_open_ends_have_no_plane(database):
    """The ring is still there, but it is not bonded to the neighbor."""
    linker = database.get_bb("E14")
    point = linker.connection_point_indices[1]
    bonds = linker.bonds[(linker.bonds != point).all(axis=1)]
    block = pormake.BuildingBlock.from_atoms(linker.atoms, "open", bonds)
    first, second = connection_normals(block)
    np.testing.assert_allclose(np.linalg.norm(first), 1)
    np.testing.assert_array_equal(second, 0)


def test_empty_places_at_a_joint_do_not_repel_each_other():
    """Padding shorter lists of atoms must not add contacts at the origin."""
    tip = Tips(
        planes=np.array(0j),
        depths=np.array([1.0, 0.0]),
        offsets=np.array([0j, 0j]),
        bonds=np.array([1, 0]),
        numbers=np.array([6, 0]),
    )
    assert joint_energy(tip, tip) == 0


def test_rounding_does_not_choose_the_side_of_a_normal(database):
    """Neither do the last digits choose the atoms that define a frame."""
    rng = np.random.default_rng(1)
    for name in ("E14", "E_bromanilate", "N16", "N79", "N163", "N651"):
        block = database.get_bb(name)
        expected = connection_groups(block)
        for _ in range(5):
            other = block.copy()
            other.atoms.positions += 1e-12 * rng.normal(
                size=block.atoms.positions.shape
            )
            found = connection_groups(other)
            assert found.corners == expected.corners
            np.testing.assert_allclose(
                found.normals, expected.normals, atol=1e-6
            )


@pytest.mark.parametrize(
    "axis", [REFERENCE, -REFERENCE, REFERENCE[::-1], [1, 0, 0]]
)
def test_a_frame_stays_right_handed_even_along_the_reference(axis):
    """Each axis, including one parallel to the reference, defines a frame."""
    frame = axis_frame(axis)
    np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(frame) == pytest.approx(1)
    np.testing.assert_allclose(frame[0], axis / np.linalg.norm(axis))
    np.testing.assert_allclose(
        axis_frame(np.multiply(axis, 3)), frame, atol=1e-12
    )
