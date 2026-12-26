from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake
from pormake.assembly.choice import SAME_COST
from pormake.assembly.contacts import CLASH_FRACTION, total_overlap
from pormake.assembly.edge_ends import EdgeEnds, resolve_edge_ends
from pormake.assembly.twist import (
    TWISTS,
    _clash_function,
    _coplanar_twist,
    _find_surroundings,
    _first_valley,
    _gather,
    _mount,
    axis_frame,
    connection_groups,
    connection_normals,
    joint_energy,
    lay_linkers,
    measure_joints,
    preferred_twist,
    stand_up,
)


def make_block(tmp_path, name, atoms, bonds):
    lines = [f"{s} {x} {y} {z}" for s, x, y, z in atoms]
    lines += [f"{i} {j} S" for i, j in bonds]
    path = tmp_path / f"{name}.xyz"
    path.write_text("\n".join([str(len(atoms)), name, *lines]) + "\n")
    return pormake.BuildingBlock(path)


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
    start = _coplanar_twist(here, there) or 0.0
    return here, there.turned([start]), there.turned(start + TWISTS)


def preferred_angle(first, second):
    """Return the angle between the planes that two blocks prefer."""
    here, _, there = facing(first, second)
    angle = np.degrees(preferred_twist(joint_energy(here, there))) % 180
    return min(angle, 180 - angle)


def ring(tmp_path, name, others="CH CH CH CH", nitrogen=()):
    """Return a phenylene with other groups next to its connection points.

    ``others`` lists what is attached to the carbon atoms beside the first
    and the second connection point, and ``nitrogen`` which of them are
    nitrogen atoms without anything attached.
    """
    lengths = {"H": 1.08, "Cl": 1.74, "Br": 1.90}
    angles = np.radians([0, 60, -60, 180, 120, -120])
    out = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(6)])
    atoms = [("C", *(1.39 * v)) for v in out]
    bonds = [(0, 1), (0, 2), (1, 4), (2, 5), (3, 4), (3, 5)]
    for k in (0, 3):
        bonds.append((k, len(atoms)))
        atoms.append(("X", *(2.14 * out[k])))
    for k, group in zip((1, 2, 4, 5), others.split(), strict=True):
        symbol = group.removeprefix("C")
        if k in nitrogen:
            atoms[k] = ("N", *atoms[k][1:])
            continue
        bonds.append((k, len(atoms)))
        atoms.append((symbol, *((1.39 + lengths[symbol]) * out[k])))
    return make_block(tmp_path, name, atoms, bonds)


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


def test_a_valley_is_found_and_not_its_edge():
    """The first valley that is as deep as others counts, down to its bottom."""
    costs = np.array([9, 5, 1.0001, 1.0, 4, 2, 4, 1.0 - 1e-6, 3, 0.0])
    assert _first_valley(costs) == 2
    # Both ends are only neighbors.
    assert _first_valley(np.array([0.0, 1.0, 2.0, 3.0])) == 0
    flat = 1.0 + 1e-6 * np.random.default_rng(0).normal(size=20)
    assert _first_valley(flat, SAME_COST) == 0


def test_preferred_twist_is_the_first_of_equal_ones():
    twist = preferred_twist(1 - np.cos(4 * TWISTS))
    assert twist == pytest.approx(0, abs=1e-9)
    assert preferred_twist(np.zeros(len(TWISTS))) == 0


class TwoRings:
    """Two phenylene nodes with a third one as the linker between them."""

    def __init__(self, tmp_path, twist=0.0):
        phenylene = ring(tmp_path, "phenylene")
        self.cell = 40 * np.eye(3)
        x = phenylene.connection_points[0, 0]
        first, second = phenylene.copy(), phenylene.copy()
        # The linker reaches from -x to x.
        first.atoms.positions += [10 - 2 * x, 10, 10]
        c, s = np.cos(twist), np.sin(twist)
        second.atoms.positions = second.atoms.positions @ np.array(
            [[1, 0, 0], [0, c, s], [0, -s, c]]
        ) + [10 + 2 * x, 10, 10]
        self.bbs = [first, second, phenylene]
        # The first connection point of a ring lies towards +x.
        self.edge = EdgeEnds(2, (0, 1), (0, 0), (0, 0, 0))
        self.permutations = [[0], [1], [1, 0]]

    def reversed(self):
        """Return the same edge, but listed from its other end."""
        other = replace(self.edge, nodes=self.edge.nodes[::-1])
        return other, [*self.permutations[:2], self.permutations[2][::-1]]

    def lay(self, edge, permutations):
        (linker,) = lay_linkers(
            [edge], self.cell, self.bbs, permutations
        ).values()
        return linker

    def angle(self, linker, node):
        """Return the signed angle from the plane of a node to the linker."""
        planes = []
        for bb in (self.bbs[node], linker):
            normal = connection_normals(bb)[0]
            planes.append((normal[1] + 1j * normal[2]) ** 2)
        return np.degrees(np.angle(planes[1] / planes[0])) / 2


def test_linker_takes_the_twist_that_both_of_its_ends_prefer(tmp_path):
    rings = TwoRings(tmp_path)
    linker = rings.lay(rings.edge, rings.permutations)
    assert abs(rings.angle(linker, 0)) == pytest.approx(42, abs=4)


def test_linkers_turn_the_same_way_whichever_end_is_listed_first(tmp_path):
    """Both senses are equally good, so only a rule gives a regular crystal."""
    rings = TwoRings(tmp_path)
    linkers = [
        rings.lay(*ends)
        for ends in ((rings.edge, rings.permutations), rings.reversed())
    ]
    first, second = (rings.angle(linker, 0) for linker in linkers)
    assert first == pytest.approx(second, abs=0.1)


@pytest.mark.parametrize("name", ["E1", "E14", "E34", "E185", "E203"])
def test_linkers_stand_up_the_same_way_however_they_were_drawn(database, name):
    linker = database.get_bb(name)
    expected = stand_up(linker)
    start, stop = expected.connection_points
    np.testing.assert_allclose((stop - start)[1:], 0, atol=1e-9)
    np.testing.assert_allclose(
        expected.atoms.get_all_distances(),
        linker.atoms.get_all_distances(),
        atol=1e-9,
    )
    for seed in range(4):
        turned = linker.copy()
        turned.atoms.positions = Rotation.random(None, seed).apply(
            linker.atoms.positions
        )
        np.testing.assert_allclose(
            stand_up(turned).atoms.positions,
            expected.atoms.positions,
            atol=1e-6,
        )


# On the wrong side the bonds are bent by twice as much. For 2.5 degrees that costs
# less than the energies of two sides may differ by if their planes decide.
@pytest.mark.parametrize("bend", [20.0, 2.5])
@pytest.mark.parametrize("angle", [30, 100, 200])
def test_bent_linker_turns_so_that_its_bonds_are_straight(
    tmp_path, angle, bend
):
    """Only one of all twists continues the bonds of both neighbors."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    turn = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    # The bonds meet at the connection points, a little off the axis.
    x, y = np.cos(np.radians(bend)), np.sin(np.radians(bend))
    linker = make_block(
        tmp_path,
        "bent",
        [
            ("X", -3, 0, 0),
            ("N", -3 + x, y, 0),
            ("C", 0, 1.2, 0),
            ("N", 3 - x, y, 0),
            ("X", 3, 0, 0),
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4)],
    )
    nodes = []
    for side in (-1, 1):
        atoms = [("Zn", side * x, -y, 0), ("X", 0, 0, 0)]
        node = make_block(tmp_path, f"metal{side}", atoms, [(0, 1)])
        node.atoms.positions = node.atoms.positions @ turn + [side * 3, 0, 0]
        nodes.append(node)
    (laid,) = lay_linkers(
        [EdgeEnds(2, (0, 1), (0, 0), (0, 0, 0))],
        40 * np.eye(3),
        [*nodes, linker],
        [[0], [0], [0, 1]],
    ).values()
    for node, nitrogen, point in ((nodes[0], 1, 0), (nodes[1], 3, 4)):
        across = laid.atoms.positions[nitrogen] - node.atoms.positions[0]
        assert np.linalg.norm(across) == pytest.approx(2, abs=1e-3)
        np.testing.assert_allclose(
            laid.atoms.positions[point], node.atoms.positions[1], atol=1e-6
        )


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
    groups = [connection_groups(bb) for bb in bbs]
    rods = [
        _mount(edge, cell, bbs, groups, permutations)
        for edge in resolve_edge_ends(net)
    ]
    return rods, bbs, cell, framework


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


def test_overlap_is_not_traded_for_straighter_bonds(database):
    """The methyl groups in ZIF-8 touch where its bonds are straightest."""
    net = database.get_topo("sod")
    framework = pormake.Builder().build_by_type(
        net,
        {0: database.get_bb("N_tetrahedral_Zn")},
        {(0, 0): database.get_bb("E_2-methylimidazolate")},
        settle=False,
    )
    assert framework.info["min_contact"] >= CLASH_FRACTION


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
    surroundings = _find_surroundings(rods, crowd, cell)
    atoms = framework.atoms.copy()
    atoms.set_cell(cell)
    atoms.positions = crowd.positions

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
    for rod, around in zip(rods, surroundings, strict=True):
        own = np.zeros(len(atoms), dtype=bool)
        own[crowd.rows[rod.slot]] = True
        home = atoms.positions[own]
        expected = []
        for twist in twists:
            atoms.positions[own] = rod.positions(twist)[crowd.atoms[rod.slot]]
            expected.append(overlap(own))
        atoms.positions[own] = home

        assert max(expected) > 0
        np.testing.assert_allclose(
            _clash_function(rod, crowd, around)(twists), expected, atol=1e-9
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
