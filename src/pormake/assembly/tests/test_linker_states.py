import ase
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pormake import BuildingBlock
from pormake.assembly import linker_states
from pormake.assembly.contacts import total_overlap
from pormake.assembly.draft import connect
from pormake.assembly.edge_ends import resolve_edge_ends
from pormake.assembly.linker_images import (
    LinkerImages,
    LinkerSet,
    LinkerStates,
    SetImages,
    Step,
)
from pormake.assembly.linker_states import Linkers, Shape, distinct_angles
from pormake.assembly.twist import axis_frame, groups_by_slot


def shape_of(linker):
    """Describe a linker as it is seen along its axis from both ends."""
    points = linker.connection_points
    bodies = [
        (linker.atoms.positions - linker.centroid)
        @ axis_frame(points[1 - end] - points[end]).T
        for end in (0, 1)
    ]
    real = linker.atoms.numbers > 0
    bodies = np.array(bodies)[:, real]
    return Shape(
        linker.atoms.numbers[real],
        bodies[..., 0],
        bodies[..., 1] + 1j * bodies[..., 2],
    )


def degrees(angles):
    return sorted(np.degrees(angles).round().astype(int) % 360)


class TestShape:
    @pytest.mark.parametrize("is_reversed", [False, True])
    @pytest.mark.parametrize("is_mirrored", [False, True])
    def test_a_benzene_ring_looks_the_same_after_half_a_turn(
        self, database, is_reversed, is_mirrored
    ):
        shape = shape_of(database.get_building_block("E14"))
        first, second = degrees(shape.matches(0, 0, is_reversed, is_mirrored))
        assert second - first == 180

    def test_two_different_ends(self, database):
        """E142 has a CH2 group on one side of its ring only."""
        shape = shape_of(database.get_building_block("E142"))
        assert shape.matches(0, 0, False, False)
        assert not shape.matches(0, 0, True, False)
        assert not shape.matches(0, 1, False, False)
        assert shape.matches(0, 1, True, False) or shape.matches(
            0, 1, True, True
        )

    def test_a_bent_linker_has_one_position(self, database):
        shape = shape_of(database.get_building_block("E_2-methylimidazolate"))
        assert degrees(shape.matches(0, 0, False, False)) == [0]
        assert len(shape.matches(0, 0, False, True)) == 1

    def test_equal_drawings(self, database):
        ring = shape_of(database.get_building_block("E14"))
        assert ring.equals(shape_of(database.get_building_block("E14")))
        assert not ring.equals(shape_of(database.get_building_block("E16")))

    def test_a_straight_linker_has_a_direction_at_most(self):
        """Cyanide looks the same after any turn, but not from both ends."""
        shape = shape_of(cyanide())
        for is_mirrored in (False, True):
            assert shape.matches(0, 0, False, is_mirrored) == [0.0]
            assert shape.matches(0, 0, True, is_mirrored) == []
            assert shape.matches(0, 1, True, is_mirrored) == [0.0]


def cyanide():
    atoms = ase.Atoms(
        "CNXX", [[0, 0, 0], [0, 0, 1.15], [0, 0, -0.75], [0, 0, 1.9]]
    )
    return BuildingBlock.from_atoms(
        atoms, "E_cyanide", bonds=[(0, 1), (0, 2), (1, 3)]
    )


class TestLinkers:
    @pytest.mark.parametrize("angle", [0, np.pi / 4, np.pi, 2 * np.pi])
    def test_a_twist_must_obey_both_reflections(
        self, mounted, angle, monkeypatch
    ):
        """Reflection t -> a - t fixes a/2 and a/2 + pi modulo full turns."""
        linkers, *_ = mounted
        images = LinkerImages(
            linkers, np.arange(linkers.n)[None], np.eye(3)[None]
        )

        def reflect(g, n, order):
            """The first mirror is fixed, the other offset by half the angle."""
            return [Step(order, -1, angle * g)]

        monkeypatch.setattr(images, "step", reflect)
        both = images._one_set(np.array([0, 1]), np.array([0, 0]), 0, 0)
        if angle in (0, 2 * np.pi):
            _, twists = both
            np.testing.assert_allclose(sorted(twists), [0, np.pi])
        else:
            assert both is None

    @pytest.fixture(params=[("pcu", "N_octahedral_Fe"), ("pts", None)])
    def mounted(self, request, builder, database):
        """Return crowded linkers, and what is needed to join the blocks."""
        net, node = request.param
        topology = database.get_topology(net)
        names = [node] if node else ["N_square_Pt", "N_tetrahedral_Zn"]
        framework = builder.build_by_type(
            topology,
            {n: database.get_building_block(k) for n, k in enumerate(names)},
            {
                tuple(edge): database.get_building_block("E185")
                for edge in topology.unique_edge_types
            },
            settle=False,
        )
        info = framework.info
        scaled, bbs = info["topology"], info["located_bbs"]
        edges = resolve_edge_ends(topology)
        permutations = [
            None if p is None else np.asarray(p) for p in info["permutations"]
        ]
        linkers = Linkers(
            edges,
            scaled.atoms.cell[:],
            bbs,
            permutations,
            groups_by_slot(bbs),
            set(),
        )
        return linkers, scaled, edges, bbs, permutations

    def test_linker_twists_agree_within_two_degrees(self, mounted):
        """A small rotation about the axis preserves the linker on either side of zero."""
        _, net, edges, blocks, permutations = mounted
        single = Linkers(
            edges[:1],
            net.atoms.cell[:],
            blocks,
            permutations,
            groups_by_slot(blocks),
            set(),
        )
        angles = np.radians([1.9, 2.1, 357.9, 358.1])
        turns = Rotation.from_rotvec(angles[:, None] * single.frames[0, 0])
        images = LinkerImages(
            single, np.zeros((4, 1), dtype=int), turns.as_matrix()
        )
        np.testing.assert_array_equal(
            images.are_followed(np.arange(4), np.zeros(1)),
            [True, False, False, True],
        )

    def test_overlap_is_that_of_the_finished_structure(self, mounted):
        linkers, net, edges, bbs, permutations = mounted
        rng = np.random.default_rng(0)
        everyone = np.full(linkers.n, True)
        for _ in range(3):
            orders = rng.integers(0, 2, linkers.n)
            twists = rng.uniform(0, 2 * np.pi, linkers.n)
            placed, turned = list(bbs), list(permutations)
            for n, slot in enumerate(linkers.slots):
                placed[slot] = bbs[slot].copy()
                rod = linkers.rods[orders[n]][n]
                placed[slot].atoms.set_positions(rod.positions(twists[n]))
                if orders[n]:
                    turned[slot] = turned[slot][::-1]
            joined = connect(net, edges, placed, turned)
            expected = total_overlap(
                joined["atoms"],
                joined["bonds"],
                joined["bond_images"],
                joined["owners"],
            )
            found = sum(
                linkers.overlaps(n, orders[None], twists[None], everyone)[0]
                for n in range(linkers.n)
            )
            assert expected > 0.1
            assert found == pytest.approx(expected, rel=1e-6)

    def test_many_states_at_once_are_those_one_by_one(
        self, mounted, monkeypatch
    ):
        linkers = mounted[0]
        rng = np.random.default_rng(1)
        orders = rng.integers(0, 2, (7, linkers.n))
        twists = rng.uniform(0, 2 * np.pi, (7, linkers.n))
        others = rng.random(linkers.n) < 0.7

        def overlaps(n, chosen=slice(None)):
            return linkers.overlaps(n, orders[chosen], twists[chosen], others)

        for n in range(linkers.n):
            together = overlaps(n)
            alone = [overlaps(n, [state])[0] for state in range(7)]
            np.testing.assert_allclose(together, alone, rtol=1e-9)
            with monkeypatch.context() as patch:
                patch.setattr(linker_states, "MAX_AT_ONCE", 1)
                np.testing.assert_allclose(overlaps(n), alone, rtol=1e-9)

    @pytest.mark.parametrize("linker", ["E185", "E142", None])
    def test_a_linker_given_the_other_way_round(
        self, builder, database, linker
    ):
        """It is the same linker, not one of another kind."""
        linker = database.get_building_block(linker) if linker else cyanide()
        topology = database.get_topology("pcu")
        framework = builder.build_by_type(
            topology,
            {0: database.get_building_block("N_octahedral_Fe")},
            {(0, 0): linker},
            settle=False,
        )
        info = framework.info
        net, bbs = info["topology"], list(info["located_bbs"])
        for slot in topology.edge_indices:
            bbs[slot] = linker
        permutations = [
            None if p is None else np.asarray(p) for p in info["permutations"]
        ]
        first, second = topology.edge_indices[:2]
        permutations[first] = permutations[second][::-1]
        linkers = Linkers(
            resolve_edge_ends(topology),
            net.atoms.cell[:],
            bbs,
            permutations,
            groups_by_slot(bbs),
            set(),
        )
        assert linkers.kinds[0] == linkers.kinds[1]
        assert linkers.is_flipped[0] != linkers.is_flipped[1]
        # With its ends swapped, the first one lies as the second one does.
        none = pytest.approx([0.0], abs=1e-9)
        assert linkers.matches(0, 1, 0, 1, False, False) == none
        assert linkers.matches(0, 0, 0, 0, False, False) == none

    def test_twists_of_linkers_that_lie_somewhere(self, mounted):
        linkers, *_, bbs, _ = mounted
        np.testing.assert_allclose(
            np.exp(1j * linkers.twists_of(bbs)), 1, atol=1e-6
        )
        turned = list(bbs)
        for n, slot in enumerate(linkers.slots):
            turned[slot] = bbs[slot].copy()
            rod = linkers.rods[0][n]
            turned[slot].atoms.set_positions(rod.positions(0.1 * n))
        np.testing.assert_allclose(
            linkers.twists_of(turned), 0.1 * np.arange(linkers.n), atol=1e-6
        )


@pytest.mark.parametrize("noise", [-1e-9, 0, 1e-9])
def test_angles_have_an_order_that_does_not_depend_on_rounding(noise):
    angles = np.radians([180, 360, 90, 5]) + noise
    assert degrees(distinct_angles(angles)) == [0, 90, 180]
    np.testing.assert_allclose(
        np.degrees(distinct_angles(angles)), [360, 90, 180], atol=1e-6
    )
    # Half a turn can be 180 or -180 degrees.
    assert degrees(distinct_angles([-np.pi, 0])) == degrees(
        distinct_angles([0, np.pi])
    )
    assert np.argmin(np.abs(distinct_angles([-np.pi + noise, noise]))) == 0


@pytest.mark.parametrize("turn", [-360, 0, 360])
def test_close_twists_across_zero_share_one_state(turn):
    """Within one degree of zero a negative twist starts the list."""
    angles = np.radians(np.array([-0.9, 3, 120, 240]) + turn)
    for order in (angles, angles[::-1]):
        np.testing.assert_allclose(distinct_angles(order), angles[[0, 2, 3]])
    # A separate orientation just before the wrap comes last.
    angles = np.radians([-1.1, 10, 120])
    np.testing.assert_allclose(distinct_angles(angles), angles[[1, 2, 0]])


@pytest.mark.parametrize("sense", [1, -1])
def test_linker_images_depend_on_phase_modulo_a_turn(sense):
    """The second linker follows the first with a quarter turn of offset."""
    states = LinkerStates(np.array([0]), np.zeros(1))

    def pair(angle):
        """Map two linkers to the outer slots of an array."""
        image = SetImages(
            np.array([0, 1]), np.array([1, sense]), np.radians([0, angle])
        )
        return LinkerSet(np.array([0, 2]), {0: image}, states, False)

    assert pair(90).key == pair(-270).key == pair(450).key
    assert pair(90).key != pair(-90).key
    orders, twists = np.full(3, -1), np.zeros(3)
    pair(90).apply(0, np.radians(30), orders, twists)
    np.testing.assert_array_equal(orders, [0, -1, 1])
    np.testing.assert_allclose(np.degrees(twists), [30, 0, 90 + sense * 30])
