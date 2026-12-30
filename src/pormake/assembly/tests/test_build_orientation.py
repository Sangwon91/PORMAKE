"""Rotation of linkers and nodes in real frameworks.

The angles are measured on the finished atoms and bonds, not with the
functions that choose the orientations.
"""

import logging
from collections import Counter

import ase
import ase.geometry
import numpy as np
import pytest
from ase.data import vdw_radii
from ase.neighborlist import neighbor_list
from scipy.spatial.transform import Rotation

import pormake
from pormake.assembly.edge_ends import resolve_edge_ends


def joint_dihedrals(framework):
    """Return the angle between the planes at both ends of every joint.

    A joint is the bond between two blocks. The plane at each end is spanned
    by the joint and one more bond of the atom there. Joints to an atom
    without a planar environment are left out.

    Returns
    -------
    numpy.ndarray
        Angles between 0 and 90 degrees, one per joint.
    """
    atoms, bonds = framework.atoms, framework.bonds
    cell = atoms.cell[:]

    def bond_vector(i, j):
        span = (atoms.positions[j] - atoms.positions[i]) @ np.linalg.inv(cell)
        return (span - np.rint(span)) @ cell

    bonded = {i: [] for i in range(len(atoms))}
    for i, j in bonds.tolist():
        bonded[i].append(j)
        bonded[j].append(i)

    # The builder lists the joints after all bonds within the blocks.
    located = [bb for bb in framework.info["located_bbs"] if bb is not None]
    n_within = sum(
        not {i, j} & {*bb.connection_point_indices.tolist()}
        for bb in located
        for i, j in bb.bonds.tolist()
    )

    angles = []
    for i, j in bonds[n_within:].tolist():
        axis = bond_vector(i, j)
        sides = [
            [bond_vector(end, k) for k in bonded[end] if k != other]
            for end, other in ((i, j), (j, i))
        ]
        if any(len(side) != 2 for side in sides):
            continue
        normals = [np.cross(axis, side[0] - side[1]) for side in sides]
        cosine = abs(normals[0] @ normals[1]) / np.prod(
            np.linalg.norm(normals, axis=1)
        )
        angles.append(np.degrees(np.arccos(min(cosine, 1))))
    return np.array(angles)


def closest_contact(framework):
    """Return the smallest distance between atoms over three bonds apart.

    It is given relative to the sum of the van der Waals radii.
    """
    atoms = framework.atoms
    n = len(atoms)
    linked = np.eye(n, dtype=bool)
    linked[tuple(framework.bonds.T)] = True
    linked |= linked.T
    near = linked
    for _ in range(2):
        near = (near.astype(np.float32) @ linked.astype(np.float32)) > 0
    radii = np.nan_to_num(vdw_radii[atoms.numbers], nan=2.0)
    i, j, distances = neighbor_list("ijd", atoms, 4.0)
    apart = ~near[i, j]
    return (distances / (radii[i] + radii[j]))[apart].min()


def warnings(caplog):
    """Return the captured messages a user sees by default."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]


def build(builder, database, net, nodes, linker, repeats=1, **kwargs):
    """Build from blocks, given by their name in the database or as such."""

    def block(name):
        return database.get_bb(name) if isinstance(name, str) else name

    topology = database.get_topo(net)
    if repeats != 1:
        topology = topology * repeats
    node_bbs = {t: block(name) for t, name in enumerate(nodes)}
    edge_bbs = {tuple(t): block(linker) for t in topology.unique_edge_types}
    return builder.build_by_type(topology, node_bbs, edge_bbs, **kwargs)


HKUST1 = ("tbo", ("N10", "N409"))


@pytest.fixture(scope="module")
def stretched_hkust1(builder, database):
    """HKUST-1 with a phenylene ring in every edge."""
    return build(builder, database, *HKUST1, "E14")


class TestLinkerRotation:
    @pytest.mark.parametrize(
        ("net", "nodes", "linker", "repeats", "limit"),
        [
            ("pcu", ["N16"], "E14", 2, 0.5),
            (*HKUST1, None, 1, 0.5),
            ("fcu", ["N419"], "E14", 1, 0.5),
            ("fcu", ["N419"], "E34", 1, 0.5),
        ],
        ids=["MOF-5", "HKUST-1", "UiO-66", "UiO-67"],
    )
    def test_carboxylates_on_rings_are_coplanar(
        self, builder, database, net, nodes, linker, repeats, limit
    ):
        framework = build(builder, database, net, nodes, linker, repeats)
        assert joint_dihedrals(framework).max() < limit

    def test_ring_between_a_ring_and_a_carboxylate_compromises(
        self, stretched_hkust1
    ):
        """One neighbor asks for 44 degrees, the other one for 0.

        The net holds both neighbors in one plane.
        """
        angles = joint_dihedrals(stretched_hkust1)
        assert len(angles) == 2 * 96
        assert angles.min() > 15
        assert angles.max() < 40

    def test_parallel_linkers_are_twisted_the_same_way(self, stretched_hkust1):
        """Both senses are equally good, but mixing them would be disorder.

        The net is face-centered, so a shift changes little. The wheels are not
        quite square and may lie differently, but no ring is turned the other
        way, which would move its hydrogen atoms by more than 1 angstrom.
        """
        atoms = stretched_hkust1.atoms.copy()
        atoms.translate([0.5, 0.5, 0] @ atoms.cell[:])
        _, distances = ase.geometry.get_distances(
            atoms.positions[::11],
            stretched_hkust1.atoms.positions,
            cell=atoms.cell,
            pbc=True,
        )
        assert distances.min(axis=1).max() < 0.5

    def test_before_they_were_not(self, builder, database):
        old = build(
            builder, database, *HKUST1, "E14", optimize_orientation=False
        )
        assert joint_dihedrals(old).max() > 60

    def test_info_reports_the_angles(self, stretched_hkust1):
        info = stretched_hkust1.info
        topology = info["topology"]
        residuals = info["twist_residuals"]
        assert residuals.shape == (topology.n_slots, 2)
        assert np.isnan(residuals[topology.node_indices]).all()
        edges = residuals[topology.edge_indices]
        assert (edges >= 0).all() and (edges <= 90).all()
        assert info["max_twist"] == edges.max()
        assert info["mean_twist"] == pytest.approx(edges.mean())
        assert set(info) >= {
            "topology",
            "located_bbs",
            "permutations",
            "relax_obj",
            "max_rmsd",
            "mean_rmsd",
        }

    def test_nodes_across_a_straight_linker_are_coplanar(
        self, builder, database
    ):
        """E41 is a chain of carbons without any atom beside its axis."""
        framework = build(builder, database, *HKUST1, "E41")
        assert framework.info["max_twist"] < 4
        assert not np.isnan(framework.info["mean_twist"])

    def test_asymmetric_linker(self, builder, database):
        """E220 is a ring with one nitro group, which needs a little room."""
        framework = build(builder, database, "pcu", ["N16"], "E220", 2)
        assert Counter(framework.atoms.symbols)["N"] == 24
        assert joint_dihedrals(framework).max() < 8

    def test_linker_with_different_ends_settles_in_between(
        self, builder, database
    ):
        """The rings of E121 are 58 degrees apart, the nodes 90 or 0."""
        framework = build(
            builder, database, "pcu", ["N16"], "E121", 2, settle=False
        )
        edges = framework.info["topology"].edge_indices
        first, second = framework.info["twist_residuals"][edges].T
        np.testing.assert_allclose(first, second, atol=1)
        np.testing.assert_allclose(first, (90 - 58.4) / 2, atol=0.5)

    def test_saturated_end_has_no_say(self, builder, database):
        """One end of E142 is a ring, the other a CH2 group."""
        framework = build(builder, database, "pcu", ["N16"], "E142", 2)
        edges = framework.info["topology"].edge_indices
        residuals = framework.info["twist_residuals"][edges]
        assert (np.isnan(residuals).sum(axis=1) == 1).all()

    def test_linker_without_any_plane(self, builder, database):
        framework = build(builder, database, "pcu", ["N16"], "E50", 2)
        assert np.isnan(framework.info["twist_residuals"]).all()
        assert np.isnan(framework.info["max_twist"])
        # 8 Zn4O(CO2)6 clusters and 24 C2H4 linkers.
        assert len(framework.atoms) == 8 * 23 + 24 * 6


class TestClashes:
    def test_bulky_groups_turn_a_carboxylate(self, builder, database):
        """Tetrabromoterephthalate is far from coplanar.

        Atoms that do not overlap yet may still be uncomfortably close.
        """
        framework = build(builder, database, "pcu", ["N16"], "E185", 2)
        assert joint_dihedrals(framework).min() > 55
        assert closest_contact(framework) > 0.77

    def test_better_fit_that_makes_atoms_overlap_is_refused(
        self, builder, database
    ):
        """Turning this node over brings C and O to within 2.0 angstrom."""
        framework = build(builder, database, "bcu", ["N337"], "E14")
        assert closest_contact(framework) > 0.70

    def test_gaps_are_not_closed_by_pushing_blocks_into_each_other(
        self, builder, database
    ):
        """Shorter joints would bring atoms to 53% of their distance."""
        case = ("acs-a", ["N93"], "E43")
        framework = build(builder, database, *case)
        assert framework.info["min_contact"] > 0.58
        # The nodes are where the net has them.
        net = framework.info["topology"]
        for i in net.node_indices:
            np.testing.assert_allclose(
                framework.info["located_bbs"][i].centroid,
                net.atoms.positions[i],
                atol=1e-6,
            )

    def test_bulky_linker_turns_away_from_the_nodes(
        self, builder, database, skewed_block
    ):
        """The bromine atoms of this linker are too close when it is coplanar."""
        linker = skewed_block("E185")
        framework = build(builder, database, "pcu", ["N16"], linker, 2)
        old = build(
            builder,
            database,
            "pcu",
            ["N16"],
            linker,
            2,
            optimize_orientation=False,
        )
        assert joint_dihedrals(framework).min() > 30
        assert closest_contact(framework) > 0.70 > closest_contact(old)

    def test_linkers_take_each_other_into_account(self, builder, database):
        """Around the 8-connected N362 the chlorine atoms are close."""
        framework = build(builder, database, "bcu", ["N362"], "E206")
        assert closest_contact(framework) > 0.74

    def test_no_new_clash_where_there_was_none(self, builder, database):
        """Coplanar linkers alone would bring atoms to within 0.9 angstrom."""
        framework = build(builder, database, "pcu", ["N694"], "E26")
        assert closest_contact(framework) > 0.70


# (net, node blocks, linker) with regular, irregular and chiral blocks.
VARIED = [
    ("tbo", ("N10", "N409"), None),
    ("pcu", ("N577",), "E14"),
    ("dia", ("N156",), "E220"),
    ("ith", ("N3", "N114"), "E41"),
    ("ith", ("N601", "N452"), "E1"),
    ("hxg", ("N506",), "E23"),
    ("srs", ("N117",), "E14"),
    ("lvt", ("N330",), "E206"),
    ("she", ("N424", "N269"), "E41"),
]
# Nodes may fit a little worse than possible where the bonds between the
# blocks gain from it. This RMSD turns the connections by one degree.
MAX_RMSD_LOSS = 0.0175


@pytest.mark.parametrize(("net", "nodes", "linker"), VARIED)
def test_everything_but_the_twist_stays_as_good(
    builder, database, net, nodes, linker
):
    new = build(
        builder,
        database,
        net,
        nodes,
        linker,
        settle=False,
        max_enlarged_atoms=0,
    )
    old = build(
        builder, database, net, nodes, linker, optimize_orientation=False
    )

    assert Counter(new.atoms.symbols) == Counter(old.atoms.symbols)
    assert len(new.bonds) == len(old.bonds)
    np.testing.assert_array_equal(
        np.bincount(new.bonds.ravel()), np.bincount(old.bonds.ravel())
    )
    for rmsd in ("max_rmsd", "mean_rmsd"):
        assert new.info[rmsd] <= old.info[rmsd] + MAX_RMSD_LOSS
    assert new.info["relax_obj"] <= old.info["relax_obj"] + 0.02
    # The bonds between the blocks are what the user looks at.
    assert new.info["max_joint_length"] <= old.info["max_joint_length"] + 0.05
    volumes = new.atoms.get_volume(), old.atoms.get_volume()
    assert volumes[0] == pytest.approx(volumes[1], rel=0.03)


def test_nodes_are_chosen_for_their_fit_as_well(
    builder, database, skewed_block
):
    """Arms of a skewed node that bend opposite ways fit together."""
    new, old = (
        build(
            builder,
            database,
            "lvt",
            [skewed_block("N330")],
            "E206",
            optimize_orientation=optimize,
        )
        for optimize in (True, False)
    )
    assert new.info["max_rmsd"] < 0.7 * old.info["max_rmsd"]


@pytest.mark.parametrize(
    ("net", "nodes", "linker", "misfit"),
    [
        # Arms of different length must not pull the net apart. These fit as
        # well as others on their own, but left a misfit of 0.07.
        ("fsd", ["N503", "N180"], "E203", 0.04),
        ("flu", ["N256", "N352"], "E14", 0.05),
    ],
)
def test_nodes_are_chosen_for_the_net_as_a_whole(
    builder, database, net, nodes, linker, misfit
):
    framework = build(builder, database, net, nodes, linker)
    assert framework.info["relax_obj"] < misfit


def test_second_estimate_helps_where_the_first_one_fails(builder, database):
    """N27 is far from a tetrahedron, so a simple model of the net is wrong."""
    topology = database.get_topo("dia")
    bbs = [database.get_bb("E14")] * topology.n_slots
    for n, i in enumerate(topology.node_indices):
        bbs[i] = database.get_bb(("N305", "N27")[n % 2])
    framework = builder.build(topology, bbs)
    assert framework.info["relax_obj"] < 0.15
    assert framework.info["max_rmsd"] < 0.4


def test_the_worst_node_decides_whether_a_fit_is_acceptable(builder, database):
    """Shorter joints are worth it if some nodes fit worse, but none is bad."""
    first, best = (
        build(
            builder, database, "dia", ["N305"], "E14", optimize_orientation=o
        ).info
        for o in (False, True)
    )
    assert best["max_rmsd"] < first["max_rmsd"]
    assert best["max_joint_length"] < min(1.6, first["max_joint_length"])


def test_no_structure_is_built_in_vain(database, monkeypatch):
    """The first choice is often as good as it gets."""
    builder = pormake.Builder()
    n_calls = 0
    scale = builder.scaler.scale

    def count(*args, **kwargs):
        nonlocal n_calls
        n_calls += 1
        return scale(*args, **kwargs)

    monkeypatch.setattr(builder.scaler, "scale", count)
    build(builder, database, "pcu", ["N16"], "E14", max_enlarged_atoms=0)
    assert n_calls == 1
    build(builder, database, "pcu", ["N16"], "E14", 2)
    assert n_calls == 1 + 1
    # Here all orientations are nearly the same.
    build(builder, database, *HKUST1, None)
    assert n_calls == 1 + 1 + 1


def test_mirror_images_of_an_achiral_block_are_used(builder, database):
    """N577 is a Zn4O cluster whose symmetry is not quite exact.

    Its rotations alone leave twists of 7 degrees on average.
    """
    framework = build(builder, database, "pcu", ["N577"], "E14", 2)
    assert joint_dihedrals(framework).max() < 3


def test_chiral_blocks_keep_their_hand_on_request(builder, database):
    """Its mirror image would fit better."""
    framework = build(builder, database, "dia", ("N93",), "E9", mirror=False)
    block = database.get_bb("N93")
    shape = block.atoms.positions - block.centroid
    for i in framework.info["topology"].node_indices:
        located = framework.info["located_bbs"][i]
        found = located.atoms.positions - located.centroid
        _, rssd = Rotation.align_vectors(shape, found)
        assert rssd == pytest.approx(0, abs=1e-3)


def test_first_end_of_a_linker_goes_to_the_node_of_lower_type(
    builder, database
):
    framework = build(builder, database, *HKUST1, "E142")
    info = framework.info
    first_atom, second_atom = database.get_bb("E142").connection_point_indices
    for edge in info["topology"].edge_indices:
        ends = info["topology"].neighbor_list[edge]
        types = [info["topology"].node_types[end.index] for end in ends]
        atoms = info["located_bbs"][edge].atoms
        axis = atoms.positions[second_atom] - atoms.positions[first_atom]
        towards_higher = ends[int(np.argmax(types))].distance_vector
        assert axis @ towards_higher > 0


class TestInterface:
    def test_unknown_option_is_rejected(self, builder, database):
        with pytest.raises(TypeError):
            build(builder, database, "pcu", ["N16"], None, optimise=True)

    def test_optimization_can_be_switched_off(self, builder, database):
        """Nodes then keep the first fit that the locator finds."""
        framework = build(
            builder,
            database,
            "pcu",
            ["N16"],
            "E14",
            2,
            optimize_orientation=False,
        )
        topology = database.get_topo("pcu") * 2
        for i in topology.node_indices:
            _, expected, _ = builder.locator.locate(
                topology.local_structure(i), database.get_bb("N16")
            )
            np.testing.assert_array_equal(
                framework.info["permutations"][i], expected
            )

    def test_given_permutations_are_respected(self, builder, database):
        """Even if they force neighboring clusters to be perpendicular."""
        old = build(
            builder,
            database,
            "pcu",
            ["N16"],
            "E14",
            2,
            optimize_orientation=False,
        )
        given = {
            i: permutation
            for i, permutation in enumerate(old.info["permutations"])
            if i % 2 == 0
        }
        for slot, permutation in given.items():
            if slot in old.info["topology"].edge_indices:
                given[slot] = permutation[::-1]

        new = build(
            builder,
            database,
            "pcu",
            ["N16"],
            "E14",
            2,
            permutations=given,
        )
        for slot, permutation in given.items():
            np.testing.assert_array_equal(
                new.info["permutations"][slot], permutation
            )
        nodes = set(old.info["topology"].node_indices.tolist())
        assert nodes & set(given)

    def test_builds_are_reproducible(self, builder, database):
        first, second = (
            build(builder, database, "she", ("N424", "N269"), "E220")
            for _ in range(2)
        )
        # NumPy 1.26 does not round the same way every time.
        np.testing.assert_allclose(
            first.atoms.positions, second.atoms.positions, rtol=0, atol=1e-6
        )
        np.testing.assert_array_equal(first.bonds, second.bonds)


class TestGivenPermutations:
    @pytest.mark.parametrize("optimize", [True, False])
    def test_those_of_a_framework_reproduce_it(
        self, builder, database, caplog, optimize
    ):
        """Every other node of this net holds the mirror image of N109."""
        topology = database.get_topo("dia")
        bbs = builder.make_bbs_by_type(
            topology, {0: database.get_bb("N109")}, {(0, 0): None}
        )
        framework = builder.build(topology, bbs, settle=optimize)
        # The net stays a little closer to its regular shape than ideal.
        assert framework.info["max_rmsd"] < 5e-3

        with caplog.at_level(logging.WARNING):
            again = builder.build(
                topology,
                bbs,
                permutations=dict(enumerate(framework.info["permutations"])),
                optimize_orientation=optimize,
            )
        assert warnings(caplog) == []
        np.testing.assert_allclose(
            again.atoms.positions, framework.atoms.positions, atol=1e-3
        )

    def test_those_in_another_order_are_reported(
        self, builder, database, caplog
    ):
        """Files saved with older versions list the neighbors differently."""
        topology = database.get_topo("pcu")
        (node,) = topology.node_indices
        framework = build(builder, database, "pcu", ["N16"], None)
        permutation = framework.info["permutations"][node].copy()
        # Exchanging two perpendicular neighbors is no symmetry.
        directions = topology.local_structure(node).positions
        other = np.argmin(np.abs(directions @ directions[0]))
        permutation[[0, other]] = permutation[[other, 0]]

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            build(
                builder,
                database,
                "pcu",
                ["N16"],
                None,
                permutations={node: permutation},
            )
        message = warnings(caplog)[0]
        assert "permutations given for 1 nodes of pcu" in message
        assert "version 1.0" in message


class TestReferenceFit:
    """The best fit of a block is estimated once per node type."""

    @pytest.mark.parametrize(
        ("net", "node", "accuracy"), [("wfi", "N673", 6), ("vne", "N401", 8)]
    )
    def test_better_fit_found_later_is_welcome(
        self, builder, database, net, node, accuracy
    ):
        framework = build(
            builder, database, net, [node], None, accuracy=accuracy
        )
        reference = pormake.Locator().calculate_rmsd(
            database.get_topo(net).unique_local_structures[0],
            database.get_bb(node),
            max_n_slices=8,
        )
        assert framework.info["max_rmsd"] < 1.2 * reference

    def test_better_fit_raises_the_bar_for_later_slots(self, database):
        """Slots that the quick search leaves behind are searched again."""

        class Lucky(pormake.Locator):
            """Underrates the first slot and finds the best fit once."""

            quick = 0
            thorough = 0

            def calculate_rmsd(self, *args, **kwargs):
                return 0.5

            def locate(self, target, bb, max_n_slices=4):
                bb, permutation, _ = super().locate(target, bb, max_n_slices)
                if max_n_slices != 4:
                    self.thorough += 1
                    return bb, permutation, 0.1
                self.quick += 1
                return bb, permutation, 0.1 if self.quick == 1 else 0.4

        locator = Lucky()
        build(pormake.Builder(locator), database, "pcu", ["N16"], None, 2)
        assert (locator.quick, locator.thorough) == (8, 7)

    def test_blocks_are_not_told_apart_by_name(self, builder, database, caplog):
        topology = database.get_topo("pcu") * 2
        good, bad = database.get_bb("N16"), database.get_bb("N105")
        bad.name = good.name
        for first, second in ((good, bad), (bad, good)):
            bbs = [None] * topology.n_slots
            for n, i in enumerate(topology.node_indices):
                bbs[i] = (first, second)[n % 2]
            framework = builder.build(topology, bbs, optimize_orientation=False)
            assert framework.info["max_rmsd"] < 0.3

            # The worse block must not be measured against the better one.
            caplog.clear()
            builder.build(
                topology,
                bbs,
                permutations=dict(enumerate(framework.info["permutations"])),
                optimize_orientation=False,
            )
            assert not any("permutations" in w for w in warnings(caplog))


class Recorder(pormake.Locator):
    """A locator as a project may bring its own. Remembers its results."""

    def __init__(self):
        self.results = []

    def locate_with_permutation(self, target, bb, permutation):
        located, rmsd = super().locate_with_permutation(target, bb, permutation)
        self.results.append(located.atoms.positions - located.centroid)
        return located, rmsd


def test_orientations_of_a_custom_locator_are_kept(database):
    locator = Recorder()
    framework = build(
        pormake.Builder(locator), database, "dia", ["N305"], "E14"
    )
    blocks = framework.info["located_bbs"]
    assert len(blocks) == 24
    for bb in blocks:
        shape = bb.atoms.positions - bb.centroid
        assert any(
            shape.shape == result.shape and np.abs(shape - result).max() < 1e-9
            for result in locator.results
        )


class TestLargerCell:
    def test_blocks_that_must_alternate_get_the_cells_they_need(
        self, builder, database, caplog
    ):
        """Nobody has to know that neighboring clusters of MOF-5 differ."""
        with caplog.at_level(logging.INFO):
            framework = build(builder, database, "pcu", ["N16"], "E14")
        assert framework.info["supercell"] == (2, 2, 2)
        assert framework.info["better_supercell"] is None
        assert framework.info["max_twist"] < 1
        assert len(framework.atoms) == 424
        assert warnings(caplog) == []
        assert "2x2x2 cells" in caplog.text

    def test_it_is_the_structure_of_the_repeated_net(self, builder, database):
        chosen = build(builder, database, "pcu", ["N577"], "E14")
        repeats = chosen.info["supercell"]
        asked_for = build(builder, database, "pcu", ["N577"], "E14", repeats)
        assert asked_for.info["supercell"] == (1, 1, 1)
        np.testing.assert_allclose(
            chosen.atoms.positions, asked_for.atoms.positions, rtol=0, atol=1e-6
        )
        assert chosen.info["mean_twist"] < 3

    @pytest.mark.parametrize("most", [0, 423])
    def test_the_cell_of_the_net_can_be_kept(
        self, builder, database, most, caplog
    ):
        """It is advice and no warning, as nothing is wrong."""
        with caplog.at_level(logging.INFO):
            framework = build(
                builder,
                database,
                "pcu",
                ["N16"],
                "E14",
                max_enlarged_atoms=most,
            )
        assert framework.info["supercell"] == (1, 1, 1)
        assert framework.info["better_supercell"] == (2, 2, 2)
        assert len(framework.atoms) == 53
        assert warnings(caplog) == []
        assert "`topology * (2, 2, 2)`" in caplog.records[-1].getMessage()

    def test_a_larger_cell_that_is_not_better_is_dropped(
        self, builder, database, caplog
    ):
        """The estimate promises more than the finished structure keeps."""
        blocks = "pth", ["N385", "N623"], "E157"
        with caplog.at_level(logging.INFO):
            framework = build(builder, database, *blocks)
        alone = build(builder, database, *blocks, max_enlarged_atoms=0)
        assert alone.info["better_supercell"] is not None
        assert framework.info["better_supercell"] is None
        assert framework.info["supercell"] == (1, 1, 1)
        np.testing.assert_allclose(
            framework.atoms.positions, alone.atoms.positions, rtol=0, atol=1e-6
        )
        assert "cells" not in caplog.text

    def test_the_limit_counts_the_atoms_of_the_result(self, builder, database):
        """Atoms that a missing linker does not have do not count."""
        pcu = database.get_topo("pcu")
        bbs = builder.make_bbs_by_type(
            pcu, {0: database.get_bb("N16")}, {(0, 0): database.get_bb("E14")}
        )
        bbs = pormake.remove_linkers(pcu, bbs, [int(pcu.edge_indices[0])])
        framework = builder.build(pcu, bbs, max_enlarged_atoms=360)
        assert len(framework.atoms) == 360
        framework = builder.build(pcu, bbs, max_enlarged_atoms=359)
        assert framework.info["better_supercell"] == (2, 2, 2)

    def test_a_custom_scaler_only_gets_the_given_net(self, database):
        """It may know nothing of others."""

        class Known(pormake.Scaler):
            def scale(self, topology, *args, **options):
                assert topology.n_slots == 4
                return super().scale(topology, *args, **options)

        builder = pormake.Builder(scaler=Known())
        framework = build(builder, database, "pcu", ["N16"], "E14")
        assert framework.info["supercell"] == (1, 1, 1)
        assert framework.info["better_supercell"] == (2, 2, 2)

    def test_open_ends_leave_the_advice(self, builder, database):
        """Without a strain, nobody can tell which structure is better."""
        net = database.get_topo("pcu") * (3, 3, 1)
        E14 = database.get_bb("E14")
        bbs = builder.make_bbs_by_type(
            net, {0: database.get_bb("N16")}, {(0, 0): E14}
        )
        empty = pormake.vacancy(E14)
        bbs[int(net.edge_indices[0])] = pormake.BuildingBlock.from_atoms(
            empty.atoms, empty.name, empty.bonds, empty.bond_types
        )
        framework = builder.build(net, bbs)
        assert np.isnan(framework.info["strain"])
        assert framework.info["supercell"] == (1, 1, 1)
        assert framework.info["better_supercell"] == (2, 2, 2)

    def test_a_build_can_be_repeated(self, builder, database):
        """The permutations belong to the repeated net, not to the given one."""
        framework = build(builder, database, "pcu", ["N16"], "E14")
        given = dict(enumerate(framework.info["permutations"]))
        blocks = "pcu", ["N16"], "E14"
        with pytest.raises(ValueError, match="only has slots 0 to 3"):
            build(builder, database, *blocks, permutations=given)
        repeats = framework.info["supercell"]
        again = build(builder, database, *blocks, repeats, permutations=given)
        assert np.allclose(again.atoms.positions, framework.atoms.positions)

    def test_choices_for_a_slot_hold_in_every_cell(self, builder, database):
        """A given permutation and a missing linker are repeated."""
        pcu = database.get_topo("pcu")
        bbs = builder.make_bbs_by_type(
            pcu, {0: database.get_bb("N16")}, {(0, 0): database.get_bb("E19")}
        )
        missing, turned, _ = map(int, pcu.edge_indices)
        bbs = pormake.remove_linkers(pcu, bbs, [missing])
        options = {"permutations": {turned: [1, 0]}}
        alone = builder.build(pcu, bbs, max_enlarged_atoms=0, **options)
        framework = builder.build(pcu, bbs, **options)
        assert framework.info["supercell"] == (2, 2, 2)
        assert len(framework.atoms) == 8 * len(alone.atoms)
        orders = framework.info["permutations"][turned :: pcu.n_slots]
        assert [list(order) for order in orders] == [[1, 0]] * 8

    @pytest.mark.parametrize(
        ("net", "nodes", "linker", "repeats"),
        [
            ("pcu", ["N16"], "E14", 2),
            (*HKUST1, None, 1),
            # The nodes do not suit their slots at all.
            ("pcu", ["N197"], "E14", 1),
        ],
    )
    def test_the_cell_stays_without_need(
        self, builder, database, net, nodes, linker, repeats
    ):
        framework = build(builder, database, net, nodes, linker, repeats)
        assert framework.info["supercell"] == (1, 1, 1)
        assert framework.info["better_supercell"] is None

    @pytest.mark.parametrize("most", [5000, 0])
    def test_bent_linkers_get_neighbors_that_are_turned(
        self, builder, database, most
    ):
        """Dimethylammonium zinc formate has 6.01 angstrom between its zinc atoms.

        The crystal is that of 10.1039/c2dt12300b. The bonds of a formate are far from
        parallel, and those of a zinc atom to opposite neighbors are. One cell of ``pcu``
        has only one zinc atom, which is bonded to its own images.
        """
        formate = pormake.BuildingBlock.from_atoms(
            ase.Atoms(
                "CHOOXX",
                [
                    (0.0, 0.0, 0.0),
                    (0.0, 1.05, 0.0),
                    (1.108, -0.565, 0.0),
                    (-1.108, -0.565, 0.0),
                    (1.704, -0.275, 0.0),
                    (-1.704, -0.275, 0.0),
                ],
            ),
            "formate",
            bonds=[(0, 1), (0, 2), (0, 3), (2, 4), (3, 5)],
        )
        framework = builder.build_by_type(
            database.get_topo("pcu"),
            {0: database.get_bb("N_octahedral_Zn")},
            {(0, 0): formate},
            max_enlarged_atoms=most,
        )
        info = framework.info
        if not most:
            assert info["strain"] > 2
            assert info["better_supercell"] == (2, 2, 2)
            return
        assert info["supercell"] == (2, 2, 2)
        assert info["better_supercell"] is None
        assert info["strain"] < 0.1
        zinc = np.flatnonzero(framework.atoms.numbers == 30)
        nearest = framework.atoms.get_distances(zinc[0], zinc[1:], mic=True)
        assert sorted(nearest)[:3] == pytest.approx([6.01] * 3, abs=0.1)

    def test_what_counts_is_the_strain_after_the_blocks_settled(
        self, builder, database
    ):
        """The arrangement with a strain of 18.5 before that is left with 9.6.

        Another one starts with 22.2.
        """
        framework = build(
            builder, database, "bcu", ["N337"], "E14", mirror=False
        )
        assert framework.info["strain_before"] > 20
        assert framework.info["strain"] < 6

    def test_errors_of_the_blocks_are_no_reason_for_another_arrangement(
        self, builder, database
    ):
        """Another one has a strain of 0.93 instead of 1.09, but less symmetry."""
        info = build(builder, database, "pcu-h", ["N610"], None).info
        assert info["settled_symmetry"] == "R32"

    def test_the_cell_stays_without_optimization(self, builder, database):
        framework = build(
            builder,
            database,
            "pcu",
            ["N16"],
            "E14",
            optimize_orientation=False,
        )
        assert framework.info["supercell"] == (1, 1, 1)
        assert framework.info["better_supercell"] is None


class Press(pormake.Scaler):
    """A scaler that flattens the net, as distorted blocks may do."""

    def scale(self, topology, bbs, perms, return_result=False):
        net, result = super().scale(topology, bbs, perms, return_result=True)
        net.atoms.set_cell(net.atoms.cell[:] * [1, 1, 1e-4], scale_atoms=True)
        for end in (end for ends in net.neighbor_list for end in ends):
            end.distance_vector[2] *= 1e-4
        return net, result


class TestCollapsedCell:
    def test_build_finishes_and_names_the_block(
        self, database, caplog, monkeypatch
    ):
        """Contacts must not be searched for, memory would run out."""

        def search(*args, **kwargs):
            pytest.fail("searched a collapsed cell for contacts")

        monkeypatch.setattr(
            "pormake.assembly.laying_linkers.primitive_neighbor_list", search
        )
        monkeypatch.setattr("pormake.assembly.contacts.cKDTree", search)
        with caplog.at_level(logging.WARNING):
            framework = build(
                pormake.Builder(scaler=Press()), database, *HKUST1, "E14"
            )
        assert np.ptp(framework.atoms.positions[:, 2]) < 0.1 * np.ptp(
            framework.atoms.positions[:, 0]
        )
        messages = warnings(caplog)
        assert messages == pormake.find_doubts(framework)
        [warning] = [m for m in messages if "unusual length" not in m]
        assert "tbo is too small for its atoms" in warning
        assert "may overlap" in warning and "not usable" in warning

    @pytest.mark.parametrize(
        ("net", "nodes", "linker"),
        [
            ("pcu", ["N5"], "E14"),
            ("roa", ["N638"], None),
            ("gwg", ["N211", "N196"], None),
            ("gwg", ["N200", "N130"], None),
        ],
    )
    def test_net_that_folds_up_is_kept_open(
        self, builder, database, caplog, net, nodes, linker
    ):
        with caplog.at_level(logging.WARNING):
            framework = build(builder, database, net, nodes, linker)
        cell = framework.atoms.cell
        spacings = 1 / np.linalg.norm(cell.reciprocal(), axis=1)
        assert spacings.min() > 4
        # Blocks that let a net fold up do not suit it, so atoms overlap too.
        assert any(f"{net} can fold up" in w for w in warnings(caplog))

    @pytest.mark.parametrize("sound", [1, 2])
    def test_candidate_that_collapses_is_not_considered(
        self, builder, database, sound
    ):
        """One of several arrangements remains open, the first or the second."""
        scaler = builder.scaler
        n_calls = 0

        class PressOthers(Press):
            def scale(self, *args, **kwargs):
                nonlocal n_calls
                n_calls += 1
                return (scaler if n_calls == sound else super()).scale(
                    *args, **kwargs
                )

        case = ("dia", ["N156"], "E220")
        framework = build(
            pormake.Builder(scaler=PressOthers()), database, *case
        )
        assert n_calls > 2
        expected = build(builder, database, *case, settle=False)
        assert framework.atoms.cell.volume == pytest.approx(
            expected.atoms.cell.volume, rel=0.05
        )

    def test_no_warning_for_blocks_that_fit(self, builder, database, caplog):
        with caplog.at_level(logging.WARNING):
            build(builder, database, *HKUST1, None)
        assert warnings(caplog) == []


class TestJoints:
    """Blocks that do not suit the net leave long joints behind."""

    # The linker is too long for its edge, whose two nodes are bonded to
    # nearer copies of each other as well.
    BADLY_FITTING = ("tnn", ("N671", "N572"))

    def misfit(self, builder, database, **kwargs):
        net, nodes = self.BADLY_FITTING
        return builder.build_by_type(
            database.get_topo(net),
            {t: database.get_bb(name) for t, name in enumerate(nodes)},
            {(1, 1): database.get_bb("E110")},
            **kwargs,
        )

    def test_bonds_lead_to_the_copies_that_the_net_joins(
        self, builder, database
    ):
        """The offsets around every closed path of bonds must match the net."""
        framework = self.misfit(builder, database, wrap=False)
        images = framework.bond_images
        topology = framework.info["topology"]
        expected = Counter(
            tuple(np.abs(edge.image)) for edge in resolve_edge_ends(topology)
        )
        found = Counter(tuple(np.abs(image)) for image in images)
        del expected[0, 0, 0], found[0, 0, 0]
        assert found == expected

    def test_flat_block_does_not_follow_a_node_out_of_its_plane(
        self, builder, database, skewed_block
    ):
        """The scaler moves the 3-connected nodes of tbo by 0.3 angstrom.

        It does so for a paddle wheel that is no exact square. Their three
        neighbors stay in place, so the block must as well.
        """
        nodes = ("N10", skewed_block("N409"))
        info = build(builder, database, "tbo", nodes, None, settle=False).info
        assert 1.49 < info["max_joint_length"] < 1.53
        net = info["topology"]
        shifts = [
            np.linalg.norm(
                info["located_bbs"][i].centroid - net.atoms.positions[i]
            )
            for i in net.node_indices
            if len(net.neighbor_list[i]) == 3
        ]
        np.testing.assert_allclose(shifts, 0.3, atol=0.1)

    def test_blocks_stay_at_the_nodes_without_optimization(
        self, builder, database
    ):
        info = build(
            builder, database, *HKUST1, None, optimize_orientation=False
        ).info
        for i in info["topology"].node_indices:
            np.testing.assert_allclose(
                info["located_bbs"][i].centroid,
                info["topology"].atoms.positions[i],
                atol=1e-6,
            )

    def test_long_joints_are_reported(self, builder, database, caplog):
        with caplog.at_level(logging.WARNING):
            framework = self.misfit(builder, database, settle=False)
        assert any("longer than 3.5" in w for w in warnings(caplog))
        assert framework.info["max_joint_length"] > 6

    def test_sound_joints_are_not(self, builder, database, caplog):
        with caplog.at_level(logging.WARNING):
            framework = build(builder, database, *HKUST1, "E14")
        assert warnings(caplog) == []
        assert 1.3 < framework.info["max_joint_length"] < 1.8


def test_a_build_reports_itself_in_one_line(builder, database, caplog):
    with caplog.at_level(logging.INFO):
        build(builder, database, *HKUST1, "E14")
    (line,) = [r.getMessage() for r in caplog.records if r.levelno >= 20]
    assert line.startswith("Built tbo with ")
