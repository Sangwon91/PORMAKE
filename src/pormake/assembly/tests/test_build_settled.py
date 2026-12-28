"""The builder lets the blocks settle together with the cell."""

import dataclasses
import logging

import numpy as np
import pytest
import spglib
from net_tools import layer_net

import pormake
from pormake.assembly import settling
from pormake.assembly.contacts import CLASH_FRACTION
from pormake.nets.net import NetDescription, NetNode

from .settling_tools import IRREGULAR_WHEEL, joined_blocks, read_block

ENTRIES = ("settled", "strain_before", "strain", "settled_symmetry", "folded")


@pytest.fixture(scope="module")
def build(database):
    """Return a function that builds with one linker on all edges."""

    def build(net, nodes, linker=None, builder=None, **options):
        if isinstance(net, str):
            net = database.get_topo(net)
        nodes = nodes if isinstance(nodes, list) else [nodes]
        edges = map(tuple, net.unique_edge_types)
        return (builder or pormake.Builder()).build_by_type(
            net,
            {i: read_block(name) for i, name in enumerate(nodes)},
            dict.fromkeys(edges, linker and database.get_bb(linker)),
            **options,
        )

    return build


@pytest.fixture(scope="module")
def zif8(build):
    return build("sod", "N_tetrahedral_Zn", "E_2-methylimidazolate")


def bond_lengths(framework, images):
    """Return the lengths of all bonds from the positions of the atoms."""
    atoms = framework.atoms
    first, second = framework.bonds.T
    vectors = atoms.positions[second] + images @ atoms.cell[:]
    return np.linalg.norm(vectors - atoms.positions[first], axis=1)


def assert_identical(first, second):
    """Check that two frameworks are the same but for rounding.

    NumPy 1.26 does not round the same way every time, not even for the same
    input. Newer versions do.
    """
    for one, other in (
        (first.atoms.positions, second.atoms.positions),
        (first.atoms.cell[:], second.atoms.cell[:]),
    ):
        np.testing.assert_allclose(one, other, rtol=0, atol=1e-9)
    assert np.array_equal(first.bonds, second.bonds)
    assert np.array_equal(first.bond_images, second.bond_images)
    for key, value in first.info.items():
        if key in ("topology", "located_bbs", "permutations"):
            continue
        if key == "before_settling":
            nets = [info["topology"] for info in (value, second.info[key])]
            positions = [net.atoms.positions for net in nets]
            np.testing.assert_allclose(*positions, rtol=0, atol=1e-9)
            continue
        other = second.info[key]
        if isinstance(value, (float, np.ndarray)):
            np.testing.assert_allclose(value, other, atol=1e-9, err_msg=key)
        else:
            assert value == other, key


class TestCells:
    def test_zif8_has_the_cell_of_the_crystal(self, build, zif8):
        """Wong-Ng et al., Powder Diffr. 2011, 26, 234: 17.012 angstrom.

        The length of the bond is that of COD 7236367, which has cobalt on half
        of the metal sites.
        """
        draft = build(
            "sod",
            "N_tetrahedral_Zn",
            "E_2-methylimidazolate",
            settle=False,
        )
        assert zif8.atoms.cell.cellpar() == pytest.approx(
            [17.012] * 3 + [90.0] * 3, rel=0.01
        )
        assert zif8.info["max_joint_length"] == pytest.approx(1.991, abs=0.005)
        assert draft.info["max_joint_length"] < 1.95

    def test_hkust1_is_cubic(self, build):
        """Chui et al., Science 1999, 283, 1148: 26.343 angstrom."""
        framework = build("tbo", ["N10", IRREGULAR_WHEEL])
        cell = framework.atoms.cell.cellpar()
        assert cell[:3] == pytest.approx([cell[0]] * 3, abs=1e-6)
        assert cell[3:] == pytest.approx([90.0] * 3, abs=1e-6)
        assert cell[0] == pytest.approx(26.343, rel=5e-3)
        assert framework.info["settled_symmetry"] == "Fm-3m"

    @pytest.mark.parametrize(
        "case",
        [("pcu", "N16", "E14", (2, 2, 2)), ("fcu", "N419", "E14", (1, 1, 1))],
        ids=["MOF-5", "UiO-66"],
    )
    def test_nothing_changes_where_nothing_is_gained(
        self, build, database, case
    ):
        net, node, linker, repeats = case
        net = database.get_topo(net) * repeats
        settled, draft = (
            build(net, node, linker, settle=choice) for choice in (True, False)
        )
        assert not settled.info["settled"]
        assert_identical(settled, draft)

    def test_substituents_do_not_pull_a_cubic_cell_askew(self, build, database):
        """Each bromine ring has to turn to one of two sides."""
        net = database.get_topo("pcu") * (2, 2, 2)
        framework = build(net, "N16", "E185")
        cell = framework.atoms.cell.cellpar()
        assert framework.info["settled"]
        assert framework.info["strain"] < framework.info["strain_before"]
        assert cell[:3] == pytest.approx([cell[0]] * 3, abs=1e-6)
        assert cell[3:] == pytest.approx([90.0] * 3, abs=1e-6)

    def test_a_symmetric_cell_is_worth_some_strain(self, build):
        """MOF-101 is cubic with 21.607 angstrom, and has a bromine atom more.

        See Eddaoudi et al., J. Am. Chem. Soc. 2002, 124, 376. A rhombohedral
        cell would have a strain of 0.83 instead of 1.00 and a volume that is
        7 % smaller than that of the crystal.
        """
        cell = build("nbo", "N409", "E14").atoms.cell.cellpar()
        assert cell[:3] == pytest.approx([21.607] * 3, rel=0.01)
        assert cell[3:] == pytest.approx([90.0] * 3, abs=1e-3)

    @pytest.mark.parametrize(
        ("case", "order"),
        [
            # The cell is far from that of the regular net.
            (("nbo", "N409", "E6"), 12),
            (("dia", "N_tetrahedral_Zn", "E_imidazolate"), 8),
            # The cell is kept as symmetric as that of the net.
            (("crb", "N_tetrahedral_Zn", "E_benzimidazolate"), 4),
        ],
        ids=["R-3m", "I-42d", "F222"],
    )
    def test_the_atoms_have_the_symmetry_that_is_reported(
        self, build, case, order, request
    ):
        """It was lost where the cell of the regular net was tried."""
        framework = build(*case)
        atoms = framework.atoms[framework.atoms.numbers > 1]
        crystal = atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers
        symmetry = spglib.get_symmetry_dataset(crystal, 0.05)
        symbol = request.node.callspec.id
        assert framework.info["settled_symmetry"] == symbol
        assert symmetry.international == symbol
        rotations = np.unique(symmetry.rotations, axis=0)
        assert len(rotations) == order


class TestInfo:
    def test_entries(self, zif8):
        info = zif8.info
        assert info["settled"] is True
        assert info["strain"] < 0.01 < 1.0 < info["strain_before"]
        assert info["settled_symmetry"] == "I-43m"
        assert info["folded"] is False

    def test_entries_without_settling(self, build):
        info = build("dia", "N305", "E14", settle=False).info
        assert info["settled"] is False
        assert info["strain"] == info["strain_before"]
        assert info["settled_symmetry"] is None
        assert info["folded"] is False

    def test_strain_before_is_that_without_settling(self, build):
        """Rings that have no room to be coplanar are strained in both."""
        settled, draft = (
            build("dia", "N600", "E6", settle=choice).info
            for choice in (True, False)
        )
        assert settled["strain_before"] == pytest.approx(draft["strain"])
        assert 0.1 < settled["strain"] < draft["strain"]

    def test_strain_is_that_of_a_bond_between_blocks(self, build, database):
        """It does not depend on the size of the cell."""
        net = database.get_topo("fcu")
        one, two = (
            build(net * repeats, "N419", "E14", settle=False).info["strain"]
            for repeats in ((1, 1, 1), (1, 1, 2))
        )
        assert one > 0.1
        assert one == pytest.approx(two, rel=1e-6)

    def test_everything_describes_what_is_written(self, build):
        framework = build(
            "sod", "N_tetrahedral_Zn", "E_2-methylimidazolate", wrap=False
        )
        info, cell = framework.info, framework.atoms.cell[:]
        net, blocks = info["topology"], info["located_bbs"]
        assert info["settled"]
        assert np.allclose(net.atoms.cell[:], cell)

        real = [bb.atoms.positions[bb.atoms.numbers > 0] for bb in blocks]
        assert np.allclose(np.vstack(real), framework.atoms.positions)

        # Bonds between blocks come last.
        n_joints = 2 * len(net.edge_indices)
        lengths = bond_lengths(framework, framework.bond_images)[-n_joints:]
        assert lengths.max() == pytest.approx(info["max_joint_length"])

        for slot in net.node_indices:
            assert np.allclose(blocks[slot].centroid, net.atoms.positions[slot])

    def test_the_fit_to_the_net_is_that_before_settling(self, build, zif8):
        """Bonds do not follow the straight edges of a net any more."""
        case = ("sod", "N_tetrahedral_Zn", "E_2-methylimidazolate")
        draft = build(*case, settle=False)
        for key in ("max_rmsd", "mean_rmsd", "relax_obj"):
            assert zif8.info[key] == draft.info[key]

    def test_edges_of_the_net_still_join_its_nodes(self, zif8):
        net = zif8.info["topology"]
        cell = net.atoms.cell[:]
        for slot in net.edge_indices:
            first, second, image = net.get_edge_ends(slot)
            span = net.atoms.positions[second] + np.array(image) @ cell
            span = span - net.atoms.positions[first]
            back, forth = (n.distance_vector for n in net.neighbor_list[slot])
            assert np.allclose(np.abs(forth - back), np.abs(span))


class TestChoices:
    def test_without_optimization_nothing_settles(self, build):
        nodes = ["N10", IRREGULAR_WHEEL]
        framework = build("tbo", nodes, optimize_orientation=False)
        assert not framework.info["settled"]

    @pytest.mark.parametrize(
        "part, own",
        [("locator", pormake.Locator), ("scaler", pormake.Scaler)],
    )
    def test_the_last_word_of_own_objects_is_kept(self, build, part, own):
        """Settling would change both the turns of blocks and the cell."""
        custom = type("Custom", (own,), {})()
        builder = pormake.Builder(**{part: custom})
        assert not build("tbo", ["N10", "N409"], builder=builder).info[
            "settled"
        ]

    def test_given_permutations_are_kept(self, build):
        first = build("sod", "N_tetrahedral_Zn", "E_oxide", settle=False)
        given = {
            int(i): first.info["permutations"][i]
            for i in first.info["topology"].node_indices
        }
        again = build("sod", "N_tetrahedral_Zn", "E_oxide", permutations=given)
        assert again.info["settled"]
        for slot, permutation in given.items():
            assert np.array_equal(again.info["permutations"][slot], permutation)

    def test_blocks_keep_their_hand(self, build):
        """N305 has four different arms."""
        settled, draft = (
            build("dia", "N305", "E14", settle=choice, mirror=False)
            for choice in (True, False)
        )
        assert settled.info["settled"]
        for new, old in zip(
            settled.info["located_bbs"], draft.info["located_bbs"], strict=True
        ):
            new, old = (
                bb.atoms.positions - bb.atoms.positions.mean(axis=0)
                for bb in (new, old)
            )
            left, _, right = np.linalg.svd(old.T @ new)
            assert np.allclose(old @ left @ right, new, atol=1e-6)
            if np.linalg.matrix_rank(old, tol=0.1) == 3:
                assert np.linalg.det(left @ right) > 0

    def test_layers_keep_their_gap(self, build):
        """The bent linkers leave the plane, and the cell follows them."""
        layer = pormake.Topology.from_net(
            NetDescription(
                name="hcb",
                space_group="P6/mmm",
                cell=(3**0.5, 3**0.5, 10.0, 90.0, 90.0, 120.0),
                nodes=(NetNode("V1", 3, (1 / 3, 2 / 3, 0.0)),),
                edges=(),
                periodicity=2,
            )
        )
        framework = build(layer, "N10", "E_2-methylimidazolate", gap=4.0)
        assert framework.info["settled"]
        a, b, c = framework.atoms.cell[:]
        normal = np.cross(a, b) / np.linalg.norm(np.cross(a, b))
        heights = framework.atoms.positions @ normal
        assert abs(c @ normal) - np.ptp(heights) == pytest.approx(4.0)
        assert heights.min() == pytest.approx(2.0)

    @pytest.mark.parametrize("gap", [1.2, 3.35])
    @pytest.mark.parametrize("repeats", [(1, 1, 1), (1, 1, 2)])
    def test_strain_is_that_of_the_layers_as_they_are_stacked(
        self, build, gap, repeats
    ):
        """Atoms of neighboring layers overlap if the gap is small."""
        square = (90.0, "P4/mmm")
        net = layer_net("sql", square, 1.0, 4, (0.0, 0.0, 0.0)) * repeats
        framework = build(net, IRREGULAR_WHEEL, "E_imidazolate", gap=gap)
        assert framework.info["settled"]
        blocks, joints, cell = joined_blocks(framework)
        again = settling.unsettled(blocks, joints, cell).strain / len(joints)
        assert framework.info["strain"] == pytest.approx(again, rel=1e-6)


class TestSafety:
    @pytest.fixture
    def overlapping(self, monkeypatch):
        """Make settling push all blocks together."""
        settle = settling.settle

        def crush(blocks, joints, cell, **options):
            settled = settle(blocks, joints, cell, **options)
            for block in settled.blocks:
                block.atoms.positions *= 0.7
            return dataclasses.replace(settled, cell=settled.cell * 0.7)

        monkeypatch.setattr(settling, "settle", crush)

    @pytest.mark.usefixtures("overlapping")
    def test_an_overlap_that_was_not_there_is_refused(self, build):
        case = ("sod", "N_tetrahedral_Si", "E_oxide")
        settled, draft = (
            build(*case, settle=choice) for choice in (True, False)
        )
        assert draft.info["min_contact"] > CLASH_FRACTION
        assert not settled.info["settled"]
        assert_identical(settled, draft)

    def test_blocks_that_stay_strained_are_reported(self, build, caplog):
        """No atoms overlap, but nothing fits, and a joint is too short."""
        with caplog.at_level(logging.WARNING, logger="pormake"):
            framework = build("sxb", "N106")
        assert framework.info["strain"] > 10
        assert framework.info["min_contact"] > CLASH_FRACTION
        messages = [r.getMessage() for r in caplog.records]
        lengths = [m for m in messages if "unusual length: C-C measures" in m]
        assert any("C-C measures 1.17 angstrom" in m for m in lengths)
        assert sum("do not suit sxb" in m for m in messages) == 1
        assert len(messages) == len(lengths) + 1

    def test_a_net_that_folds_up_is_reported(self, build, caplog):
        with caplog.at_level(logging.WARNING, logger="pormake"):
            framework = build("srs-a", "N411", "E1")
        assert framework.info["folded"]
        assert framework.info["loose_cell"] == "volume"
        messages = [r.getMessage() for r in caplog.records]
        assert sum("fold" in message for message in messages) == 1

    def test_a_volume_that_was_a_choice_is_kept(self, build):
        """This net folds up freely, and the scaler chose an open form."""
        settled, draft = (
            build("pcu-h", "N610", settle=choice) for choice in (True, False)
        )
        assert draft.info["loose_cell"] == "volume"
        assert settled.info["loose_cell"] == "volume"
        assert settled.info["strain"] < 0.7 * draft.info["strain"]
        volume = draft.atoms.get_volume()
        assert settled.atoms.get_volume() > 0.98 * volume

    def test_the_input_stays_unchanged(self, database):
        net = database.get_topo("tbo")
        blocks = {0: database.get_bb("N10"), 1: read_block(IRREGULAR_WHEEL)}
        before = [bb.atoms.positions.copy() for bb in blocks.values()]
        cell = net.atoms.cell[:].copy()
        assert pormake.Builder().build_by_type(net, blocks).info["settled"]
        assert np.array_equal(net.atoms.cell[:], cell)
        for block, positions in zip(blocks.values(), before, strict=True):
            assert np.array_equal(block.atoms.positions, positions)
