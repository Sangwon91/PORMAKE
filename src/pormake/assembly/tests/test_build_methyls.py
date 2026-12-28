"""Builds whose methyl groups follow the symmetry of all other atoms.

The space group of all atoms, hydrogen included, is found with spglib, which knows
neither the net nor the blocks.
"""

import sys

import ase
import numpy as np
import pytest
import spglib

import pormake as pm
from pormake.assembly import alike
from pormake.assembly.methyl import find_methyls
from pormake.assembly.methyl_symmetry import turn_together

from .test_build_descriptions import describe_differently

ZINC, MIM = "N_tetrahedral_Zn", "E_2-methylimidazolate"
# Atoms closer than this (angstrom) did not move between two builds.
SAME_PLACE = 1e-6


def build(database, net, node, linker=None, **options):
    """Build with one node and one linker, given by name or as they are."""

    def block(one):
        return database.get_bb(one) if isinstance(one, str) else one

    net = database.get_topo(net) if isinstance(net, str) else net
    linker = linker and block(linker)
    return pm.Builder().build_by_type(
        net,
        {int(i): block(node) for i in net.unique_node_types},
        {tuple(e): linker for e in net.unique_edge_types.tolist() if linker},
        **options,
    )


def symmetry(framework, tolerance=0.01):
    """Return symbol, order of the point group, and number of different atoms."""
    atoms = framework.atoms
    data = spglib.get_symmetry_dataset(
        (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers), tolerance
    )
    order = len(np.unique(data.rotations, axis=0))
    return data.international, order, len(set(data.equivalent_atoms.tolist()))


@pytest.fixture(scope="module")
def zif8(database):
    return build(database, "sod", ZINC, MIM, wrap=False)


@pytest.mark.parametrize(
    ("net", "node", "linker", "expected", "contact"),
    [
        # Every methyl group lies on one mirror plane.
        ("rho", ZINC, MIM, ("Im-3m", 48, 15), 0.82),
        # Here they are on twofold axes, which three atoms cannot have, so half
        # of the operations of I-42d and P6_3/mmc have to go.
        ("dia", ZINC, MIM, ("Fdd2", 4, 12), 0.82),
        ("gme", ZINC, MIM, ("P-31c", 12, 46), 0.76),
        # Four groups on each ring.
        ("pcu", "N16", "E205", ("P23", 12, 10), 0.83),
        ("nbo", "N409", "E205", ("I432", 24, 9), 0.83),
        # Groups on the nodes.
        ("nbo", "N267", None, ("R-3", 6, 33), 0.80),
        ("pcu", "N148", None, ("P-1", 2, 21), 0.75),
    ],
)
def test_space_groups(database, net, node, linker, expected, contact):
    framework = build(database, net, node, linker)
    assert symmetry(framework) == expected
    assert framework.info["min_contact"] > contact


class TestZif8:
    def test_it_has_the_space_group_of_the_crystal(self, zif8):
        """Zinc, five atoms and two hydrogen atoms of the linker, methyl's two."""
        assert symmetry(zif8, 1e-3) == ("I-43m", 24, 8)
        # Turned one by one, the closest hydrogen atoms were at 0.958.
        assert zif8.info["min_contact"] == pytest.approx(0.980, abs=1e-3)

    def test_other_atoms_do_not_move(self, database, zif8, monkeypatch):
        monkeypatch.setattr(alike, "turn_together", lambda *_: {})
        before = build(database, "sod", ZINC, MIM, wrap=False)
        shifts = zif8.atoms.positions - before.atoms.positions
        moved = (np.abs(shifts) > SAME_PLACE).any(axis=1)
        hydrogen = zif8.atoms.numbers == 1
        assert not moved[~hydrogen].any()
        # Three of the five hydrogen atoms of each of the 24 linkers.
        assert 0 < np.count_nonzero(moved) <= 72
        np.testing.assert_array_equal(before.bonds, zif8.bonds)
        assert symmetry(before) == ("P1", 1, 276)

    def test_the_drawing_of_the_linker_does_not_matter(self, database, zif8):
        linker = database.get_bb(MIM)
        ((parent, atom, light),) = find_methyls(linker)
        positions = linker.atoms.positions.copy()
        group = ase.Atoms("H3", positions[light])
        axis = positions[atom] - positions[parent]
        group.rotate(35, axis, center=positions[atom])
        positions[light] = group.positions
        linker.atoms.set_positions(positions)
        other = build(database, "sod", ZINC, linker, wrap=False)
        away = other.atoms.positions[:, None] - zif8.atoms.positions
        assert np.linalg.norm(away, axis=2).min(axis=0).max() < 1e-4

    def test_a_larger_cell_is_the_same_crystal(self, database):
        """A cell of 2 x 2 x 1 has no threefold axis, but the crystal does."""
        net = database.get_topo("sod") * (2, 2, 1)
        framework = build(database, net, ZINC, MIM)
        data = symmetry(framework)
        assert data[0] == "I-43m"
        assert framework.info["min_contact"] == pytest.approx(0.980, abs=1e-3)

    def test_spglib_is_not_needed(self, database, zif8, monkeypatch):
        monkeypatch.setitem(sys.modules, "spglib", None)
        again = build(database, "sod", ZINC, MIM, wrap=False)
        np.testing.assert_allclose(
            again.atoms.positions, zif8.atoms.positions, rtol=0, atol=SAME_PLACE
        )

    def test_blocks_move_as_a_whole_when_they_settle(self, zif8):
        """What is shown before that has the same hydrogen atoms."""
        before = zif8.info["before_settling"]["located_bbs"]
        for first, last in zip(before, zif8.info["located_bbs"], strict=True):
            np.testing.assert_allclose(
                first.atoms.get_all_distances(),
                last.atoms.get_all_distances(),
                atol=1e-6,
            )

    def test_exact_blocks_and_copies_of_the_net(self, database):
        exact = build(database, "sod", ZINC, MIM, symmetrize=True)
        assert symmetry(exact, 1e-3)[0] == "I-43m"
        cubes = build(
            database, "pcu", "N16", "E205", max_enlarged_atoms=0, wrap=False
        )
        packed = pm.interpenetrate(cubes, 2)
        assert symmetry(packed) == ("I23", 12, symmetry(cubes)[2])


@pytest.mark.parametrize("net", ["sod", "dia"])
def test_the_description_of_the_net_does_not_matter(database, net):
    """Two groups of the same size compete on dia, Fdd2 and I-4."""
    expected = symmetry(build(database, net, ZINC, MIM))
    topology = database.get_topo(net)
    for seed in range(2):
        rng = np.random.default_rng(seed)
        plain, _ = describe_differently(topology, rng)
        found = symmetry(build(database, plain, ZINC, MIM))
        assert (found[0], found[2]) == (expected[0], expected[2])


@pytest.mark.parametrize("net", ["sod", "gme"])
def test_errors_of_the_last_digits_change_nothing(database, monkeypatch, net):
    """Several groups leave P6_3/mmc, and their images are equally good."""
    turn_together = alike.turn_together
    expected = build(database, net, ZINC, MIM, wrap=False).atoms.positions
    rng = np.random.default_rng(3)

    def disturbed(bbs, cell):
        bbs = [bb and bb.copy() for bb in bbs]
        for bb in filter(None, bbs):
            noise = 1e-5 * rng.normal(size=bb.atoms.positions.shape)
            bb.atoms.positions += noise
        return turn_together(bbs, cell)

    monkeypatch.setattr(alike, "turn_together", disturbed)
    found = build(database, net, ZINC, MIM, wrap=False).atoms.positions
    assert np.linalg.norm(found - expected, axis=1).max() < 1e-3


def test_groups_stay_if_they_only_lose_room(database, monkeypatch):
    """It happened to ZIF-8 in 3 x 3 x 3 cells, which followed no symmetry."""

    def push_out(bbs, cell):
        """Move the hydrogen atoms of all groups into the windows."""
        turned = turn_together(bbs, cell)
        for bb in turned.values():
            for parent, atom, light in find_methyls(bb):
                axis = bb.atoms.positions[atom] - bb.atoms.positions[parent]
                bb.atoms.positions[light] += axis
        return turned

    built = []
    for turn in (lambda *_: {}, push_out):
        monkeypatch.setattr(alike, "turn_together", turn)
        built.append(build(database, "sod", ZINC, MIM, wrap=False))
    before, after = built
    np.testing.assert_allclose(
        after.atoms.positions, before.atoms.positions, rtol=0, atol=SAME_PLACE
    )


def test_crowded_groups_have_no_less_room(database):
    """Overlap comes before symmetry. Without it, 0.714 was the closest."""
    framework = build(database, "fcu", "N419", "E205")
    assert framework.info["min_contact"] > 0.725


def test_equal_primitive_axes_keep_the_hydrogen_order(zif8):
    """Equal body diagonals can exchange places in the reduced cell."""
    blocks = zif8.info["located_bbs"]
    cell = zif8.atoms.cell.array
    expected = turn_together(blocks, cell)
    for axis in np.eye(3):
        other = turn_together(blocks, cell + 1e-11 * np.diag(axis))
        for slot, block in expected.items():
            np.testing.assert_allclose(
                other[slot].atoms.positions,
                block.atoms.positions,
                rtol=0,
                atol=SAME_PLACE,
            )
