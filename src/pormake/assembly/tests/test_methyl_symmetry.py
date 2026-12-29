"""Methyl groups that turn together, in structures made of a few blocks."""

import ase
import numpy as np
import pytest
import spglib

from pormake import BuildingBlock
from pormake.assembly import methyl_symmetry
from pormake.assembly.contacts import CLASH_FRACTION
from pormake.assembly.methyl import find_methyls, follow_methyls
from pormake.assembly.methyl_symmetry import turn_together

LIGHT = [8, 9, 10]


@pytest.fixture
def linker(database):
    """Lies in the plane z = 0, with its methyl group along -y or y."""
    return database.get_building_block("E_2-methylimidazolate")


def drawn(bb, degrees):
    """Return a block whose methyl groups are drawn with another turn."""
    bb = bb.copy()
    positions = bb.atoms.positions.copy()
    for parent, atom, light in find_methyls(bb):
        group = ase.Atoms("H3", positions[light])
        axis = positions[atom] - positions[parent]
        group.rotate(degrees, axis, center=positions[atom])
        positions[light] = group.positions
    bb.atoms.set_positions(positions)
    return bb


def moved(bb, turn=None, shift=(0, 0, 0)):
    bb = bb.copy()
    positions = bb.atoms.positions
    bb.atoms.set_positions(positions @ (np.eye(3) if turn is None else turn))
    bb.atoms.translate(shift)
    return bb


def symmetry(bbs, cell):
    """Return symbol, number of operations and of different atoms."""
    atoms = sum((bb.atoms for bb in bbs if bb), ase.Atoms())
    atoms = atoms[atoms.numbers > 0]
    x = atoms.positions @ np.linalg.inv(cell)
    data = spglib.get_symmetry_dataset((cell, x, atoms.numbers), 1e-3)
    different = len(set(data.equivalent_atoms.tolist()))
    return data.international, len(data.rotations), different


def turned(bbs, cell):
    changed = turn_together(bbs, cell)
    return [changed.get(slot, bb) for slot, bb in enumerate(bbs)]


CELL = np.diag([14.0, 15.0, 13.0])


def test_a_twofold_axis_leaves_one_mirror_plane(linker):
    """No turn of three hydrogen atoms has the symmetry mm2 of the ring."""
    heavy = linker.copy()
    del heavy.atoms[LIGHT]
    assert symmetry([heavy], CELL)[:2] == ("Pmm2", 4)
    (bb,) = turned([linker], CELL)
    symbol, order, _ = symmetry([bb], CELL)
    assert (symbol, order) == ("Pm", 2)


def test_only_hydrogen_atoms_of_methyl_groups_move(linker):
    before = linker.atoms.positions.copy()
    changed = turn_together([None, linker], CELL)
    assert list(changed) == [1]
    np.testing.assert_array_equal(linker.atoms.positions, before)
    after = changed[1].atoms.positions
    rest = np.setdiff1d(np.arange(len(before)), LIGHT)
    np.testing.assert_array_equal(after[rest], before[rest])
    # Lengths and angles are those of the block.
    for atom in (0, 7):
        lengths = [
            np.linalg.norm(x[LIGHT] - x[atom], axis=1) for x in (before, after)
        ]
        np.testing.assert_allclose(*lengths, atol=1e-3)


def test_blocks_without_such_groups(database):
    assert turn_together([None, database.get_bb("E14")], CELL) == {}


@pytest.mark.parametrize("degrees", [10, 47, 60, 180])
def test_the_drawing_does_not_matter(linker, degrees):
    """Neither do different drawings in one structure."""
    cell = np.diag([14.0, 8.0, 13.0])
    half_turn = np.diag([-1.0, -1.0, 1.0])
    places = [(None, (0, 0, 0)), (half_turn, (5.0, 2.0, 4.0))]
    expected = turned([moved(linker, *place) for place in places], cell)
    bbs = [
        moved(drawn(linker, n * degrees), *place)
        for n, place in enumerate(places, start=1)
    ]
    for bb, wanted in zip(turned(bbs, cell), expected, strict=True):
        steps = bb.atoms.positions[LIGHT][:, None]
        steps = steps - wanted.atoms.positions[LIGHT]
        assert np.linalg.norm(steps, axis=2).min(axis=0).max() < 1e-5


def test_three_hydrogen_atoms_that_are_not_even_stay_as_they_are():
    """They would get equal angles, but this one is flat with 90 degrees."""
    symbols = ["Re", "X", "X", "Re", "H", "H", "H"]
    positions = [(0, 0, 0), (1.2, 0, -0.5), (-1.2, 0, -0.5), (0, 0, 2.8)]
    positions += [(1.6, 0, 2.8), (-1.6, 0, 2.8), (0, 1.6, 2.8)]
    bonds = [(0, 1), (0, 2), (0, 3), (3, 4), (3, 5), (3, 6)]
    atoms = ase.Atoms(symbols, positions)
    bb = BuildingBlock.from_atoms(atoms, "ReH3", bonds=bonds)
    assert turn_together([bb], np.diag([11.0, 12.0, 13.0])) == {}


def test_equivalent_groups_follow_an_operation(linker):
    """An inversion center joins two linkers that were drawn differently."""
    cell = np.array([[14.0, 0, 0], [2.0, 15.0, 0], [1.0, 3.0, 13.0]])
    tilt = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    other = moved(drawn(linker, 25), -tilt, (4.0, 5.0, 6.0))
    bbs = [moved(linker, tilt), other]
    assert symmetry(bbs, cell)[1] == 1
    symbol, order, different = symmetry(turned(bbs, cell), cell)
    assert (symbol, order) == ("P-1", 2)
    assert different == np.count_nonzero(linker.atoms.numbers)


def test_groups_overlap_less_even_if_that_costs_symmetry(linker):
    """Two groups face each other so closely that they have to mesh."""
    other = moved(linker, np.diag([1.0, -1.0, 1.0]), (0, 2 * 1.8982 + 2.6, 0))
    cell = 30 * np.eye(3)
    bbs = [linker, other]
    heavy = [bb.copy() for bb in bbs]
    for bb in heavy:
        del bb.atoms[LIGHT]
    # With the mirror plane between them, atoms would face each other.
    assert symmetry(heavy, cell)[1] == 8
    found = turned(bbs, cell)
    a, b = (bb.atoms.positions[LIGHT] for bb in found)
    closest = np.linalg.norm(a[:, None] - b, axis=2).min()
    assert closest >= 2.4 * CLASH_FRACTION
    assert symmetry(found, cell)[1] >= 2


def test_a_rounded_threefold_turn_does_not_define_a_mirror_plane():
    """A methyl group on z has a mirror at x = y, even after a rounded turn."""
    groups = methyl_symmetry._Groups(
        np.zeros((1, 3)),
        np.array([[0.0, 0.0, 1.0]]),
        np.zeros((1, 3)),
        np.array([0.36]),
        np.array([1.03]),
    )
    # Rounding sin(120°) down puts the determinant just below one.
    sine = 0.866025403784
    turn = np.array([[-0.5, sine, 0], [-sine, -0.5, 0], [0, 0, 1]])
    mirror = np.eye(3)[[1, 0, 2]]
    operations = np.array([np.eye(3), turn, mirror])
    images = np.zeros((3, 1), dtype=int)
    (start,) = methyl_symmetry._complete(groups, images, operations)
    np.testing.assert_allclose(start @ mirror, start, atol=1e-12)
    assert start[2] == pytest.approx(0)
    assert np.linalg.norm(start) == pytest.approx(1)


def test_a_group_on_a_line_of_atoms(monkeypatch):
    """Nothing in propyne says where 0 degrees is, but a mirror plane does."""
    angles = np.radians([13, 133, 253])
    light = np.column_stack([np.cos(angles), np.sin(angles), [-0.36] * 3])
    line = [[0, 0, 0], [0, 0, 1.46], [0, 0, 2.66], [0, 0, 3.4]]
    propyne = BuildingBlock.from_atoms(
        ase.Atoms("CCCXHHH", [*line, *light]),
        "propyne",
        bonds=[(0, 1), (1, 2), (2, 3), (0, 4), (0, 5), (0, 6)],
    )
    # The plane contains the line, at an angle that is no multiple of 5.
    direction = np.array([np.cos(0.4), np.sin(0.4), 0.0])
    normal = np.cross([0, 0, 1.0], direction)
    cell = np.array([12 * direction, 11 * normal, [0, 0, 9.0]])
    atom = BuildingBlock.from_atoms(
        ase.Atoms("NeX", [3.1 * direction, 3.1 * direction + [0, 0, 1]]),
        "neon",
        bonds=[(0, 1)],
    )
    bbs = [propyne, atom]
    assert symmetry(bbs, cell)[1] == 1
    found = turned(bbs, cell)
    assert symmetry(found, cell)[:2] == ("Pm", 2)

    # Both signs of the normal describe the same mirror plane.
    eigh = np.linalg.eigh

    def opposite(matrix):
        """Return the other possible sign for each eigenvector."""
        values, vectors = eigh(matrix)
        return values, -vectors

    monkeypatch.setattr(np.linalg, "eigh", opposite)
    again = turned(bbs, cell)
    np.testing.assert_allclose(
        again[0].atoms.positions, found[0].atoms.positions, atol=1e-6
    )


def test_copies_turn_alike_in_a_larger_cell(linker):
    cell = np.diag([14.0, 9.0, 5.0])
    (one,) = turned([linker], cell)
    shifts = [(0, 0, 0), (0, 0, 5.0), (0, 0, 10.0)]
    many = [moved(drawn(linker, 20 * z), None, (0, 0, z)) for *_, z in shifts]
    found = turned(many, np.diag([14.0, 9.0, 15.0]))
    for bb, shift in zip(found, shifts, strict=True):
        np.testing.assert_allclose(
            np.sort(bb.atoms.positions[LIGHT] - shift, axis=0),
            np.sort(one.atoms.positions[LIGHT], axis=0),
            atol=1e-5,
        )


def test_too_many_images_still_give_the_symmetry(linker, monkeypatch):
    """Then only the smallest cell is looked at."""
    monkeypatch.setattr(methyl_symmetry, "MAX_IMAGES", 1)
    many = [moved(drawn(linker, 9 * z), None, (0, 0, z)) for z in (0, 6.5)]
    assert symmetry(turned(many, CELL), CELL)[:2] == ("Pm", 4)


def test_a_part_of_a_block_follows_it(linker):
    """A cap keeps the methyl group of the linker, and its turn."""
    part = linker.copy()
    follow_methyls(part, drawn(linker, 33))
    np.testing.assert_allclose(
        part.atoms.positions[LIGHT],
        drawn(linker, 33).atoms.positions[LIGHT],
    )
    far = moved(linker, None, (0, 0, 5.0))
    before = far.atoms.positions.copy()
    follow_methyls(far, linker)
    np.testing.assert_array_equal(far.atoms.positions, before)


def test_which_methyl_hydrogens_are_fixed_by_symmetry():
    """Two groups on a threefold axis lie in a mirror plane through it."""
    images = methyl_symmetry.MethylImages(
        np.array([[0, 1], [0, 1], [0, 1], [1, 0]]),
        np.array([1, 1, -1, -1]),
        np.array([[0, 0], [120, 120], [0, 0], [0, 0]]),
    )
    # Identity, threefold turn, reflection, and interchange of the two groups.
    np.testing.assert_array_equal(
        methyl_symmetry._count_fixed_hydrogen(images), [6, 0, 2, 0]
    )


@pytest.mark.parametrize("other_block", [True, False])
def test_a_methyl_group_ignores_its_own_axis_atoms(other_block):
    """Only the third carbon can obstruct a rotation in this large cell."""
    positions = np.array([[0.0, 0, 0], [-1.5, 0, 0], [-2.0, 1.4, 0]])
    groups = methyl_symmetry._Groups(
        positions[:1],
        np.array([[1.0, 0, 0]]),
        np.array([[0.0, 1, 0]]),
        np.array([0.36]),
        np.array([1.03]),
    )
    around = methyl_symmetry._find_neighbors(
        groups,
        positions,
        np.full(3, 6),
        20 * np.eye(3),
        np.arange(3),
        np.array([0]),
        np.array([1]),
        np.array([0, 0, int(other_block)]),
    )
    np.testing.assert_array_equal(around.others.groups, [0])
    np.testing.assert_allclose(around.others.positions, positions[2:])
    np.testing.assert_array_equal(around.others.away, [other_block])
