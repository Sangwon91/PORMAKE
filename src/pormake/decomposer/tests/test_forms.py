"""Isomers have the same bonds and another form."""

import numpy as np
import pytest
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols

import pormake as pm
from pormake.decomposer import decompose
from pormake.decomposer.forms import _Stiff, compare_forms
from pormake.decomposer.matching import Colors, Shape, isomorphism, superpose
from pormake.decomposer.recognition import recognize, shape_of_block


def painted(*shapes):
    """Give shapes the colors of the same instance."""
    colors = Colors()
    return [colors.paint(shape) for shape in shapes]


def bundled(name):
    """Return the shape of a bundled block."""
    return shape_of_block(pm.Database(download=False).get_bb(name))


def molecule(text, positions, bonds):
    """Return a shape from its elements, places and pairs of atoms."""
    numbers = [atomic_numbers.get(s, 0) for s in text.split()]
    return Shape(
        np.array(numbers), np.array(positions, float), bonds, np.zeros((0, 3))
    )


def test_a_bond_with_no_direction_cannot_decide_an_angle():
    """A site coinciding with its neighbor carries no angular information."""
    bonds = [(0, 1), (0, 2)]
    one = molecule("Zn N O", [[0, 0, 0], [2, 0, 0], [0, 2, 0]], bonds)
    other = molecule("Zn N O", [[0, 0, 0], [2, 0, 0], [0, 0, 0]], bonds)
    a, b = painted(one, other)
    assert compare_forms(a, b) == compare_forms(b, a) == "same"


def turned(shape, atoms, axis, angle):
    """Turn some atoms of a shape about the bond between two of them."""
    a, b = shape.positions[list(axis)]
    u = (b - a) / np.linalg.norm(b - a)
    v = shape.positions[atoms] - a
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    v = v * c + np.cross(u, v) * s + np.outer(v @ u, u) * (1 - c)
    positions = shape.positions.copy()
    positions[atoms] = v + a
    return Shape(shape.numbers, positions, shape.bonds, shape.lattice)


def exchanged(shape, center, first, second):
    """Exchange the places of two neighbors of an atom, with their own lengths."""
    arms = shape.positions[[first, second]] - shape.positions[center]
    lengths = np.linalg.norm(arms, axis=1, keepdims=True)
    positions = shape.positions.copy()
    positions[[second, first]] = (
        shape.positions[center] + arms / lengths * lengths[::-1]
    )
    return Shape(shape.numbers, positions, shape.bonds, shape.lattice)


@pytest.fixture
def isomer():
    """Camphorate with its connection points on opposite sides of the ring."""
    return exchanged(bundled("E79"), 2, 8, 23)


def alkene(is_trans, length=1.34):
    """Return two carbon atoms with a connection point and hydrogen each."""
    side = -1 if is_trans else 1
    x = length / 2
    return molecule(
        "C C X H X H",
        [
            (-x, 0, 0),
            (x, 0, 0),
            (-x - 0.4, 0.65, 0),
            (-x - 0.55, -0.94, 0),
            (x + 0.4, side * 0.65, 0),
            (x + 0.55, -side * 0.94, 0),
        ],
        [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)],
    )


def complex_of_four(directions):
    """Return a metal atom with four nitrogen atoms at its corners."""
    corners = np.array(directions, float)
    corners *= 2.0 / np.linalg.norm(corners, axis=1, keepdims=True)
    return molecule(
        "Zn N N N N", [(0, 0, 0), *corners], [(0, k) for k in range(1, 5)]
    )


TETRAHEDRON = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
SQUARE = [(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)]


@pytest.mark.parametrize("name", ["N10", "N16", "E1", "E79", "N600"])
def test_unit_has_its_own_form(name):
    a, b = painted(bundled(name), bundled(name))
    order = np.random.default_rng(0).permutation(len(b.numbers))
    place = np.argsort(order)
    b = Shape(
        b.numbers[order],
        b.positions[order] + 3.0,
        [(int(place[i]), int(place[j])) for i, j in b.bonds],
        b.lattice,
    )
    a, b = painted(a, b)

    assert compare_forms(a, b) == "same"


def test_substituents_on_the_other_side_of_a_ring_are_another_form(isomer):
    a, b = painted(bundled("E79"), isomer)

    assert isomorphism(a, b) is not None
    assert compare_forms(a, b) is None


def test_methyl_groups_may_turn():
    # The two files hold the same camphorate with other places of the hydrogen atoms.
    a, b = painted(bundled("E79"), bundled("E115"))

    assert compare_forms(a, b) == "same"
    placement = superpose(a, b, tolerance=2.0)[0]
    assert placement.distances[a.numbers != 1].max() < 0.5


def test_mirror_image_of_a_chiral_unit():
    a = bundled("E79")
    b = Shape(a.numbers, a.positions * (1, 1, -1), a.bonds, a.lattice)

    assert compare_forms(*painted(a, b)) == "mirrored"


def test_cis_and_trans():
    cis, trans, other = painted(alkene(False), alkene(True), alkene(True))

    assert compare_forms(cis, trans) is None
    assert compare_forms(trans, other) == "same"


@pytest.mark.parametrize("saturated", [0, 1])
def test_a_short_bond_to_a_four_coordinate_carbon_is_single(saturated):
    """Neither end of a C=C bond can have four neighbors."""
    pair = alkene(False)
    assert (0, 1) in _Stiff(pair).doubles
    extra = pair.positions[saturated] + [0, 0, 1.1]
    added = Shape(
        np.append(pair.numbers, 1),
        np.vstack([pair.positions, extra]),
        [*pair.bonds, (saturated, 6)],
        pair.lattice,
    )
    assert not {(0, 1), (1, 0)} & _Stiff(added).doubles


def test_parts_may_turn_about_single_bonds():
    cis, trans = painted(alkene(False, 1.52), alkene(True, 1.52))
    assert compare_forms(cis, trans) == "same"

    rings = bundled("E34")
    first = rings.positions[:, 0].argsort()[: len(rings.numbers) // 2]
    side = set(first.tolist())
    (axis,) = [
        (i, j) if j in side else (j, i)
        for i, j in rings.bonds
        if (i in side) != (j in side)
    ]
    twisted = turned(rings, first, axis, 70.0)
    assert compare_forms(*painted(rings, twisted)) == "same"


def test_square_is_no_tetrahedron():
    flat, high = painted(complex_of_four(SQUARE), complex_of_four(TETRAHEDRON))
    bent = [(1, 1, 0.7), (1, -1, -0.8), (-1, 1, -0.9), (-1, -1, 1.2)]
    other = painted(complex_of_four(TETRAHEDRON), complex_of_four(bent))

    assert compare_forms(flat, high) is None
    assert compare_forms(*other) == "same"


def framework_with(*shapes):
    """Join zinc oxide clusters by linkers of the given shapes in turn."""
    database = pm.Database(download=False)
    linkers = [
        pm.BuildingBlock.from_atoms(
            Atoms([chemical_symbols[n] for n in s.numbers], s.positions),
            f"linker{k}",
            s.bonds,
        )
        for k, s in enumerate(shapes)
    ]
    net = database.get_topo("pcu")
    blocks = [None] * net.n_slots
    blocks[net.node_indices[0]] = database.get_bb("N16")
    for k, edge in enumerate(net.edge_indices):
        blocks[edge] = linkers[k % len(linkers)]
    return pm.Builder().build(net, blocks, settle=False)


def test_only_the_same_form_gets_the_name(isomer):
    (same,) = decompose(framework_with(bundled("E79")).atoms).linkers
    (other,) = decompose(framework_with(isomer).atoms).linkers

    assert same.known_as in ("E79", "E115")
    assert other.known_as is None
    assert other.remark in (
        "same bonds as E79 in another form",
        "same bonds as E115 in another form",
    )


def test_other_conformation_keeps_the_name_with_a_remark():
    rings = bundled("E34")
    first = rings.positions[:, 0].argsort()[: len(rings.numbers) // 2]
    side = set(first.tolist())
    (axis,) = [
        (i, j) if j in side else (j, i)
        for i, j in rings.bonds
        if (i in side) != (j in side)
    ]
    colors = Colors()
    twisted = colors.paint(turned(rings, first, axis, 80.0))
    match = recognize(twisted, colors)[0]

    assert match.name == "E34"
    assert match.form == "same"
    assert match.is_turned


def test_mirror_image_is_named_only_beside_the_block():
    block = bundled("E79")
    mirror = Shape(
        block.numbers, block.positions * (1, 1, -1), block.bonds, block.lattice
    )
    alone = decompose(framework_with(mirror).atoms)
    (linker,) = alone.linkers
    assert linker.known_as is None
    assert linker.remark in ("mirror image of E79", "mirror image of E115")

    (linker,) = decompose(framework_with(block, mirror).atoms).linkers
    assert linker.count == 3
    assert linker.known_as in ("E79", "E115")
