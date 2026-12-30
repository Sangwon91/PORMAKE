"""Units are compared by their bonds, and laid on top of each other."""

import itertools

import networkx as nx
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pormake.blocks.periodic_index import load_periodic_block
from pormake.decomposer.matching import Colors, Shape, isomorphism, superpose
from pormake.decomposer.recognition import (
    recognize,
    recognize_without_hydrogen,
    shape_of_block,
)
from pormake.decomposer.units import SAME_ENDS, lay_on

rng = np.random.default_rng(7)


def moved(shape, *, mirrored=False, noise=0.0):
    """Return a copy with its atoms turned, shifted and in another order."""
    matrix = Rotation.random(random_state=3).as_matrix()
    if mirrored:
        matrix = -matrix
    order = rng.permutation(len(shape.numbers))
    where = np.argsort(order)
    positions = shape.positions @ matrix + [1.0, -2.0, 0.5]
    positions += rng.normal(scale=max(noise, 1e-12), size=positions.shape)
    return Shape(
        shape.numbers[order],
        positions[order],
        [(int(where[i]), int(where[j])) for i, j in shape.bonds],
        shape.lattice @ matrix,
    )


# The clusters of UiO-66 and HKUST-1, a porphyrin, and linkers, one of them
# without any symmetry.
@pytest.mark.parametrize("name", ["N419", "N409", "N17", "E14", "E34", "E1"])
@pytest.mark.parametrize("mirrored", [False, True])
def test_copy_is_found_in_any_orientation(database, name, mirrored):
    colors = Colors()
    shape = colors.paint(shape_of_block(database.get_bb(name)))
    copy = moved(shape, mirrored=mirrored, noise=0.02)
    colors.paint(copy)

    assert copy.signature == shape.signature
    match = isomorphism(shape, copy)
    assert match is not None
    for i, near in enumerate(shape.neighbors):
        assert sorted(match[j] for j in near) == sorted(
            copy.neighbors[match[i]]
        )
    placement = superpose(shape, copy)[int(mirrored)]
    assert placement.rmsd < 0.06
    np.testing.assert_array_equal(copy.numbers[placement.order], shape.numbers)


@pytest.mark.parametrize("name", ["Zn-MOF-74", "Al-MIL-53", "Zn2-bdc2"])
def test_rods_and_sheets_are_laid_on_their_copies(name):
    colors = Colors()
    shape = colors.paint(shape_of_block(load_periodic_block(name)))
    copy = moved(shape, noise=0.02)
    # The atoms of one period may be chosen in many ways.
    steps = rng.integers(-1, 2, size=(len(copy.numbers), len(copy.lattice)))
    copy.positions += steps @ copy.lattice
    colors.paint(copy)

    assert superpose(shape, copy)[0].rmsd < 0.06


# As different as the same rod in two crystals: atoms by up to 0.5 angstrom and
# the period by two percent.
@pytest.mark.parametrize("name", ["Zn-MOF-74", "Al-MIL-53", "Zn2-bdc2"])
@pytest.mark.parametrize("mirrored", [False, True])
def test_rods_and_sheets_of_other_crystals_are_laid_on_them(name, mirrored):
    colors = Colors()
    shape = colors.paint(shape_of_block(load_periodic_block(name)))
    longer = Shape(
        shape.numbers,
        shape.positions * 1.02,
        shape.bonds,
        shape.lattice * 1.02,
    )
    copies = [
        colors.paint(moved(longer, mirrored=mirrored, noise=0.15))
        for _ in range(30)
    ]

    found = [superpose(shape, copy)[int(mirrored)] for copy in copies]

    assert None not in found


def test_a_chain_without_any_width_is_laid_on_its_copy():
    # One atom for each period, so only the lattice has a direction.
    colors = Colors()
    lattice = np.array([[0.0, 0.0, 2.5]])
    shape = Shape(np.array([29]), np.zeros((1, 3)), [], lattice)
    copy = colors.paint(moved(shape))

    assert superpose(colors.paint(shape), copy)[0].rmsd < 1e-6


def test_a_rod_is_not_laid_on_a_sheet():
    # Both have one atom for each period, and one of the periods is equal.
    colors = Colors()
    lattice = np.array([[2.5, 0.0, 0.0], [0.0, 2.5, 0.0]])
    rod, sheet = (
        colors.paint(Shape(np.array([29]), np.zeros((1, 3)), [], lattice[:k]))
        for k in (1, 2)
    )

    assert superpose(rod, sheet) == superpose(sheet, rod) == (None, None)


def test_chiral_unit_fits_its_mirror_image_only_when_mirrored():
    # A carbon atom with four different neighbors.
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    numbers = np.array([6, 1, 7, 8, 9])
    positions = np.vstack([np.zeros(3), 0.8 * corners])
    bonds = [(0, k) for k in range(1, 5)]
    colors = Colors()
    shape = colors.paint(Shape(numbers, positions, bonds, np.zeros((0, 3))))
    copy = moved(shape, mirrored=True)
    turned, mirrored = superpose(shape, colors.paint(copy))

    assert mirrored.rmsd < 1e-6
    assert mirrored.is_mirrored
    assert turned is None or turned.rmsd > 0.3


def test_catalogue_lookup_ignores_bonds_between_metal_atoms(database):
    shape = shape_of_block(database.get_bb("N409"))
    metal = np.flatnonzero(shape.numbers == 29).tolist()
    without = [b for b in shape.bonds if set(b) != set(metal)]
    other = Shape(shape.numbers, shape.positions, without, shape.lattice)
    colors = Colors()

    assert len(without) < len(shape.bonds)
    assert colors.paint(shape).signature == colors.paint(other).signature
    assert recognize(other, colors)[0].name == "N409"
    assert lay_on(shape, other) is not None
    assert lay_on(shape, other, for_rebuild=True) is None


# The cluster of UiO-66, a cage of 12 paddle wheels, a rod with zinc and gadolinium, and
# a sheet with cyanide. In all of these a wrong choice can go unnoticed for long.
@pytest.mark.parametrize("name", ["N419", "N22", "R1767", "S288"])
def test_the_order_of_the_atoms_does_not_matter(database, name):
    """Copies of UiO-66 were taken for something else in one of eight orders."""
    load = database.get_bb if name[0] == "N" else load_periodic_block
    colors = Colors()
    shape = colors.paint(shape_of_block(load(name)))
    for _ in range(20):
        copy = colors.paint(moved(shape))
        match = isomorphism(shape, copy, max_steps=40 * len(shape.numbers))
        assert match is not None
        for i, near in enumerate(shape.neighbors):
            assert sorted(match[j] for j in near) == sorted(
                copy.neighbors[match[i]]
            )


def test_graphs_that_look_alike_are_told_apart():
    """Atoms with three neighbors each all have the same color. NetworkX agrees."""
    seen = set()
    for size, seed in itertools.product((6, 8, 10), range(12)):
        graphs = [nx.random_regular_graph(3, size, seed=k) for k in (seed, 1)]
        colors = Colors()
        shapes = [
            colors.paint(
                Shape(
                    np.full(size, 6),
                    np.zeros((size, 3)),
                    list(graph.edges),
                    np.zeros((0, 3)),
                )
            )
            for graph in graphs
        ]
        assert shapes[0].signature == shapes[1].signature
        same = isomorphism(*shapes) is not None
        assert same == nx.is_isomorphic(*graphs)
        seen.add(same)
    assert seen == {True, False}


def test_same_formula_with_other_bonds_is_not_the_same():
    # Six atoms in a ring, and in two rings of three.
    ring = [(k, (k + 1) % 6) for k in range(6)]
    pair = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    colors = Colors()
    shapes = [
        colors.paint(
            Shape(np.full(6, 6), rng.random((6, 3)), bonds, np.zeros((0, 3)))
        )
        for bonds in (ring, pair)
    ]

    # The colors cannot tell them apart, the search can.
    assert shapes[0].signature == shapes[1].signature
    assert isomorphism(*shapes) is None


@pytest.mark.parametrize("name", ["N419", "N16", "E14", "E54", "Zn-MOF-74"])
def test_bundled_block_is_recognized(database, name):
    try:
        block = database.get_bb(name)
    except KeyError:
        block = load_periodic_block(name)
    colors = Colors()
    copy = moved(shape_of_block(block))

    assert recognize(colors.paint(copy), colors)[0].name == name


def test_block_without_hydrogen_is_found_as_similar(database):
    full = shape_of_block(database.get_bb("E14"))
    kept = np.flatnonzero(full.numbers != 1).tolist()
    bare = Shape(
        full.numbers[kept],
        full.positions[kept],
        [
            (kept.index(i), kept.index(j))
            for i, j in full.bonds
            if i in kept and j in kept
        ],
        full.lattice,
    )
    colors = Colors()
    colors.paint(bare)

    assert recognize(bare, colors) == []
    assert ("E14", 4) in recognize_without_hydrogen(bare, colors)


def bend_an_end(shape, by):
    """Return a moved copy with one connection point off by some angstrom."""
    bent = moved(shape)
    end = int(np.flatnonzero(bent.numbers == 0)[0])
    outwards = bent.positions[end] - bent.positions.mean(axis=0)
    aside = np.cross(outwards, [0.0, 0.0, 1.0])
    bent.positions[end] += by * aside / np.linalg.norm(aside)
    return bent


@pytest.mark.parametrize("bend, same", [(0.4, True), (0.8, False)])
def test_a_bent_neighbor_makes_no_other_unit(database, bend, same):
    colors = Colors()
    shape = colors.paint(shape_of_block(database.get_bb("N409")))

    bent = colors.paint(bend_an_end(shape, bend))

    assert (lay_on(shape, bent) is not None) == same


def test_the_ends_are_the_shape_of_a_single_atom():
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    shape = Shape(
        np.array([30, 0, 0, 0, 0]),
        np.vstack([np.zeros(3), 0.6 * corners]),
        [(0, k) for k in range(1, 5)],
        np.zeros((0, 3)),
    )
    colors = Colors()
    colors.paint(shape)

    bent = colors.paint(bend_an_end(shape, 0.8))

    assert superpose(shape, bent)[0].distances.max() < SAME_ENDS
    assert lay_on(shape, bent) is None
