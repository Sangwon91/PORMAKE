"""The names of space groups, compared with the International Tables and spglib."""

import itertools
import sys

import numpy as np
import pytest
import spglib

from pormake.nets.group_names import (
    NotASpaceGroup,
    _crystal_classes,
    _descriptions,
    name_space_group,
)
from pormake.nets.net import with_default_setting
from pormake.nets.operations import Operations, primitive_basis
from pormake.nets.space_groups import symmetry_operations
from pormake.nets.subgroups import lower_symmetry, maximal_subgroups

SYMBOLS = [
    symbol
    for _, symbols in sorted(_crystal_classes().values())
    for symbol in symbols
]
RIGHT_HANDED = np.diag([7.0, 8.0, 9.0])
IDENTITY = np.eye(3, dtype=int)


def in_cell(symbol, vectors, origin=(0, 0, 0)):
    """Return a tabulated group modulo the lattice of a cell.

    The rows of ``vectors`` are the axes of the cell in those of the table.
    """
    rotations, shifts = symmetry_operations(with_default_setting(symbol))
    to_cell = np.linalg.inv(vectors.T)
    _, first = np.unique(rotations, axis=0, return_index=True)
    first = sorted(first, key=lambda i: (rotations[i] != IDENTITY).any())
    turned = to_cell @ rotations[first] @ vectors.T
    np.testing.assert_allclose(turned, np.rint(turned), atol=1e-9)
    offsets = shifts[first] + origin - rotations[first] @ origin
    offsets[0] = 0

    primitive = primitive_of(symbol)
    n = round(abs(np.linalg.det(vectors) / np.linalg.det(primitive)))
    steps = np.array(list(itertools.product(range(n), repeat=3)))
    points = np.rint(steps @ primitive @ to_cell.T * n) % n
    translations = np.unique(points, axis=0) / n
    assert len(translations) == n
    return Operations(
        np.rint(turned).astype(int), offsets @ to_cell.T, translations
    )


def primitive_of(symbol):
    rotations, shifts = symmetry_operations(with_default_setting(symbol))
    return primitive_basis(shifts[(rotations == IDENTITY).all(axis=(1, 2))])


def cells_of(symbol, rng, count):
    """Return random cells that all operations keep, up to four times as large."""
    rotations, _ = symmetry_operations(with_default_setting(symbol))
    larger = [
        np.array([[a, i, j], [0, b, k], [0, 0, c]])
        for a, b, c in itertools.product(range(1, 5), repeat=3)
        if a * b * c <= 4
        for i, j, k in itertools.product(range(b), range(c), range(c))
    ]
    kept = []
    for start in (IDENTITY, primitive_of(symbol)):
        for multiple in larger:
            vectors = multiple @ start
            turned = np.linalg.inv(vectors.T) @ rotations @ vectors.T
            if np.allclose(turned, np.rint(turned), atol=1e-9):
                kept.append(vectors)
    for _ in range(count):
        vectors = kept[rng.integers(len(kept))]
        for _ in range(rng.integers(2, 7)):
            i, j = rng.permutation(3)[:2]
            vectors = vectors.copy()
            vectors[i] += rng.choice([-2, -1, 1, 2]) * vectors[j]
        yield vectors if np.linalg.det(vectors) > 0 else -vectors


def named_by_spglib(cell, operations):
    """Return the name that spglib gives in a primitive cell.

    It takes every cell for a right-handed one.
    """
    basis = primitive_basis(operations.translations)
    if np.linalg.det(basis @ cell) < 0:
        basis = -basis
    to_primitive = np.linalg.inv(basis.T)
    found = spglib.get_spacegroup_type_from_symmetry(
        np.rint(to_primitive @ operations.rotations @ basis.T).astype(int),
        operations.offsets @ to_primitive.T,
        lattice=basis @ cell,
        symprec=0.02,
    )
    return found.international_short.replace("_", ""), found.number


def test_symbols_are_those_of_the_international_tables():
    first = {}
    for hall_number in range(1, 531):
        kind = spglib.get_spacegroup_type(hall_number)
        symbol = kind.international_short.replace("_", "")
        first.setdefault(kind.number, symbol)
    assert dict(enumerate(SYMBOLS, 1)) == first


def test_no_two_groups_have_the_same_description():
    """This proves that a name is right, because nothing changes a description."""
    classes = _crystal_classes()
    assert len(classes) == 32
    for _, symbols in classes.values():
        assert len(_descriptions(symbols)) == len(symbols)


@pytest.mark.parametrize("first", range(0, 230, 46))
def test_every_group_has_its_name_in_every_cell(first):
    """Also in skewed and repeated cells, and wherever the origin is."""
    rng = np.random.default_rng(first)
    for number, symbol in enumerate(SYMBOLS[first : first + 46], first + 1):
        for vectors in cells_of(symbol, rng, 4):
            origin = rng.integers(0, 60, 3) / 60 + rng.choice([0, 0.0123])
            group = in_cell(symbol, vectors, origin)
            cell = vectors.astype(float)
            assert name_space_group(cell, group) == (symbol, number)
            assert named_by_spglib(cell, group) == (symbol, number)


@pytest.mark.parametrize(
    "symbol", ["P41", "P3121", "P6522", "P43212", "P4132", "P21", "I41"]
)
def test_left_handed_axes_describe_the_same_crystal(symbol):
    """If a and b change places, a right-handed screw stays right-handed."""
    group = in_cell(symbol, IDENTITY)
    swap = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    swapped = Operations(
        swap @ group.rotations @ swap,
        group.offsets @ swap,
        group.translations @ swap,
    )
    name = symbol, SYMBOLS.index(symbol) + 1
    assert name_space_group(RIGHT_HANDED, group) == name
    assert name_space_group(swap @ RIGHT_HANDED, swapped) == name


def test_errors_of_positions_do_not_matter():
    """Offsets come from the positions of a file or of a finished structure."""
    rng = np.random.default_rng(0)
    for number, symbol in enumerate(SYMBOLS, 1):
        group = in_cell(symbol, IDENTITY, rng.random(3))
        errors = rng.uniform(-0.01, 0.01, group.offsets.shape)
        errors[0] = 0
        group = group._replace(offsets=group.offsets + errors)
        assert name_space_group(RIGHT_HANDED, group) == (symbol, number)


@pytest.mark.parametrize(
    "rotations, offsets",
    [
        pytest.param(
            [IDENTITY, np.diag([1, 1, -1])],
            [[0, 0, 0], [0.15, 0, 0]],
            id="neither a mirror nor a glide",
        ),
        pytest.param(
            [IDENTITY, np.diag([1, 1, -1]), np.diag([1, -1, 1])],
            np.zeros((3, 3)),
            id="without a product",
        ),
        pytest.param(
            [IDENTITY, [[0, -1, 0], [1, 0, 0], [0, 0, 1]]],
            np.zeros((2, 3)),
            id="without the inverse",
        ),
    ],
)
def test_what_is_no_group_gets_no_name(rotations, offsets):
    operations = Operations(
        np.array(rotations), np.array(offsets, dtype=float), np.zeros((1, 3))
    )
    with pytest.raises(NotASpaceGroup):
        name_space_group(RIGHT_HANDED, operations)


@pytest.mark.parametrize("name", ["dia", "qtz", "snb", "srs", "acs", "tbo"])
def test_subgroups_of_nets_are_named_like_spglib_does(database, name):
    """Two steps down, and of a repeated cell."""
    net = database.get_topology(name)
    nets = [net, *(lower_symmetry(net, r) for r in maximal_subgroups(net))]
    if net.n_slots < 50:
        nets.append(net * (1, 1, 2))
    for lowered in nets:
        cell = lowered.atoms.cell.array
        for r in maximal_subgroups(lowered):
            expected = named_by_spglib(cell, Operations(**r.operations))
            assert (r.space_group, r.space_group_number) == expected


def test_spglib_is_not_needed(database, monkeypatch):
    """There is none for web browsers."""
    monkeypatch.setitem(sys.modules, "spglib", None)
    group = in_cell("P63/mmc", IDENTITY)
    assert name_space_group(RIGHT_HANDED, group) == ("P63/mmc", 194)
