"""The table of symmetry operations, checked against spglib.

The order of the operations is protected by
``src/pormake/nets/tests/test_topology_samples.py::test_slots_of_all_bundled_nets``.
"""

import numpy as np
import pytest
import spglib

from pormake.nets.connectivity import expand
from pormake.nets.net import NetConnectivityError, NetDescription, NetNode
from pormake.nets.space_groups import (
    _table,
    space_group_settings,
    symmetry_operations,
)

# Where spglib writes a newer symbol than most sources: "e" for two glides.
OLDER_SYMBOL = {
    206: "C2eb",
    317: "Cmmb",
    318: "Abmm",
    319: "Acmm",
    320: "Bmcm",
    321: "Bmam",
    323: "Ccca:2",
    325: "Cccb:2",
    327: "Abaa:2",
    329: "Acaa:2",
    333: "Bbab:2",
}


def whole_numbers(rotations, translations):
    """Return a group as rows of integers, translations in 24ths of a cell."""
    shifts = translations * 24
    np.testing.assert_allclose(shifts, np.rint(shifts), atol=1e-6)
    shifts = np.rint(shifts).astype(int) % 24
    return np.hstack([np.rint(rotations).astype(int).reshape(-1, 9), shifts])


def as_set(rows):
    return set(map(tuple, rows.tolist()))


def test_every_setting_that_spglib_knows_is_right():
    """It has 530 of them, for all 230 groups, and shares no code with us."""
    table = _table()
    for hall_number in range(1, 531):
        kind = spglib.get_spacegroup_type(hall_number)
        # In its choice, "2cab" is the second origin with other axes, which
        # the symbol already tells.
        origin = kind.choice[:1] if kind.choice[:1] in "12HR" else ""
        full = kind.international_full.replace(" ", "").replace("_", "")
        short = kind.international_short.replace("_", "")
        candidates = [
            OLDER_SYMBOL.get(hall_number),
            *(f"{symbol}:{origin}" for symbol in (full, short) if origin),
            # Short symbols of monoclinic groups do not tell the axis.
            *([full] if not origin else []),
            *([short] if not origin and kind.number > 15 else []),
        ]
        symbol = next(name for name in candidates if name in table)
        theirs = spglib.get_symmetry_from_database(hall_number)
        assert as_set(whole_numbers(*symmetry_operations(symbol))) == as_set(
            whole_numbers(theirs["rotations"], theirs["translations"])
        ), (symbol, hall_number)


def test_every_line_of_the_table_is_a_group():
    """It has more settings than spglib, such as shifted origins."""
    weights = 24 ** np.arange(3)
    for operations in dict.fromkeys(_table().values()):
        symbol = next(k for k, v in _table().items() if v == operations)
        rows = whole_numbers(*symmetry_operations(symbol))
        assert len(as_set(rows)) == len(rows), symbol
        rotations, shifts = rows[:, :9].reshape(-1, 3, 3), rows[:, 9:]
        assert (*np.eye(3, dtype=int).ravel(), 0, 0, 0) in as_set(rows), symbol
        # A finite set is a group if it holds the product of any two members.
        products = np.einsum("aij,bjk->abik", rotations, rotations)
        moved = np.einsum("aij,bj->abi", rotations, shifts)
        moved = (moved + shifts[:, np.newaxis]) % 24
        digits = 3 ** np.arange(9)
        known = (rows[:, :9] + 1) @ digits * 24**3 + shifts @ weights
        found = (products.reshape(*products.shape[:2], 9) + 1) @ digits
        assert np.isin(found * 24**3 + moved @ weights, known).all(), symbol


def test_the_settings_of_spglib_have_the_same_hall_symbols():
    """A Hall symbol tells all operations, so equal ones prove the rows right."""
    settings = {s.hall_symbol: s for s in space_group_settings()}
    assert len(settings) == len(space_group_settings())
    found = set()
    for hall_number in range(1, 531):
        kind = spglib.get_spacegroup_type(hall_number)
        setting = settings[kind.hall_symbol]
        found.add(setting)
        assert setting.number == kind.number
        assert setting.is_usual
        theirs = spglib.get_symmetry_from_database(hall_number)
        ours = symmetry_operations(setting.symbol)
        assert as_set(whole_numbers(*ours)) == as_set(
            whole_numbers(theirs["rotations"], theirs["translations"])
        ), setting
    assert found == {s for s in space_group_settings() if s.is_usual}


def glides(setting, axis):
    """Return the moves of all planes across an axis, in halves of the cell."""
    rotations, shifts = symmetry_operations(setting.symbol)
    mirror = np.eye(3)
    mirror[axis, axis] = -1
    is_plane = (rotations == mirror).all(axis=(1, 2))
    moves = np.delete(shifts[is_plane], axis, axis=1) * 2 % 2
    return {tuple(move) for move in moves.tolist()}


def test_every_letter_of_an_orthorhombic_symbol_is_a_plane():
    """Several editions of the International Tables have different letters."""
    counted = 0
    for setting in space_group_settings():
        if not 25 <= setting.number <= 74 or not setting.is_usual:
            continue
        for name in setting.names:
            # pymatgen has C2eb for C2ce, whose other planes have a glide along b.
            if "/" in name or name == "C2eb":
                continue
            for axis, letter in enumerate(name[1:].replace("21", "2")):
                others = [k for k in range(3) if k != axis]
                along = {
                    "abc"[k]: tuple(float(k == other) for other in others)
                    for k in others
                }
                known = glides(setting, axis)
                if letter == "2":
                    assert not known, (setting, name)
                elif letter == "e":
                    assert set(along.values()) <= known, (setting, name)
                elif letter == "d":
                    assert (0.5, 0.5) in known, (setting, name)
                else:
                    wanted = {"m": (0.0, 0.0), "n": (1.0, 1.0), **along}
                    assert wanted[letter] in known, (setting, name)
                counted += 1
    assert counted > 600


@pytest.mark.parametrize(
    "spelling, symbol",
    [
        ("Fd-3m", "Fd-3m:1"),
        ("R-3m", "R-3m:H"),
        ("R-3mR", "R-3m:R"),
        ("P 1 21/c 1", "P12_1/c1"),
        ("P6_3/mmc", "P63/mmc"),
        ("F4/m-32/m", "Fm-3m"),
    ],
)
def test_a_setting_has_several_symbols(spelling, symbol):
    """Files write them in all these ways."""
    for ours, theirs in zip(
        symmetry_operations(spelling), symmetry_operations(symbol), strict=True
    ):
        np.testing.assert_array_equal(ours, theirs)


def test_the_two_origins_and_axes_differ():
    """Otherwise nets would silently get other nodes."""
    for one, other, sizes in [
        ("Fd-3m:1", "Fd-3m:2", (192, 192)),
        ("R-3m:H", "R-3m:R", (36, 12)),
    ]:
        one, other = (
            whole_numbers(*symmetry_operations(symbol))
            for symbol in (one, other)
        )
        assert (len(one), len(other)) == sizes
        assert as_set(one) != as_set(other)


@pytest.mark.parametrize("symbol", ["Pm-3x", "", "pm-3m", "Pm-3m:2", "#"])
def test_unknown_symbols_are_refused_by_name(symbol):
    """The message names the net and its source as well."""
    with pytest.raises(ValueError, match="unknown space group"):
        symmetry_operations(symbol)
    node = NetNode("V1", 6, (0.0, 0.0, 0.0))
    net = NetDescription("odd", symbol, None, (node,), (), source="my.cgd")
    with pytest.raises(NetConnectivityError) as caught:
        expand(net)
    assert str(caught.value) == (
        f"net odd (my.cgd): unknown space group {symbol!r}"
    )
