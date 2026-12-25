"""Builds with blocks whose point groups are made exact on request."""

import numpy as np
import pytest
import spglib
from scipy.spatial import cKDTree

import pormake as pm

from .settling_tools import IRREGULAR_WHEEL, read_block


@pytest.fixture(scope="module")
def build(database):
    """Return a function that builds on tbo, the net of HKUST-1."""
    tbo = database.get_topo("tbo")

    def build(wheel, **options):
        nodes = {0: database.get_bb("N10"), 1: read_block(wheel)}
        return pm.Builder().build_by_type(tbo, nodes, **options)

    return build


def space_group(framework, tolerance=0.01):
    """Return the symbol of the space group of all atoms."""
    atoms = framework.atoms
    crystal = atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers
    return spglib.get_symmetry_dataset(crystal, tolerance).international


def test_irregular_blocks_get_the_group_of_the_crystal(build):
    """HKUST-1 is Fm-3m, but a wheel that is no square does not allow it."""
    as_given = build(IRREGULAR_WHEEL)
    assert as_given.info["symmetrized"] == {}
    assert space_group(as_given) != "Fm-3m"

    exact = build(IRREGULAR_WHEEL, symmetrize=True)
    assert space_group(exact) == "Fm-3m"
    assert set(exact.info["symmetrized"]) == {"N10", "N409"}
    symbol, shift = exact.info["symmetrized"]["N409"]
    assert symbol == "D4h"
    assert 0.05 < shift < 0.1


def test_the_limit_can_be_set(build):
    framework = build(IRREGULAR_WHEEL, symmetrize=0.01, settle=False)
    symbol, shift = framework.info["symmetrized"]["N409"]
    assert symbol == "Ci"
    assert shift < 0.01
    for limit in (-0.1, 1):
        with pytest.raises(ValueError, match=r"by 0 to 0\.5 angstrom"):
            build(IRREGULAR_WHEEL, symmetrize=limit)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_blocks_with_the_same_name_are_told_by_the_largest_shift(
    database, order
):
    wheels = read_block(IRREGULAR_WHEEL), read_block("N409")
    net = database.get_topo("nbo")
    first, second = (wheels[i] for i in order)
    assert first.name == second.name
    bbs = [None] * net.n_slots
    for n, slot in enumerate(net.node_indices):
        bbs[slot] = second if n else first
    framework = pm.Builder().build(
        net, bbs, symmetrize=np.True_, settle=False, max_enlarged_atoms=0
    )
    symbol, shift = framework.info["symmetrized"]["N409"]
    assert symbol == "D4h"
    assert shift == pytest.approx(0.098, abs=0.002)


def test_exact_blocks_change_nothing(build):
    """A square fits its slot in several ways, which only renumber its atoms."""
    one, other = (
        build("N409", symmetrize=choice, settle=False).atoms
        for choice in (False, True)
    )
    np.testing.assert_allclose(one.cell[:], other.cell[:], atol=1e-2)
    places = one.get_scaled_positions(), other.get_scaled_positions()
    nearest = cKDTree(places[0] % 1.0, boxsize=1.0).query(places[1] % 1.0)
    assert nearest[0].max() * one.cell.lengths().max() < 1e-2
    assert np.array_equal(one.numbers[nearest[1]], other.numbers)


def test_blocks_of_the_user_stay_as_they_are(database):
    wheel = read_block(IRREGULAR_WHEEL)
    before = wheel.atoms.positions.copy()
    net = database.get_topo("nbo")
    pm.Builder().build_by_type(net, {0: wheel}, settle=False, symmetrize=True)
    assert np.array_equal(wheel.atoms.positions, before)


def test_a_defect_moves_nothing_else(database):
    """The caps take their places in the framework of exact blocks."""
    net = database.get_topo("nbo")
    builder = pm.Builder()
    bbs = builder.make_bbs_by_type(
        net,
        {0: read_block(IRREGULAR_WHEEL)},
        {(0, 0): database.get_bb("E14")},
    )
    slot = int(net.edge_indices[0])
    whole = builder.build(net, bbs, symmetrize=True, wrap=False)
    capped = builder.build(
        net, pm.remove_linkers(net, bbs, [slot]), symmetrize=True, wrap=False
    )
    np.testing.assert_allclose(
        capped.atoms.cell[:], whole.atoms.cell[:], atol=1e-9
    )
    for i in map(int, net.node_indices):
        placed, expected = (
            framework.info["located_bbs"][i].atoms
            for framework in (capped, whole)
        )
        heavy = np.isin(expected.numbers, [6, 8, 29])
        np.testing.assert_allclose(
            placed.positions[: len(expected)][heavy],
            expected.positions[heavy],
            atol=1e-6,
        )
