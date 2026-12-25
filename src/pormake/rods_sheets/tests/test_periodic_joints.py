"""Ties between equally good fits, places for the ends of linkers, and derivatives."""

import itertools
import time

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from pormake.blocks.periodic_block import nearest
from pormake.rods_sheets.periodic_builder import _Refinement, _Rows
from pormake.rods_sheets.periodic_joints import (
    PORT_TOLERANCE,
    Linker,
    Sites,
    _Ports,
    ranked,
    superpose,
)

ROUNDING = 1e-12


@pytest.mark.parametrize("error", [-ROUNDING, 0.0, ROUNDING])
def test_halves_are_rounded_alike_with_and_without_errors(error):
    numbers = np.array([-1.5, -0.5, 0.5, 1.5, 0.6, -0.4]) + error
    assert nearest(numbers).tolist() == [-2, -1, 0, 1, 1, 0]


@pytest.mark.parametrize("error", [-ROUNDING, 0.0, ROUNDING])
def test_equal_numbers_leave_the_choice_to_the_next_criterion(error):
    items = [(2.0, 1, "a"), (1.0 + error, 3, "b"), (1.0, 2, "c")]
    items += [(1.0, 3, "d")]
    order = ranked(
        items, (lambda item: item[0], 1e-6), (lambda item: item[1], 0)
    )
    assert "".join(name for *_, name in order) == "cbda"


def test_points_in_one_line_keep_the_turn_of_the_reference():
    points = np.array([[[0, 0, -1.0], [0, 0, 1.0]]])
    directions = points.copy()
    turned = np.array([[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1.0]])
    for seed in range(3):
        errors = np.random.default_rng(seed).normal(0, ROUNDING, (4, 1, 2, 3))
        matrix = superpose(
            points + errors[0],
            directions + errors[1],
            points + errors[2],
            -directions + errors[3],
            turned[np.newaxis],
        )[0]
        np.testing.assert_allclose(matrix, turned, atol=1e-5)


@pytest.mark.parametrize("n_vectors, turns", [(2, True), (1, False)])
def test_the_refinement_knows_its_derivatives(n_vectors, turns):
    rng = np.random.default_rng(0)
    n_links, n_blocks, n = 3, 2, 6

    def rows():
        """Return two pairs of vectors for every linker."""
        return _Rows(
            links=np.repeat(np.arange(n_links), 2),
            nodes=rng.integers(n_blocks, size=n),
            images=rng.integers(-1, 2, size=(n, n_vectors)),
            targets=rng.normal(size=(n, 3)),
            own=rng.normal(size=(n, 3)),
        )

    refinement = _Refinement(
        rows(),
        rows(),
        np.array([np.eye(3)] * n_links),
        vectors=rng.normal(size=(n_vectors, 3)),
        shifts=rng.normal(size=(n_blocks - 1, 3)),
        turns=turns,
    )
    x = refinement.initial + rng.normal(size=len(refinement.initial))
    np.testing.assert_allclose(
        refinement._jacobian(x),
        approx_fprime(x, refinement._residuals, 1e-7),
        atol=1e-5,
    )


def sites(points):
    """Return connection points at some places, directions do not matter."""
    n = len(points)
    zeros = np.zeros((n, 3))
    return Sites(points, zeros, zeros, zeros, np.ones(n))


@pytest.mark.parametrize("error", [0.0, ROUNDING])
def test_symmetric_bent_linker_can_be_turned(error):
    """The line between its ends does not say how it is turned."""
    points = np.array([[-1.0, 0.0, 0.0], [1.0, error, 0.0]])
    directions = np.array([[-0.8, 0.0, 0.6], [0.8, 0.0, 0.6]])
    planes = np.array([[0.0, 1.0, 0.0]] * 2)
    linker = Linker(Sites(points, directions, planes, np.arange(2), np.ones(2)))
    assert linker.has_offset
    blocks = Sites(points, -directions, planes, np.arange(2), np.ones(2))
    for along in np.eye(3):
        found = linker.orientations((0, 1), blocks, along)
        assert found
        for matrix in found:
            np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_every_place_for_an_end_is_found(seed):
    """Compare with a search through all combinations."""
    rng = np.random.default_rng(seed)
    lattice = np.array([[0.0, 0.0, 3.0]])
    points = rng.uniform(0, 3, size=(5, 3))
    ports = [3, 0, 4, 1]
    # One end of the linker fits to three of the ports, two in other periods.
    end = points[[4, 3, 0]] + np.array([[0], [1], [-1]]) @ lattice
    linker = Linker(sites(np.vstack([end, end + 9.0])))

    found = list(
        _Ports(sites(points), ports, lattice).placements(linker, (0, 1, 2))
    )

    def misfit(chosen, shifts):
        """Return the errors of the distances to the first, and of the last."""
        places = points[list(chosen)] + np.array(shifts) @ lattice
        return [
            abs(
                np.linalg.norm(places[a] - places[b])
                - np.linalg.norm(end[a] - end[b])
            )
            for a, b in ((0, 1), (0, 2), (1, 2))
        ]

    expected = []
    for chosen in itertools.permutations(ports, 3):
        for shifts in itertools.product(((0,), (-1,), (1,)), repeat=2):
            one, two, across = misfit(chosen, ((0,), *shifts))
            if max(one, two, across / 2) < PORT_TOLERANCE:
                expected.append((chosen, ((0,), *shifts)))
    assert found == expected
    assert ((4, 3, 0), ((0,), (1,), (-1,))) in found


def test_many_different_items_are_ranked_in_a_few_steps():
    """The time grows with the number of items, not with its square."""
    values = np.random.default_rng(0).permutation(200_000)
    start = time.perf_counter()

    order = ranked(values.tolist(), (float, 0.1))

    assert order == list(range(len(values)))
    # It takes 0.2 s, and a minute if every item goes over all others.
    assert time.perf_counter() - start < 5
