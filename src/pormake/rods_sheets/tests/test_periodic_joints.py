"""Ties between equally good fits."""

import time

import numpy as np
import pytest

from pormake.blocks.periodic_block import nearest
from pormake.rods_sheets.overlays import superpose
from pormake.rods_sheets.periodic_joints import rank, ranked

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


def test_places_are_ranked_like_items():
    values = np.random.default_rng(0).integers(5, size=40) + 0.01
    values += np.random.default_rng(1).normal(scale=ROUNDING, size=40)
    items = list(enumerate(values.tolist()))
    order = ranked(items, (lambda item: item[1], 1e-6))
    assert list(rank(values, 1e-6)) == [place for place, _ in order]
    assert list(rank(np.zeros(0), 1e-6)) == []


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


def test_many_different_items_are_ranked_in_a_few_steps():
    """The time grows with the number of items, not with its square."""
    values = np.random.default_rng(0).permutation(200_000)
    start = time.perf_counter()

    order = ranked(values.tolist(), (float, 0.1))

    assert order == list(range(len(values)))
    # It takes 0.2 s, and a minute if every item goes over all others.
    assert time.perf_counter() - start < 5
