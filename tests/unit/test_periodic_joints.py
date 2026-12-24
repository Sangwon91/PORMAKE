"""Ties between equally good fits, and the derivatives of the refinement."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from pormake.periodic_block import nearest
from pormake.periodic_builder import _Refinement, _Rows
from pormake.periodic_joints import ranked, superpose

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
