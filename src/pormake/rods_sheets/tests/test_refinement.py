"""Test the least squares fit of rigid blocks and linkers."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from pormake.rods_sheets.refinement import Refinement, Rows


@pytest.mark.parametrize("n_vectors, turns", [(2, True), (1, False)])
def test_the_refinement_knows_its_derivatives(n_vectors, turns):
    rng = np.random.default_rng(0)
    n_links, n_blocks, n = 3, 2, 6

    def rows():
        """Return two pairs of vectors for every linker."""
        return Rows(
            links=np.repeat(np.arange(n_links), 2),
            nodes=rng.integers(n_blocks, size=n),
            images=rng.integers(-1, 2, size=(n, n_vectors)),
            targets=rng.normal(size=(n, 3)),
            own=rng.normal(size=(n, 3)),
        )

    refinement = Refinement(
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
