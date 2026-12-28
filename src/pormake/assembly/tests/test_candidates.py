"""How long the arrangement that is chosen in the end is relaxed."""

import pytest
import scipy.sparse

from pormake.assembly.candidates import LAST_STEPS, last_steps
from pormake.assembly.relaxation import MAX_STEPS


@pytest.mark.parametrize(
    ("n_motions", "steps"),
    [
        (0, LAST_STEPS),
        (6_000, LAST_STEPS),
        (30_000, 100),
        (10_000_000, MAX_STEPS),
    ],
)
def test_only_cells_with_thousands_of_motions_get_fewer_steps(n_motions, steps):
    """There, 500 steps would take minutes and change next to nothing."""
    motions = scipy.sparse.csr_matrix((n_motions + 6, n_motions))
    assert last_steps(motions) == steps
