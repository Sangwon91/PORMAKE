"""What is left of displacements when linkers are turned back."""

import numpy as np
import pytest

from pormake.decomposer.movement import _without_twist

# The axis of both linkers leads from the first to the second end.
ENDS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
LINKERS = {
    "two atoms": [[0.5, 0.1, 1.4], [-0.5, -0.1, 2.6]],
    "bent": [[0.0, 0.2, 1.0], [1.2, 0.1, 2.0], [0.1, 0.0, 3.0]],
}


@pytest.mark.parametrize("name", LINKERS)
def test_a_turn_about_the_axis_is_taken_out(name):
    before = np.array(LINKERS[name])
    cos, sin = np.cos(2.0), np.sin(2.0)
    turned = before @ [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]]
    assert np.linalg.norm(turned - before, axis=1).max() > 0.8
    shift = np.array([0.02, -0.01, 0.03])
    rest = _without_twist(before, turned + shift, ENDS)
    assert np.linalg.norm(rest, axis=1).max() < 0.1
