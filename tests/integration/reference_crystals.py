"""What the tests with crystals from the literature share.

The crystals and the answers with their sources are in ``tests/data/crystals``,
see the README there. Nothing in the answers was made to agree with PORMAKE.
"""

import functools
import json
from collections import Counter
from pathlib import Path

import pytest

import pormake as pm

FOLDER = Path(__file__).parents[1] / "data" / "crystals"
ANSWERS = json.loads((FOLDER / "answers.json").read_text())["crystals"]

# These take several seconds instead of tenths of a second.
_SLOW = {"MIL-100-Fe"}


def crystals(names=None, *, expected_failures=None):
    """Return parameters for a test, one for each name.

    Parameters
    ----------
    names : iterable of str, optional
        All crystals by default.
    expected_failures : dict, optional
        What is not solved, with the reason.
    """
    expected_failures = expected_failures or {}
    parameters = []
    for name in names or ANSWERS:
        marks = [pytest.mark.slow] if name in _SLOW else []
        if name in expected_failures:
            marks.append(
                pytest.mark.xfail(reason=expected_failures[name], strict=True)
            )
        parameters.append(pytest.param(name, marks=marks))
    return parameters


@functools.lru_cache(maxsize=8)
def taken_apart(name, convention="blocks"):
    """Return the parts of a crystal, with the best arrangement of its atoms."""
    return pm.decompose(
        FOLDER / f"{name}.cif", convention=convention, ambiguous="accept"
    )


def units_by_neighbors(parts):
    """Count the units per unit cell by the number of units around them."""
    found = Counter()
    for framework in parts.frameworks:
        network = framework.network
        neighbors = Counter(end for edge in network.edges for end in edge.ends)
        joints = {
            fragment: neighbors[k]
            for k, fragment in enumerate(network.vertices)
        }
        for fragment, (unit, _) in enumerate(framework.units):
            # Everything that is no vertex of the net joins two of them.
            found[joints.get(fragment, 2)] += unit.count / len(unit.members)
    return found
