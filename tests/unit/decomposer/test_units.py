"""Equal fragments become one unit, whatever their order."""

import itertools

import numpy as np

from pormake.decomposer.matching import Colors, Shape
from pormake.decomposer.units import SAME_SHAPE, lay_on, sort_by_shape

# A chain of atoms of which the last one leans aside by a different amount.
CHAIN = np.array(
    [[0.0, 0, 0], [1.4, 0.3, 0], [2.8, -0.3, 0], [4.2, 0.3, 0], [5.6, 0, 0]]
)


def leaning(amount, colors):
    positions = CHAIN.copy()
    positions[-1, 2] += amount
    bonds = [(i, i + 1) for i in range(4)]
    return colors.paint(
        Shape(np.array([7, 6, 6, 6, 8]), positions, bonds, np.zeros((0, 3)))
    )


def groups(shapes, order):
    """Return which copies are together, and which one stands for them."""
    copies = [(0, k, shapes[k], tuple(range(5))) for k in order]
    return {
        (members[0].fragment, frozenset(m.fragment for m in members))
        for _, members in sort_by_shape(copies)
    }


def test_groups_do_not_depend_on_the_order():
    # Neighbors in this row can be laid on each other, the ends cannot.
    colors = Colors()
    shapes = [leaning(amount, colors) for amount in np.arange(9) * 0.4]
    rng = np.random.default_rng(0)
    results = [groups(shapes, rng.permutation(9).tolist()) for _ in range(40)]
    assert len(results[0]) > 1
    assert all(result == results[0] for result in results)


def test_one_group_is_found_if_its_middle_reaches_all():
    # From one end, the other one is too far away.
    colors = Colors()
    shapes = [leaning(amount, colors) for amount in np.arange(5) * 0.35]
    assert lay_on(shapes[0], shapes[4]) is None
    for order in itertools.permutations(range(5)):
        ((middle, members),) = groups(shapes, order)
        assert middle == 2 and len(members) == 5


def test_copies_stay_within_the_limit_of_their_representative():
    colors = Colors()
    amounts = np.random.default_rng(3).uniform(0, 1.5, 12)
    shapes = [leaning(amount, colors) for amount in amounts]
    copies = [(0, k, shape, tuple(range(5))) for k, shape in enumerate(shapes)]
    found = list(sort_by_shape(copies))
    assert sum(len(members) for _, members in found) == 12
    for _, members in found:
        assert all(m.distances.max() <= SAME_SHAPE for m in members)
