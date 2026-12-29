import numpy as np
import pytest

from pormake.assembly.joint_symmetry import Symmetry
from pormake.assembly.rigid_blocks import RigidBlocks
from pormake.assembly.strands import _meet, _strands, is_relinked

from . import settling_tools
from .settling_tools import (
    joined_blocks,
    on_all_edges,
    passages,
    two_cubic_nets,
)


@pytest.fixture(scope="module")
def cubic_nets():
    """Return two nets, one in the holes of the other, and which is which."""
    structure = joined_blocks(on_all_edges(two_cubic_nets(), "E14"))
    model = RigidBlocks(*structure)
    return structure, model, Symmetry(model).net.parts


def moved(blocks, shifts):
    copies = [block.copy() for block in blocks]
    for block, shift in zip(copies, shifts, strict=True):
        block.atoms.translate(shift)
    return copies


@pytest.mark.parametrize("x", [-1, 0, 0.5, 1, 2])
def test_only_a_crossing_inside_both_segments_counts(x):
    """Touching an end does not pass one strand through another."""
    horizontal = np.array([[0, 0, 0], [1, 0, 0]])
    vertical = np.array([[x, -1, 0], [x, 1, 0]])
    for a in (horizontal, horizontal[::-1]):
        for b in (vertical, vertical[::-1]):
            for one, other in ((a, b), (b, a)):
                assert _meet(one[None], other[None]).item() == (0 < x < 1)


def test_strands_reach_the_joint_of_the_rotated_blocks(cubic_nets):
    """Compare both images of each midpoint with the actual connection sites."""
    (blocks, joints, cell), model, _ = cubic_nets
    assert joints[:, 4:].any()
    # Turn one linker about its center, leaving the neighboring nodes fixed.
    i = np.flatnonzero(model.linkers)[0]
    rotated = [b.copy() for b in blocks]
    center = model.placed.centers[i]
    rotated[i].atoms.rotate(90, "z", center=center)
    turns = model.placed.rotations.copy()
    turns[i] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    expected = settling_tools._strands(rotated, joints, cell)
    actual = _strands(model, model.placed._replace(rotations=turns))
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_a_net_that_moves_through_another_one(cubic_nets):
    """Compare with a count that goes through all pairs of strands."""
    (blocks, joints, cell), model, parts = cubic_nets
    rng = np.random.default_rng(3)
    found = []
    for size in (0.1, 0.2, 0.4, 0.4, 0.9, 0.9):
        push = size * rng.uniform(-1, 1, size=3) @ cell
        shifts = parts[:, None] * push
        start = model.placed
        found.append(
            is_relinked(model, start._replace(centers=start.centers + shifts))
        )
        after = moved(blocks, shifts), cell
        count = passages((blocks, cell), after, joints, parts)
        assert found[-1] == bool(count)
    assert not found[0]
    assert found[-1]


def test_all_of_it_can_move(cubic_nets):
    _, model, _ = cubic_nets
    start = model.placed
    turn = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    assert not is_relinked(
        model,
        start._replace(
            centers=start.centers @ turn + [30, 20, 10],
            rotations=start.rotations @ turn,
            cell=start.cell @ turn,
        ),
    )


def test_a_linker_may_turn_about_its_ends(cubic_nets):
    """Its atoms go past the bonds at its ends."""
    _, model, _ = cubic_nets
    start = model.placed
    rotations = start.rotations.copy()
    for body in np.flatnonzero(model.linkers):
        axis = np.diff(model.points[body], axis=0)[0]
        axis /= np.linalg.norm(axis)
        rotations[body] = 2 * np.outer(axis, axis) - np.eye(3)
    assert not is_relinked(model, start._replace(rotations=rotations))


def test_strands_that_meet_just_at_their_ends(cubic_nets):
    """A linker is two strands, and two linkers meet in their middles here.

    Where they end up in one place, small errors do not tell whether they passed
    each other. By symmetry, such arrangements are not rare.
    """
    (blocks, joints, cell), model, parts = cubic_nets
    centers, rotations, _ = model.placed
    # The middles of all blocks are at the corners, edges, faces and the center.
    places = np.rint(2 * centers @ np.linalg.inv(cell)) / 2 @ cell
    middles = [
        model.atoms.vectors[model.atoms.bodies == n].mean(axis=0) @ rotation
        for n, rotation in enumerate(rotations)
    ]
    shifted = moved(blocks, places - middles - centers)
    model = RigidBlocks(shifted, joints, cell)
    start = model.placed
    rng = np.random.default_rng(4)
    for share, answers in ((0.4, {False}), (0.5, None), (0.6, {True})):
        push = parts[:, None] * ([share, 0, 0] @ cell)
        found = set()
        for size in (0, 1e-12, *[1e-5] * 8):
            error = size * rng.normal(size=push.shape)
            centers = start.centers + push + error
            found.add(is_relinked(model, start._replace(centers=centers)))
        assert len(found) == 1
        assert answers in (None, found)
