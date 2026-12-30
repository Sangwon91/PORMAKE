from types import SimpleNamespace

import numpy as np
import pytest

from pormake.assembly import contacts, strands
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


@pytest.mark.parametrize("x", [-1, 0, 1e-12, 0.5, 1 - 1e-12, 1, 1 + 1e-12, 2])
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


def _relinked(monkeypatch, start, stop, cell):
    """Give the crossing check exact endpoints, with no symmetry offsets."""
    n = len(start)
    ends = np.column_stack([np.arange(n), np.zeros(n, int)])
    model = SimpleNamespace(
        placed=SimpleNamespace(cell=cell),
        n=n,
        first=ends[: n // 2],
        second=ends[n // 2 :],
        images=np.zeros((n // 2, 3), int),
    )
    paths = iter((start @ np.linalg.inv(cell), stop @ np.linalg.inv(cell)))
    monkeypatch.setattr(strands, "_strands", lambda *_: next(paths))
    monkeypatch.setattr(strands, "_offsets", lambda _: 0)
    return is_relinked(model, model.placed)


def _paths(t):
    # Where the second strand meets y = 0 its height above the first
    # is (t - 1/4)(t - 3/4) / (2 + t).
    return np.array(
        [
            [[-1, 0, 0], [1, 0, 0]],
            [[0, -1, t - 1], [0, 1 + t, 1.1875 - t]],
            [[3, 5, 4], [4, 5, 4]],
            [[3, 7, 6], [4, 7, 6]],
        ],
        float,
    )


def _bound_search(monkeypatch, images, pairs):
    class Tree(contacts.cKDTree):
        def sparse_distance_matrix(self, other, *args, **kwargs):
            assert self.n <= images
            assert other.n <= images
            assert self.n * other.n <= pairs
            return super().sparse_distance_matrix(other, *args, **kwargs)

    monkeypatch.setattr(contacts, "cKDTree", Tree)
    monkeypatch.setattr(strands, "MAX_IMAGES", images)
    monkeypatch.setattr(strands, "MAX_PAIRS", pairs)


@pytest.mark.parametrize(
    ("t", "crossed"), [(0, False), (0.5, True), (1, False)]
)
def test_two_passages_of_the_same_image_cancel(monkeypatch, t, crossed):
    # The same cubic lattice, but over 100,000 copies in the fractional box.
    cell = 20 * np.eye(3)
    cell[2, :2] = 520 * 20
    start, stop = _paths(0), _paths(t)
    for ends in (start, stop):
        ends[1] += cell[1]
    _bound_search(monkeypatch, 512, 2048)
    assert _relinked(monkeypatch, start, stop, cell) is crossed


def test_dense_search_bounds_matches_and_passage_history(monkeypatch):
    # Every sphere touches every other. The strands stay parallel.
    ends = np.tile([[3.0, 4, 4], [5, 4, 4]], (24, 1, 1))
    _bound_search(monkeypatch, 32, 64)
    monkeypatch.setattr(strands, "MAX_PASSAGES", 5)
    heights = strands._heights
    sizes = []

    def count(one, other):
        sizes.append(len(one))
        assert len(one) <= 5
        return heights(one, other)

    monkeypatch.setattr(strands, "_heights", count)
    assert not _relinked(monkeypatch, ends, ends, 8 * np.eye(3))
    # Exclude the 12 pairs of strands joined to each other.
    assert sum(sizes) == 33 * (24 * 23 // 2 - 12)


def test_direction_and_image_of_each_strand_pair(monkeypatch):
    # Radius 2.5 in a cell of length 4. Each strand meets the next copy
    # of itself. The other strand is offset by two whole cells and one unit.
    cell = np.diag([4.0, 16, 16])
    way = np.array([[0, -2.5, 0], [0, 2.5, 0]] * 2)
    ways = np.array([way, way + np.array([9, 0, 0])])
    _bound_search(monkeypatch, 1, 1)
    found = sorted(
        (i, j, tuple(image))
        for first, second, images in strands._near_pairs(ways, cell)
        for i, j, image in zip(first, second, images, strict=True)
    )
    assert found == [
        (0, 0, (1, 0, 0)),
        (0, 1, (-3, 0, 0)),
        (0, 1, (-2, 0, 0)),
        (1, 1, (1, 0, 0)),
    ]


def test_a_joint_excludes_only_the_image_it_joins(monkeypatch):
    cell = 20 * np.eye(3)
    start, stop = _paths(0)[:2], _paths(0.5)[:2]
    _bound_search(monkeypatch, 1, 1)
    assert not _relinked(monkeypatch, start, stop, cell)
    start[1] += cell[0]
    stop[1] += cell[0]
    assert _relinked(monkeypatch, start, stop, cell)
