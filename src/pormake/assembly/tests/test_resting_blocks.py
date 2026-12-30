"""Blocks that have no strain where a crystal has them."""

import numpy as np
import pytest

from pormake.assembly.resting_blocks import (
    HOLD_WEIGHT,
    RestingBlocks,
    compare_ends,
)
from pormake.assembly.rigid_blocks import RigidBlocks
from pormake.assembly.twist import connection_groups

from .settling_tools import DATA, build, joined_blocks

# Rings are best in the plane of the carboxylates on both sides, which is the same one.
UIO66 = ("fcu", "N419", "E14")
UIO67 = ("fcu", "N419", "E34")


def about(axis, angle):
    """Return the rotation by some degrees about an axis, for row vectors."""
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    angle = np.radians(angle)
    return (
        np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    )


def with_twisted_linkers(case, angle):
    """Return the blocks of a framework whose linkers are turned about themselves."""
    blocks, *others = joined_blocks(build(*case))
    twisted = []
    for block in blocks:
        points = block.connection_points
        if len(points) == 2:
            block = block.copy()
            middle = points.mean(axis=0)
            turn = about(points[1] - points[0], angle)
            block.atoms.set_positions(
                (block.atoms.positions - middle) @ turn + middle
            )
        twisted.append(block)
    return twisted, *others


def resting(blocks, others, newcomers):
    """Return the model of finite blocks with their joints and cell."""
    return RestingBlocks(blocks, *others, [()] * len(blocks), newcomers)


def turns_after_relaxing(model, start=None):
    """Return the angles (degrees) between the blocks and those that were given."""
    relaxed, _ = model.relax(start or model.placed)
    turns = relaxed.rotations @ np.swapaxes(model.placed.rotations, 1, 2)
    cosines = (np.trace(turns, axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(cosines, -1, 1)))


@pytest.mark.parametrize("case", [UIO66, UIO67])
def test_the_twists_of_a_crystal_are_no_strain(case):
    """Here the node is not quite regular, which costs some strain in any case."""
    flat = RigidBlocks(*joined_blocks(build(*case)))
    least = flat.strain(flat.placed)
    blocks, *others = with_twisted_linkers(case, 25)
    ideal = RigidBlocks(blocks, *others)
    assert ideal.strain(ideal.placed) > least + 10
    assert turns_after_relaxing(ideal).max() == pytest.approx(25, abs=0.1)

    model = resting(blocks, others, [None] * len(blocks))
    assert model.strain(model.placed) == pytest.approx(least, abs=1e-3)
    assert turns_after_relaxing(model).max() < 0.1


def test_blocks_at_rest_pull_back():
    """They are not free, but have their least strain in the crystal."""
    blocks, *others = with_twisted_linkers(UIO66, 25)
    model = resting(blocks, others, [None] * len(blocks))
    step = 0.05 * np.random.default_rng(1).normal(size=model.n_motions)
    step[-6:] /= 10
    moved = model.moved(model.placed, step)
    assert model.strain(moved) > 10 * model.strain(model.placed)
    relaxed, _ = model.relax(moved)
    np.testing.assert_allclose(
        relaxed.cell @ relaxed.cell.T,
        model.placed.cell @ model.placed.cell.T,
        rtol=2e-3,
        atol=0.1,
    )
    assert model.strain(relaxed) <= model.strain(model.placed)


def test_a_new_ring_takes_over_the_twist_of_the_old_one():
    """The packing has turned a ring, and it does so with every other one."""
    blocks, *others = with_twisted_linkers(UIO66, 25)
    still = np.eye(3)
    newcomers = [
        compare_ends(block, block, np.arange(block.n_connection_points), still)
        if block.n_connection_points == 2
        else None
        for block in blocks
    ]
    model = resting(blocks, others, newcomers)
    assert turns_after_relaxing(model).max() < 0.1


def test_a_ring_that_says_nothing_about_the_new_one_leaves_the_twist_free():
    """A ring of other elements binds in another way, so its own best twist counts."""
    blocks, *others = with_twisted_linkers(UIO66, 25)
    new = []
    newcomers = []
    for block in blocks:
        if block.n_connection_points != 2:
            new.append(block)
            newcomers.append(None)
            continue
        # Nitrogen atoms beside the carbon atoms that hold the connection points.
        other = block.copy()
        beside = other.atoms.numbers == 6
        beside[connection_groups(block).attached] = False
        other.atoms.numbers[beside] = 7
        new.append(other)
        newcomers.append(compare_ends(other, block, np.arange(2), np.eye(3)))
        assert not newcomers[-1].lays.any()
    linkers = [one is not None for one in newcomers]
    # Back into the plane of the groups on both sides.
    np.testing.assert_allclose(
        turns_after_relaxing(resting(new, others, newcomers))[linkers],
        25,
        atol=0.1,
    )


def two_nets_in_each_other():
    """Return a model of two equal nets, the numbers of their blocks, and the cell."""
    blocks, joints, cell = joined_blocks(build("pcu", "N16", "E1"))
    n = len(blocks)
    others = []
    for block in blocks:
        other = block.copy()
        other.atoms.positions += 0.4 * cell.sum(axis=0)
        others.append(other)
    further = joints.copy()
    further[:, [0, 2]] += n
    both = [*blocks, *others]
    model = resting(both, (np.vstack([joints, further]), cell), [None] * 2 * n)
    return model, [np.arange(n), np.arange(n, 2 * n)]


def middles(arrangement, pieces):
    """Return the fractional way from the first net to the second one."""
    first, second = (arrangement.centers[p].mean(axis=0) for p in pieces)
    return (second - first) @ np.linalg.inv(arrangement.cell)


def test_nets_stay_where_they_are_unless_atoms_push():
    """Nothing else ties them to each other, so any small step would stay."""
    model, pieces = two_nets_in_each_other()
    place = middles(model.placed, pieces)
    step = np.zeros(model.n_motions)
    step[3 * pieces[1][0] : 3 * pieces[1][-1] + 3] = 0.3
    aside = model.moved(model.placed, step)
    assert abs(middles(aside, pieces) - place).max() > 0.01

    free, _ = model.relax(aside)
    np.testing.assert_allclose(
        middles(free, pieces), middles(aside, pieces), atol=1e-3
    )
    model.hold(model.placed, pieces, [])
    held, _ = model.relax(aside)
    np.testing.assert_allclose(middles(held, pieces), place, atol=1e-4)
    # These threads are too weak to strain anything.
    assert model.strain(held) == pytest.approx(
        model.strain(model.placed), abs=1e-4
    )


def test_threads_let_a_layer_grow_whichever_vector_leads_to_the_next():
    """One that leans by three steps along the layer has to change with these steps."""
    blocks, joints, cell = joined_blocks(build("pcu", "N16", "E1"))
    model = resting(blocks, (joints, cell), [None] * len(blocks))
    leaning = cell.copy()
    leaning[2] += 3 * cell[0]
    given = model.placed._replace(cell=leaning)
    grown = leaning.copy()
    grown[0] *= 1.1
    grown[2] += 3 * (grown[0] - leaning[0])
    without = len(model.residuals(given)[0])
    model.hold(given, [np.arange(len(blocks))], [2])
    pull = model.residuals(given._replace(cell=grown))[0][without:]
    np.testing.assert_allclose(pull, 0, atol=1e-9)
    grown[2, 1] += 0.5
    pull = model.residuals(given._replace(cell=grown))[0][without:]
    assert pull @ pull == pytest.approx(HOLD_WEIGHT * 0.25)


@pytest.mark.parametrize("open_vectors", [[], [2], [0, 1]])
@pytest.mark.parametrize("split", [False, True])
def test_derivative_with_threads_agrees_with_finite_differences(
    open_vectors, split
):
    model, pieces = two_nets_in_each_other()
    rng = np.random.default_rng(3)
    start = model.moved(model.placed, 0.02 * rng.normal(size=model.n_motions))
    model.find_pairs(start)
    without = len(model.residuals(start)[0])
    # Each piece after the first has a restraint on its own center.
    one, other = pieces
    groups = [one, other[:1], other[1:]] if split else [one, other[:-1]]
    model.hold(model.placed, groups, open_vectors)
    residuals, jacobian = model.residuals(start)
    rows = len(residuals) - without
    assert rows == 3 * (len(groups) - 1 + len(open_vectors))
    for _ in range(3):
        step = rng.normal(size=model.n_motions)
        ahead, behind = (
            model.residuals(model.moved(start, sign * 1e-5 * step))[0][-rows:]
            for sign in (1, -1)
        )
        slope = (ahead - behind) / 2e-5
        np.testing.assert_allclose(
            (jacobian @ step)[-rows:],
            slope,
            atol=1e-6 * np.abs(slope).max(),
        )


def test_ends_are_compared_by_what_is_there(database):
    ring, longer = database.get_bb("E14"), database.get_bb("E34")
    direction = ring.connection_points[1] - ring.connection_points[0]
    twisted = ring.copy()
    twisted.atoms.set_positions(ring.atoms.positions @ about(direction, 40))
    points = np.arange(2)

    same = compare_ends(ring, twisted, points, np.eye(3))
    assert same.is_same.all()
    normal = ring.atoms.positions[:6]
    for lay in same.lays:
        # The rotation lays the ring on the other one.
        np.testing.assert_allclose(lay @ lay.T, np.eye(3), atol=1e-9)
        planes = [
            np.linalg.svd(x - x.mean(0))[2][2]
            for x in (normal @ lay, twisted.atoms.positions[:6])
        ]
        assert abs(planes[0] @ planes[1]) == pytest.approx(1, abs=1e-6)

    # The first ring of biphenyl is one as well.
    assert (
        compare_ends(longer, ring, points, np.eye(3))
        .lays.any(axis=(1, 2))
        .all()
    )

    triple = database.get_bb("E44")
    nothing = compare_ends(triple, ring, points, np.eye(3))
    assert not nothing.lays.any() and not nothing.is_same.any()


def test_planes_beside_a_bent_hinge_can_rest():
    """A planar neighbor can keep its angle to the two bonds of sulfur."""
    case = ("srs", "N10", str(DATA / "thioether.xyz"))
    blocks, *others = joined_blocks(build(*case))
    model = resting(blocks, others, [None] * len(blocks))
    assert np.isfinite(model.strain(model.placed))
