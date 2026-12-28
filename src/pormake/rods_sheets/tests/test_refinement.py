"""The least squares fit of rods, linkers and the cell."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
from net_tools import TETRAGONAL, layer_net
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from pormake.assembly.contacts import CLASH_FRACTION
from pormake.blocks.periodic_index import load_periodic_block
from pormake.rods_sheets import overlays, refinement
from pormake.rods_sheets.combining import _close, search
from pormake.rods_sheets.parallel_task import make_task
from pormake.rods_sheets.periodic_builder import PeriodicBuilder
from pormake.rods_sheets.refinement import (
    START_WEIGHT,
    Place,
    Refinement,
    Springs,
    refine,
)

N_STARTS, N_LINKS, N_BLOCKS, SIZE = 3, 5, 3, 2


def rotations(rng, *shape):
    """Return random rotations."""
    turns = Rotation.random(int(np.prod(shape)), random_state=rng)
    return turns.as_matrix().reshape(*shape, 3, 3)


def about_z(angle):
    """Return the matrix that turns row vectors about z."""
    return Rotation.from_rotvec([0, 0, angle]).as_matrix().T


class Joints:
    """Random connection points and directions of linkers and blocks.

    They are far from a fit, or, with some ``error``, near one.
    """

    def __init__(self, n_vectors, turns, *, error=None):
        rng = np.random.default_rng(10 * n_vectors + turns)
        shape = N_STARTS, N_LINKS, 2, SIZE, 3
        self.nodes = rng.integers(N_BLOCKS, size=(N_STARTS, N_LINKS, 2))
        # Every block is joined to the first one, or its place would be free.
        self.nodes[:, 1:N_BLOCKS] = [[0, k] for k in range(1, N_BLOCKS)]
        self.images = rng.integers(-1, 2, size=(N_STARTS, N_LINKS, n_vectors))
        self.points, self.own_points = rng.normal(size=(2, *shape))
        self.directions, self.own_directions = rng.normal(size=(2, *shape))
        self.turns = turns
        self.matrices = rotations(rng, N_STARTS, N_LINKS)
        self.vectors = rng.normal(size=(N_STARTS, n_vectors, 3))
        self.shifts = rng.normal(size=(N_STARTS, N_BLOCKS - 1, 3))
        if error is not None:
            self._bring_together(rng, error)
        # The last start has a linker less.
        self.sizes = np.full((N_STARTS, N_LINKS), float(SIZE))
        self.sizes[-1, -1] = 0
        for array in (self.points, self.own_points):
            array[-1, -1] = 0
        self.directions[-1, -1] = self.own_directions[-1, -1] = 0
        self.holds = np.full((N_STARTS, N_LINKS), START_WEIGHT**2)

    def _bring_together(self, rng, error):
        """Lay the blocks to the linkers but for some error."""
        for s, k, end in np.ndindex(N_STARTS, N_LINKS, 2):
            shift = self._shift(s, k, end, self.vectors[s], self.shifts[s])
            errors = rng.normal(scale=error, size=(2, SIZE, 3))
            matrix = self.matrices[s, k]
            self.points[s, k, end] = (
                self.own_points[s, k, end] @ matrix - shift + errors[0]
            )
            self.directions[s, k, end] = (
                self.own_directions[s, k, end] @ matrix + errors[1]
            )

    def _shift(self, start, link, end, vectors, shifts):
        """Return where the block at one end of a linker is."""
        node = self.nodes[start, link, end]
        shift = np.vstack([np.zeros(3), shifts])[node]
        return shift + end * self.images[start, link] @ vectors

    def refinement(self):
        """Return what is tested, which only gets sums."""
        middles = self.own_points.mean(axis=(2, 3), keepdims=True)
        own = self.own_points - middles
        own[-1, -1] = 0
        springs = Springs(
            nodes=self.nodes,
            images=self.images,
            sizes=self.sizes,
            products=own.swapaxes(3, 4) @ self.points
            + self.own_directions.swapaxes(3, 4) @ self.directions,
            arms=own[:, :, 1].sum(axis=2),
            points=self.points.sum(axis=3),
            matrices=self.matrices,
            holds=self.holds,
        )
        return Refinement(
            springs,
            vectors=self.vectors,
            shifts=self.shifts,
            turns=self.turns,
        )

    def residuals(self, start, x, matrices, *, turns=0.0):
        """Return all gaps and bends of one start, written out one by one."""
        n = self.vectors.shape[1]
        rows = x[: 3 * (n + N_BLOCKS - 1)].reshape(-1, 3)
        vectors, shifts = rows[:n], rows[n:]
        angles = np.zeros(N_BLOCKS)
        if self.turns:
            angles[1:] = x[3 * (n + N_BLOCKS - 1) :]
        found = []
        for k in range(N_LINKS):
            if not self.sizes[start, k]:
                continue
            gaps = []
            for end in range(2):
                turn = about_z(angles[self.nodes[start, k, end]])
                shift = self._shift(start, k, end, vectors, shifts)
                gaps.append(
                    self.own_points[start, k, end] @ matrices[k]
                    - self.points[start, k, end] @ turn
                    - shift
                )
                found.append(
                    self.own_directions[start, k, end] @ matrices[k]
                    - self.directions[start, k, end] @ turn
                )
            found.append(np.vstack(gaps) - np.vstack(gaps).mean(axis=0))
        return np.concatenate([np.ravel(each) for each in found])


CASES = [(2, True), (2, False), (1, False)]


@pytest.mark.parametrize(("n_vectors", "turns"), CASES)
def test_the_sums_say_the_same_as_all_connection_points(n_vectors, turns):
    """What a linker contributes follows from sums over its points."""
    joints = Joints(n_vectors, turns)
    rng = np.random.default_rng(1)
    joints.holds = rng.random((N_STARTS, N_LINKS))
    fit = joints.refinement()
    places = [
        Place(
            fit.start + rng.normal(size=fit.start.shape),
            rotations(rng, N_STARTS, N_LINKS),
        )
        for _ in range(2)
    ]
    found, expected = [], []
    for place in places:
        pull = START_WEIGHT**2 * np.sum((place.x - fit.start) ** 2, axis=1)
        turned = (place.matrices - joints.matrices) ** 2
        # For small angles, this is the square of the angle.
        pull += np.sum(joints.holds * 0.5 * turned.sum(axis=(2, 3)), axis=1)
        found.append(fit.slope(place).misfit - 0.5 * pull)
        expected.append(
            [
                0.5 * np.sum(joints.residuals(s, *each) ** 2)
                for s, each in enumerate(zip(*place, strict=True))
            ]
        )
    # The sums know everything but a constant.
    np.testing.assert_allclose(
        found[0] - found[1], np.subtract(*expected), rtol=1e-7
    )


@pytest.mark.parametrize("weight", [START_WEIGHT, 0.25])
@pytest.mark.parametrize(("n_vectors", "turns"), CASES)
def test_the_refinement_knows_its_derivatives(
    n_vectors, turns, weight, monkeypatch
):
    # A weak spring to the start can hide a wrong derivative in rounding.
    monkeypatch.setattr(refinement, "START_WEIGHT", weight)
    joints = Joints(n_vectors, turns)
    rng = np.random.default_rng(2)
    joints.holds = rng.random((N_STARTS, N_LINKS))
    fit = joints.refinement()
    place = Place(
        fit.start + rng.normal(size=fit.start.shape),
        rotations(rng, N_STARTS, N_LINKS),
    )
    slope = fit.slope(place)
    n = fit.start.shape[1]
    step = 1e-5

    def change(variable):
        """Return the differences when one variable changes in all starts."""
        steps = np.zeros((2, N_STARTS, n + 3 * N_LINKS))
        steps[:, :, variable] = [[step], [-step]]
        up, down = (
            fit.slope(
                place.after(
                    each[:, :n], each[:, n:].reshape(N_STARTS, N_LINKS, 3)
                )
            )
            for each in steps
        )
        return [(a - b) / (2 * step) for a, b in zip(up, down, strict=True)]

    for k in range(n):
        misfit, blocks, linkers, *_ = change(k)
        np.testing.assert_allclose(misfit, slope.blocks[:, k], atol=1e-6)
        np.testing.assert_allclose(blocks, slope.of_blocks[:, k], atol=1e-6)
        np.testing.assert_allclose(
            linkers, slope.between[:, :, :, k], atol=1e-6
        )
    for link, axis in itertools.product(range(N_LINKS), range(3)):
        misfit, _, linkers, *_ = change(n + 3 * link + axis)
        np.testing.assert_allclose(
            misfit, slope.linkers[:, link, axis], atol=1e-6
        )
        # Rotations do not commute, so the two sides differ by half a rotation.
        np.testing.assert_allclose(
            linkers[:, link, axis],
            slope.of_linkers[:, link, axis, axis],
            atol=1e-6,
        )
        others = [each for each in range(N_LINKS) if each != link]
        assert np.abs(linkers[:, others]).max() < 1e-6
    turned = np.random.default_rng(3).normal(size=(N_STARTS, N_LINKS, 3))
    nothing = np.zeros_like(fit.start)
    up, down = (
        fit.slope(place.after(nothing, sign * 1e-4 * turned)).misfit
        for sign in (1, -1)
    )
    curvature = (up + down - 2 * slope.misfit) / 1e-8
    np.testing.assert_allclose(
        curvature,
        np.einsum("mna,mnab,mnb->m", turned, slope.of_linkers, turned),
        rtol=1e-5,
    )


@pytest.mark.parametrize(("n_vectors", "turns"), CASES)
def test_no_other_method_finds_a_better_fit(n_vectors, turns):
    """SciPy gets all points and one rotation vector for each linker."""
    joints = Joints(n_vectors, turns, error=0.1)
    vectors, shifts, angles, matrices = joints.refinement().solve(lambda: None)
    for s in range(N_STARTS):
        x = [vectors[s].ravel(), shifts[s, 1:].ravel(), angles[s, 1:] * turns]
        x = np.concatenate(x[: 2 + turns])
        n = len(x)

        def residuals(variables, s=s, n=n):
            turned = Rotation.from_rotvec(variables[n:].reshape(-1, 3))
            return joints.residuals(
                s, variables[:n], matrices[s] @ turned.as_matrix()
            )

        here = np.append(x, np.zeros(3 * N_LINKS))
        mine = np.sum(residuals(here) ** 2)
        best = least_squares(residuals, here, xtol=1e-12, ftol=1e-12).fun
        assert mine == pytest.approx(np.sum(best**2), abs=1e-5)
        # Without any step, it is the square of the error for each of 120 numbers.
        assert mine < 0.8 * 120 * 0.1**2


def test_starts_do_not_influence_each_other():
    joints = Joints(2, True, error=0.3)
    fit = joints.refinement()
    together = fit.solve(lambda: None)
    for s in range(N_STARTS):
        alone = fit.only(np.arange(N_STARTS) == s).solve(lambda: None)
        for one, all_of_them in zip(alone, together, strict=True):
            np.testing.assert_allclose(one[0], all_of_them[s], atol=1e-8)


def test_a_refinement_ends_when_the_time_is_over():
    """Every step asks, since there may be hundreds of linkers."""
    n_steps = 0

    def check():
        nonlocal n_steps
        n_steps += 1
        if n_steps == 3:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        Joints(2, True).refinement().solve(check)
    assert n_steps == 3


@pytest.mark.parametrize("reverse", [False, True])
def test_two_alternating_layers_close_after_one_full_period(reverse):
    """Two gaps of 3 Å and opposite slips give a vertical period of 6 Å."""
    task = SimpleNamespace(
        nodes=[0, 1],
        lattice=np.array([[4, 0, 0], [0, 4, 0]]),
        net_axes=[2],
        block_axes=[0, 1],
        edges=[],
    )
    state = SimpleNamespace(poses={}, joints={}, cost=0)
    for i, sign in enumerate((1, -1)):
        nodes = (i, 1 - i)
        image = np.array([0, 0, i])
        shift = np.array([sign * 1.5, 0, 3])
        if reverse:
            nodes, image, shift = nodes[::-1], -image, -shift
        task.edges.append(SimpleNamespace(slot=i, nodes=nodes, image=image))
        state.joints[i] = SimpleNamespace(
            displacement=shift, links=[], changes=(0, 0)
        )
    result = _close(task, state)
    np.testing.assert_allclose(result.positions[1], [1.5, 0, 3], atol=1e-10)
    np.testing.assert_allclose(result.cell, np.diag([4, 4, 6]), atol=1e-10)


def test_nothing_is_refined_without_a_start():
    assert refinement.refine(None, []) == []


@pytest.fixture(scope="module")
def offset(database):
    """Return a square net with a linker whose two bonds are parallel.

    Nothing but the planes at its joints says how it turns about them, and the rod at one
    end moves around the other meanwhile.
    """
    net = layer_net("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0))
    rod, linker = load_periodic_block("R575"), database.get_bb("E189")
    return net, [
        rod if i in net.node_indices else linker for i in range(net.n_slots)
    ]


@pytest.mark.parametrize("crosswise", [False, True])
def test_a_bent_linker_stays_as_it_was_laid(offset, crosswise):
    """The planes are coplanar or at right angles, which the refinement cannot see."""
    task = make_task(*offset, None, None)
    starts = search(task, crosswise)
    turns = [
        Rotation.from_matrix(before.matrix.T @ after.matrix).magnitude()
        for start, end in zip(starts, refine(task, starts), strict=True)
        for slot, laid in start.links.items()
        for before, after in zip(laid, end.links[slot], strict=True)
    ]
    assert np.degrees(np.median(turns)) < 2


def test_there_is_room_where_a_bent_linker_was_laid(offset):
    """If it turned away, the rods would overlap, and all joints would be bent."""
    built = PeriodicBuilder().build(*offset, max_enlarged_atoms=0)
    assert built.info["min_contact"] > CLASH_FRACTION + 0.05
    assert max(joint.bend for joint in built.info["junctions"]) < 5


@pytest.mark.parametrize("phase", [0, 0.37, 5.8])
def test_a_bend_can_remove_the_second_minimum(phase):
    """The curvature of b cos(t) - cos(2t) is 4 + b at pi and 4 - b at zero."""
    axis = np.exp(1j * phase)
    angles, minima = overlays.best_angles(
        axis * np.array([3.5, 4.5]), np.full(2, axis**2)
    )
    np.testing.assert_array_equal(minima, [[True, True], [True, False]])
    np.testing.assert_allclose(
        np.exp(1j * angles[minima]), axis * np.array([-1, 1, -1]), atol=1e-8
    )


def test_only_an_unconstrained_straight_ring_can_turn_freely():
    """A bent linker or a plane on the neighbor fixes the turn."""
    links, linkers, edges = {}, {}, []
    for slot, (straight, planes) in enumerate(
        itertools.product([True, False], repeat=2)
    ):
        edges.append(SimpleNamespace(slot=slot))
        linkers[slot] = SimpleNamespace(is_straight=straight, has_planes=planes)
        links[slot] = [
            SimpleNamespace(
                targets=SimpleNamespace(normals=np.array([0, k, 0]))
            )
            for k in (0, 1)
        ]
    task = SimpleNamespace(linkers=linkers, edges=edges)
    assert refinement._free_turns(task, SimpleNamespace(links=links)) == [0]
