import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse
from ase.geometry import cell_to_cellpar
from net_tools import layer_net

import pormake
from pormake.assembly import cells, leaning_linkers, settling
from pormake.assembly.block_images import Shapes
from pormake.assembly.candidates import choose_candidate
from pormake.assembly.fits import good_fits
from pormake.assembly.group_elements import is_closed
from pormake.assembly.joint_symmetry import Symmetry
from pormake.assembly.rigid_blocks import RigidBlocks
from pormake.assembly.settling import SAME_STRAIN, settle
from pormake.nets import operations

from .settling_tools import (
    IRREGULAR_WHEEL,
    bonds_and_angles,
    build,
    joined_blocks,
    on_all_edges,
    passages,
    read_block,
    two_cubic_nets,
)

# The wheel of the database is an exact square, which leaves nothing to settle.
HKUST1 = ("tbo", ("N10", IRREGULAR_WHEEL))
ZIF8 = ("sod", "N_tetrahedral_Zn", "E_2-methylimidazolate")
QUARTZ = ("qtz", "N_tetrahedral_Si", "E_oxide")
CHABAZITE = ("cha", "N_tetrahedral_Si", "E_oxide")
# Its node has no symmetry, and neither does the result.
CARBOXYLATE = ("dia", "N305", "E14")

# With the symmetry of the net its linkers are held on a ridge.
RHO = ("rho", "N_tetrahedral_Zn", "E_imidazolate")

CASES = {
    "HKUST-1": HKUST1,
    "ZIF-8": ZIF8,
    "quartz": QUARTZ,
    "chabazite": CHABAZITE,
    "carboxylate": CARBOXYLATE,
}


def cell_parameters(settled):
    return cell_to_cellpar(settled.cell)


def strain_per_joint(blocks, joints, cell):
    model = RigidBlocks(blocks, joints, cell)
    return model.strain(model.placed) / len(joints)


@pytest.fixture(scope="module", params=CASES.values(), ids=CASES)
def structure(request):
    return joined_blocks(build(*request.param))


@pytest.fixture(scope="module")
def settled(structure):
    return settle(*structure)


class TestResult:
    def test_reported_strain_is_that_of_the_blocks(self, structure, settled):
        blocks, joints, cell = structure
        assert settled.changed
        for arrangement, strain in (
            ((blocks, joints, cell), settled.strain_before),
            ((settled.blocks, joints, settled.cell), settled.strain),
        ):
            assert strain_per_joint(*arrangement) == pytest.approx(
                strain / len(joints), abs=1e-6
            )
        assert settled.strain**0.5 < (
            settled.strain_before**0.5 + (SAME_STRAIN * len(joints)) ** 0.5
        )

    def test_no_small_motion_lowers_the_strain(self, structure, settled):
        """Neither do motions that break the symmetry."""
        _, joints, _ = structure
        model = RigidBlocks(settled.blocks, joints, settled.cell)
        # The paddle wheels of HKUST-1 are not quite square and pull at the
        # cell, which stays cubic all the same.
        n_free = model.n_motions - 6 * (settled.space_group == "Fm-3m")
        motions = scipy.sparse.eye(model.n_motions, n_free, format="csr")
        for seed in range(2):
            step = np.random.default_rng(seed).normal(size=n_free)
            step[6 * model.n :] /= 10
            start = model.moved(model.placed, 0.02 * (motions @ step))
            _, strain = model.relax(start, motions)
            assert strain > settled.strain - SAME_STRAIN * len(joints)

    def test_the_input_is_not_modified(self, structure):
        blocks, joints, cell = structure
        before = [b.atoms.positions.copy() for b in blocks], cell.copy()
        settle(blocks, joints, cell)
        for block, positions in zip(blocks, before[0], strict=True):
            assert np.array_equal(block.atoms.positions, positions)
        assert np.array_equal(cell, before[1])

    def test_blocks_keep_their_hand(self, structure, settled):
        for old, new in zip(structure[0], settled.blocks, strict=True):
            before, after = old.atoms.positions, new.atoms.positions
            turn = np.linalg.lstsq(
                before - before.mean(axis=0), after - after.mean(axis=0)
            )[0]
            distances = np.linalg.norm(before - before[0], axis=1)
            np.testing.assert_allclose(
                np.linalg.norm(after - after[0], axis=1), distances, atol=1e-9
            )
            if np.linalg.matrix_rank(before - before.mean(axis=0), 1e-3) == 3:
                assert np.linalg.det(turn) == pytest.approx(1, abs=1e-6)


def renumbered(blocks, joints, cell, rng):
    """Change the order of blocks and joints and the sides of the joints."""
    order = rng.permutation(len(blocks))
    number = np.argsort(order)
    joints = joints[rng.permutation(len(joints))]
    joints[:, [0, 2]] = number[joints[:, [0, 2]]]
    swapped = rng.random(len(joints)) < 0.5
    joints[swapped] = joints[swapped][:, [2, 3, 0, 1, 4, 5, 6]]
    joints[swapped, 4:] *= -1
    return [blocks[i] for i in order], joints, cell


def turned(blocks, joints, cell, rng):
    """Turn and shift the whole structure."""
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.linalg.det(turn)
    copies = [block.copy() for block in blocks]
    for block in copies:
        block.atoms.set_positions(block.atoms.positions @ turn + [1, 2, 3])
    return copies, joints, cell @ turn


def rounded(blocks, joints, cell, rng):
    """Add errors like those of another library for linear algebra."""
    copies = [block.copy() for block in blocks]
    for block in copies:
        noise = 1e-10 * rng.normal(size=3)
        block.atoms.translate(noise)
    return copies, joints, cell + 1e-10 * rng.normal(size=(3, 3))


def relabelled(blocks, joints, cell, rng):
    """Give the lattice vectors other names, as another source of a net may."""
    while True:
        basis = rng.integers(-1, 2, size=(3, 3))
        if np.linalg.det(basis) == pytest.approx(1):
            break
    joints = joints.copy()
    joints[:, 4:] = np.rint(joints[:, 4:] @ np.linalg.inv(basis))
    return blocks, joints, basis @ cell


@pytest.mark.parametrize("change", [renumbered, turned, rounded, relabelled])
def test_result_does_not_depend_on_the_description(structure, settled, change):
    rng = np.random.default_rng(4)
    again = settle(*change(*structure, rng))
    assert again.space_group == settled.space_group
    assert again.strain == pytest.approx(settled.strain, abs=1e-4)
    if change is relabelled:
        volumes = [abs(np.linalg.det(s.cell)) for s in (again, settled)]
        assert volumes[0] == pytest.approx(volumes[1], rel=1e-6)
        return
    np.testing.assert_allclose(
        cell_parameters(again), cell_parameters(settled), atol=2e-3
    )


@pytest.mark.parametrize(
    "case",
    [
        # Oxygen bends to either side of each of four independent edges.
        ("dia", "N305", "E_oxide"),
        # Any diagonal of the cube can stay a threefold axis. Paddle wheels
        # are not quite square, so it matters a little which one does.
        ("nbo", IRREGULAR_WHEEL, "E6"),
    ],
    ids=["dia", "nbo"],
)
def test_the_cell_does_not_depend_on_names(case):
    structure = joined_blocks(build(*case))
    volumes = []
    for seed in range(3):
        change = np.random.default_rng(seed)
        settled = settle(*relabelled(*turned(*structure, change), change))
        volumes.append(abs(np.linalg.det(settled.cell)))
    assert np.ptp(volumes) < 1e-3 * max(volumes)


def test_search_does_not_repeat_its_work(monkeypatch):
    """The strain is calculated 872 times, and 1555 times if each start is
    followed to its end, even where it is worse than another one without atoms
    or where another one has led to the same place.
    """
    n_strains = 0
    rows = RigidBlocks._rows

    def counted(self, arrangement):
        nonlocal n_strains
        n_strains += 1
        return rows(self, arrangement)

    monkeypatch.setattr(RigidBlocks, "_rows", counted)
    settled = settle(*joined_blocks(build(*RHO)))
    assert settled.space_group == "I-43m"
    assert n_strains < 1000


def test_opposite_bends_survive_the_budget_for_free_blocks():
    directions = [np.array(v) for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    choices = [directions] * 3
    budget = leaning_linkers.MAX_RELAXED_BLOCKS
    all_sides = leaning_linkers._combinations(choices, 0)
    assert len(all_sides) == 4
    np.testing.assert_array_equal(
        leaning_linkers._combinations(choices, budget // 4), all_sides
    )
    opposite = leaning_linkers._combinations(choices, budget)
    assert len(opposite) == 2
    np.testing.assert_array_equal(opposite[0], -np.array(opposite[1]))


def test_a_start_that_atoms_lead_elsewhere_is_not_left_out():
    """A search that ignores atoms at first ends in an arrangement with 0.093.

    Atoms are not in the way there, but from the same start, they lead to a
    better one, with 0.071.
    """
    structure = joined_blocks(build("nbo", "N561", "E162"))
    settled = settle(*structure)
    assert settled.strain / len(structure[1]) < 0.08


def test_the_least_strain_does_not_lose_for_a_symmetry_that_it_has():
    """The search finds the best arrangement only without the screw axis.

    It has one all the same, like a worse arrangement that is found with it.
    """
    structure = joined_blocks(build("bbk", "N_tetrahedral_Zn", "E185"))
    settled = settle(*structure)
    assert settled.space_group == "P21"
    assert settled.strain / len(structure[1]) < 6.5


class TestRidge:
    def test_skip_a_large_space_before_diagonalizing(self):
        model = RigidBlocks(*joined_blocks(build(*QUARTZ)))
        symmetry = Symmetry(model)
        whole = symmetry.action(symmetry.full.members, model.placed.cell)
        identity = symmetry.action(np.array([0]), model.placed.cell)
        args = whole, identity, symmetry.layers
        motions = settling.breaking_motions(*args)
        count = motions.shape[1]
        assert count > 0
        assert (
            settling.breaking_motions(*args, max_motions=count).shape
            == motions.shape
        )
        skipped = settling.breaking_motions(*args, max_motions=count - 1)
        assert skipped.shape == (model.n_motions, 0)

    @pytest.fixture(scope="class")
    def structure(self):
        return joined_blocks(build(*RHO))

    @pytest.fixture(scope="class")
    def settled(self, structure):
        return settle(*structure)

    def test_result_is_a_minimum(self, structure, settled):
        """No small push leads down from it, whatever symmetry that breaks."""
        joints = structure[1]
        model = RigidBlocks(settled.blocks, joints, settled.cell)
        push = np.random.default_rng(1).normal(size=model.n_motions)
        push[-6:] /= 10
        _, strain = model.relax(model.moved(model.placed, 0.05 * push))
        assert strain > settled.strain - SAME_STRAIN * len(joints)

    @pytest.mark.parametrize("seed", [1, 2])
    def test_rounding_does_not_decide(self, structure, settled, seed):
        blocks, joints, cell = structure
        rng = np.random.default_rng(seed)
        blocks = [block.copy() for block in blocks]
        for block in blocks:
            block.atoms.translate(1e-9 * rng.normal(size=3))
        cell = cell + 1e-9 * rng.normal(size=(3, 3))
        again = settle(blocks, joints, cell)
        assert again.space_group == settled.space_group
        assert again.strain == pytest.approx(settled.strain, abs=1e-3)
        np.testing.assert_allclose(
            cell_parameters(again), cell_parameters(settled), atol=2e-3
        )


def test_atoms_in_the_way_do_not_hold_linkers_back():
    """The methyl groups have to pass each other to reach good places."""
    case = ("gme", "N_tetrahedral_Zn", "E_2-methylimidazolate")
    blocks, joints, cell = joined_blocks(build(*case))
    settled = settle(blocks, joints, cell)
    assert settled.strain / len(joints) < 0.1


@pytest.mark.parametrize("seed", [1, 2])
def test_order_of_the_operations_does_not_matter(monkeypatch, seed):
    """It decides which one of several equivalent subgroups is tried."""
    structure = joined_blocks(build("lon", "N_tetrahedral_Zn", "E_imidazolate"))
    settled = settle(*structure)
    find = operations.lattice_rotations

    def shuffled(cell, tolerance):
        rotations = find(cell, tolerance)
        order = np.random.default_rng(seed).permutation(len(rotations))
        return rotations[order]

    monkeypatch.setattr(operations, "lattice_rotations", shuffled)
    again = settle(*structure)
    assert again.space_group == settled.space_group
    assert again.strain == pytest.approx(settled.strain, abs=1e-3)
    # The cell may be turned by an operation of the net.
    volumes = [abs(np.linalg.det(s.cell)) for s in (again, settled)]
    assert volumes[0] == pytest.approx(volumes[1], rel=1e-4)


@pytest.mark.slow
def test_equally_good_sides_do_not_depend_on_the_numbers():
    """This net has several orbits of linkers that can bend to four sides."""
    structure = joined_blocks(build("zni", "N_tetrahedral_Zn", "E_imidazolate"))
    first, again = (
        settle(*renumbered(*structure, np.random.default_rng(seed)))
        for seed in (1, 2)
    )
    assert again.space_group == first.space_group
    np.testing.assert_allclose(
        cell_parameters(again), cell_parameters(first), atol=2e-3
    )


def test_result_is_reproducible(structure, settled):
    again = settle(*structure)
    np.testing.assert_allclose(again.cell, settled.cell, rtol=0, atol=1e-6)
    for one, other in zip(again.blocks, settled.blocks, strict=True):
        np.testing.assert_allclose(
            one.atoms.positions, other.atoms.positions, rtol=0, atol=1e-6
        )


@pytest.mark.parametrize(
    "case", [("pcu", "N16", "E14", (2, 2, 2)), ("fcu", "N419", "E14")]
)
def test_good_joints_are_left_alone(case):
    """MOF-5 and UiO-66 come out right without this step."""
    blocks, joints, cell = joined_blocks(build(*case))
    settled = settle(blocks, joints, cell)
    assert not settled.changed
    assert settled.blocks is blocks
    assert np.array_equal(settled.cell, cell)
    assert settled.strain == settled.strain_before


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_other_names_do_not_change_a_good_arrangement(seed):
    """It has one of four equivalent symmetries, whichever is found first."""
    structure = joined_blocks(build("pcu", "N16", "E_2-methylimidazolate"))
    rng = np.random.default_rng(seed)
    assert not settle(*relabelled(*structure, rng)).changed


def wheel_fits(topology, block):
    """Return the fits of the paddle wheel on each of its slots."""
    points = block.local_structure().positions
    return {
        int(i): good_fits(topology.local_structure(i).positions, points, 0.0)
        for i in topology.node_indices
        if topology.node_types[i] == 1
    }


def turned_wheels(chosen):
    """Build HKUST-1 with a given fit for every paddle wheel.

    The four connection points of the wheel are no exact square. How the
    wheels are turned therefore decides how the draft is strained.
    """
    database = pormake.Database()
    net, (linker, wheel) = HKUST1
    topology, wheel = database.get_topo(net), read_block(wheel)
    permutations = {
        slot: chosen(topology.local_structure(slot).positions, fits)
        for slot, fits in wheel_fits(topology, wheel).items()
    }
    return pormake.Builder().build_by_type(
        topology,
        {0: database.get_bb(linker), 1: wheel},
        permutations=permutations,
        settle=False,
    )


def at_random(seed):
    random = np.random.default_rng(seed)
    return lambda target, fits: random.choice(fits).permutation


def aligned(direction):
    """Lay the long diagonals of all wheels as near as possible to a line."""

    def choose(target, fits):
        def alignment(fit):
            points = np.empty((4, 3))
            points[fit.permutation] = target
            long, short = points[0] - points[1], points[2] - points[3]
            sides = np.abs([long @ direction, short @ direction])
            return round(float(sides[0] - sides[1]), 6)

        return max(fits, key=alignment).permutation

    return choose


def disturbed(size, degrees):
    """Return the draft of the builder with shifted and turned blocks."""
    blocks, joints, cell = joined_blocks(build(*HKUST1))
    model = RigidBlocks(blocks, joints, cell)
    random = np.random.default_rng(5)
    step = np.zeros(model.n_motions)
    shifts, turns = np.split(step[:-6], 2)
    shifts[:] = random.normal(scale=size, size=len(shifts))
    turns[:] = random.normal(scale=np.radians(degrees), size=len(turns))
    return model.placed_blocks(model.moved(model.placed, step)), joints, cell


def fully_relaxed():
    """Return the lopsided cell that suits the irregular wheels best."""
    blocks, joints, cell = DRAFTS["wheels in line with 123"]()
    model = RigidBlocks(blocks, joints, cell)
    relaxed, _ = model.relax(model.placed)
    return model.placed_blocks(relaxed), joints, relaxed.cell


DRAFTS = {
    "as built": lambda: joined_blocks(build(*HKUST1)),
    "first fits": lambda: joined_blocks(
        turned_wheels(lambda _, fits: fits[0].permutation)
    ),
    "wheels at random": lambda: joined_blocks(turned_wheels(at_random(1))),
    "wheels at random, too": lambda: joined_blocks(turned_wheels(at_random(2))),
    # These cells give way to the irregular wheels as much as possible.
    "wheels in line with 011": lambda: joined_blocks(
        turned_wheels(aligned([0, 1, 1]))
    ),
    "wheels in line with 123": lambda: joined_blocks(
        turned_wheels(aligned([1, 2, 3]))
    ),
    "disturbed by 0.001": lambda: disturbed(1e-3, 0.06),
    "disturbed by 5 degrees": lambda: disturbed(0.1, 5.0),
    "fully relaxed": fully_relaxed,
}


@pytest.mark.parametrize("draft", DRAFTS.values(), ids=DRAFTS)
def test_hkust1_becomes_cubic(draft):
    """The paddle wheel was cut from a crystal and is not quite square."""
    settled = settle(*draft())
    a, b, c, *angles = cell_parameters(settled)
    assert settled.space_group == "Fm-3m"
    assert (b, c) == pytest.approx((a, a), abs=1e-6)
    assert angles == pytest.approx([90.0] * 3, abs=1e-6)
    # Chui et al., Science 1999, 283, 1148.
    assert a == pytest.approx(26.343, rel=5e-3)


def test_a_symmetric_cell_costs_less_than_the_shapes_are_known():
    """The strain may rise by a gap of 0.01 A or a bend of 1.5 degrees."""
    settled = settle(*(structure := fully_relaxed()))
    before, after = (
        (strain / len(structure[1])) ** 0.5
        for strain in (settled.strain_before, settled.strain)
    )
    assert before < after < before + SAME_STRAIN**0.5


@pytest.mark.parametrize(
    "changes, strain, room, wins",
    [(1, 1, 1, True), (2, 1, 1, False), (1, 2, 1, False), (0, 1, 0.5, False)],
)
def test_fewer_changed_partners_per_cell_cannot_cost_a_clash_or_strain(
    monkeypatch, changes, strain, room, wins
):
    """Doubling the cell doubles both the joint count and the budget."""

    def structure(n, changed, average, contact):
        """One bond per primitive cell, with a known number of changed ends."""
        task = SimpleNamespace(points=True, changed=changed)
        draft = SimpleNamespace(
            outcome=SimpleNamespace(strain=n * average),
            joint_lengths=[1.5] * n,
            contact=contact,
            located_bbs=[],
            permutations=[],
        )
        return cells.Structure(task, draft, draft)

    monkeypatch.setattr(
        cells, "changed_ends", lambda task, orders: task.changed
    )
    primitive = structure(1, 1, 1, 1)
    double = structure(2, changes, strain, room)
    assert double.keeps_more_bonds(primitive, 2) == wins


@pytest.mark.parametrize("next_strain, expected", [(1, 3), (3.9, 2), (5, 2)])
def test_a_descent_can_leave_more_than_one_ridge(
    monkeypatch, next_strain, expected
):
    """A further loss of symmetry needs a gain beyond the shape uncertainty."""

    def state(order, strain):
        """An already relaxed cubic cell with a given residual strain."""
        return SimpleNamespace(
            order=order,
            strain=strain,
            turn=0,
            arrangement=SimpleNamespace(cell=np.eye(3)),
        )

    lower = {4: state(2, next_strain), 2: state(1, 0)}
    monkeypatch.setattr(
        settling, "relaxed_to_the_end", lambda given, best: best
    )
    monkeypatch.setattr(
        settling, "_pushed", lambda given, best: [lower[best.order]]
    )
    found = settling._leave_ridges(None, [state(4, 4)], 0.01)
    assert [c.order for c in found] == [4, 2, 1][:expected]


def test_very_irregular_blocks_get_the_cell_they_need():
    """A symmetric cell must not cost more than it is worth."""
    blocks, joints, cell = joined_blocks(build(*HKUST1))
    # The other drafts use the same cached framework with its original wheels.
    blocks = [block.copy() for block in blocks]
    for block in blocks:
        if block.n_connection_points == 4:
            # Lengthen one diagonal of the paddle wheel at the expense of the
            # other.
            points = block.connection_point_indices
            attached = block.attached_atoms
            for k, change in enumerate((0.15, 0.15, -0.15, -0.15)):
                arm = block.connection_points[k] - block.centroid
                shift = change * arm / np.linalg.norm(arm)
                block.atoms.positions[[points[k], attached[k]]] += shift
    settled = settle(blocks, joints, cell)
    assert settled.changed
    assert settled.space_group != "Fm-3m"
    assert settled.strain < settled.strain_before


def test_settling_twice_changes_nothing():
    structure = joined_blocks(build(*HKUST1))
    first = settle(*structure)
    again = settle(first.blocks, structure[1], first.cell)
    assert not again.changed
    assert again.blocks is first.blocks


def flipped_linkers(structure, seed):
    """Turn linkers at random by half a turn about their line."""
    random = np.random.default_rng(seed)
    blocks = [block.copy() for block in structure[0]]
    for block in blocks:
        if block.n_connection_points == 2 and random.random() < 0.5:
            first, second = block.connection_points
            axis = (second - first) / np.linalg.norm(second - first)
            arms = block.atoms.positions - first
            block.atoms.positions = (
                first + 2 * np.outer(arms @ axis, axis) - arms
            )
    return blocks, *structure[1:]


@pytest.mark.parametrize(
    "case, symbol",
    [
        # The group of COF-300, 10.1021/ja8096256.
        (("dia", "N600", "E6"), "I41/a"),
        (("pcu", "N16", "E6"), "R3m"),
        (("nbo", IRREGULAR_WHEEL, "E6"), "R-3m"),
    ],
    ids=["dia", "pcu", "nbo"],
)
def test_stepped_linkers_find_their_order(case, symbol):
    """Half a turn about the line suits such a linker equally well.

    The builder therefore leaves its turns to chance. A crystal has an order.
    """
    structure = joined_blocks(build(*case))
    results = [
        settle(*start)
        for start in (
            structure,
            flipped_linkers(structure, 1),
            flipped_linkers(structure, 2),
        )
    ]
    assert {settled.space_group for settled in results} == {symbol}
    for settled in results:
        assert settled.strain < 0.5 * settled.strain_before
        assert cell_parameters(settled) == pytest.approx(
            cell_parameters(results[0]), rel=1e-4
        )


class TestOverlap:
    @pytest.mark.parametrize(
        "case",
        [
            ("sod", "N_tetrahedral_Zn", "E_imidazolate"),
            ("stu", ("N610", "N409")),
            ("fni", "N383", "E1"),
        ],
        ids=lambda case: case[0],
    )
    def test_atoms_end_clear_of_each_other(self, case):
        """The balance of forces alone would leave them a little too close."""
        blocks, joints, cell = joined_blocks(build(*case))
        settled = settle(blocks, joints, cell)
        assert settled.changed
        model = RigidBlocks(settled.blocks, joints, settled.cell)
        assert model.closest(model.placed) >= 1.0

    def test_clearing_costs_no_noticeable_strain(self, monkeypatch):
        case = ("gme", "N_tetrahedral_Zn", "E_2-methylimidazolate")
        structure = joined_blocks(build(*case))
        cleared = settle(*structure)
        monkeypatch.setattr(settling, "CLEARANCES", ())
        monkeypatch.setattr(settling, "_is_worse", lambda *_: False)
        touching = settle(*structure)
        same = SAME_STRAIN * len(structure[1])
        assert touching.strain < cleared.strain < touching.strain + same

    def test_new_overlap_is_refused(self, monkeypatch):
        """Without a way to clear it, the blocks stay where they are."""
        structure = joined_blocks(build("cds", "N_square_Cu", "E14"))
        monkeypatch.setattr(settling, "CLEARANCES", ())
        assert not settle(*structure).changed


class TestSymmetry:
    @pytest.mark.parametrize(
        ("case", "symbol"),
        [
            (ZIF8, "Im-3m"),
            (HKUST1, "Fm-3m"),
            (QUARTZ, "P6222"),
            (CHABAZITE, "R-3m"),
            (CARBOXYLATE, "Fd-3m"),
            (("mfi", "N_tetrahedral_Si", "E_oxide"), "Pnma"),
            (("pcu", "N16", None, (3, 3, 3)), "Pm-3m"),
        ],
    )
    def test_of_the_joints_is_that_of_the_net(self, case, symbol):
        """The groups are those of the nets in RCSR, and of the zeolite MFI."""
        model = RigidBlocks(*joined_blocks(build(*case)))
        symmetry = Symmetry(model)
        assert symmetry.symbol(symmetry.full.members) == symbol

    def test_names_do_not_need_spglib(self, monkeypatch):
        """There is no spglib for web browsers."""
        monkeypatch.setitem(sys.modules, "spglib", None)
        symmetry = Symmetry(RigidBlocks(*joined_blocks(build(*QUARTZ))))
        assert symmetry.symbol(symmetry.full.members[:1]) == "P1"
        assert symmetry.symbol(symmetry.full.members) == "P6222"

    def test_different_blocks_are_not_equivalent(self):
        blocks, joints, cell = joined_blocks(build(*QUARTZ))
        germanium = pormake.Database().get_bb("N_tetrahedral_Ge")
        first = next(i for i, b in enumerate(blocks) if b.name != "E_oxide")
        germanium.atoms.translate(blocks[first].centroid)
        blocks = [*blocks[:first], germanium, *blocks[first + 1 :]]
        symmetry = Symmetry(RigidBlocks(blocks, joints, cell))
        assert len(symmetry.full.members) == 4

    def test_a_cube_has_four_threefold_axes(self):
        """A group that keeps one of them has three images."""
        symmetry = Symmetry(RigidBlocks(*joined_blocks(build(*ZIF8))))
        full = symmetry.full.members
        n_translations = symmetry.full.group.n_t
        rotations = symmetry.full.group.operations.rotations
        diagonals = rotations @ np.ones(3, dtype=int)
        kept = np.abs(diagonals.sum(axis=1)) == 3
        members = full[np.repeat(kept, n_translations)]
        assert symmetry.symbol(members) == "R-3m"
        images = [group for _, group in symmetry.images(members)]
        assert len({g.tobytes() for g in [members, *images]}) == 4
        assert {symmetry.symbol(g) for g in images} == {"R-3m"}
        assert len([*symmetry.closed_groups(images)]) == len(images)

    @pytest.mark.parametrize(
        "case", [("sod", "N_tetrahedral_Zn", "E_imidazolate"), QUARTZ]
    )
    def test_images_of_a_structure_are_the_same_structure(self, case):
        """Its blocks are symmetric, so only the names of the axes change."""
        model = RigidBlocks(*joined_blocks(build(*case)))
        symmetry, shapes = Symmetry(model), Shapes(model)
        push = np.random.default_rng(3).normal(size=model.n_motions)
        given = model.moved(model.placed, 0.02 * push)
        for element in symmetry.full.members[1::7]:
            image = symmetry.image(shapes, element, given)
            assert model.strain(image) == pytest.approx(
                model.strain(given), rel=1e-4
            )

    @pytest.fixture(scope="class")
    def compared(self):
        """A larger cell, whose translations map it onto itself."""
        model = RigidBlocks(
            *joined_blocks(build("pcu", "N16", "E14", (2,) * 3))
        )
        symmetry, shapes = Symmetry(model), Shapes(model)
        action = symmetry.action(symmetry.full.members, model.placed.cell)
        return model, shapes, action

    def test_operations_that_a_structure_has_are_used(self, compared):
        """What they do is known, so few of the others are compared."""
        model, shapes, action = compared
        comparison = shapes.compare(action, model.placed)
        assert len(action.members) == 384
        assert len(comparison.corrections) <= 48
        for g in range(0, 384, 17):
            alone = replace(action.subset([g]), group=None)
            one = shapes.compare(alone, model.placed)
            assert comparison.turns[g] == pytest.approx(one.turns[0], abs=1e-2)
            np.testing.assert_allclose(
                comparison.corrections[comparison.rows[g]],
                one.corrections[0],
                atol=1e-4,
            )

    def test_mean_over_a_group_is_that_over_all_operations(self, compared):
        model, _, action = compared
        values = np.random.default_rng(0).normal(size=(model.n, 3))
        total = np.zeros_like(values)
        for bodies, turn in zip(action.bodies, action.turns, strict=True):
            total[bodies] += values @ turn
        np.testing.assert_allclose(
            action.mean(values, action.bodies, action.turns),
            total / len(action.bodies),
            atol=1e-12,
        )

    def test_a_group_with_an_element_missing_is_none(self, compared):
        model, *_ = compared
        symmetry = Symmetry(model)
        for group in symmetry.subgroups(symmetry.full, set()):
            assert is_closed(symmetry.full.group, group.members)
            assert not is_closed(symmetry.full.group, group.members[1:])
            assert not is_closed(symmetry.full.group, group.members[:-1])

    def test_layers_are_equivalent(self):
        """Operations that exchange them come on top of those of one layer."""
        square = layer_net("sql", (90.0, "P4/mmm"), 1.0, 4, (0.0, 0.0, 0.0))
        orders, cells, strains = [], [], []
        for n_layers in (1, 2):
            net = square * (1, 1, n_layers)
            structure = joined_blocks(on_all_edges(net, "E_imidazolate"))
            symmetry = Symmetry(RigidBlocks(*structure))
            orders.append(len(symmetry.full.members))
            settled = settle(*structure)
            strains.append(settled.strain / len(structure[1]))
            cells.append(cell_parameters(settled) / [1, 1, n_layers, 1, 1, 1])
        assert orders == [16, 32]
        assert strains[0] == pytest.approx(strains[1], abs=1e-4)
        np.testing.assert_allclose(*cells, atol=2e-3)

    def test_nets_that_interpenetrate_are_equivalent(self):
        """The net pcu-c of RCSR has the symmetry of a centered cube."""
        structure = joined_blocks(on_all_edges(two_cubic_nets(), "E14"))
        symmetry = Symmetry(RigidBlocks(*structure))
        assert symmetry.symbol(symmetry.full.members) == "Im-3m"


class TestVolume:
    def test_the_most_open_form_is_the_regular_net(self):
        """Without a bend nothing can be larger than primitive cubic MOF-5."""
        model = RigidBlocks(*joined_blocks(build("pcu", "N16", "E14")))
        cell = model.placed.cell
        assert Symmetry(model).min_volume(cell) == pytest.approx(
            0.5 * abs(np.linalg.det(cell)), rel=1e-3
        )

    def test_a_folded_cell_must_not_lose_more(self):
        model = RigidBlocks(*joined_blocks(build("pcu", "N16", "E14")))
        flat = model.placed.cell @ np.diag([1, 1, 0.3])
        assert Symmetry(model).min_volume(flat) == pytest.approx(
            abs(np.linalg.det(flat))
        )

    def test_nets_that_fold_up_stay_open(self):
        """Chains of bent joints would flatten this net without strain."""
        blocks, joints, cell = joined_blocks(build("srs-a", "N411", "E1"))
        settled = settle(blocks, joints, cell)
        minimum = Symmetry(RigidBlocks(blocks, joints, cell)).min_volume(cell)
        assert settled.folded
        assert abs(np.linalg.det(settled.cell)) > 0.97 * minimum

    def test_crystals_are_not_held(self, settled):
        assert not settled.folded


class TestUnusualNets:
    def test_layers_keep_their_distance(self, layers):
        blocks, joints, cell = joined_blocks(
            build.__wrapped__("sql", "N_tetrahedral_Zn", "E_imidazolate")
        )
        settled = settle(blocks, joints, cell)
        assert settled.changed
        height, before = (
            abs(np.linalg.det(c)) / np.linalg.norm(np.cross(c[0], c[1]))
            for c in (settled.cell, cell)
        )
        assert height == pytest.approx(before, rel=1e-6)

    @pytest.mark.parametrize("linker", ["E6", "E_benzimidazolate"])
    def test_nets_do_not_pass_through_each_other(self, linker):
        """Atoms do so for some steps, but the nets stay where they are."""
        structure = joined_blocks(on_all_edges(two_cubic_nets(), linker))
        blocks, joints, cell = structure
        model = RigidBlocks(*structure)
        parts = Symmetry(model).net.parts
        settled = settle(*structure)
        assert settled.changed
        assert settled.strain < settled.strain_before
        before, after = (blocks, cell), (settled.blocks, settled.cell)
        # With 40 steps, strands that glide past each other are mistaken for
        # strands that cross. From 160 steps on, none are.
        assert not passages(before, after, joints, parts, n_steps=320)

    def test_other_links_are_refused(self, monkeypatch):
        structure = joined_blocks(on_all_edges(two_cubic_nets(), "E6"))
        monkeypatch.setattr(settling, "is_relinked", lambda *_: True)
        assert not settle(*structure).changed
        monkeypatch.setattr(settling, "MIN_BLOCKS_FOR_EARLY_CHECK", 0)
        assert not settle(*structure).changed

    @pytest.mark.parametrize("linker", ["E14", "E_2-methylimidazolate"])
    def test_double_layer(self, linker):
        """The mean of the neighbors is the same for both of its nodes."""
        database = pormake.Database()
        framework = pormake.Builder().build_by_type(
            layer_net("bilayer", (90.0, "P4/mmm"), 1.0, 5, (0.0, 0.0, 0.05)),
            {0: database.get_bb("N482")},
            {(0, 0): database.get_bb(linker)},
            settle=False,
        )
        blocks, joints, cell = joined_blocks(framework)
        symmetry = Symmetry(RigidBlocks(blocks, joints, cell))
        (points,) = symmetry.action(symmetry.full.members, cell).points
        np.testing.assert_array_equal(points, np.arange(len(points)))
        settled = settle(blocks, joints, cell)
        assert settled.changed
        assert settled.strain < 0.9 * settled.strain_before

    @pytest.mark.parametrize("case", [ZIF8, HKUST1])
    def test_a_cell_without_room(self, case):
        """All atoms on top of each other count as infinite strain."""
        blocks, joints, cell = joined_blocks(build(*case))
        settled = settle(blocks, joints, 0.3 * cell)
        assert settled.strain_before == np.inf
        assert settled.changed == np.isfinite(settled.strain)

    def test_nothing_is_joined(self):
        blocks, _, cell = joined_blocks(build(*QUARTZ))
        settled = settle(blocks[:1], [], cell)
        assert not settled.changed


def test_zif8():
    blocks, joints, cell = joined_blocks(build(*ZIF8))
    settled = settle(blocks, joints, cell)
    lengths, angles = bonds_and_angles(
        settled.blocks, joints, settled.cell, "Zn"
    )
    assert settled.space_group == "I-43m"
    np.testing.assert_allclose(lengths, 1.99, atol=2e-3)
    np.testing.assert_allclose(angles, 109.47, atol=0.2)


def test_a_small_turn_is_preferred_when_strain_and_symmetry_tie():
    """A turn of ten degrees preserves the orientation within its tolerance."""
    cell = SimpleNamespace(cell=np.eye(3))
    first, second = [
        SimpleNamespace(order=2, strain=1.0, arrangement=cell, turn=angle)
        for angle in (25, 10)
    ]
    assert choose_candidate([first, second], 0.0) is second
