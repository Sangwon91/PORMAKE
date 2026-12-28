"""Building with blocks whose place and hand are known."""

from dataclasses import replace
from types import SimpleNamespace

import ase
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pormake as pm
from pormake.assembly.fits import good_fits
from pormake.assembly.methyl import find_methyls
from pormake.decomposer import proof
from pormake.decomposer.crystal import Crystal
from pormake.decomposer.matching import fit
from pormake.decomposer.network import NetEdge, Network, Step
from pormake.decomposer.proof import SETTLED
from pormake.decomposer.rebuild import (
    Slot,
    _chains,
    build_again,
    build_from_slots,
    with_single_edges,
)
from pormake.decomposer.units import End, Fragment
from pormake.platform.time_limit import TimeIsOver


@pytest.mark.parametrize("n", [2, 3, 4])
def test_a_chain_of_linkers_has_two_external_ends(n):
    """A row of n carbon atoms forms one linker, with n-1 internal bonds."""
    cell = (0, 0, 0)
    atoms = ase.Atoms(
        "C" * (n + 2), [[i * 1.5, 0, 0] for i in range(n + 2)], cell=[20] * 3
    )
    crystal = Crystal(
        "chain",
        atoms,
        np.array([[i, i + 1] for i in range(n + 1)]),
        np.zeros((n + 1, 3), int),
    )
    fragments = [
        Fragment((i,), (cell,), (), (End(i - 1, 1), End(i, 0)))
        for i in range(1, n + 1)
    ]
    edge = SimpleNamespace(
        steps=[Step(i, cell) for i in range(n)], bonds=[[(1, 0)]] * (n + 1)
    )
    net = SimpleNamespace(
        edges=[edge], part=SimpleNamespace(fragments=fragments)
    )
    block, member = _chains(crystal, net)[0]
    assert block.n_connection_points == 2
    assert len(block.bonds) == n + 1
    assert sorted(member.atoms) == list(range(1, n + 1))
    assert np.linalg.norm(
        np.subtract(*block.connection_points)
    ) == pytest.approx(n * 1.5)


@pytest.mark.parametrize("residual", [0, 0.49, 0.5, 1])
def test_twist_must_explain_more_than_half_the_displacement(residual):
    """Only a large gain for heavy atoms justifies blaming a linker twist."""
    check = proof.Check(
        "own net",
        max_displacement=2,
        max_heavy_displacement=1,
        without_twist=residual,
        cell_change=0,
    )
    assert ("turned about their axes" in check.explain()) == (residual < 0.5)


@pytest.fixture(scope="module")
def nearly_achiral():
    """Return a net and its slots, with a node close to its mirror image."""
    database = pm.Database()
    topology = database.get_topo("srs")
    node, linker = database.get_bb("N110"), database.get_bb("E1")
    points = node.local_structure().positions
    slots = [Slot(linker, None, np.arange(0))] * topology.n_slots
    for i in topology.node_indices:
        target = topology.local_structure(i).positions
        order = good_fits(target, points)[0].permutation
        slots[i] = Slot(node, order, np.arange(0))
    return topology, slots


def farthest_atom(framework, slots):
    """Return how far atoms of nodes are from those of the given blocks."""
    distances = []
    for i in framework.info["topology"].node_indices:
        points = slots[i].block.atoms.positions
        there = framework.info["located_bbs"][i].atoms.positions
        matrix, shift = fit(points, there)
        distances.append(
            np.linalg.norm(points @ matrix + shift - there, axis=1)
        )
    return np.max(distances)


def test_nodes_of_a_crystal_keep_their_hand(nearly_achiral):
    """The builder may take mirror images, which would exchange the atoms."""
    topology, slots = nearly_achiral
    blocks = [slot.block for slot in slots]
    orders = {i: slots[i].permutation for i in topology.node_indices}
    # Without this there would be nothing to prevent.
    usual = pm.Builder().build(topology, blocks, orders)
    assert farthest_atom(usual, slots) > 0.1

    rebuilt = build_from_slots(topology, slots)
    assert farthest_atom(rebuilt, slots) < 1e-6
    for i, order in orders.items():
        np.testing.assert_array_equal(rebuilt.info["permutations"][i], order)


def test_a_proof_judges_by_itself(nearly_achiral, caplog):
    """The builder must not warn users about a structure they never see."""
    with caplog.at_level("DEBUG"):
        build_again(*nearly_achiral, keep_cell=False)
    assert not caplog.records


@pytest.fixture(scope="module")
def chelated(database):
    """MOF-5, taken apart into zinc atoms and linkers with both oxygens."""
    framework = pm.Builder().build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N16")},
        {(0, 0): database.get_bb("E14")},
    )
    return pm.decompose(framework, convention="ligand")


@pytest.fixture(scope="module")
def zif8():
    """ZIF-8 as it is built by default, close to the crystal."""
    database = pm.Database()
    framework = pm.Builder().build_by_type(
        database.get_topo("sod"),
        {0: database.get_bb("N_tetrahedral_Zn")},
        {(0, 0): database.get_bb("E_2-methylimidazolate")},
    )
    assert framework.info["settled"]
    return pm.decompose(framework)


def test_a_proof_shows_where_the_net_puts_the_blocks_and_where_they_settle(
    zif8,
):
    """Settling turns the linkers of ZIF-8 as they are."""
    outcome = zif8.verify()
    kinds = [check.kind for check in outcome.checks[0]]
    assert kinds == ["parts", "net", "own net", "ideal net", SETTLED]
    for kind in ("own net", "ideal net"):
        assert not outcome.worst(kind).framework.info["settled"]
        assert not outcome.worst(kind).is_reproduced
    settled = outcome.worst(SETTLED)
    assert settled.framework.info["settled"]
    assert settled.max_heavy_displacement < 0.05
    assert settled.explain().startswith(
        "Built on the ideal net sod, with the blocks settled"
    )
    assert "only by linkers that are turned" in outcome.conclusion
    assert "with the blocks settled" in outcome.conclusion
    same = zif8.build(net="ideal").atoms.positions
    np.testing.assert_allclose(settled.framework.atoms.positions, same)


def test_a_crystal_is_not_reproduced_with_another_cell(zif8):
    """Atoms can be in place only because the cell was stretched before."""
    outcome = zif8.verify()
    settled = outcome.worst(SETTLED)
    right = replace(settled, kind="own net")
    folded = replace(right, max_heavy_displacement=0.01, cell_change=0.186)
    assert right.is_reproduced and not folded.is_reproduced

    parts, net = outcome.checks[0][:2]
    # One of two frameworks is folded. Its atoms are the closer ones.
    both = replace(outcome, checks=[[parts, net, right], [parts, net, folded]])
    assert both.worst("own net") is folded
    assert not both.is_reproduced
    assert "another cell than the crystal" in both.conclusion
    assert "lengths change by up to 19 %" in both.conclusion


@pytest.mark.parametrize("angle", [25, 60])
def test_turned_methyl_groups_do_not_count_as_a_difference(zif8, angle):
    """Files often show one of several places of their hydrogen atoms."""
    database = pm.Database()
    framework = pm.Builder().build_by_type(
        database.get_topo("sod"),
        {0: database.get_bb("N_tetrahedral_Zn")},
        {(0, 0): database.get_bb("E_2-methylimidazolate")},
    )
    positions = framework.atoms.positions
    groups = find_methyls(framework)
    assert len(groups) == 24
    for parent, carbon, light in groups:
        # The group may lie in another cell than the atom it hangs on.
        axis = framework.atoms.get_distance(
            parent, carbon, mic=True, vector=True
        )
        turn = Rotation.from_rotvec(
            np.radians(angle) * axis / np.linalg.norm(axis)
        )
        arms = framework.atoms.get_distances(
            carbon, light, mic=True, vector=True
        )
        positions[light] = positions[carbon] + turn.apply(arms)
    turned = pm.decompose(framework).verify()

    settled, same = turned.worst(SETTLED), zif8.verify().worst(SETTLED)
    assert settled.is_reproduced
    assert settled.max_heavy_displacement < 0.05
    # The groups themselves do differ, and the check says so.
    assert settled.max_displacement > 0.4 > same.max_displacement
    assert turned.without_twist == pytest.approx(
        zif8.verify().without_twist, abs=0.01
    )


def test_only_the_settled_entry_runs_out_of_time(zif8, monkeypatch):
    """All others are finished before the blocks begin to settle."""

    def stop():
        raise TimeIsOver

    monkeypatch.setattr("pormake.assembly.relaxation.check_time", stop)
    *others, settled = proof.prove(zif8.frameworks, 60.0).checks[0]
    assert settled.kind == SETTLED and settled.is_cut
    assert "the time limit of 60 s was reached" in settled.reason
    assert not any(check.is_cut or check.reason for check in others)


def test_nothing_is_built_if_the_net_took_all_the_time(zif8, monkeypatch):
    """Nets of thousands of atoms take seconds, and so do their builds."""

    def fill(*args):
        monkeypatch.setattr(
            "pormake.platform.time_limit.time.monotonic", lambda: 1e99
        )
        return proof.slots_of_units(*args)

    monkeypatch.setattr(proof, "slots_of_units", proof.fill_slots, False)
    monkeypatch.setattr(proof, "fill_slots", fill)
    monkeypatch.setattr(proof, "build_again", None)
    checks = proof.prove(zif8.frameworks, 60.0).checks[0]
    assert [check.is_cut for check in checks] == [False, False] + [True] * 3


def test_joints_of_several_bonds_settle(chelated):
    checks = chelated.verify().checks[0]
    assert not checks[-1].reason
    assert checks[-1].framework.info["strain"] < 0.05
    assert checks[-1].is_reproduced


def test_only_new_materials_settle(zif8):
    """On its own net a crystal keeps its lengths and angles."""
    database, parts = pm.Database(), zif8
    other = parts.replace({"linker1": database.get_bb("E_imidazolate")})
    assert other.build(net="ideal").info["settled"]
    assert parts.build().info["strain"] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_parallel_edges_are_distinguished_by_their_cells(reverse):
    """Only a linker can separate two paths to the very same neighbor."""
    bond = ((0, 0),)
    home, away = (0, 0, 0), (1, 0, 0)
    edge = NetEdge((0, 1), away, (), (bond,))
    other = NetEdge((1, 0), (-1, 0, 0), (), (bond,)) if reverse else edge
    net = Network(None, [0, 1], [edge, other], np.eye(3, dtype=int))
    with pytest.raises(
        pm.DecompositionError, match="bonded directly in several places"
    ):
        with_single_edges(net)
    distinct = replace(net, edges=[edge, replace(other, cell=home)])
    assert with_single_edges(distinct) is distinct
    path = replace(other, steps=(Step(2, home),), bonds=(bond, bond))
    split = with_single_edges(replace(net, edges=[edge, path]))
    assert split.vertices == [0, 1, 2]
    assert len(split.edges) == 3
    assert all(not e.steps for e in split.edges)
    assert split.edges[1].cell == home
    assert split.edges[2].cell == other.cell
