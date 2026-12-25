"""What a framework tells other programs about its blocks and its making."""

import numpy as np
import pytest
from net_tools import HEXAGONAL, TETRAGONAL, layer_net

import pormake as pm
from pormake.assembly.framework import Framework


@pytest.fixture(scope="module")
def build(database):
    """Return a function that builds with one linker on all edges."""

    def build(net, nodes, linker=None, **options):
        nodes = {i: database.get_bb(name) for i, name in enumerate(nodes)}
        edges = map(tuple, net.unique_edge_types)
        linkers = linker and dict.fromkeys(edges, database.get_bb(linker))
        return pm.Builder().build_by_type(net, nodes, linkers, **options)

    return build


@pytest.fixture(scope="module")
def hkust1(build, database):
    return build(database.get_topo("tbo"), ["N10", "N409"])


@pytest.fixture(scope="module")
def bent(build, database):
    """Return a framework whose linkers push the clusters aside."""
    return build(database.get_topo("pcu") * (2, 2, 2), ["N16"], "E19")


@pytest.fixture(scope="module")
def layers(build):
    square = layer_net("sql", TETRAGONAL, 1.0, 4, (0.0, 0.0, 0.0))
    return build(square, ["N1"], "E19")


def lattice_steps(framework, vectors):
    """Return vectors in units of the cell, and what they are when rounded."""
    fractions = vectors @ np.linalg.inv(framework.atoms.cell[:])
    return fractions, np.rint(fractions)


def assert_slots_are_right(framework, slots):
    """Check that the atoms of each slot are those of its block."""
    assert len(slots) == len(framework.atoms)
    located_bbs = framework.info["located_bbs"]
    n_atoms = 0
    for slot, block in enumerate(located_bbs):
        blocks = block if isinstance(block, tuple) else (block,)
        for block in filter(None, blocks):
            real = block.atoms[block.atoms.numbers != 0]
            n_atoms += len(real)
            own = framework.atoms[slots == slot]
            moves = own.positions[:, None] - real.positions
            fractions, steps = lattice_steps(framework, moves)
            is_same = np.abs(fractions - steps).max(axis=2) < 1e-6
            is_same &= own.numbers[:, None] == real.numbers
            assert is_same.any(axis=0).all()
    assert n_atoms == len(slots)


class TestSlotsOfAtoms:
    def test_of_a_build(self, hkust1, bent, layers):
        for framework in (hkust1, bent, layers):
            assert_slots_are_right(framework, framework.atom_slots)
        # 24 copper paddlewheels and 32 benzene rings.
        metal = hkust1.atoms.numbers == 29
        net = hkust1.info["topology"]
        assert set(net.node_types[hkust1.atom_slots[metal]].tolist()) == {1}
        assert len(set(hkust1.atom_slots.tolist())) == 24 + 32

    def test_of_rods(self, database):
        """Their builder lists the atoms in another order."""
        net = layer_net("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))
        rod, linker = pm.load_periodic_block("Zn-IRMOF-74"), "E54"
        bbs = [
            rod if i in net.node_indices else database.get_bb(linker)
            for i in range(net.n_slots)
        ]
        framework = pm.PeriodicBuilder().build(net, bbs)
        assert_slots_are_right(framework, framework.atom_slots)

    def test_follow_atoms_that_moved_or_changed_places(self, hkust1):
        rng = np.random.default_rng(2)
        order = rng.permutation(len(hkust1.atoms))
        for moved in (0.0, 0.05):
            atoms = hkust1.atoms[order]
            atoms.positions += rng.normal(scale=moved, size=(len(order), 3))
            other = Framework(
                atoms, np.empty((0, 2), dtype=int), [], hkust1.info
            )
            np.testing.assert_array_equal(
                other.atom_slots, hkust1.atom_slots[order]
            )

    def test_follow_equal_blocks_that_changed_places(self, hkust1, database):
        """Every other cluster of MOF-5 is the same but for a translation."""
        N16, E14 = map(database.get_bb, ("N16", "E14"))
        mof5 = pm.Builder().build_by_type(
            database.get_topo("pcu"), {0: N16}, {(0, 0): E14}
        )
        n = len(mof5.atoms)
        cells = np.arange(n).reshape(8, -1)
        for order, shift in (
            (np.random.default_rng(0).permutation(n), 0.0),
            # Two cells of the net change places, atom by atom.
            (cells[[3, 1, 2, 0, 4, 5, 6, 7]].ravel(), 0.0),
            # Nothing changes places if the whole structure moves.
            (np.arange(n), 12.9),
        ):
            atoms = mof5.atoms[order]
            atoms.positions += shift
            other = Framework(atoms, np.empty((0, 2), dtype=int), [], mof5.info)
            np.testing.assert_array_equal(
                other.atom_slots, mof5.atom_slots[order]
            )

    def test_of_packed_frameworks(self, build, database, layers):
        """The net holds all copies, each with all slots of the first one."""
        cubes = build(database.get_topo("pcu"), ["N16"], "E32")
        for framework, packed in (
            (cubes, pm.interpenetrate(cubes, 2)),
            (layers, pm.stack_layers(layers, "staggered")),
        ):
            slots = packed.atom_slots
            assert_slots_are_right(packed, slots)
            assert packed.info["supercell"] == framework.info["supercell"]
            n_slots = framework.info["topology"].n_slots
            copies = packed.info["packing"]["copy_of_atom"]
            np.testing.assert_array_equal(slots // n_slots, copies)
            for copy in range(2):
                np.testing.assert_array_equal(
                    slots[copies == copy] % n_slots, framework.atom_slots
                )

    def test_unknown_ones_are_an_error(self, hkust1):
        bonds = np.empty((0, 2), dtype=int)
        with pytest.raises(ValueError, match="no topology"):
            _ = Framework(hkust1.atoms, bonds, [], {}).atom_slots
        shorter = Framework(hkust1.atoms[1:], bonds, [], hkust1.info)
        with pytest.raises(ValueError, match="added or removed"):
            _ = shorter.atom_slots


class TestStepsOfABuild:
    def test_are_in_one_frame(self, hkust1, bent, layers):
        """Blocks go from step to step without a jump to another cell."""
        # The blocks of HKUST-1 suit their net, so nothing has to move.
        assert not hkust1.info["settled"]
        assert bent.info["settled"] and layers.info["settled"]
        for framework in (hkust1, bent, layers):
            before = framework.info["before_settling"]
            nets = before["topology"], framework.info["topology"]
            cells = [net.atoms.cell[:] for net in nets]
            # The axes do not turn, only their lengths and angles change.
            np.testing.assert_allclose(*cells, atol=2.0)
            steps = zip(
                before["located_bbs"],
                framework.info["located_bbs"],
                strict=True,
            )
            for slot, (first, last) in enumerate(steps):
                if first is None:
                    assert last is None
                    continue
                # The same atoms in the same order, moved as a whole.
                assert first.name == last.name
                assert np.array_equal(first.atoms.numbers, last.atoms.numbers)
                np.testing.assert_allclose(
                    first.atoms.get_all_distances(),
                    last.atoms.get_all_distances(),
                    atol=1e-6,
                )
                moved = np.subtract(
                    first.centroid @ np.linalg.inv(cells[0]),
                    last.centroid @ np.linalg.inv(cells[1]),
                )
                assert np.abs(moved).max() < 0.1
                if slot in nets[0].node_indices:
                    # Blocks may lie a little off the nodes until they settle.
                    settled = framework.info["settled"]
                    for net, block, limit in (
                        (nets[0], first, 0.5),
                        (nets[1], last, 1e-6 if settled else 0.5),
                    ):
                        away = net.atoms.positions[slot] - block.centroid
                        assert np.linalg.norm(away) < limit

    def test_lead_to_the_atoms(self, bent):
        """Folding atoms into the cell moves them by lattice vectors only."""
        blocks = bent.info["located_bbs"]
        placed = [b.atoms[b.atoms.numbers != 0] for b in blocks if b]
        positions = np.concatenate([atoms.positions for atoms in placed])
        fractions, steps = lattice_steps(bent, bent.atoms.positions - positions)
        np.testing.assert_allclose(fractions, steps, atol=1e-9)

    def test_without_settling_nothing_moves(self, build, database):
        framework = build(
            database.get_topo("pcu"), ["N16"], "E19", settle=False
        )
        info = framework.info
        before = info["before_settling"]
        for first, last in zip(
            before["located_bbs"], info["located_bbs"], strict=True
        ):
            np.testing.assert_array_equal(
                first.atoms.positions, last.atoms.positions
            )

    def test_a_cap_comes_after_the_linker_that_it_replaces(self, database):
        net = database.get_topo("pcu") * (2, 1, 1)
        edges = {tuple(e): database.get_bb("E1") for e in net.unique_edge_types}
        builder = pm.Builder()
        bbs = builder.make_bbs_by_type(net, {0: database.get_bb("N16")}, edges)
        slot = int(net.edge_indices[0])
        info = builder.build(net, pm.remove_linkers(net, bbs, [slot])).info
        assert info["before_settling"]["located_bbs"][slot].name == "E1"
        assert info["located_bbs"][slot].name != "E1"
