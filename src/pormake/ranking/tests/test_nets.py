"""Nets of known materials come first for their building blocks."""

import logging
import shutil

import numpy as np
import pytest
from ase import Atoms
from net_tools import DATA

import pormake as pm
from pormake.assembly.contacts import CLASH_FRACTION
from pormake.nets.net import NetConnectivityError
from pormake.ranking.nets import NetFit, _alternate, _faults, _freedom


@pytest.fixture
def only(tmp_path, database):
    """Return a database that knows only the named nets."""

    def choose(*names):
        for name in names:
            shutil.copy(database.topo_dir / f"{name}.cgd", tmp_path)
        return pm.Database(topo_dir=tmp_path, download=False)

    return choose


@pytest.mark.parametrize(
    ("nodes", "linker", "nets"),
    [
        # The first net is that of the crystal.
        pytest.param(
            ["N10", "N409"], None, ["tbo", "pto", "bor"], id="HKUST-1"
        ),
        pytest.param(["N16"], "E14", ["pcu", "acs", "nia"], id="MOF-5"),
        pytest.param(["N419"], "E14", ["fcu", "hcp"], id="UiO-66"),
        pytest.param(
            ["N_tetrahedral_Zn"],
            "E_2-methylimidazolate",
            ["sod", "qtz", "nbo", "crb"],
            id="ZIF-8",
        ),
    ],
)
def test_the_net_of_the_crystal_comes_first(
    database, only, nodes, linker, nets
):
    linker = linker and database.get_bb(linker)
    fits = pm.rank_nets(
        [database.get_bb(node) for node in nodes], linker, database=only(*nets)
    )
    assert {fit.name for fit in fits} == set(nets)
    best = fits[0]
    assert best.name == nets[0]
    built = pm.Builder().build_by_type(best.topology, best.nodes, best.edges)
    assert built.info["strain"] == best.strain
    assert built.info["min_contact"] == best.contact > CLASH_FRACTION


def test_blocks_go_where_their_shape_belongs(database, only):
    """Half of the nodes of ``pts`` are squares, the others tetrahedra."""
    square, tetrahedron = map(database.get_bb, ["N409", "N_tetrahedral_Zn"])
    for blocks in ([square, tetrahedron], [tetrahedron, square]):
        (fit,) = pm.rank_nets(blocks, database=only("pts"), n_built=0)
        shapes = pm.Locator().calculate_rmsds(
            fit.topology.unique_local_structures, [square, tetrahedron]
        )
        expected = [[square, tetrahedron][k] for k in shapes.argmin(axis=1)]
        assert [fit.nodes[t] for t in range(2)] == expected
        assert set(expected) == {square, tetrahedron}


def test_clusters_are_not_bonded_to_each_other(database, only):
    """The squares of ``tfz`` are, although the shapes of the blocks fit well."""
    blocks = [database.get_bb("N10"), database.get_bb("N409")]
    nets = only("tfz", "tbo")
    for linker in (None, database.get_bb("E14")):
        fits = pm.rank_nets(blocks, linker, database=nets)
        assert [fit.name for fit in fits] == ["tbo"]


def test_blocks_take_turns_on_equal_nodes(database, only):
    """Aluminium and phosphorus in AlPO4-20. In ``sod``, all nodes are the same."""
    blocks = [
        database.get_bb(f"N_tetrahedral_{metal}") for metal in ("Al", "P")
    ]
    oxygen, nets = database.get_bb("E_oxide"), only("sod", "sod-b")
    (fit,) = pm.rank_nets(blocks, oxygen, database=nets)
    assert fit.name == "sod-b"
    assert set(fit.nodes.values()) == set(blocks)
    assert fit.strain < 0.1
    # One block needs no such net.
    (fit,) = pm.rank_nets(blocks[0], oxygen, database=nets)
    assert fit.name == "sod"


def test_only_the_best_are_built(database, only):
    """The others follow, without what only a structure tells."""
    nets = only("sni", "smw", "snw", "snx")
    block = database.get_bb("N16")
    fits = pm.rank_nets(block, database=nets, n_stretched=3, n_built=1)
    assert [fit.strain is None for fit in fits] == [False, True, True]
    assert [fit.contact is None for fit in fits] == [False, True, True]
    assert fits[1].rmsd <= fits[2].rmsd


def test_nets_with_equal_edges_are_always_built(only):
    """The net of soc-MOF only suits its blocks after they have settled."""
    crystal = pm.decompose(DATA / "crystals" / "soc-MOF-Fe.cif")
    fits = pm.rank_nets(
        [unit.block for unit in crystal.nodes],
        database=only("soc", "stp", "myd", "tsf"),
        n_stretched=2,
        n_built=1,
    )
    assert [fit.name for fit in fits] == ["soc", "stp", "myd"]
    assert fits[0].rmsd > max(fits[1].rmsd, fits[2].rmsd)
    assert fits[0].strain < fits[1].strain
    assert fits[2].strain is None


def test_nets_inside_each_other_are_left_out(database, only):
    """``eta-c`` is two nets."""
    nets = only("srs", "eta-c")
    fits = pm.rank_nets(database.get_bb("N10"), database=nets, n_built=0)
    assert [fit.name for fit in fits] == ["srs"]


def test_a_bad_net_does_not_hide_the_next_one(database, only, monkeypatch):
    """One contradictory entry must leave the rest of the search intact."""
    nets = only("pcu", "nia")
    load = nets.get_topology
    attempted = []

    def load_after_first(name):
        """Let the first entry be the one that contradicts itself."""
        attempted.append(name)
        if len(attempted) == 1:
            raise NetConnectivityError("wrong coordination number")
        return load(name)

    monkeypatch.setattr(nets, "get_topology", load_after_first)
    fits = pm.rank_nets(database.get_bb("N16"), database=nets, n_built=0)
    assert len(attempted) == 2
    assert [fit.name for fit in fits] == [attempted[1]]


def test_large_nets_are_left_out(database, only):
    nets = only("pcu", "nia")
    n_slots = nets.get_topology("nia").n_slots
    names = {
        size: [
            fit.name
            for fit in pm.rank_nets(
                database.get_bb("N16"),
                database=nets,
                max_slots=size,
                n_built=0,
            )
        ]
        for size in (n_slots, n_slots - 1)
    }
    assert set(names[n_slots]) == {"pcu", "nia"}
    assert names[n_slots - 1] == ["pcu"]


def test_no_net_has_such_nodes(database, only):
    assert pm.rank_nets(database.get_bb("N419"), database=only("pcu")) == []


def test_other_periodicities_are_left_out(database, only):
    nets = only("pcu", "srs")
    block = database.get_bb("N10")
    assert pm.rank_nets(block, database=nets, periodicity=2) == []
    assert pm.rank_nets(block, database=nets, periodicity=3, n_built=0)


def test_faults_of_the_others_are_not_reported(database, only, caplog):
    """The structures are only built to be compared."""
    with caplog.at_level(logging.INFO, logger=pm.log.logger.name):
        pm.rank_nets(database.get_bb("N16"), database=only("pcu", "nia"))
    assert not caplog.records


def test_missing_nets_are_reported(database, only, caplog):
    """Without RCSR, the best net can be missing. Tests have no network."""
    nets = pm.Database(topo_dir=only("pcu").topo_dir)
    fits = pm.rank_nets(database.get_bb("N16"), database=nets)
    assert [fit.name for fit in fits] == ["pcu"]
    assert "RCSR" in caplog.text


@pytest.mark.parametrize(
    ("nodes", "linker", "message"),
    [
        ([], None, "no building block"),
        (["E14"], None, "E14 is a linker"),
        (["C_water"], None, "C_water is not a node"),
        (["N16", "N10"], "N10", "N10 is not a linker: it has 3"),
    ],
)
def test_blocks_that_cannot_be_used(database, nodes, linker, message):
    linker = linker and database.get_bb(linker)
    with pytest.raises(ValueError, match=message):
        pm.rank_nets([database.get_bb(node) for node in nodes], linker)


@pytest.mark.parametrize("option", ["n_built", "n_stretched"])
def test_a_negative_number_of_nets_is_refused(database, option):
    """Counted from the end, it stood for all nets but a few."""
    with pytest.raises(ValueError, match="must not be negative"):
        pm.rank_nets(database.get_bb("N16"), **{option: -1})


def test_a_linker_without_a_length_is_refused(database):
    """No net was to blame, but all of them would have been tried."""
    atoms = Atoms("CX2", [(0, 0, 0), (1, 0, 0), (1, 0, 0)])
    linker = pm.BuildingBlock.from_atoms(atoms, "short")
    with pytest.raises(ValueError, match="short cannot be used"):
        pm.rank_nets(database.get_bb("N16"), linker)


class TestAlternation:
    """Neighbors have different blocks, and no block is left over."""

    CHAIN = ((0, 1), (1, 2))

    def test_the_better_one_of_two_ways(self):
        rmsds = np.array([[0.1, 0.2], [0.2, 0.3], [0.1, 0.2]])
        assert _alternate(rmsds, self.CHAIN) == [0, 1, 0]
        assert _alternate(rmsds[:, ::-1], self.CHAIN) == [1, 0, 1]

    def test_other_numbers_of_connection_points_are_impossible(self):
        rmsds = np.array([[np.nan, 0.9], [0.1, np.nan], [np.nan, 0.8]])
        assert _alternate(rmsds, self.CHAIN) == [1, 0, 1]
        assert _alternate(rmsds, [*self.CHAIN, (0, 2)]) is None

    def test_nobody_is_bonded_to_the_same_block(self):
        rmsds = np.zeros((3, 2))
        assert _alternate(rmsds, [*self.CHAIN, (2, 2)]) is None

    def test_every_block_is_used(self):
        rmsds = np.array([[0.1, 0.5, 0.2], [0.5, 0.1, 0.5], [0.1, 0.5, 0.3]])
        assert _alternate(rmsds, self.CHAIN) == [2, 1, 0]
        assert _alternate(rmsds[:2], self.CHAIN[:1]) is None


class TestFreedom:
    """A bent linker allows the bonds of a node to point past the edges."""

    @pytest.mark.parametrize("name", ["E14", "E9"])
    def test_straight_linkers_allow_none(self, database, name):
        assert _freedom(database.get_bb(name)) == pytest.approx(0, abs=0.02)
        assert _freedom(None) == 0

    def test_imidazolate(self, database):
        """Its bonds are at 144°, so each leaves the line by 18°."""
        freedom = _freedom(database.get_bb("E_imidazolate"))
        assert freedom == pytest.approx(2 * np.sin(np.radians(9)), abs=0.02)


def test_overlap_is_worse_than_strain():
    def faults(strain, contact):
        return _faults(NetFit("", None, {}, {}, 0.0, strain, contact))

    clash = 0.9 * CLASH_FRACTION
    order = [(0.0, 0.95), (0.04, 0.8), (0.3, 0.95), (90.0, 0.8), (0.0, clash)]
    order.append((np.inf, 0.0))
    keys = [faults(*numbers) for numbers in order]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)
