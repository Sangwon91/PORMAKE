"""Find the layer or chain of a crystal from the blocks alone."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

import pormake as pm
from pormake.rods_sheets.periodic_builder import PeriodicBuildError


@pytest.mark.parametrize(
    ("name", "linker", "net"),
    [
        ("Zn-MOF-74", "dobdc-ring", "hcb"),
        ("Zn-IRMOF-74", None, "hcb"),
        ("Al-MIL-53", "E14", "sql"),
        ("Zn2-bdc2", "dabco", "stack"),
        ("Zn2-bdc2-py2", None, "stack"),
        # HOZDIL has one site on one side of a sheet and two on the other.
        ("S60", "E14", "stack"),
    ],
)
def test_the_crystal_comes_first(layers, name, linker, net):
    database = pm.Database()
    block = database.get_bb(name)
    edge = database.get_bb(linker) if linker else None
    best = pm.rank_nets(block, edge)[0]
    assert best.name == net
    assert best.nodes == {0: block}
    assert best.edges == {(0, 0): edge}
    built = pm.PeriodicBuilder().build_by_type(
        best.topology, best.nodes, best.edges
    )
    assert best.contact == built.info["min_contact"]
    assert best.strain == pytest.approx(
        100 * built.info["relax_obj"] / len(built.info["junctions"])
    )
    assert not pm.find_doubts(built)


def test_only_rods_need_the_layers(database):
    with pytest.raises(ValueError, match=r"RCSR.*2dall\.txt"):
        pm.rank_nets(database.get_bb("Zn-MOF-74"))
    assert pm.rank_nets([database.get_bb("Zn2-bdc2-py2")])[0].name == "stack"


def test_no_mixed_nodes(database):
    blocks = [database.get_bb(name) for name in ("N10", "Zn-MOF-74")]
    with pytest.raises(ValueError, match="one rod or sheet"):
        pm.rank_nets(blocks)


def test_a_linker_needs_two_ends(database):
    rod = database.get_bb("Zn-MOF-74")
    with pytest.raises(ValueError, match="even number"):
        pm.rank_nets(rod, database.get_bb("N10"))
    with pytest.raises(ValueError, match="does not go on an edge"):
        pm.rank_nets(rod, rod)


def rod_at(*angles):
    """Give a rod one bond in each of the named directions."""
    radians = np.radians(angles)
    arms = np.column_stack(
        (np.cos(radians), np.sin(radians), np.zeros(len(angles)))
    )
    atoms = Atoms(
        "C" + "X" * len(angles),
        positions=np.vstack((np.zeros(3), arms)),
        pbc=(False, False, True),
        cell=(0, 0, 5),
    )
    bonds = [(0, i + 1) for i in range(len(angles))]
    return pm.PeriodicBlock.from_atoms(atoms, "rod", bonds)


def test_only_possible_neighbors_are_tried(layers, monkeypatch):
    attempted = []

    def refuse(self, topology, nodes, edges):
        attempted.append(topology.name)
        raise PeriodicBuildError("cannot join")

    monkeypatch.setattr(pm.PeriodicBuilder, "build_by_type", refuse)
    # Enough points for a square, but only three different directions.
    rod = rod_at(0, 0, 120, 120, 240, 240)
    assert not pm.rank_nets(rod, periodicity=3)
    assert not pm.rank_nets(rod, max_slots=4)
    assert not pm.rank_nets(rod, n_built=0)
    assert not attempted
    assert not pm.rank_nets(rod)
    assert attempted == ["hcb"]
    # Two arms per linker end. Three points per neighbor cannot serve it.
    linker = pm.Database().get_bb("dobdc-ring")
    assert not pm.rank_nets(rod_at(0, 0, 0, 120, 240, 240), linker)
    assert attempted == ["hcb"]
    # A rhombus with an acute angle of 20 degrees still serves four
    # neighbors, though its arms miss those of a square by 35 degrees.
    assert not pm.rank_nets(rod_at(0, 20, 180, 200), max_slots=3)
    assert attempted == ["hcb", "sql"]


@pytest.mark.parametrize(
    ("strain", "doubts", "room", "first"),
    [
        (0.2, [], 1.0, "sql"),
        (0.1, ["bent"], 1.0, "sql"),
        (0.1, [], 1.0, "hcb"),
    ],
)
def test_strain_then_doubts_then_room(
    layers, monkeypatch, strain, doubts, room, first
):
    def build(self, topology, nodes, edges):
        cost, faults, contact = (
            (strain, doubts, room) if topology.name == "hcb" else (0.1, [], 0.8)
        )
        return SimpleNamespace(
            info={
                "relax_obj": cost / 100,
                "junctions": [None],
                "doubts": faults,
                "min_contact": contact,
            }
        )

    monkeypatch.setattr(pm.PeriodicBuilder, "build_by_type", build)
    rod = rod_at(0, 65, 150, 255)
    fits = pm.rank_nets(rod)
    assert {fit.name for fit in fits} == {"sql", "hcb"}
    assert fits[0].name == first
    assert len(pm.rank_nets(rod, n_built=1)) == 1


def test_a_doubt_alone_rules_out_a_large_net(layers, monkeypatch):
    """A doubtful result can require a larger cell even without a clash."""
    monkeypatch.setattr("pormake.ranking.nets._ENLARGE_UP_TO", 0)

    def build(self, net, nodes, edges, max_enlarged_atoms):
        """Give every net room but leave a doubt about its joints."""
        assert max_enlarged_atoms == 0
        return SimpleNamespace(
            info={
                "relax_obj": 0.0,
                "junctions": [None],
                "doubts": ["bent joint"],
                "min_contact": 1.2,
            }
        )

    monkeypatch.setattr(pm.PeriodicBuilder, "build_by_type", build)
    assert pm.rank_nets(rod_at(0, 120, 240)) == []
