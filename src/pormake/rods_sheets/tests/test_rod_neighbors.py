"""Joints of rods with several neighbors in the same direction."""

import numpy as np
import pytest
from net_tools import DATA

import pormake as pm
from pormake.rods_sheets import wiring
from pormake.rods_sheets.block_net import PeriodicBuildError
from pormake.rods_sheets.tests.test_mixed_nets import net


def test_the_first_spread_cannot_take_all_the_work(monkeypatch):
    """GAMTUK needs one period, even though the first spread takes three."""
    relax = wiring.Puzzle._relax
    entries = 0

    def counted(puzzle, states, rounds):
        nonlocal entries
        entries += (
            len(states) * len(states[0].joints) * (len(puzzle.bodies) + 3)
        )
        assert entries <= 1_500_000
        return relax(puzzle, states, rounds)

    monkeypatch.setattr(wiring.Puzzle, "_relax", counted)
    check_bonds("GAMTUK")


@pytest.mark.parametrize("name", ["ZOXNEH", "EHAFIE", "QEKLUP", "YUZSUH"])
def test_the_cut_bonds_close(name):
    check_bonds(name)


def check_bonds(name):
    """Every half bond has its partner, even across a sloping cell face."""
    parts = pm.decompose(DATA / "core_mof_2019" / f"{name}.cif")
    choice = parts.net.blocks_by_type
    built = pm.PeriodicBuilder().build_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    assert built.info["max_gap"] < 0.05
    assert built.info["max_bend"] < 5
    atoms = parts.net.crystal.atoms
    assert built.atoms.cell.volume / len(built.atoms) == pytest.approx(
        atoms.cell.volume / len(atoms), rel=0.01
    )
    assert np.allclose(list(built.info["strains"].values()), 0, atol=1e-3)


def test_unequal_neighbors_need_two_cells():
    """The two opposite rod turns of IPICOA cannot share one kgd cell."""
    parts = pm.decompose(DATA / "core_mof_2019/IPICOA.cif")
    choice = parts.net.blocks_by_type
    build = pm.PeriodicBuilder().build_by_type
    # The offline catalogue has no kgd. Give it one rod per primitive cell.
    layer = net(
        "kgd",
        (np.sqrt(3), np.sqrt(3), 10, 90, 90, 120),
        [("A", (0, 0, 0)), ("B", (1 / 3, 2 / 3, 0)), ("B", (2 / 3, 1 / 3, 0))],
        [
            (1, 0, (0, 0, 0)),
            (1, 0, (0, 1, 0)),
            (1, 0, (1, 1, 0)),
            (2, 0, (0, 0, 0)),
            (2, 0, (1, 0, 0)),
            (2, 0, (1, 1, 0)),
        ],
        2,
    )
    blocks = {b.name: b for b in choice.node_bbs.values()}
    args = layer, {0: blocks["node1"], 1: blocks["node2"], 2: blocks["node2"]}
    measured = parts.net.crystal.atoms
    with pytest.raises(PeriodicBuildError, match="do not fit"):
        build(*args, max_enlarged_atoms=len(measured) - 1)
    built = build(*args, max_enlarged_atoms=len(measured))
    assert built.info["supercell"] == (2, 1, 1)
    assert len(built.atoms) == len(measured)
    assert built.atoms.cell.volume == pytest.approx(measured.cell.volume)
    assert built.info["max_gap"] < 1e-5
