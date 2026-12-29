"""Blocks that touch their neighbors without a bond."""

import logging
from collections import Counter

import ase
import numpy as np
import pytest

import pormake as pm


@pytest.fixture
def warnings_of(caplog, monkeypatch):
    """Return the messages of all warnings so far."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    caplog.set_level(logging.WARNING, logger="pormake")
    return lambda: [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]


@pytest.fixture
def uio66(database):
    """Return the net of UiO-66 and its blocks by slot."""
    fcu = database.get_topo("fcu")
    linker = {(0, 0): database.get_bb("E14")}
    nodes = {0: database.get_bb("N419")}
    return fcu, pm.Builder().make_bbs_by_type(fcu, nodes, linker)


def by_hand(block):
    """Return the same block as if it had been read from a file."""
    return pm.BuildingBlock.from_atoms(
        block.atoms, block.name, block.bonds, block.bond_types
    )


def bonds_between(framework):
    """Return how many bonds there are between each pair of elements."""
    symbols = framework.atoms.symbols
    return Counter(
        "".join(sorted((symbols[i], symbols[j]))) for i, j in framework.bonds
    )


@pytest.mark.parametrize("made", [lambda block: block, by_hand])
def test_atoms_without_a_partner_are_reported(
    uio66, builder, warnings_of, made
):
    fcu, bbs = uio66
    bbs[0] = made(pm.vacancy(bbs[0]))
    framework = builder.build(fcu, bbs)
    [message] = warnings_of()
    assert message.startswith("12 atoms at the ends of building blocks of fcu")
    assert "next to slot 0" in message
    assert bonds_between(framework)["CC"] == 24 * 6 + 24 * 2 - 12
    assert np.isfinite(framework.info["max_rmsd"])


def test_uio66_with_an_open_linker_slot(uio66, builder, warnings_of):
    """Two carboxylates have no partner, and nothing else has changed."""
    fcu, bbs = uio66
    whole = builder.build(fcu, bbs, wrap=False)
    bbs[4] = pm.vacancy(bbs[4])
    framework = builder.build(fcu, bbs, wrap=False)
    [message] = warnings_of()
    assert message.startswith("2 atoms")
    removed = whole.atoms.symbols.formula.count()
    removed.update({"C": removed["C"] - 6, "H": removed["H"] - 4})
    assert framework.atoms.symbols.formula.count() == removed
    # Six bonds of the ring, four to hydrogen and two to the carboxylates.
    assert len(framework.bonds) == len(whole.bonds) - 12
    placed = (f.info["located_bbs"] for f in (framework, whole))
    for slot, (own, other) in enumerate(zip(*placed, strict=True)):
        if slot != 4:
            np.testing.assert_allclose(
                own.atoms.positions, other.atoms.positions, atol=1e-6
            )
    np.testing.assert_allclose(
        framework.atoms.cell[:], whole.atoms.cell[:], atol=1e-6
    )
    assert framework.info["min_contact"] == whole.info["min_contact"]


@pytest.mark.parametrize("made", [lambda block: block, by_hand])
@pytest.mark.parametrize("ends", [(0,), (1,)])
def test_open_ends_turn_towards_each_other(
    uio66, builder, warnings_of, ends, made
):
    """Which end of the block has the cap does not matter."""
    fcu, bbs = uio66
    whole = builder.build(fcu, bbs)
    bbs[0] = made(pm.vacancy(bbs[0]))
    for neighbor in fcu.neighbor_list[0]:
        cap = pm.cap_ends(bbs[neighbor.index], ends=ends)
        bbs[neighbor.index] = made(cap)
    framework = builder.build(fcu, bbs)
    assert warnings_of() == []
    assert bonds_between(framework)["CH"] == 60
    assert framework.info["min_contact"] == pytest.approx(
        whole.info["min_contact"], abs=1e-5
    )


def test_nodes_turn_their_open_ends_to_gaps(database, builder, warnings_of):
    """Two clusters of MOF-5 that lack the bond to one linker each."""
    pcu = database.get_topo("pcu") * (2, 1, 1)
    cluster, linker = database.get_bb("N16"), database.get_bb("E14")
    point = cluster.connection_point_indices[2]
    kept = (cluster.bonds != point).all(axis=1)
    five = pm.BuildingBlock.from_atoms(
        cluster.atoms, "five", cluster.bonds[kept]
    )
    assert five.open_ends.tolist() == [2]
    gap = by_hand(pm.vacancy(linker))
    for slot in pcu.edge_indices:
        first, second, _ = pcu.get_edge_ends(slot)
        if first == second:
            continue
        bbs = builder.make_bbs_by_type(pcu, {0: five}, {(0, 0): linker})
        bbs[slot] = gap
        framework = builder.build(pcu, bbs)
        assert warnings_of() == []
        assert bonds_between(framework)["CC"] == 5 * (6 + 2)
        assert framework.atoms.cell.lengths() == pytest.approx(
            [25.93, 12.96, 12.96], abs=0.02
        )


def test_the_given_direction_of_a_linker_is_respected(
    uio66, builder, warnings_of
):
    """A cap goes to the end that has a neighbor, if its linker is known."""
    fcu, bbs = uio66
    bbs = pm.remove_nodes(fcu, bbs, 0)
    slot = fcu.neighbor_list[0][0].index
    right = builder.build(fcu, bbs).info["permutations"][slot]
    turned = {slot: right[::-1]}
    framework = builder.build(fcu, bbs, permutations=turned)
    assert list(framework.info["permutations"][slot]) == list(turned[slot])
    assert warnings_of() == []
    bbs[slot] = by_hand(bbs[slot])
    builder.build(fcu, bbs, permutations=turned)
    [message] = warnings_of()
    assert message.startswith("2 atoms")


def test_closed_molecules_at_a_distance(database, builder, warnings_of):
    """Tetraphenylmethane molecules, all apart by the length of the gap."""
    cage = database.get_bb("N218")
    inner = [
        k
        for k, bond in enumerate(cage.bonds)
        if not set(bond) & {*cage.connection_point_indices}
    ]
    molecule = pm.BuildingBlock.from_atoms(
        cage.atoms, "molecule", cage.bonds[inner]
    )
    dia = database.get_topo("dia")
    sizes = {}
    for length in (3.0, 7.0):
        gap = pm.BuildingBlock.from_atoms(
            ase.Atoms("X2", [[0, 0, 0], [length, 0, 0]]), "gap"
        )
        framework = builder.build_by_type(dia, {0: molecule}, {(0, 0): gap})
        assert len(framework.bonds) == dia.n_nodes * len(inner)
        assert framework.info["max_joint_length"] == 0
        assert np.isnan(framework.info["max_twist"])
        net = framework.info["topology"]
        sizes[length] = np.mean(
            [
                2 * np.linalg.norm(net.neighbor_list[s][0].distance_vector)
                for s in net.edge_indices
            ]
        )
    assert sizes[7.0] - sizes[3.0] == pytest.approx(4.0, abs=0.1)
    assert warnings_of() == []


def test_a_layer_may_lack_all_atoms(layers, builder, warnings_of):
    """It is as thin as its flat net then, with a gap on either side."""
    database = pm.Database()
    hcb = database.get_topo("hcb") * (1, 1, 2)
    node = database.get_bb("N10")
    bbs = builder.make_bbs_by_type(
        hcb, {0: node}, {(0, 0): database.get_bb("E14")}
    )
    whole = builder.build(hcb, bbs)
    # The slots of the second layer follow the heights of the net.
    upper = hcb.atoms.get_scaled_positions()[:, 2] > 0.4
    assert upper.sum() * 2 == hcb.n_slots
    bbs = [
        by_hand(pm.vacancy(bb)) if is_up else bb
        for bb, is_up in zip(bbs, upper, strict=True)
    ]
    framework = builder.build(hcb, bbs)
    assert warnings_of() == []
    assert 2 * len(framework.atoms) == len(whole.atoms)
    a, b, c = whole.atoms.cell.lengths()
    assert framework.atoms.cell.lengths() == pytest.approx(
        [a, b, c / 2 + 3.4], abs=0.05
    )


@pytest.mark.parametrize(
    ("bonds", "n_atoms"), [([], 23), ([(0, 1), (1, 2)], 29)]
)
def test_a_linker_with_open_ends_may_join_a_node_to_its_image(
    database, builder, bonds, n_atoms
):
    """The direction of its bonds was asked for, but an open end has none."""
    atoms = ase.Atoms("XCCX", [(x, 0, 0) for x in (-1.3, -0.6, 0.6, 2.5)])
    if not bonds:
        del atoms[[1, 2]]
    linker = pm.BuildingBlock.from_atoms(atoms, "open", bonds)
    framework = builder.build_by_type(
        database.get_topo("pcu"), {0: database.get_bb("N16")}, {(0, 0): linker}
    )
    assert len(framework.atoms) == n_atoms
    assert framework.info["settled"] is False
    assert np.isnan(framework.info["strain"])


def test_something_must_have_atoms(database, builder):
    pcu = database.get_topo("pcu")
    nothing = by_hand(pm.vacancy(database.get_bb("N16")))
    with pytest.raises(
        ValueError, match="No building block contains any atoms"
    ):
        builder.build_by_type(pcu, {0: nothing})


@pytest.mark.parametrize("optimize", [True, False])
def test_a_block_built_before_can_be_used_again(
    uio66, builder, warnings_of, optimize
):
    """It has been moved, but still knows how it lay in the block it is for."""
    fcu, bbs = uio66
    bbs = pm.remove_nodes(fcu, bbs, 0)
    first = builder.build(fcu, bbs, optimize_orientation=optimize)
    again = builder.build(
        fcu, first.info["located_bbs"], optimize_orientation=optimize
    )
    assert warnings_of() == []
    assert bonds_between(again) == bonds_between(first)
    assert again.atoms.cell.cellpar() == pytest.approx(
        first.atoms.cell.cellpar(), abs=1e-6
    )
