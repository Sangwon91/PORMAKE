"""Metal atoms beside rods, sheets and their linkers get a cap of their own."""

import ase
import numpy as np
import pytest

import pormake as pm
from pormake.assembly.capping import remove_linkers, remove_nodes
from pormake.blocks.metals import needs_donor
from pormake.blocks.periodic_index import load_periodic_block as load
from pormake.rods_sheets.periodic_builder import PeriodicBuilder, stack
from pormake.rods_sheets.tests.test_block_net import PERIOD, rod, star
from pormake.rods_sheets.tests.test_build_periodic import (
    blocks,
    hcb,  # noqa: F401
)
from pormake.rods_sheets.tests.test_mixed_nets import blocks_on, honeycomb


@pytest.fixture
def water(database):
    return database.get_bb("C_water")


def with_ends(block, symbols):
    """Return a rod or finite block with other atoms at its ends."""
    atoms = block.atoms.copy()
    chosen = atoms.get_chemical_symbols()
    for atom, symbol in zip(block.anchors, symbols, strict=True):
        chosen[atom] = symbol
    atoms.set_chemical_symbols(chosen)
    name = f"{block.name}-{''.join(symbols)}"
    if isinstance(block, pm.PeriodicBlock):
        return pm.PeriodicBlock.from_atoms(atoms, name, block.bonds.tolist())
    return pm.BuildingBlock.from_atoms(atoms, name, block.bonds.tolist())


def two_faced():
    """Return a sheet with zinc atoms on one side and nitrogen on the other."""
    sheet = load("Zn2-bdc2")
    atoms = sheet.atoms.copy()
    low, high = sheet.connection_point_indices
    if atoms.positions[low, 2] > atoms.positions[high, 2]:
        low, high = high, low
    zinc = sheet.anchors[list(sheet.connection_point_indices).index(low)]
    n = len(atoms)
    place = atoms.positions[zinc] - [0, 0, 2.08]
    atoms += ase.Atoms("N", [place])
    atoms.positions[low] = place - [0, 0, 0.71]
    bonds = [pair for pair in sheet.bonds.tolist() if low not in pair]
    return pm.PeriodicBlock.from_atoms(
        atoms, "two-faced", [*bonds, (int(zinc), n), (n, int(low))]
    )


def build_both(net, bbs, changed):
    """Build with and without a defect, and check all but the caps.

    Returns
    -------
    list of (str, str, float)
        The elements that are bonded where the caps are, and the lengths of
        these bonds, in rising order.
    """
    whole, framework = (
        PeriodicBuilder().build(net, each) for each in (bbs, changed)
    )
    slots = [
        i
        for i, (a, b) in enumerate(zip(bbs, changed, strict=True))
        if a is not b
    ]
    left, before = (
        f.atoms[~np.isin(f.atom_slots, slots)] for f in (framework, whole)
    )
    assert (left.numbers == before.numbers).all()
    np.testing.assert_allclose(left.positions, before.positions, atol=1e-9)

    atoms, is_new = framework.atoms, np.isin(framework.atom_slots, slots)
    caps = []
    for i, j in framework.bonds.tolist():
        for one, other in ((i, j), (j, i)):
            if is_new[other] and not is_new[one]:
                length = atoms.get_distance(one, other, mic=True)
                caps.append((*atoms.symbols[[one, other]], round(length, 2)))
    assert caps
    for atom, cap, _ in caps:
        assert (cap == "O") == needs_donor(atom)
    n_water = sum(cap == "O" for _, cap, _ in caps)
    assert is_new.sum() == 3 * n_water + len(caps) - n_water
    # Each cap is a part of its own for the search for overlapping atoms.
    for placed in framework.info["located_bbs"]:
        for block in placed if isinstance(placed, tuple) else (placed,):
            if block is not None and block.caps is not None:
                parts = block.parts[block.atoms.numbers > 0]
                sizes = [3 if on else 1 for on in block.caps.on_metal]
                assert np.bincount(parts).tolist() == sizes
    return sorted(caps)


def test_the_linker_of_two_sheets(database, water):
    """The linker has a zinc atom on one side and nitrogen on the other."""
    net = stack(4)
    bbs = blocks(net, two_faced(), database.get_bb("E_bipyridine"))
    found = []
    for edge in net.edge_indices.tolist():
        changed = remove_linkers(net, bbs, edge, "H", water)
        found += build_both(net, bbs, changed)
    assert {pair[:2] for pair in found} == {("Zn", "O"), ("N", "H")}
    assert all(2.0 <= d <= 2.2 for atom, _, d in found if atom == "Zn")
    assert all(0.99 <= d <= 1.06 for atom, _, d in found if atom == "N")
    for node in net.node_indices.tolist():
        changed = remove_nodes(net, bbs, node, "H", water)
        assert len(build_both(net, bbs, changed)) == 2


def test_a_sheet_that_is_bonded_directly(water):
    """Its own ends say nothing about the atoms that they were bonded to."""
    net = stack(4)
    bbs = blocks(net, two_faced())
    for node in net.node_indices.tolist():
        changed = remove_nodes(net, bbs, node, "H", water)
        assert len(build_both(net, bbs, changed)) == 2


@pytest.mark.parametrize("ends", [("Zn", "C", "C"), ("Zn", "Zn", "Zn")])
@pytest.mark.parametrize("linker", ["E_bipyridine", None])
def test_parallel_rods_in_several_layers(
    hcb,  # noqa: F811
    database,
    water,
    ends,
    linker,
):
    net = hcb * (2, 1, 2)
    bbs = blocks(
        net, with_ends(rod(3), ends), linker and database.get_bb(linker)
    )
    node = int(net.node_indices[0])
    changed = remove_nodes(net, bbs, node, "H", water)
    # One of three arms in each of two layers, for each of three neighbors.
    assert len(build_both(net, bbs, changed)) == 6
    if linker:
        edges = net.edge_indices[:3].tolist()
        changed = remove_linkers(net, bbs, edges, "H", water)
        assert len(build_both(net, bbs, changed)) == 6


@pytest.mark.parametrize("linker", ["E1", None])
@pytest.mark.parametrize("periods", [1, 2])
def test_rods_with_finite_blocks(database, water, linker, periods):
    """The rod has zinc atoms and carbon atoms at its ends."""
    net = honeycomb() * (2, 1, 2)
    axis = with_ends(rod(3), ("Zn", "C", "C"))
    axis = axis.fitted([periods], periods * axis.lattice)
    edges = {(0, 1): database.get_bb(linker)} if linker else None
    bbs = blocks_on(net, {0: axis, 1: star(3)}, edges)
    per_layer = 3 * periods
    for kind, n in ((0, 2 * per_layer), (1, per_layer)):
        node = int(np.flatnonzero(net.node_types == kind)[0])
        changed = remove_nodes(net, bbs, node, "H", water)
        found = build_both(net, bbs, changed)
        assert len(found) == n
        # The finite blocks end in carbon atoms.
        assert any(cap == "O" for _, cap, _ in found) == (kind == 1)
    if linker:
        edges = net.edge_indices[:3].tolist()
        changed = remove_linkers(net, bbs, edges, "H", water)
        assert len(build_both(net, bbs, changed)) == 2 * 3 * periods


def ladder(levels=2):
    """Return a finite block bonded to each of several periods of a rod."""
    rung = star(3)
    atoms = ase.Atoms()
    bonds = []
    for k in range(levels):
        n = len(atoms)
        bonds.extend((rung.bonds + n).tolist())
        if k:
            bonds.append((n - rung.n_atoms, n))
        atoms += rung.atoms
        atoms.positions[n:, 2] += PERIOD * (k - (levels - 1) / 2)
    return pm.BuildingBlock.from_atoms(atoms, "ladder", bonds)


def test_every_cap_is_bonded_when_a_rod_is_missing_for_four_periods(database):
    """Removing the rod leaves one C-H bond on each of three arms per level."""
    net = honeycomb()
    bbs = blocks_on(
        net, {0: rod(3), 1: ladder(4)}, {(0, 1): database.get_bb("E201")}
    )
    built = PeriodicBuilder().build(net, remove_nodes(net, bbs, 0))

    degrees = np.bincount(built.bonds.ravel(), minlength=len(built.atoms))
    assert degrees[built.atoms.numbers == 1].tolist() == [1] * 12
    assert degrees[built.atoms.numbers == 6].tolist() == [2] * 12
    carbons = set()
    xyz = built.atoms.positions
    for (i, j), shift in zip(built.bonds, built.bond_images, strict=True):
        if built.atoms[i].symbol == "H" or built.atoms[j].symbol == "H":
            carbon = j if built.atoms[i].symbol == "H" else i
            assert built.atoms[carbon].symbol == "C"
            carbons.add(carbon)
            vector = xyz[j] - xyz[i] + shift @ built.atoms.cell.array
            assert np.linalg.norm(vector) == pytest.approx(1.08, abs=0.01)
    assert len(carbons) == 12


@pytest.mark.parametrize("ends", [("C", "C", "C"), ("Zn", "C", "C")])
@pytest.mark.parametrize("linker", ["E201", "E1"])
def test_the_builder_repeats_the_rod(database, water, ends, linker):
    """The slot of the missing rod holds one period, and its body has two."""
    net = honeycomb() * (2, 1, 1)
    edges = {(0, 1): database.get_bb(linker)}
    axis = with_ends(rod(3), ends)
    bbs = blocks_on(net, {0: ladder(), 1: axis}, edges)
    for kind in (0, 1):
        node = int(np.flatnonzero(net.node_types == kind)[0])
        changed = remove_nodes(net, bbs, node, "H", water)
        # Each of three neighbors has lost two bonds.
        assert len(build_both(net, bbs, changed)) == 6
