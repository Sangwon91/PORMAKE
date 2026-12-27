"""Warnings about finished structures."""

import logging

import ase
import pytest

import pormake as pm


def from_ring(database, name, with_hydrogen):
    """Return benzene with nitrogen beside the two carbon atoms at the ends.

    With hydrogen these are carbenes, and without it is a tetrazine ring.
    """
    ring = database.get_bb("E14")
    atoms = ring.atoms.copy()
    ends = set(ring.anchors.tolist())
    for i in range(len(atoms)):
        if atoms.symbols[i] == "C" and i not in ends:
            atoms.symbols[i] = "N"
    kept = [i for i, s in enumerate(atoms.symbols) if with_hydrogen or s != "H"]
    bonds = [
        (kept.index(i), kept.index(j))
        for i, j in ring.bonds.tolist()
        if i in kept and j in kept
    ]
    return pm.BuildingBlock.from_atoms(atoms[kept], name, bonds)


def on_a_line(name, symbols, places):
    """Return a linker whose atoms are one after the other."""
    atoms = ase.Atoms(symbols, [(x, 0, 0) for x in places])
    bonds = [(i, i + 1) for i in range(len(atoms) - 1)]
    return pm.BuildingBlock.from_atoms(atoms, name, bonds)


@pytest.fixture
def warnings_with(database, builder, caplog, monkeypatch):
    """Return a function that builds with a node of one atom and a linker."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)

    def build(node, linker):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="pormake"):
            builder.build_by_type(
                database.get_topo("pcu"),
                {0: database.get_bb(node)},
                {(0, 0): linker},
                max_enlarged_atoms=0,
            )
        messages = [record.getMessage() for record in caplog.records]
        return [m for m in messages if "carbon atoms" in m]

    return build


@pytest.mark.parametrize("name", ["E14", "E9"])
def test_carbon_on_a_metal_atom_is_reported(database, warnings_with, name):
    """Nothing said that these linkers have no donor atom."""
    [message] = warnings_with("N_octahedral_Fe", database.get_bb(name))
    assert message.startswith("6 bonds between building blocks join Fe to")
    assert "E_pyrazine" in message


def test_a_tetrazine_ring_is_no_carbene(database, warnings_with):
    linker = from_ring(database, "tetrazine", with_hydrogen=False)
    assert warnings_with("N_octahedral_Fe", linker)


def test_groups_that_bind_metal_atoms_with_carbon_are_not_reported(
    database, warnings_with
):
    """As in Prussian blue, and in frameworks of alkynyls and carbenes."""
    linkers = [
        on_a_line("cyanide", "XCNX", [-0.75, 0, 1.15, 1.86]),
        on_a_line("ethynediyl", "XCCX", [-0.75, 0, 1.2, 1.95]),
        from_ring(database, "carbene", with_hydrogen=True),
        database.get_bb("E_pyrazine"),
    ]
    for linker in linkers:
        assert warnings_with("N_octahedral_Fe", linker) == [], linker.name


def test_carbon_on_silicon_is_not_reported(database, warnings_with):
    """Tetraphenylsilane is a usual node, and carboxylates are no metals."""
    ring = database.get_bb("E14")
    assert warnings_with("N_octahedral_Si", ring) == []
    assert warnings_with("N16", ring) == []


@pytest.mark.parametrize("name", ["E_oxalate", "E_bipyrimidine"])
def test_a_carboxylate_cannot_take_a_chelate(database, warnings_with, name):
    [message] = warnings_with("N16", database.get_bb(name))
    assert "chelating" in message and "metal atoms" in message
