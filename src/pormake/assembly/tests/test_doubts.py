"""What speaks against a structure is said in words that lead to the cause."""

import logging
import re

import ase
import numpy as np
import pytest
from ase.data import vdw_radii
from net_tools import HEXAGONAL, layer_net

import pormake as pm


@pytest.fixture
def build(database, builder, caplog, monkeypatch):
    """Return a function that builds a net with one kind of node and of linker."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)

    def build(net, node, linker, **options):
        return builder.build_by_type(
            database.get_topo(net) if isinstance(net, str) else net,
            {0: database.get_bb(node)},
            {(0, 0): database.get_bb(linker)},
            **options,
        )

    return build


def closest_of(framework, text):
    """Return the atoms that a text names, after a look at what it says of them."""
    first, second = map(int, re.findall(r"atoms (\d+) and (\d+)", text)[0])
    distance = framework.atoms.get_distance(first, second, mic=True)
    assert f"{distance:.2f} angstrom apart" in text
    radii = vdw_radii[framework.atoms.numbers[[first, second]]].sum()
    assert framework.info["min_contact"] == pytest.approx(
        distance / radii, abs=1e-4
    )
    return first, second


def test_nothing_is_wrong_with_mof_5(build):
    assert pm.find_doubts(build("pcu", "N16", "E14")) == []


def test_a_bond_that_is_too_long_is_named(builder, database):
    """The points of a linker are half an angstrom too far from its atoms."""
    linker = database.get_bb("E14")
    atoms = linker.atoms.copy()
    ends = np.flatnonzero(atoms.numbers == 0)
    axis = np.diff(atoms.positions[ends], axis=0)[0]
    axis /= np.linalg.norm(axis)
    atoms.positions[ends] += np.outer([-0.5, 0.5], axis)
    framework = builder.build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N16")},
        {(0, 0): pm.BuildingBlock.from_atoms(atoms, "long", linker.bonds)},
    )
    longest = framework.info["max_joint_length"]
    assert 1.9 < longest < 2.1
    [doubt] = pm.find_doubts(framework)
    assert f"unusual length: C-C measures {longest:.2f} angstrom" in doubt


def test_closest_atoms_are_named(build, caplog):
    """Isophthalate is bent, so that it cannot join the clusters of MOF-5 straight."""
    framework = build("pcu", "N16", "E92")
    overlap, strain = pm.find_doubts(framework)
    first, second = closest_of(framework, overlap)
    symbols = framework.atoms.symbols
    assert f"{symbols[first]} of N16 and {symbols[second]} of E92" in overlap
    assert "hydrogen bond" not in overlap
    assert "strained" in strain
    for text in (overlap, strain):
        assert text in caplog.text


def test_hydrogen_bond_is_recognized(build):
    """In UiO-66-NH2 the amino group points at the carboxylate beside it."""
    framework = build("fcu", "N419", "E72")
    (overlap,) = pm.find_doubts(framework)
    pair = closest_of(framework, overlap)
    assert sorted(framework.atoms.symbols[list(pair)]) == ["H", "O"]
    assert "It may be a hydrogen bond" in overlap


def test_atom_can_be_close_to_its_own_image(build):
    """Layers lie on each other in a cell that is only two angstrom high."""
    hcb = layer_net("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))
    framework = build(hcb, "N19", "E14", gap=2.0)
    text = pm.find_doubts(framework)[0]
    assert "and its own image in another cell, 2.00 angstrom apart" in text


def test_atoms_at_the_same_place_are_reported(build):
    """A contact of 0 % is an overlap like any other, as long as the cell has room."""
    framework = build("pcu", "N16", "E14")
    framework.info["min_contact"] = 0.0
    (text,) = pm.find_doubts(framework)
    assert "Atoms overlap: the closest are at 0%" in text


@pytest.mark.parametrize("info", [{}, {"doubts": []}, {"min_contact": 1.0}])
def test_framework_of_unknown_origin_is_refused(info):
    """A builder supplies both the minimum contact and a list of doubts."""
    framework = pm.Framework(
        ase.Atoms("H", cell=[9, 9, 9], pbc=True), [], [], info
    )
    with pytest.raises(ValueError, match="does not come from a builder"):
        pm.find_doubts(framework)


def test_nonbonded_hydrogens_can_overlap_inside_one_block():
    """Two C–H tips almost coincide across the cell face of one rigid block."""
    for gap in np.random.default_rng(7).uniform(0.5, 0.7, 8):
        atoms = ase.Atoms(
            "CHHC",
            [(1.1, 0, 0), (0, 0, 0), (15 - gap, 0, 0), (13.9 - gap, 0, 0)],
            cell=[15] * 3,
            pbc=True,
        )
        info = {"doubts": [], "min_contact": 1.0}
        built = pm.Framework(atoms, [[0, 1], [2, 3]], ["S", "S"], info)
        warnings = pm.find_doubts(built)
        assert len(warnings) == 1
        warning = warnings[0]
        assert "overlap" in warning
        assert "H" in warning and "atoms 1 and 2" in warning
        assert f"{gap:.2f} angstrom" in warning
        assert built.info["min_contact"] == 1.0

        atoms.positions[2:] -= [1.0, 0, 0]
        apart = pm.Framework(atoms, [[0, 1], [2, 3]], ["S", "S"], info)
        assert not pm.find_doubts(apart)


def test_molecular_hydrogen_is_not_an_overlap():
    """A short H₂ bond has no competing attachments to heavier atoms."""
    atoms = ase.Atoms("H2", [(0, 0, 0), (0.737, 0, 0)], cell=[15] * 3, pbc=True)
    info = {"doubts": [], "min_contact": 1.0}
    assert not pm.find_doubts(pm.Framework(atoms, [[0, 1]], ["S"], info))
