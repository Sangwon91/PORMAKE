from collections import Counter

import pytest
import spglib


@pytest.fixture(scope="module")
def hkust1(database, builder):
    tbo = database.get_topo("tbo")
    node_bbs = {0: database.get_bb("N10"), 1: database.get_bb("N409")}
    return builder.build_by_type(topology=tbo, node_bbs=node_bbs)


def test_hkust1_atom_count(hkust1):
    assert len(hkust1.atoms) == 624


def test_hkust1_composition(hkust1):
    composition = Counter(hkust1.atoms.get_chemical_symbols())
    assert composition == Counter({"C": 288, "O": 192, "H": 96, "Cu": 48})


def test_hkust1_cell_equals_the_experiment(hkust1):
    a, b, c = hkust1.atoms.cell.cellpar()[:3]
    # Chui et al., Science 1999, 283, 1148.
    assert a == pytest.approx(26.343, rel=1e-2)
    assert b == pytest.approx(26.343, rel=1e-2)
    assert c == pytest.approx(26.343, rel=1e-2)


def test_hkust1_has_the_space_group_of_the_crystal(hkust1):
    """All atoms count, within a thousandth of an angstrom."""
    atoms = hkust1.atoms
    crystal = atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers
    symmetry = spglib.get_symmetry_dataset(crystal, symprec=1e-3)
    assert symmetry.international == "Fm-3m"
    assert len(symmetry.rotations) == 192
