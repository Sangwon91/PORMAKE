"""Taking HKUST-1 apart again must give back the blocks it was built from."""

from collections import Counter

import pytest

from pormake.experimental.decomposer import (
    MOFDecomposer,
    estimate_atoms_dimension,
)


@pytest.fixture(scope="module")
def hkust1_cif(database, builder, tmp_path_factory):
    """HKUST-1 built from the copper paddle-wheel and the BTC linker."""
    hkust1 = builder.build_by_type(
        topology=database.get_topo("tbo"),
        node_bbs={0: database.get_bb("N10"), 1: database.get_bb("N409")},
    )
    path = tmp_path_factory.mktemp("decomposer") / "HKUST-1.cif"
    hkust1.write_cif(path)
    return path


@pytest.fixture(scope="module")
def decomposer(hkust1_cif):
    """The decomposer after the recommended cleanup."""
    result = MOFDecomposer(hkust1_cif)
    result.cleanup()
    return result


def test_hkust1_gives_its_linkers_and_paddle_wheels(decomposer):
    """One fragment per node of tbo: 32 linkers and 24 paddle-wheels."""
    formulas = Counter(
        atoms.get_chemical_formula() for atoms in decomposer.building_blocks
    )

    assert formulas == {"C6H3X3": 32, "C4Cu2O8X4": 24}


def test_fragments_partition_the_atoms(decomposer):
    """No atom is lost or shared between fragments."""
    indices = [
        i for block in decomposer.building_block_atom_indices for i in block
    ]

    assert sorted(indices) == list(range(len(decomposer.atoms)))


def test_each_edge_of_the_net_is_one_connecting_bond(decomposer):
    """The tbo net has 96 edges, so 96 bonds are cut."""
    assert len(decomposer.building_blocks) == 56
    assert len(decomposer.connecting_bonds) == 96


def test_connecting_bonds_can_be_read_first(hkust1_cif):
    """The properties are computed on demand, in any order."""
    assert len(MOFDecomposer(hkust1_cif).connecting_bonds) == 96


def test_a_fragment_is_a_molecule(decomposer):
    """Undoing the periodic cuts leaves a finite cluster."""
    assert estimate_atoms_dimension(decomposer.building_blocks[0]) == 0
