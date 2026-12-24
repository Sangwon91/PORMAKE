"""Taking HKUST-1 apart again must give back the blocks it was built from."""

from collections import Counter

import ase
import ase.io
import numpy as np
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


def distances_to_connection_points(fragment):
    """Return how far each X is from the atom it belongs to."""
    is_x = fragment.symbols == "X"
    offsets = fragment.positions[is_x][:, None] - fragment.positions[~is_x]
    return np.linalg.norm(offsets, axis=-1).min(axis=1)


def test_connection_points_in_an_oblique_cell(decomposer, hkust1_cif, tmp_path):
    """The shape of the cell that describes a crystal makes no difference."""
    cubic = ase.io.read(hkust1_cif)
    # The same crystal, described by a sheared cell.
    oblique = cubic.copy()
    oblique.set_cell(np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]]) @ cubic.cell)
    oblique.wrap()
    path = tmp_path / "oblique.cif"
    oblique.write(path)

    def all_distances(fragments):
        return np.sort(
            np.concatenate(
                [distances_to_connection_points(f) for f in fragments]
            )
        )

    expected = all_distances(decomposer.building_blocks)
    assert len(expected) == 2 * 96
    assert all_distances(MOFDecomposer(path).building_blocks) == pytest.approx(
        expected, abs=1e-3
    )


def test_atom_with_two_cut_bonds_gets_two_connection_points(tmp_path):
    """A carbon that joins two clusters is connected on both sides."""
    decomposer = MOFDecomposer.__new__(MOFDecomposer)
    decomposer.X_type = "X"
    decomposer.atoms = ase.Atoms(
        "C3", [[2.0, 5, 5], [3.5, 5, 5], [5.0, 5, 5]], cell=[10] * 3, pbc=True
    )
    decomposer._building_block_atom_indices = [{0}, {1}, {2}]
    decomposer._connecting_bonds = [(0, 1), (1, 2)]
    decomposer.bb_found = True

    middle = decomposer.make_building_block_atoms(1)

    assert middle.get_chemical_formula() == "CX2"
    assert distances_to_connection_points(middle) == pytest.approx(0.75)
