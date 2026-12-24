"""Framework geometry and the periodic bonds it writes to CIF.

The oracle for a bond is geometric: the written length must equal the
distance between the written coordinates once the second atom is moved
by the written image.
"""

from types import SimpleNamespace

import ase
import numpy as np
import pytest

import pormake
from pormake.framework import Framework

# What Framework needs to write its provenance comments.
NO_PROVENANCE = {
    "topology": SimpleNamespace(node_indices=[], edge_indices=[]),
    "located_bbs": [],
    "relax_obj": 0.0,
    "max_rmsd": 0.0,
    "mean_rmsd": 0.0,
}


def framework(fractional, cell, bonds, wrap=True, pbc=True):
    """Make a carbon framework with the given bonded atom pairs."""
    atoms = ase.Atoms(
        f"C{len(fractional)}",
        scaled_positions=fractional,
        cell=cell,
        pbc=pbc,
    )
    return Framework(
        atoms,
        np.array(bonds).reshape(-1, 2),
        ["S"] * len(bonds),
        NO_PROVENANCE,
        wrap=wrap,
    )


def written_bonds(path):
    """Parse a CIF into ``(i, j, length, image, type)`` rows.

    Also checks each length against the written coordinates.
    """
    lines = path.read_text().splitlines()
    cell = ase.io.read(path).cell
    atom_rows = [
        line.split()
        for line in lines
        if len(line.split()) == 6 and line[0].isalpha()
    ]
    labels = [row[0] for row in atom_rows]
    fractional = np.array([row[2:5] for row in atom_rows], dtype=float)

    bonds = []
    for line in lines[lines.index("_ccdc_geom_bond_type") + 1 :]:
        first, second, length, code, bond_type = line.split()
        image = (
            (0, 0, 0)
            if code == "."
            else tuple(int(digit) - 5 for digit in code[2:])
        )
        i, j = labels.index(first), labels.index(second)
        vector = (fractional[j] + image - fractional[i]) @ cell.array
        assert np.linalg.norm(vector) == pytest.approx(float(length), abs=2e-3)
        bonds.append((i, j, float(length), image, bond_type))
    return bonds


def test_one_atom_bonded_to_three_of_its_images_keeps_all_three(tmp_path):
    """The primitive cubic case: every bond leaves the cell differently."""
    path = tmp_path / "cubic.cif"

    framework([[0.5] * 3], [2.0] * 3, [(0, 0)] * 3).write_cif(path)

    images = {image for *_, image, _ in written_bonds(path)}
    assert images == {(1, 0, 0), (0, 1, 0), (0, 0, 1)}


def test_a_pair_bonded_through_two_images_keeps_both(tmp_path):
    """A two-atom chain closes on itself across the cell boundary."""
    path = tmp_path / "chain.cif"
    atoms = [[0.0, 0.5, 0.5], [0.5, 0.5, 0.5]]

    framework(atoms, [3.0, 9.0, 9.0], [(0, 1), (1, 0)]).write_cif(path)

    (first, second) = written_bonds(path)
    assert first[2] == pytest.approx(1.5, abs=1e-2)
    assert second[2] == pytest.approx(1.5, abs=1e-2)
    # Seen from atom 0 the two bonds reach different copies of atom 1.
    assert first[3] != tuple(-n for n in second[3])


def test_a_bond_listed_twice_in_a_large_cell_stays_one_bond(tmp_path):
    """Some bundled blocks repeat a bond; that adds no periodic bond."""
    path = tmp_path / "repeated.cif"
    atoms = [[0.45, 0.5, 0.5], [0.55, 0.5, 0.5]]

    framework(atoms, [14.0] * 3, [(0, 1), (0, 1)]).write_cif(path)

    (first, second) = written_bonds(path)
    assert first == second
    assert first[2] == pytest.approx(1.4, abs=1e-3)


def test_a_bond_longer_than_six_angstrom_is_written(tmp_path):
    """Badly fitting blocks give long bonds, not a missing file."""
    path = tmp_path / "long.cif"
    atoms = [[0.1, 0.5, 0.5], [0.45, 0.5, 0.5]]

    framework(atoms, [20.0] * 3, [(0, 1)]).write_cif(path)

    assert written_bonds(path) == [(0, 1, 7.0, (0, 0, 0), "S")]


def test_images_refer_to_the_written_coordinates_without_wrapping(tmp_path):
    """``wrap=False`` atoms are written folded, and so are their bonds."""
    path = tmp_path / "unwrapped.cif"
    atoms = [[1.05, 0.5, 0.5], [0.95, 0.5, 0.5]]

    framework(atoms, [10.0] * 3, [(0, 1)], wrap=False).write_cif(path)

    assert written_bonds(path) == [(0, 1, 1.0, (-1, 0, 0), "S")]


def test_wrap_folds_atoms_of_a_non_periodic_input_into_the_cell():
    """``wrap`` promises coordinates inside the cell."""
    folded = framework(
        [[-0.2, 0.5, 0.5], [2.3, 0.5, 0.5]], [10.0] * 3, [], pbc=False
    )

    np.testing.assert_allclose(
        folded.atoms.get_scaled_positions(wrap=False)[:, 0], [0.8, 0.3]
    )


def test_a_failed_write_raises_and_keeps_the_existing_file(tmp_path):
    """A library caller has to learn that nothing was written."""
    path = tmp_path / "kept.cif"
    path.write_text("previous result")
    broken = framework([[0.5] * 3], [5.0] * 3, [(0, 4)])

    with pytest.raises((IndexError, ValueError)):
        broken.write_cif(path)

    assert path.read_text() == "previous result"


def test_writing_into_a_missing_directory_raises(tmp_path):
    """The error names the path instead of being logged and dropped."""
    good = framework([[0.5] * 3], [5.0] * 3, [])

    with pytest.raises(FileNotFoundError):
        good.write_cif(tmp_path / "missing" / "out.cif")


def test_pcu_built_from_a_one_atom_node_has_three_periodic_bonds(tmp_path):
    """The same case end to end through the builder."""
    block = tmp_path / "X6.xyz"
    block.write_text(
        "7\n\nC 0 0 0\n"
        "X 0.75 0 0\nX -0.75 0 0\n"
        "X 0 0.75 0\nX 0 -0.75 0\n"
        "X 0 0 0.75\nX 0 0 -0.75\n"
        "0 1 S\n0 2 S\n0 3 S\n0 4 S\n0 5 S\n0 6 S\n"
    )
    pcu = pormake.Database().get_topo("pcu")
    built = pormake.Builder().build_by_type(
        topology=pcu, node_bbs={0: pormake.BuildingBlock(block)}
    )
    path = tmp_path / "pcu.cif"

    built.write_cif(path)

    images = {image for *_, image, _ in written_bonds(path)}
    assert images == {(1, 0, 0), (0, 1, 0), (0, 0, 1)}
