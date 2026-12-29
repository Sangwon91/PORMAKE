"""Framework geometry and the periodic bonds it writes to CIF.

The oracle for a bond is geometric: the written length must equal the
distance between the written coordinates once the second atom is moved
by the written image.
"""

import copy
import itertools
from types import SimpleNamespace

import ase
import ase.io
import numpy as np
import pytest

import pormake
from pormake.assembly.framework import Framework, bond_images_of

# What Framework needs to write its provenance comments.
NO_PROVENANCE = {
    "topology": SimpleNamespace(node_indices=[], edge_indices=[]),
    "located_bbs": [],
    "relax_obj": 0.0,
    "max_rmsd": 0.0,
    "mean_rmsd": 0.0,
}


def framework(fractional, cell, bonds, wrap=True, pbc=True, images=None):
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
        bond_images=images,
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

    # The atom is bonded to its own images, so signs are arbitrary.
    images = {
        tuple(abs(k) for k in image) for *_, image, _ in written_bonds(path)
    }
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


@pytest.mark.parametrize("wrap", [True, False])
def test_given_images_are_written_even_if_another_one_is_nearer(tmp_path, wrap):
    """The builder knows which copy it bonded, distances may not tell."""
    path = tmp_path / "stretched.cif"
    # Atom 1 lies in the cell at -1. The copy bonded to is 7 angstrom away,
    # the nearest one only 3.
    atoms = [[0.1, 0.5, 0.5], [-0.2, 0.5, 0.5]]

    framework(
        atoms, [10.0] * 3, [(0, 1)], wrap=wrap, images=[(1, 0, 0)]
    ).write_cif(path)

    assert written_bonds(path) == [(0, 1, 7.0, (0, 0, 0), "S")]


def test_wrap_changes_no_distance():
    """Folding moves atoms by whole cells, also those next to a face."""
    cell = np.array([[28.0, 0.0, 0.0], [-14.0, 24.0, 0.0], [0.0, 0.0, 200.0]])
    fractional = np.array(
        [
            [0.0004, 0.9995, 0.5],
            [-0.0008, 1.0005, 0.5],
            [2.4, -0.7, 0.0],
            [1.0, -1e-17, 1e-17],
        ]
    )
    pairs = [(0, 1), (1, 2), (2, 3)]
    images = np.array([[0, 0, 0], [-2, 1, 0], [1, 0, 0]])

    def vectors(built):
        i, j = built.bonds.T
        positions = built.atoms.positions
        return positions[j] - positions[i] + built.bond_images @ cell

    loose, folded = (
        framework(fractional, cell, pairs, wrap=wrap, images=images)
        for wrap in (False, True)
    )
    np.testing.assert_allclose(vectors(folded), vectors(loose), atol=1e-9)
    inside = folded.atoms.get_scaled_positions(wrap=False)
    assert inside.min() > -1e-5
    assert inside.max() < 1


def test_atoms_on_a_face_are_written_as_zero_not_one(tmp_path):
    """Programs that expand the file must not see such an atom twice."""
    path = tmp_path / "face.cif"
    framework(
        [[0.9999999, -1e-7, 0.0], [0.1, 0.0, 0.0]], [10.0] * 3, [(0, 1)]
    ).write_cif(path)
    row = next(
        line for line in path.read_text().splitlines() if line.startswith("C0")
    )
    assert row.split()[2:5] == ["0.00000"] * 3
    assert written_bonds(path) == [(0, 1, 1.0, (0, 0, 0), "S")]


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


def test_a_bond_of_two_types_is_refused(tmp_path):
    """Nobody could tell from the file which one is right."""
    given = framework([[0.1] * 3, [0.3, 0.1, 0.1]], [6.0] * 3, [(0, 1), (1, 0)])
    given.bond_types = ["S", "D"]
    path = tmp_path / "two.cif"
    with pytest.raises(ValueError, match="C0 and C1 is listed as S and as D"):
        given.write_cif(path)
    assert not path.exists()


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

    # The atom is bonded to its own images, so signs are arbitrary.
    images = {
        tuple(abs(k) for k in image) for *_, image, _ in written_bonds(path)
    }
    assert images == {(1, 0, 0), (0, 1, 0), (0, 0, 1)}


# Two atoms that are bonded inside the cell and across its upper face along a.
TWICE_BONDED = {
    "fractional": [[0.1, 0.5, 0.5], [0.5, 0.5, 0.5]],
    "cell": [4.0, 10.0, 10.0],
    "bonds": [(0, 1), (0, 1)],
    "images": [(0, 0, 0), (-1, 0, 0)],
}


def bond_lengths(built):
    """Return the length of every bond through the image that it names."""
    i, j = built.bonds.T
    vectors = built.atoms.positions[j] - built.atoms.positions[i]
    vectors = vectors + built.bond_images @ built.atoms.cell.array
    return np.linalg.norm(vectors, axis=1)


def test_bonds_stay_the_same_when_the_atoms_are_folded_with_ase(tmp_path):
    """Relaxation programs return atoms that are moved, shifted and folded."""
    path = tmp_path / "relaxed.cif"
    built = framework(**TWICE_BONDED)
    built.atoms.positions += [2.9, 7.0, -3.0]
    built.atoms.positions[1] += [0.1, 0.0, 0.0]
    built.atoms.wrap()

    np.testing.assert_allclose(bond_lengths(built), [1.7, 2.3])
    built.write_cif(path)
    lengths = [bond[2] for bond in written_bonds(path)]
    assert lengths == pytest.approx([1.7, 2.3])


@pytest.mark.parametrize(
    "reverse", [[True, False], [False, True], [True, True]]
)
def test_reordering_bonds_preserves_their_directed_images(reverse):
    """Reading a bond backwards negates its lattice translation."""
    built = framework(
        [[0.1, 0, 0], [0.8, 0, 0], [0, 0.7, 0]],
        [10.0] * 3,
        [(0, 1), (0, 2)],
        images=[(1, 0, 0), (0, -1, 0)],
    )
    built.bonds = built.bonds[::-1].copy()
    built.bonds[reverse] = built.bonds[reverse, ::-1]
    signs = np.where(reverse, -1, 1)
    expected = np.array([[0, -1, 0], [1, 0, 0]]) * signs[:, None]
    np.testing.assert_array_equal(built.bond_images, expected)
    np.testing.assert_allclose(bond_lengths(built), [np.sqrt(10), 17])


def test_images_follow_a_cell_that_grows():
    built = framework(**TWICE_BONDED)
    built.atoms.set_cell(1.5 * built.atoms.cell.array, scale_atoms=True)
    built.atoms.positions += [4.0, 0.0, 0.0]
    built.atoms.wrap()
    np.testing.assert_allclose(bond_lengths(built), [2.4, 3.6])


@pytest.mark.parametrize("wrap", [True, False])
def test_a_bond_can_be_added(tmp_path, wrap):
    """A new bond reaches the nearest copy, and the others stay."""
    path = tmp_path / "added.cif"
    built = framework(
        [[0.1, 0.5, 0.5], [0.4, 0.5, 0.5], [0.95, 0.5, 0.5]],
        [10.0] * 3,
        [(0, 1), (1, 2)],
        images=[(1, 0, 0), (0, 0, 0)],
        wrap=wrap,
    )
    built.bonds = np.vstack([[2, 0], built.bonds])
    built.bond_types.append("S")

    built.wrap()
    np.testing.assert_allclose(bond_lengths(built), [1.5, 13.0, 5.5])
    built.write_cif(path)
    lengths = [bond[2] for bond in written_bonds(path)]
    assert lengths == pytest.approx([1.5, 13.0, 5.5])


def test_a_bond_can_be_removed_or_turned_round():
    built = framework(
        [[0.1, 0.5, 0.5], [0.4, 0.5, 0.5], [0.95, 0.5, 0.5]],
        [10.0] * 3,
        [(0, 1), (1, 2), (2, 0)],
        images=[(1, 0, 0), (0, 0, 0), (1, 0, 0)],
    )
    built.bonds = np.array([[0, 2], [0, 1]])
    built.bond_types = ["S", "S"]
    np.testing.assert_array_equal(built.bond_images, [[-1, 0, 0], [1, 0, 0]])


def test_removed_atoms_leave_bonds_between_nearest_copies(tmp_path):
    """The numbers of the atoms change, so the old images mean nothing."""
    path = tmp_path / "removed.cif"
    built = framework(
        [[0.5, 0.5, 0.5], [0.95, 0.5, 0.5], [0.1, 0.5, 0.5]],
        [10.0] * 3,
        [(0, 1), (1, 2)],
        images=[(0, 0, 0), (1, 0, 0)],
    )
    del built.atoms[0]
    built.bonds = np.array([[0, 1]])
    built.bond_types = ["S"]
    built.write_cif(path)
    assert written_bonds(path) == [(0, 1, 1.5, (1, 0, 0), "S")]


def test_bond_images_can_be_set():
    built = framework(**TWICE_BONDED)
    built.bonds = built.bonds[1:]
    built.bond_types = ["S"]
    built.bond_images = [(-1, 0, 0)]
    np.testing.assert_allclose(bond_lengths(built), [2.4])
    with pytest.raises(ValueError, match=r"2 bond images .* 1 bond"):
        built.bond_images = [(0, 0, 0), (0, 0, 0)]


def test_moved_atoms_keep_the_bond_that_changed_least():
    """In a slanted cell, the nearest whole numbers are not the nearest translation.

    Every translation of up to three cells is tried here.
    """
    rng = np.random.default_rng(11)
    shifts = np.array([*itertools.product(range(-3, 4), repeat=3)])
    n_far = 0
    for _ in range(60):
        cell = np.diag(rng.uniform(5, 9, 3))
        cell[np.tril_indices(3, -1)] = rng.uniform(-4.5, 4.5, 3)
        before, after = rng.uniform(size=(2, 6, 3))
        pairs = [(0, 1), (2, 3), (4, 5)]
        images = rng.integers(-1, 2, (3, 3))
        moved = framework(before, cell, pairs, wrap=False, images=images)
        vectors = (before[1::2] + images - before[::2]) @ cell
        moved.atoms.set_scaled_positions(after)
        found = moved.bond_images
        for k, vector in enumerate(vectors):
            i, j = pairs[k]
            changes = (after[j] - after[i] + shifts) @ cell - vector
            least = np.linalg.norm(changes, axis=1).min()
            change = (after[j] - after[i] + found[k]) @ cell - vector
            assert np.linalg.norm(change) == pytest.approx(least)
            wanted = np.linalg.solve(cell.T, vector) - (after[j] - after[i])
            n_far += (np.rint(wanted) != found[k]).any()
    # Otherwise this would not test anything.
    assert n_far > 10


@pytest.mark.parametrize("images", [None, [(0, 0, 0), (0, 0, 0)]])
@pytest.mark.parametrize("pair", [(0, 2), (-1, 0)])
def test_bonds_of_atoms_that_do_not_exist_are_refused(tmp_path, images, pair):
    """Someone removed an atom and not its bonds."""
    given = framework(
        [[0.1, 0, 0], [0.3, 0, 0], [0.5, 0, 0]],
        [5, 5, 5],
        [(0, 1), (1, 2)],
        images=images,
    )
    del given.atoms[2]
    given.bonds[1] = pair
    said = "bond 1 joins .* numbered from 0 to 1. After removing atoms"
    with pytest.raises(ValueError, match=said):
        given.write_cif(tmp_path / "x.cif")
    assert not (tmp_path / "x.cif").exists()
    with pytest.raises(ValueError, match=said):
        bond_images_of(given)


def test_atoms_and_cells_without_a_place_are_not_written(tmp_path):
    """A program that failed to relax a structure leaves such numbers."""
    given = framework([[0.1, 0, 0], [0.3, 0, 0]], [5, 5, 5], [(0, 1)])
    lost = copy.deepcopy(given)
    lost.atoms.positions[1, 2] = np.nan
    with pytest.raises(ValueError, match="atom 1 has no position"):
        lost.write_cif(tmp_path / "x.cif")
    given.atoms.set_cell([5, 5, 0])
    with pytest.raises(ValueError, match="cell has no volume"):
        given.write_cif(tmp_path / "x.cif")
    assert not (tmp_path / "x.cif").exists()


def test_an_atom_is_bonded_to_its_copies_only():
    """A bond from an atom to itself has no length."""
    given = framework([[0.1, 0, 0]], [2, 5, 5], [(0, 0)], images=[(1, 0, 0)])
    assert given.bond_images.tolist() == [[1, 0, 0]]
    with pytest.raises(ValueError, match="bond 0 joins atom 0 to itself"):
        given.bond_images = [(0, 0, 0)]


@pytest.mark.parametrize("word", ["T\x00", "S\x7f", "D\x1bX"])
def test_control_characters_cannot_overwrite_a_cif(tmp_path, word):
    path = tmp_path / "types.cif"
    path.write_text("data_previous\n")
    built = framework([[0, 0, 0], [0.2, 0, 0]], [6, 6, 6], [(0, 1)])
    built.bond_types[0] = word
    with pytest.raises(ValueError, match="type of bond 0"):
        built.write_cif(path)
    assert path.read_text() == "data_previous\n"


def test_too_few_bond_types_are_refused(tmp_path):
    path = tmp_path / "types.cif"
    built = framework(**TWICE_BONDED)
    built.bond_types = ["S"]
    with pytest.raises(ValueError, match=r"1 bond type.* 2 bonds"):
        built.write_cif(path)
    assert not path.exists()


def test_a_framework_pickled_by_an_older_version_can_be_written(tmp_path):
    """Version 0.2 knew nothing about images."""
    path = tmp_path / "old.cif"
    old = Framework.__new__(Framework)
    old.__dict__.update(
        atoms=ase.Atoms(
            "C2",
            scaled_positions=[[0.95, 0.5, 0.5], [0.1, 0.5, 0.5]],
            cell=[10.0] * 3,
            pbc=True,
        ),
        bonds=np.array([[0, 1]]),
        bond_types=["S"],
        info=NO_PROVENANCE,
    )
    assert old.bond_images is None
    old.wrap()
    old.write_cif(path)
    assert written_bonds(path) == [(0, 1, 1.5, (1, 0, 0), "S")]


@pytest.mark.parametrize("missing", [["located_bbs"], ["relax_obj"], None])
def test_a_framework_of_unknown_origin_can_be_written(tmp_path, missing):
    """Someone who makes a framework from atoms has nothing to say about it."""
    given = framework([[0.1, 0, 0], [0.3, 0, 0]], [5, 5, 5], [(0, 1)])
    given.info = {
        key: value
        for key, value in NO_PROVENANCE.items()
        if missing is not None and key not in missing
    }
    path = tmp_path / "unknown.cif"
    given.write_cif(path)
    assert len(written_bonds(path)) == 1


def test_the_comments_of_a_file_say_which_block_is_in_which_slot(tmp_path):
    """People read them, so types are plain numbers."""
    database = pormake.Database()
    node, linker = database.get_bb("N16"), database.get_bb("E14")
    built = pormake.Builder().build_by_type(
        database.get_topo("pcu"),
        {0: node},
        {(0, 0): linker},
        max_enlarged_atoms=0,
    )
    built.write_cif(tmp_path / "pcu.cif")
    text = (tmp_path / "pcu.cif").read_text("utf-8")
    assert f"Node 0, Type 0, {node}" in text
    assert f"Edge 3, Type (0, 0), {linker}" in text
