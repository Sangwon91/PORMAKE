"""The CIF writer, checked through what CIF readers parse back."""

import ase.io
import numpy as np
import pytest
from ase.io.cif import parse_cif
from pymatgen.core import Structure

from pormake.platform.cif import Bond, cif_path, write_cif, write_molecule_cif
from pormake.platform.local_structure import LocalStructure

CELL = [[8.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.0, 2.0, 10.0]]
SYMBOLS = ["Zn", "O", "C"]
FRACTIONAL = [[0.1, 0.2, 0.3], [0.25, 0.2, 0.3], [0.9, 0.5, 0.7]]


def bond_rows(path):
    """Return the whitespace-split rows of the bond loop."""
    lines = path.read_text().splitlines()
    start = lines.index("_ccdc_geom_bond_type") + 1
    return [line.split() for line in lines[start:]]


@pytest.fixture
def written(tmp_path):
    """A small triclinic structure with charges, bonds and comments."""
    path = tmp_path / "small.cif"
    write_cif(
        path,
        name="small net",
        cell=CELL,
        symbols=SYMBOLS,
        fractional=FRACTIONAL,
        charges=[1.5, -1.0, 0.25],
        bonds=[Bond(0, 1, 1.2), Bond(1, 2, 2.5, (-1, 0, 1), "A")],
        comments=["first", "second\nthird"],
    )
    return path


def test_ase_reads_back_cell_species_and_positions(written):
    """The structure survives the round trip."""
    atoms = ase.io.read(written)

    np.testing.assert_allclose(
        atoms.cell.cellpar(), ase.cell.Cell(CELL).cellpar(), atol=1e-3
    )
    assert atoms.get_chemical_symbols() == SYMBOLS
    np.testing.assert_allclose(
        atoms.get_scaled_positions(), FRACTIONAL, atol=1e-5
    )


@pytest.mark.parametrize("word", ["#", "_x", "$1", ";", "[a", "loop_", "a'"])
def test_a_bond_type_with_a_special_character_is_read_back(tmp_path, word):
    """In a CIF file, "#" begins a comment, and "_x" is the name of a column."""
    path = tmp_path / "odd.cif"
    write_cif(
        path,
        name="odd",
        cell=CELL,
        symbols=SYMBOLS,
        fractional=FRACTIONAL,
        bonds=[Bond(0, 1, 1.2, type=word), Bond(1, 2, 2.5)],
    )
    info = ase.io.read(path, store_tags=True).info
    assert info["_ccdc_geom_bond_type"] == [word, "S"]


@pytest.mark.parametrize("word", ["T\x00", "σ"])
def test_a_bond_type_that_readers_lose_is_refused(tmp_path, word):
    """pymatgen reads a type outside ASCII as an empty string."""
    path = tmp_path / "bad.cif"
    with pytest.raises(ValueError, match="bond"):
        write_cif(
            path,
            name="bad",
            cell=CELL,
            symbols=SYMBOLS,
            fractional=FRACTIONAL,
            bonds=[Bond(0, 1, 1.2, type=word)],
        )
    assert not path.exists()


def test_pymatgen_reads_back_the_same_composition(written):
    """A second, stricter parser accepts the file."""
    structure = Structure.from_file(written)

    # pymatgen groups the sites by species, so compare without order.
    parsed = {
        (str(site.specie), *np.round(site.frac_coords, 5)) for site in structure
    }
    assert parsed == {
        (symbol, *position)
        for symbol, position in zip(SYMBOLS, FRACTIONAL, strict=True)
    }


def test_bonds_carry_labels_length_image_and_type(written):
    """An image is written as a ``1_pqr`` code around 555."""
    assert bond_rows(written) == [
        ["Zn0", "O1", "1.200", ".", "S"],
        ["O1", "C2", "2.500", "1_456", "A"],
    ]


def test_charges_are_written_per_atom(written):
    """The partial charge is the sixth column of the atom loop."""
    rows = [
        line.split()
        for line in written.read_text().splitlines()
        if line.startswith(("Zn0 ", "O1 ", "C2 "))
    ]

    assert [row[5] for row in rows[:3]] == ["1.50000", "-1.00000", "0.25000"]


def test_every_comment_line_is_prefixed(written):
    """A multi-line comment cannot leak into the CIF body."""
    lines = written.read_text().splitlines()

    assert lines[:4] == ["# first", "# second", "# third", "data_small_net"]


def test_without_charges_or_bonds_the_file_is_still_readable(tmp_path):
    """Charges default to zero and an empty bond loop is left out."""
    path = tmp_path / "bare.cif"

    write_cif(
        path,
        name="bare",
        cell=[5, 5, 5, 90, 90, 90],
        symbols=["C"],
        fractional=[[0.5, 0.5, 0.5]],
    )

    assert "_geom_bond" not in path.read_text()
    assert "C0 C 0.50000 0.50000 0.50000 0.00000" in path.read_text()
    assert len(Structure.from_file(path)) == 1


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"bonds": [Bond(0, 3, 1.0)]}, id="atom-index"),
        pytest.param({"bonds": [Bond(-1, 0, 1.0)]}, id="negative-index"),
        pytest.param({"bonds": [Bond(0, 1, 1.0, (5, 0, 0))]}, id="far-image"),
        pytest.param({"charges": [0.0]}, id="charge-count"),
        pytest.param({"charges": [0.0, float("nan"), 1.0]}, id="no-charge"),
        pytest.param({"symbols": ["C"]}, id="symbol-count"),
    ],
)
def test_inconsistent_input_raises_and_keeps_the_existing_file(
    tmp_path, change
):
    """Nothing is written unless the whole file can be produced."""
    path = tmp_path / "kept.cif"
    path.write_text("previous result")
    arguments = {
        "name": "bad",
        "cell": CELL,
        "symbols": SYMBOLS,
        "fractional": FRACTIONAL,
    } | change

    with pytest.raises(ValueError):
        write_cif(path, **arguments)

    assert path.read_text() == "previous result"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("mof", "mof.cif"),
        ("mof.cif", "mof.cif"),
        ("mof.CIF", "mof.CIF"),
        # Only what is a suffix for sure is taken for one.
        ("MOF-1.5", "MOF-1.5.cif"),
        ("x.v2.dat", "x.v2.dat.cif"),
        ("mof.xyz", "mof.xyz.cif"),
    ],
)
def test_cif_path_enforces_the_suffix(tmp_path, filename, expected):
    """The writers accept names with or without ``.cif``; nothing is lost."""
    assert cif_path(tmp_path / filename) == tmp_path.resolve() / expected


@pytest.mark.parametrize("center", [[0, 0, 0], [-10.0, 4.0, 1.0]])
def test_a_molecule_has_two_angstroms_to_the_walls(tmp_path, center):
    """The two equal masses of chlorine lie 1 Å either side of the center."""
    positions = np.add(center, [[-1, 0, 0], [1, 0, 0]])
    atoms = ase.Atoms("Cl2", positions=positions)
    path = tmp_path / "chlorine.cif"
    write_molecule_cif(path, atoms, [(0, 1)], ["S"])
    cell = ase.io.read(path)
    np.testing.assert_allclose(cell.cell.array, 6 * np.eye(3), atol=1e-8)
    np.testing.assert_allclose(cell.get_center_of_mass(), [3, 3, 3], atol=1e-5)
    # Fractional coordinates are printed to five decimal places.
    assert cell.get_distance(0, 1) == pytest.approx(2, abs=6e-5)


def test_the_center_of_a_slot_has_one_bond_to_each_point(tmp_path):
    """It was bonded to itself as well."""
    slot = LocalStructure([[1, 0, 0], [0, 1, 0], [-1, -1, 0]], [0, 1, 2])
    slot.write_cif(tmp_path / "slot.cif")
    (block,) = parse_cif(str(tmp_path / "slot.cif"))
    ends = block["_geom_bond_atom_site_label_2"]
    assert block["_geom_bond_atom_site_label_1"] == ["He0"] * 3
    assert [label[-1] for label in ends] == ["1", "2", "3"]
