"""CIF files that leave things out or say them in unusual ways."""

import numpy as np
import pytest
import spglib

from pormake.decomposer.cif_file import read_cif
from pormake.decomposer.crystal import read_crystal
from pormake.decomposer.errors import DecompositionError
from pormake.nets.group_names import name_space_group
from pormake.nets.operations import Operations

CELL = """data_{name}
_cell_length_a 10.000(1)
_cell_length_b 10.000(1)
_cell_length_c 10.000(1)
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
"""


def write(path, atoms, columns=(), header="", name="test"):
    """Write a CIF file with a cubic cell and return its path."""
    tags = ["label", "fract_x", "fract_y", "fract_z", *columns]
    text = CELL.format(name=name) + header + "\nloop_\n"
    text += "".join(f"_atom_site_{tag}\n" for tag in tags)
    path.write_text(text + "\n".join(atoms) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("symbol", "label", "formula", "expected"),
    [
        ("Cu2+", "M1", "", 29),
        ("Cu", "Cu1", "C6 H6", 29),
        ("D", "D1A", "", 1),
        ("Ho", "Ho1", "", 67),
        (None, "CA1", "C12 H8 Zn", 6),
        (None, "CA1", "C12 H8 Ca", 20),
        (None, "ZN1", "", 30),
        (None, "OW1", "", 8),
        (None, "HO1", "C2 H8 O2", 1),
        (None, "D2", "C2 D8 O2", 1),
        ("?", "N1", "", 7),
        ("O2-", "O1", "", 8),
        ("Zn2+", "Zn1", "", 30),
        ("CL1-", "Cl1", "", 17),
        ("C_R", "C1", "", 6),
        ("C12A", "C12A", "", 6),
        ("OW", "O1", "", 8),
        (None, "C12A", "", 6),
        (None, "CB", "C12 H8 Zn", 6),
        (None, "DW1", "C2 D8 O2", 1),
        # Superheavy elements are in no crystal.
        (None, "CN1", "C12 H8 N2 Zn", 6),
    ],
)
def test_element_of_an_atom(tmp_path, symbol, label, formula, expected):
    columns = ["type_symbol"] if symbol else []
    path = write(
        tmp_path / "a.cif",
        [f"{label} 0.1 0.2 0.3 {symbol or ''}"],
        columns,
        f"_chemical_formula_sum '{formula or '?'}'",
    )

    assert [s.number for s in read_cif(path).sites] == [expected]


@pytest.mark.parametrize(
    ("symbol", "label", "formula"),
    [
        ("Wat", "OW1", ""),
        ("Du", "Du1", ""),
        ("Cg", "Cg1", "C12 H8 Zn"),
        (None, "Du1", ""),
        (None, "Du1", "C12 H8 Zn"),
        (None, "DUM1", ""),
        (None, "Wat1", "C12 H8 O2 Zn"),
        (None, "X1", ""),
    ],
)
def test_what_names_no_element_is_no_atom(tmp_path, symbol, label, formula):
    columns = ["type_symbol"] if symbol else []
    path = write(
        tmp_path / "a.cif",
        [
            f"C1 0.5 0.5 0.5 {'C' if symbol else ''}",
            f"{label} 0.1 0.2 0.3 {symbol or ''}",
        ],
        columns,
        f"_chemical_formula_sum '{formula or '?'}'",
    )
    content = read_cif(path)

    assert [site.label for site in content.sites] == ["C1"]
    ((name, reason),) = content.skipped
    assert name == label
    assert "is not an element" in reason
    assert any(label in note for note in content.notes)


def test_columns_of_different_lengths_are_refused(tmp_path):
    path = write(tmp_path / "a.cif", ["C1 0 0 0", "C2 0.5 0 0"])
    text = path.read_text().replace("_atom_site_label\n", "")
    text = text.replace("C1 ", "").replace("C2 ", "")
    path.write_text(text + "loop_\n_atom_site_label\nC1\n")

    with pytest.raises(DecompositionError, match="but 1 labels"):
        read_cif(path)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("C2 0.5 0.5", "4 columns, but 7 values at .*'C2'"),
        ("C2 0.5 0.5 0.5 1.0", "4 columns, but 5 values at .*'C2'"),
        ("C2 0.5 abc 0.5", "gives 'abc' as a coordinate of C2"),
        ("C2 0.5 1/3 0.5", "gives '1/3' as a coordinate of C2"),
        ("C2 0.5 1e400 0.5", "gives inf as a coordinate of C2"),
    ],
)
def test_a_damaged_line_of_the_atom_list_is_refused(tmp_path, line, message):
    """The atom was left out, with the next one if the line was too short."""
    path = write(tmp_path / "a.cif", ["C1 0.1 0.1 0.1", line, "C3 0.9 0.9 0.9"])
    with pytest.raises(DecompositionError, match=message):
        read_cif(path)


def test_a_damaged_line_of_the_bond_list_is_refused(tmp_path):
    """Only a list with types is used, so any other may be damaged."""
    path = write(tmp_path / "a.cif", ["C1 0.1 0.1 0.1", "C2 0.2 0.1 0.1"])
    atoms = path.read_text(encoding="utf-8")
    tags = ["_geom_bond_atom_site_label_1", "_geom_bond_atom_site_label_2"]
    rows = "C1 C2 1.0 S\nC1 C2 S\nC1 C2 1.0 S\n"
    for more, refused in (
        (["_geom_bond_distance", "_ccdc_geom_bond_type"], True),
        (["_geom_bond_distance", "_geom_bond_publ_flag"], False),
    ):
        table = "\n".join(["loop_", *tags, *more])
        # The atom table and both bond tables all have four columns.
        path.write_text(f"{atoms}\n{table}\n{rows}", encoding="utf-8")
        if refused:
            with pytest.raises(DecompositionError, match="4 columns, but 7"):
                read_cif(path)
        else:
            assert len(read_cif(path).sites) == 2


@pytest.mark.parametrize("value", ["0.5(1)", ".5", "5e-1", "+0.50(12)", "0.5("])
def test_numbers_as_programs_write_them(tmp_path, value):
    """With an uncertainty, without a zero, or with an exponent."""
    path = write(tmp_path / "a.cif", [f"C1 {value} 0.1 0.1"])
    (site,) = read_cif(path).sites
    assert site.position == (0.5, 0.1, 0.1)


def test_more_operations_than_any_space_group_are_refused(tmp_path):
    lines = "".join(f"'x+{k}/1000,y,z'\n" for k in range(193))
    header = "loop_\n_symmetry_equiv_pos_as_xyz\n" + lines
    path = write(tmp_path / "a.cif", ["C1 0 0 0"], header=header)

    with pytest.raises(DecompositionError, match="193 symmetry operations"):
        read_cif(path)


def test_operations_that_are_repeated_count_once(tmp_path):
    lines = "'x,y,z'\n'-x,-y,-z'\n" * 200
    header = "loop_\n_symmetry_equiv_pos_as_xyz\n" + lines
    path = write(tmp_path / "a.cif", ["C1 0.1 0 0"], header=header)

    assert len(read_crystal(path).atoms) == 2


def test_more_atoms_than_can_be_handled_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr("pormake.decomposer.cif_file._MAX_POSITIONS", 100)
    path = write(
        tmp_path / "a.cif",
        ["C1 0.1 0.2 0.3"],
        header="_symmetry_space_group_name_H-M 'F m -3 m'",
    )

    with pytest.raises(DecompositionError, match="192 positions"):
        read_cif(path)


def test_what_is_no_atom_is_listed_with_the_reason(tmp_path):
    path = write(
        tmp_path / "a.cif",
        [
            "C1 0.1 0.1 0.1 C 1 d",
            "Q1 0.5 0.5 0.5 ? 1 d",
            "C2 ? ? ? C 1 d",
            "C3 0.3 0.3 0.3 C 1 dum",
            "C4 0.7 0.7 0.7 C 0 d",
        ],
        ["type_symbol", "occupancy", "calc_flag"],
    )
    content = read_cif(path)

    assert [site.label for site in content.sites] == ["C1"]
    labels, reasons = zip(*content.skipped, strict=True)
    assert labels == ("C2", "C3", "C4", "Q1")
    assert reasons[2] == "its occupancy is zero"


@pytest.mark.parametrize(
    "value", ["nan", "-inf", "1e999", "1/2", "0.5junk", "-1.00", "-0.02(3)"]
)
def test_invalid_occupancy_is_not_full_occupancy(tmp_path, value):
    path = write(tmp_path / "a.cif", [f"Ni1 0 0 0 {value}"], ["occupancy"])
    with pytest.raises(DecompositionError, match=r"a.cif.*occupancy of Ni1"):
        read_cif(path)


def test_one_occupancy_cannot_describe_two_sites(tmp_path):
    path = write(tmp_path / "a.cif", ["Ni1 0 0 0", "Ni2 0.5 0 0"])
    path.write_text(path.read_text() + "loop_\n_atom_site_occupancy\n0.25\n")
    with pytest.raises(DecompositionError, match="but 1 occupanc"):
        read_cif(path)


def test_occupancy_with_uncertainty(tmp_path):
    path = write(tmp_path / "a.cif", ["Ni1 0 0 0 0.45(3)"], ["occupancy"])
    assert read_cif(path).sites[0].occupancy == 0.45


def test_an_occupancy_above_one_is_noted(tmp_path):
    """The atom is there once. An error of refinement needs no words."""
    path = write(
        tmp_path / "a.cif",
        ["C1 0 0 0 1.5", "C2 0.3 0 0 1.005", "C3 0.6 0 0 1"],
        ["occupancy"],
    )
    content = read_cif(path)

    assert [site.occupancy for site in content.sites] == [1.0, 1.0, 1.0]
    (note,) = [note for note in content.notes if "above 1" in note]
    assert note.endswith("taken as 1: C1 (1.5).")


@pytest.mark.parametrize("value", [".", "?"])
def test_missing_occupancy_counts_as_one(tmp_path, value):
    path = write(tmp_path / "a.cif", [f"C1 0 0 0 {value}"], ["occupancy"])

    assert read_cif(path).sites[0].occupancy == 1.0


@pytest.mark.parametrize(
    "header",
    [
        "_symmetry_space_group_name_H-M 'F m -3 m'",
        "_space_group_name_H-M_alt 'Fm-3m'",
        "_symmetry_space_group_name_Hall '-F 4 2 3'",
        "_symmetry_Int_Tables_number 225",
        "_space_group_IT_number 225\n_symmetry_space_group_name_H-M ?",
    ],
)
def test_symmetry_given_only_by_name(tmp_path, header):
    path = write(tmp_path / "a.cif", ["Cu1 0.25 0.25 0.1"], header=header)

    assert len(read_crystal(path).atoms) == 48


def test_origin_is_the_one_that_suits_the_atoms(tmp_path):
    # Diamond has its atoms at 0 0 0 with the first origin of F d -3 m and at
    # 1/8 1/8 1/8 with the second one.
    counts = []
    for x in (0, 0.125):
        path = write(
            tmp_path / f"{x}.cif",
            [f"C1 {x} {x} {x}"],
            header="_symmetry_space_group_name_H-M 'F d -3 m'",
        )
        text = path.read_text().replace("10.000(1)", "3.567")
        path.write_text(text)
        crystal = read_crystal(path)
        counts.append(len(crystal.atoms))
        assert len(crystal.bonds) == 16

    assert counts == [8, 8]


CELLS = {
    "triclinic": "10 11 13 80 85 95",
    "monoclinic": "10 11 13 90 95 90",
    "orthorhombic": "10 11 13 90 90 90",
    "tetragonal": "10 10 13 90 90 90",
    "hexagonal": "10 10 13 90 90 120",
    "rhombohedral": "10 10 10 80 80 80",
    "cubic": "10 10 10 90 90 90",
}


def operations_of(path, cell, header):
    """Return what a file with one atom in a general place says about symmetry."""
    tags = ("length_a", "length_b", "length_c")
    tags += ("angle_alpha", "angle_beta", "angle_gamma")
    values = zip(tags, CELLS[cell].split(), strict=True)
    path.write_text(
        "data_a\n"
        + "".join(f"_cell_{tag} {value}\n" for tag, value in values)
        + f"{header}\n"
        + "loop_\n_atom_site_label\n_atom_site_fract_x\n"
        + "_atom_site_fract_y\n_atom_site_fract_z\nC1 0.11 0.13 0.17\n",
        encoding="utf-8",
    )
    return read_cif(path).operations


def as_set(rotations, translations):
    """Return operations as whole numbers, translations in 24ths of a cell."""
    shifts = np.rint(np.asarray(translations) * 24).astype(int) % 24
    rotations = np.rint(rotations).astype(int).reshape(-1, 9)
    return frozenset(map(tuple, np.hstack([rotations, shifts]).tolist()))


def of_spglib(hall):
    """Return the operations of a setting as spglib has them."""
    data = spglib.get_symmetry_from_database(hall)
    return as_set(data["rotations"], data["translations"])


def cell_for(hall):
    """Return the kind of cell that a setting belongs to."""
    group = spglib.get_spacegroup_type(hall)
    if group.choice == "R":
        return "rhombohedral"
    kinds = ("triclinic", "monoclinic", "orthorhombic", "tetragonal")
    kinds += ("hexagonal", "cubic")
    return kinds[np.searchsorted([2, 15, 74, 142, 194], group.number)]


def _marked_settings():
    """Yield names of groups with two origins or two kinds of axes, with their marks."""
    for hall in range(1, 531):
        group = spglib.get_spacegroup_type(hall)
        if group.choice in ("1", "2", "H", "R"):
            yield hall, f"{group.international_full}:{group.choice}"
        if group.choice in ("1", "2"):
            suffix = {"1": "S", "2": "Z"}[group.choice]
            yield hall, f"{group.international_full} {suffix}"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize(("hall", "name"), _marked_settings())
def test_the_mark_of_the_setting_counts(tmp_path, hall, name):
    """An atom in a general place would fit any of them."""
    first, *_ = operations_of(
        tmp_path / "a.cif",
        cell_for(hall),
        f"_space_group_name_H-M_alt '{name}'",
    )
    assert as_set(*first) == of_spglib(hall)
    # The atoms of the file come first, and their copies after.
    assert (first[0][0] == np.eye(3)).all() and not first[1][0].any()


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_all_settings_are_found_by_every_name(tmp_path):
    """Those of spglib, which shares no table with this package."""
    path = tmp_path / "a.cif"
    for hall in range(1, 531):
        group, expected = spglib.get_spacegroup_type(hall), of_spglib(hall)
        names = {group.international_short, group.international_full}
        names.update(group.international.split(" = "))
        symbol, cell = group.hall_symbol, cell_for(hall)
        if cell == "monoclinic":
            # The special axis can be any of the three.
            cell = "orthorhombic"
        [found] = operations_of(
            path, cell, f"_space_group_name_Hall\n;{symbol}\n;"
        )
        assert as_set(*found) == expected, symbol
        for name in names:
            found = operations_of(
                path, cell, f"_space_group_name_H-M_alt '{name}'"
            )
            found = [as_set(*operations) for operations in found]
            assert expected in found, (name, symbol)


@pytest.mark.parametrize(
    ("tag", "name", "cell", "number"),
    [
        # Without blanks, these are the Hall symbols of other groups.
        ("_symmetry_space_group_name_H-M", "P 42", "tetragonal", 77),
        ("_symmetry_space_group_name_Hall", "P 4 2", "tetragonal", 89),
        ("_symmetry_space_group_name_H-M", "P 32", "hexagonal", 145),
        ("_symmetry_space_group_name_Hall", "P 3 2", "hexagonal", 149),
        ("_symmetry_space_group_name_Hall", 'P 3 2"', "hexagonal", 150),
        ("_symmetry_space_group_name_H-M", "P 3 1 2", "hexagonal", 149),
        ("_symmetry_space_group_name_H-M", "P 62", "hexagonal", 171),
        # Names of older editions, and those that programs write.
        ("_symmetry_space_group_name_H-M", "C m c a", "orthorhombic", 64),
        ("_symmetry_space_group_name_H-M", "A b a 2", "orthorhombic", 41),
        ("_symmetry_space_group_name_H-M", "F m 3 m", "cubic", 225),
        ("_symmetry_space_group_name_H-M", "P 21/n", "monoclinic", 14),
        ("_symmetry_space_group_name_H-M", "I 2/a", "monoclinic", 15),
        ("_symmetry_space_group_name_H-M", "R -3 m H", "hexagonal", 166),
        ("_symmetry_space_group_name_H-M", "R3cr", "rhombohedral", 161),
        (
            "_symmetry_space_group_name_H-M",
            "P 21/m 21/c 21/n",
            "orthorhombic",
            62,
        ),
        # A Hermann-Mauguin symbol in the wrong place.
        ("_symmetry_space_group_name_Hall", "F m -3 m", "cubic", 225),
    ],
)
def test_names_that_are_easily_mistaken(tmp_path, tag, name, cell, number):
    path = tmp_path / "a.cif"
    [(rotations, translations)] = operations_of(path, cell, f"{tag} '{name}'")
    _, first = np.unique(rotations, axis=0, return_index=True)
    first = np.sort(first)
    is_shift = (rotations == np.eye(3)).all(axis=(1, 2))
    operations = Operations(
        rotations[first], translations[first], translations[is_shift]
    )
    _, found = name_space_group(read_cif(path).cell, operations)
    assert found == number


def test_the_first_setting_is_the_usual_one(tmp_path):
    """If the cell does not tell the axis and all atoms fit, it is b."""
    first, *others = operations_of(
        tmp_path / "a.cif", "orthorhombic", "_symmetry_space_group_name_H-M P2"
    )
    assert len(others) == 2
    assert first[0].tolist()[1] == np.diag([-1, 1, -1]).tolist()


def test_rhombohedral_axes_are_told_by_the_cell(tmp_path):
    header = "_symmetry_space_group_name_H-M 'R -3 m'"
    path = write(tmp_path / "a.cif", ["C1 0.12 0.68 0.4"], header=header)
    counts = {}
    for gamma, angles in ((120, (90, 90, 120)), (80, (80, 80, 80))):
        text = path.read_text()
        for tag, angle in zip(("alpha", "beta", "gamma"), angles, strict=True):
            text = text.replace(f"{tag} 90", f"{tag} {angle}")
        other = tmp_path / f"{gamma}.cif"
        other.write_text(text)
        counts[gamma] = len(read_crystal(other).atoms)

    assert counts == {120: 36, 80: 12}


def test_no_symmetry_at_all_is_noted(tmp_path):
    crystal = read_crystal(write(tmp_path / "a.cif", ["C1 0.1 0.2 0.3"]))

    assert len(crystal.atoms) == 1
    assert "symmetry" in crystal.notes[0]


@pytest.mark.parametrize("name", ["P 7 7 7", "R", "H", "Z", "S"])
def test_unknown_space_group_is_refused(tmp_path, name):
    """A setting or centering letter by itself specifies no space group."""
    header = f"_symmetry_space_group_name_H-M '{name}'"
    path = write(tmp_path / "a.cif", ["C1 0.1 0.2 0.3"], header=header)

    with pytest.raises(DecompositionError, match="only by name"):
        read_crystal(path)


def test_choice_of_data_block(tmp_path):
    one = write(tmp_path / "a.cif", ["C1 0 0 0"], name="one").read_text()
    two = write(tmp_path / "b.cif", ["N1 0 0 0"], name="two").read_text()
    path = tmp_path / "both.cif"
    path.write_text(one + two)

    first = read_crystal(path)
    assert first.atoms.get_chemical_formula() == "C"
    assert "2 structures" in first.notes[0]
    assert read_crystal(path, block="two").atoms.symbols[0] == "N"
    assert read_crystal(path, block=1).atoms.symbols[0] == "N"
    with pytest.raises(DecompositionError, match="'one', 'two'"):
        read_crystal(path, block="three")


@pytest.mark.parametrize("text", ["", "data_x\n_cell_length_a 3\n", "hello"])
def test_file_without_a_crystal_is_refused(tmp_path, text):
    path = tmp_path / "a.cif"
    path.write_text(text)

    with pytest.raises(DecompositionError, match=r"a\.cif"):
        read_cif(path)


@pytest.mark.parametrize("angles", ["1.5 90 120", "120 120 120", "0 90 90"])
def test_angles_between_which_no_cell_fits_are_refused(tmp_path, angles):
    """ASE stops at them with an assertion."""
    path = write(tmp_path / "a.cif", ["C1 0 0 0"])
    old = ("alpha 90", "beta 90", "gamma 90")
    text = path.read_text()
    for tag, angle in zip(old, angles.split(), strict=True):
        text = text.replace(tag, f"{tag.split()[0]} {angle}")
    path.write_text(text)
    with pytest.raises(DecompositionError, match="has no volume"):
        read_cif(path)


def test_a_cell_in_which_no_atom_has_room_is_refused(tmp_path):
    """One wrong digit in an angle makes the cell this thin."""
    path = write(tmp_path / "a.cif", ["C1 0.2 0.2 0.2"])
    path.write_text(path.read_text().replace("gamma 90", "gamma 2"))
    with pytest.raises(DecompositionError, match=r"no atom of a\.cif can be"):
        read_crystal(path)


def test_atom_near_its_own_copy_is_one_atom(tmp_path):
    header = "loop_\n_symmetry_equiv_pos_as_xyz\n'x,y,z'\n'-x,-y,-z'\n"
    path = write(
        tmp_path / "a.cif",
        ["Zn1 0.004 0 0", "Zn2 0.512 0.5 0.5"],
        header=header,
    )
    crystal = read_crystal(path)

    np.testing.assert_allclose(
        crystal.atoms.get_scaled_positions(), [[0, 0, 0], [0.5] * 3], atol=1e-9
    )
    # A shift below 0.1 Å is rounding, a larger one is worth a word.
    assert [w.split()[0] for w in crystal.warnings] == ["Zn2"]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (
            "# A project\n\nIt has *no* atoms.\n",
            "no line that begins with data_",
        ),
        ("data_x\nthis is no tag\n", "this is no tag"),
        ("data_x\n_tag\n;a text without an end\n", "rules of the format"),
    ],
)
def test_a_file_of_another_format_is_refused_with_a_reason(
    tmp_path, text, reason
):
    path = tmp_path / "README.md"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(DecompositionError, match=reason) as caught:
        read_cif(path)
    assert "README.md" in str(caught.value)


def test_origin_before_an_axis_permutation(tmp_path):
    """In Pncb:2cab the 2 still specifies the second origin of group 50."""
    first, *_ = operations_of(
        tmp_path / "a.cif",
        "orthorhombic",
        "_space_group_name_H-M_alt 'P n c b:2cab'",
    )
    assert as_set(*first) == of_spglib(236)


@pytest.mark.parametrize("group", ["P 1", "P -1"])
@pytest.mark.parametrize(
    ("start", "end", "image"),
    [(".", ".", 0), ("1_455", "1_555", 1), ("1_655", "1_455", -2)],
)
def test_typed_bonds_need_explicit_atoms(tmp_path, group, start, end, image):
    """Subtract the two translations only when symmetry generates no atoms."""
    path = write(
        tmp_path / "bond.cif",
        ["C1 .1 .2 .3", "O1 .2 .2 .3"],
        header=f"_space_group_name_H-M_alt '{group}'",
    )
    with path.open("a") as stream:
        stream.write(f"""loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_site_symmetry_1
_geom_bond_site_symmetry_2
_geom_bond_distance
_ccdc_geom_bond_type
C1 O1 {start} {end} 1.20 D
""")
    expected = [("C1", "O1", (image, 0, 0), 1.2, "D")] if group == "P 1" else []
    assert read_cif(path).bonds == expected


def test_a_damaged_row_in_another_structure_does_not_hide_the_chosen_one(
    tmp_path,
):
    """Warnings from a different data block have no bearing on this atom table."""
    path = write(tmp_path / "two.cif", ["C1 0 0 0", "C2 0 0 0 0"], name="bad")
    first = path.read_text()
    write(path, ["N1 0 0 0"], name="good")
    path.write_text(first + path.read_text())
    assert len(read_cif(path, block="good").sites) == 1


@pytest.mark.parametrize("angle", ["1e400", "wrong", "1/3"])
def test_a_damaged_angle_is_not_a_missing_angle(tmp_path, angle):
    """Only an omitted angle may default to a right angle."""
    path = write(tmp_path / "a.cif", ["C1 0.5 0.5 0.5"])
    path.write_text(path.read_text().replace("alpha 90", f"alpha {angle}"))
    with pytest.raises(DecompositionError, match="cell_angle_alpha"):
        read_cif(path)


def test_a_bond_type_that_no_cif_file_can_hold_is_refused(tmp_path):
    """The refusal comes before the crystal is taken apart."""
    path = write(tmp_path / "a.cif", ["C1 0 0 0", "C2 0.1 0 0"], [])
    path.write_text(
        path.read_text()
        + "loop_\n_geom_bond_atom_site_label_1\n_geom_bond_atom_site_label_2\n"
        "_geom_bond_distance\n_ccdc_geom_bond_type\nC1 C2 1.0 σ\n",
        encoding="utf-8",
    )
    with pytest.raises(DecompositionError, match="between C1 and C2"):
        read_cif(path)
