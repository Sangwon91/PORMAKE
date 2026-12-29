"""One arrangement is chosen where atoms have several positions."""

from collections import Counter, defaultdict
from pathlib import Path

import ase
import numpy as np
import pytest
from ase.data import covalent_radii

import pormake as pm
from pormake.decomposer import DecompositionError, disorder
from pormake.decomposer.connecting import _Paths, repeats
from pormake.decomposer.crystal import read_crystal
from pormake.decomposer.positions import Positions
from pormake.decomposer.puzzle import Puzzle
from pormake.decomposer.selection import cost_of, select


@pytest.mark.parametrize("kept", [(False, False), (False, True), (True, True)])
def test_missing_either_site_breaks_a_carbon_chain(kept):
    """Two carbon sites 1.5 Å apart span one period along a."""
    sites = Positions(
        [6, 6],
        [[0, 0, 0], [0.5, 0, 0]],
        np.diag([3, 10, 10]),
        [1, 1],
        [None, None],
        ["C1", "C2"],
        None,
    )
    sites.kept[:] = kept
    assert repeats(sites) == all(kept)


def ring(turn, start=(1.4, 0.0, 0.0), axis_only=False):
    """Return a benzene ring about x, turned about its 1,4 axis."""
    angles = np.radians([0, 60, 120, 180, 240, 300])
    flat = 1.39 * np.column_stack([np.cos(angles), np.sin(angles)])
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    points = [(x, c * y, s * y) for x, y in flat]
    if axis_only:
        points = [points[0], points[3]]
    return np.array(points) + start


def write(path, rows, columns, size=12.0, mirror=False):
    """Write atoms as (label, symbol, position, *columns) to a P1 file.

    With `mirror`, there is a second copy of everything with the opposite y.
    """
    lines = ["data_x"]
    lines += [f"_cell_length_{x} {size}" for x in "abc"]
    lines += [f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")]
    lines += ["loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z"]
    if mirror:
        lines.append("x,4/5-y,z")
    lines.append("loop_")
    tags = ["label", "type_symbol", "fract_x", "fract_y", "fract_z", *columns]
    lines += [f"_atom_site_{tag}" for tag in tags]
    for label, symbol, position, *rest in rows:
        x, y, z = np.asarray(position) / size + 0.4
        lines.append(
            f"{label} {symbol} {x:.5f} {y:.5f} {z:.5f} "
            + " ".join(map(str, rest))
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def disordered_ring(turn, share, labelled):
    """Return a ring of which four atoms have two positions."""
    rows = []
    for k, p in enumerate(ring(0, axis_only=True)):
        rows.append((f"C{k}", "C", p, 1, "."))
    for name, angle, occupancy, group in (
        ("A", 0, share, 1),
        ("B", turn, round(1 - share, 2), 2),
    ):
        for k, p in enumerate(ring(angle)):
            if k not in (0, 3):
                tag = group if labelled else "."
                rows.append((f"C{k}{name}", "C", p, occupancy, tag))
    return rows


def is_ring(crystal):
    """Return whether the atoms make up one ring of six."""
    degrees = np.bincount(crystal.bonds.ravel(), minlength=len(crystal.atoms))
    return len(crystal.graph.whole) == 1 and degrees.tolist() == [2] * 6


def test_groups_of_the_file_decide(tmp_path):
    columns = ["occupancy", "disorder_group"]
    for share, kept in ((0.7, "A"), (0.4, "B")):
        rows = disordered_ring(35, share, labelled=True)
        crystal = read_crystal(write(tmp_path / "a.cif", rows, columns))

        assert is_ring(crystal)
        assert {n[-1] for n in crystal.labels[2:]} == {kept}
        assert sum(entry.count for entry in crystal.set_aside) == 4
        assert not crystal.conflicts


def test_turned_ring_without_groups(tmp_path):
    columns = ["occupancy", "disorder_group"]
    for turn in (25, 40, 60, 75, 90):
        for share in (0.5, 0.7):
            rows = disordered_ring(turn, share, labelled=False)
            crystal = read_crystal(write(tmp_path / "a.cif", rows, columns))

            assert is_ring(crystal), (turn, share)
            assert len({n[-1] for n in crystal.labels[2:]}) == 1, (turn, share)
            assert not crystal.conflicts


@pytest.mark.parametrize("columns", [["occupancy", "disorder_group"], []])
def test_search_that_was_given_up_is_mentioned(tmp_path, monkeypatch, columns):
    rows = [
        row if columns else row[:3] for row in disordered_ring(40, 0.6, False)
    ]
    path = write(tmp_path / "a.cif", rows, columns)
    before = read_crystal(path)
    monkeypatch.setattr(
        disorder, "select", lambda problem: (select(problem)[0], False)
    )
    crystal = read_crystal(path)

    assert not any(
        "stopped after a fixed amount" in text for text in before.warnings
    )
    assert len(crystal.atoms) == len(before.atoms)
    (warning,) = [w for w in crystal.warnings if w not in before.warnings]
    assert "stopped after a fixed amount" in warning
    assert "C1A" in warning


def test_equal_groups_are_named(tmp_path):
    rows = disordered_ring(50, 0.5, labelled=True)
    columns = ["occupancy", "disorder_group"]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, columns))

    assert "have equal occupancies" in crystal.warnings[0]


def test_mixed_metal_site_goes_to_the_more_frequent_one(tmp_path):
    rows = [("Co1", "Co", (0, 0, 0), 0.3), ("Zn1", "Zn", (0, 0, 0), 0.7)]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert crystal.labels == ["Zn1"]
    assert "share a site" in crystal.warnings[0]


def test_atom_listed_twice_is_dropped(tmp_path):
    rows = [("Zn1", "Zn", (0, 0, 0)), ("Zn2", "Zn", (0.02, 0, 0))]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.labels == ["Zn1"]
    assert crystal.set_aside[0].reason == "at the same place as Zn1"


def test_two_oxygen_positions_are_too_close_for_dioxygen(tmp_path):
    # NUSXEG. The two full sites are 0.905 Å apart, both within reach of Zr.
    rows = [
        ("Fe1", "Fe", (4, 0, 0)),
        ("Fe2", "Fe", (5, 0, 0)),
        ("Zr1", "Zr", (0, 0, 0)),
        ("O2", "O", (-0.805, -1.940, -0.440)),
        ("O3", "O", (-0.432, -1.644, 0.329)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.atoms.symbols.count("O") == 1
    assert len(crystal.bonds) == 1
    assert any("O2" in w and "O3" in w for w in crystal.warnings)


def test_split_oxygen_at_samarium(tmp_path):
    # WAPTEP. The two sites are farther apart than in NUSXEG, still only 1.02 Å.
    rows = [
        ("Sm2", "Sm", (0.985, -1.232, -1.615)),
        ("O36", "O", (0, 0, 0)),
        ("O37", "O", (-0.860, 0.290, -0.476)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.atoms.symbols.count("O") == 1
    assert len(crystal.bonds) == 1
    assert any("O36" in w and "O37" in w for w in crystal.warnings)


def test_one_site_overlaps_two_oxygens_on_yttrium(tmp_path):
    # O420 is 1.015 Å from both O19 and O120. The latter two are 1.229 Å
    # apart and can coexist. O420 would hide O19 from Y31.
    rows = [
        ("O19", "O", (0, 0, 0)),
        ("O35", "O", (0, 1.423, 0)),
        ("O120", "O", (-1.065, -0.615, 0)),
        ("O420", "O", (-0.157, -0.957, 0.299)),
        ("Y31", "Y", (-0.021, -1.192, 2.355)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert [entry.label for entry in crystal.set_aside] == ["O420"]
    pairs = [{crystal.labels[i], crystal.labels[j]} for i, j in crystal.bonds]
    assert {"O19", "Y31"} in pairs
    assert {"O19", "O120"} in pairs


def test_split_oxygen_prefers_two_ordinary_zinc_bonds(tmp_path):
    # VOSWIL. O14 is 1.92 and 1.99 Å from the two Zn sites. O15 would
    # shorten the latter to 1.31 Å.
    rows = [
        ("Zn2", "Zn", (-1.241, 0.777, -1.241)),
        ("Zn3", "Zn", (0.424, 1.002, -1.662)),
        ("O14", "O", (0, 0, 0)),
        ("O15", "O", (0.526, 0.762, -0.382)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert [entry.label for entry in crystal.set_aside] == ["O15"]


def positions_of(atoms):
    return Positions(
        atoms.numbers,
        atoms.get_scaled_positions(),
        atoms.cell.array,
        np.ones(len(atoms)),
        [None] * len(atoms),
        list(atoms.symbols),
        None,
    )


def test_short_contact_at_a_bridging_oxygen_has_some_weight():
    # Stretch one Zn–O bond through the whole interval. The ordinary
    # bond to the second Zn contributes the same amount throughout.
    def weight(ratio):
        distance = ratio * (covalent_radii[30] + covalent_radii[8])
        atoms = ase.Atoms(
            "OZn2",
            [(0, 0, 0), (distance, 0, 0), (-1.94, 0, 0)],
            cell=[12] * 3,
            pbc=True,
        )
        return Puzzle(positions_of(atoms), [0]).problem.value[0]

    full = weight(0.8)
    assert full > 0
    assert weight(0.631) < weight(0.675) < weight(0.719) < full
    assert weight(0.675) == pytest.approx(0.75 * full)
    assert weight(0.721) == pytest.approx(full)


@pytest.mark.parametrize(
    "distance, follows_metal",
    [(0.58, True), (0.59, False), (1.16, False), (1.17, True)],
)
def test_only_a_possible_nonmetal_bond_excludes_a_hydride(
    distance, follows_metal
):
    atoms = ase.Atoms(
        "ZrHO",
        [(0, 0, 0), (1.85, 0, 0), (1.85 + distance, 0, 0)],
        cell=[12] * 3,
        pbc=True,
    )
    sites = positions_of(atoms)
    assert sites.follows(1, 0) == follows_metal
    sites.drop(2, "other solvent position chosen")
    assert sites.follows(1, 0)


@pytest.mark.parametrize("length, compatible", [(1.19, False), (1.21, True)])
def test_unusually_close_oxygens_are_not_called_compatible(
    tmp_path, length, compatible
):
    rows = [
        ("O1", "O", (-length / 2, 0, 0)),
        ("O2", "O", (length / 2, 0, 0)),
        ("C1", "C", (0, 0.5, 0)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.labels == ["O1", "O2"]
    ((_, text),) = crystal.conflicts
    assert ("compatible" in text) == compatible
    assert any("dioxygen" in w for w in crystal.warnings) != compatible


def test_an_extra_half_occupied_hydrogen_does_not_establish_water(tmp_path):
    rows = [
        ("O1", "O", (0, 0, 0), 1),
        ("O2", "O", (1.47, 0, 0), 1),
        ("H1", "H", (-0.96, 0, 0), 1),
        ("H2", "H", (0, 0.96, 0), 0.5),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert crystal.atoms.symbols.count("O") == 2
    assert any(
        {crystal.labels[i], crystal.labels[j]} == {"O1", "O2"}
        for i, j in crystal.bonds
    )


@pytest.mark.parametrize("length", [1.21, 1.33, 1.48])
def test_oxygen_bonds_from_dioxygen_to_peroxide(tmp_path, length):
    rows = [("O1", "O", (0, 0, 0)), ("O2", "O", (length, 0, 0))]
    if length == 1.48:
        rows += [("H1", "H", (-0.2, 0.95, 0)), ("H2", "H", (1.68, 0, 0.95))]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert not crystal.set_aside
    assert not crystal.warnings
    assert len(crystal.bonds) == len(rows) - 1


@pytest.mark.parametrize(
    "length, bonded", [(1.08, False), (1.09, True), (1.192, True)]
)
def test_split_sites_and_unusually_short_dioxygen(tmp_path, length, bonded):
    rows = [("O49", "O", (0, 0, 0)), ("O70", "O", (length, 0, 0))]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert len(crystal.bonds) == int(bonded)
    assert bool(crystal.set_aside) != bonded
    assert any(
        "O49" in w and "O70" in w and f"{length:.2f}" in w
        for w in crystal.warnings
    )


@pytest.mark.parametrize("length", [1.68, 1.70, 1.756])
def test_short_axial_bonds_in_uranyl(tmp_path, length):
    rows = [
        ("U1", "U", (0, 0, 0)),
        ("O1", "O", (-length, 0, 0)),
        ("O2", "O", (length, 0, 0)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert len(crystal.bonds) == 2


@pytest.mark.parametrize("length, bonded", [(1.65, False), (1.66, True)])
def test_limit_below_uranyl(tmp_path, length, bonded):
    # 0.63 of the sum of the U and O radii is 1.6506 Å.
    rows = [("U1", "U", (0, 0, 0)), ("O1", "O", (length, 0, 0))]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert bool(len(crystal.bonds)) == bonded
    assert bool(crystal.set_aside) != bonded


@pytest.mark.parametrize(
    "metal, short, long", [("U", 1.76, 2.39), ("V", 1.58, 2.25)]
)
def test_terminal_oxo_is_worth_a_full_bond(tmp_path, metal, short, long):
    rows = [
        (metal + "1", metal, (0, 0, 0), 1),
        ("O1", "O", (short, 0, 0), 0.5),
        ("O2", "O", (np.sqrt(long**2 - 0.8**2), 0.8, 0), 0.5),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert [entry.label for entry in crystal.set_aside] == ["O2"]


def test_uranyl_near_a_counterion(tmp_path):
    # As in ZARQAM, a short U–O bond can also have a long K–O contact.
    # K is 2.91 Å from either site. It cannot distinguish them.
    rows = [
        ("U1", "U", (0, 0, 0), 1),
        ("O1", "O", (1.76, 0, 0), 0.5),
        ("O2", "O", (2.252, 0.8, 0), 0.5),
        ("K1", "K", (4.452, -1.105, 0), 1),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert [entry.label for entry in crystal.set_aside] == ["O2"]


@pytest.mark.parametrize("donor, distance", [("Fe", 1.14), ("H", 1.10)])
def test_a_hydrogen_bond_does_not_split_peroxide(tmp_path, donor, distance):
    # O2 accepts a short or symmetric hydrogen bond from O3. H3 is not
    # evidence that O2 is a water molecule.
    rows = [
        (donor + "1", donor, (-1.85 if donor == "Fe" else -0.96, 0, 0)),
        ("O1", "O", (0, 0, 0)),
        ("O2", "O", (1.47, 0, 0)),
        ("H2", "H", (1.71, 0.93, 0)),
        ("H3", "H", (1.47, -distance, 0)),
        ("O3", "O", (1.47, -2.2, 0)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, [], size=10))

    assert not crystal.set_aside
    assert any(
        {crystal.labels[i], crystal.labels[j]} == {"O1", "O2"}
        for i, j in crystal.bonds
    )


def test_partial_carbon_next_to_two_positions_of_one_oxygen(tmp_path):
    rows = [
        ("C1", "C", (1.2, 0, 0), 0.5),
        ("C2", "C", (2.72, 0, 0), 1),
        ("O1", "O", (0, 0.45, 0), 1),
        ("O2", "O", (0, -0.45, 0), 1),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert "C1" in crystal.labels
    assert crystal.atoms.symbols.count("O") == 1
    assert len(crystal.bonds) == 2


def test_equal_oxygen_sites_in_atoms_do_not_depend_on_input_order():
    atoms = ase.Atoms(
        "O2", positions=[(4, 3, 1), (4, 3, 1.95)], cell=[12] * 3, pbc=True
    )
    forward = read_crystal(atoms)
    backward = read_crystal(atoms[::-1])

    assert len(forward.atoms) == 1
    np.testing.assert_allclose(
        forward.atoms.positions, backward.atoms.positions
    )


def test_a_split_metal_site_cannot_collide_with_oxygen(tmp_path):
    # VIGDIY. Mn4 and Mn10 are 1.47 Å apart. Only Mn4 can coexist with O2.
    rows = [
        ("Mn4", "Mn", (0, 0, 0)),
        ("Mn10", "Mn", (0.779, 0.840, -0.922)),
        ("O2", "O", (0.376, 0.651, -2.113)),
        ("O23", "O", (0.689, -0.878, -2.327)),
        ("O17", "O", (1.002, 2.130, 0.399)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert not {"Mn10", "O2"} <= set(crystal.labels)
    assert crystal.atoms.symbols.count("Mn") == 1
    assert any("Mn10" in text and "O2" in text for _, text in crystal.conflicts)


@pytest.mark.parametrize("split", [False, True])
def test_water_on_a_metal_cannot_hold_another_oxygen(tmp_path, split):
    # GAHSEQ. O37 lies between two water molecules on Pr, 1.30 Å from each.
    rows = [
        ("Pr3", "Pr", (0, 0, 0)),
        ("O9", "O", (1.197, -2.130, -0.508)),
        ("O18", "O", (-1.197, -2.130, 0.508)),
        ("O37", "O", (0, -2.121, 0)),
        ("H30", "H", (1.997, -2.430, -0.097)),
        ("H31", "H", (0.909, -2.774, -1.142)),
        ("H61", "H", (-1.997, -2.430, 0.097)),
        ("H62", "H", (-0.909, -2.774, 1.142)),
    ]
    sites = [
        (*row, 0.5 if split and row[0] in {"H31", "H62"} else 1) for row in rows
    ]
    if split:
        sites += [
            ("H32", "H", (0.85, -2.63, -1.26), 0.5),
            ("H63", "H", (-0.85, -2.63, 1.26), 0.5),
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", sites, ["occupancy"]))

    assert [a.label for a in crystal.set_aside if a.symbol == "O"] == ["O37"]
    assert crystal.atoms.symbols.count("H") == 4
    pr = crystal.labels.index("Pr3")
    assert np.count_nonzero(crystal.bonds == pr) == 2
    assert any("O37" in text for _, text in crystal.conflicts)


@pytest.mark.parametrize("grouped", [False, True])
def test_hydride_beside_a_disordered_solvent(tmp_path, grouped):
    # The minor oxygen site lies 1.05 Å from a terminal hydride. Resolve
    # the solvent both by geometry and by the groups in the file.
    rows = [
        ("Zr1", "Zr", (0, 0, 0), 1, "."),
        ("H1", "H", (1.85, 0, 0), 1, "."),
        ("O1", "O", (3.6, 0, 0), 0.7, 1 if grouped else "."),
        ("O2", "O", (2.9, 0, 0), 0.3, 2 if grouped else "."),
    ]
    path = write(tmp_path / "a.cif", rows, ["occupancy", "disorder_group"])
    crystal = read_crystal(path)

    assert [a.label for a in crystal.set_aside] == ["O2"]
    assert {crystal.labels[i] for i in crystal.bonds[0]} == {"H1", "Zr1"}


def test_hydrogen_on_carbon_is_not_an_alternative_to_an_ion(tmp_path):
    # MOBFIT. Cs1 and Cs2 are alternatives, H8 is 0.97 Å from C10 and
    # 3.05 Å from Cs2. Cs3 also lies within the search radius of C10.
    rows = [
        ("Cs1", "Cs", (-3.600, 1.495, 1.261)),
        ("Cs2", "Cs", (-2.930, 1.839, 1.671)),
        ("Cs3", "Cs", (1.093, 3.416, -1.102)),
        ("C10", "C", (0, 0, 0)),
        ("C11", "C", (0.747, 0.414, 1.263)),
        ("C7", "C", (-0.396, -1.495, -0.023)),
        ("H7", "H", (0.559, 0.188, -0.769)),
        ("H8", "H", (-0.802, 0.539, -0.080)),
        ("O1", "O", (-6.900, 1.495, 1.261)),
        ("O2", "O", (-2.930, 1.839, 5.071)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, [], size=20))

    assert crystal.atoms.symbols.count("H") == 2
    assert crystal.atoms.symbols.count("Cs") == 2
    ((_, text),) = crystal.conflicts
    assert "Cs1" in text and "Cs2" in text and "H8" not in text


def test_hydrogen_of_a_disordered_water_is_not_a_hydride(tmp_path):
    # ZETMES. H6 is 0.85 Å from O10 and 1.98 Å from Cd.
    rows = [
        ("Cd2", "Cd", (1.774, 1.214, -0.806)),
        ("O9", "O", (0, 0, 0)),
        ("O10", "O", (0.482, 0.166, 0.877)),
        ("H3", "H", (0.358, -0.575, 0.514)),
        ("H4", "H", (-0.617, -0.358, -0.446)),
        ("H5", "H", (0.150, -0.726, 0.758)),
        ("H6", "H", (1.309, 0.353, 0.920)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.atoms.symbols.formula.count() == {"Cd": 1, "O": 1, "H": 2}
    assert ("H6" in crystal.labels) == ("O10" in crystal.labels)


def test_split_oxygen_preserves_the_carboxylate(tmp_path):
    # LARPIF. A carbon at C27 would be only 0.94 Å from O3. C1 has
    # normal bonds to O3 and O4, with O17 an alternative to O3.
    rows = [
        ("C1", "C", (0, 0, 0)),
        ("C27", "C", (-0.072, 0.099, -0.624)),
        ("C5", "C", (0.872, -0.995, -0.845)),
        ("O3", "O", (-0.629, 0.850, -0.663)),
        ("O4", "O", (-0.118, -0.036, 1.256)),
        ("O17", "O", (-0.628, 0.795, -1.458)),
        ("O18", "O", (-0.277, 0.211, 0.619)),
        ("Fe2", "Fe", (-1.659, 1.581, 1.176)),
        ("Na2", "Na", (-0.620, 3.188, -1.456)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert {"C1", "O3", "O4"} <= set(crystal.labels)
    assert "O17" not in crystal.labels


def test_disordered_phosphate_has_no_unique_arrangement(tmp_path):
    # KUTBAE. Each phosphorus position can bond to only one of O1 and O50.
    rows = [
        ("P1", "P", (0, 0, 0)),
        ("P15", "P", (-0.044, -0.044, -0.565)),
        ("O7", "O", (-0.957, 0.952, 0.220)),
        ("O56", "O", (-0.996, 0.913, -0.785)),
        ("O1", "O", (-0.351, 0.292, 1.497)),
        ("O50", "O", (-0.336, 0.307, -2.062)),
        ("O5", "O", (1.391, 0.296, -0.265)),
        ("O54", "O", (-0.340, -1.435, -0.300)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.conflicts


def test_hydrogen_goes_with_its_carrier(tmp_path):
    rows = [
        ("C1", "C", (0, 0, 0), 1),
        ("O1A", "O", (1.4, 0, 0), 0.6),
        ("H1A", "H", (1.7, 0.8, 0), 0.6),
        ("O1B", "O", (0, 1.4, 0), 0.4),
        ("H1B", "H", (-0.8, 1.7, 0), 0.4),
        ("O1C", "O", (1.0, 1.0, 0), 0.1),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert crystal.labels[:3] == ["C1", "H1A", "O1A"]
    assert "H1B" not in crystal.labels or "O1B" in crystal.labels


def test_positions_that_match_no_occupancy_are_a_conflict(tmp_path):
    # Four places around an atom, each taken in three of four unit cells, but
    # neighboring ones are too close for two atoms.
    places = [(1.2, 0, 0), (0, 1.2, 0), (-1.2, 0, 0), (0, -1.2, 0)]
    rows = [("C1", "C", (0, 0, 0), 1)]
    rows += [(f"F{k}", "F", p, 0.75) for k, p in enumerate(places)]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert len(crystal.atoms) == 3
    ((atoms, text),) = crystal.conflicts
    assert {crystal.atoms.symbols[i] for i in atoms} == {"F"}
    assert "2 F instead of 3.0" in text


def test_copies_of_a_negative_group_exclude_each_other(tmp_path):
    # A methoxy group on a mirror plane, next to its image. The two carbon atoms
    # are as far apart as if they were bonded.
    rows = [
        ("Zn1", "Zn", (0, 0, 0), 1, "."),
        ("O1", "O", (1.9, 0, 0), 1, "."),
        ("C1", "C", (2.5, 0.75, 1.0), 0.5, -1),
    ]
    columns = ["occupancy", "disorder_group"]
    path = write(tmp_path / "a.cif", rows, columns, mirror=True)

    crystal = read_crystal(path)

    assert sorted(crystal.labels) == ["C1", "O1", "Zn1"]
    assert not crystal.conflicts


def test_three_positions_that_share_their_neighbors(tmp_path):
    # A ring that turns about its axis in steps of 60 degrees, on symmetry
    # elements, so that all positions have the same label.
    rows = [(f"C{k}", "C", p, 1) for k, p in enumerate(ring(0, axis_only=True))]
    for angle in (0, 60, 120):
        rows += [
            ("C9", "C", p, 0.333)
            for k, p in enumerate(ring(angle))
            if k not in (0, 3)
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    assert is_ring(crystal)
    assert not crystal.conflicts
    assert not crystal.warnings


def test_cluster_in_two_orientations(tmp_path):
    # Two tetrahedra of metal atoms that make up a cube.
    corners = np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, 8).T
    rows = [("Zn1", "Zn", 2.2 * corner, 0.5) for corner in corners]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))

    distances = crystal.atoms.get_all_distances()
    assert len(crystal.atoms) == 4
    assert distances[~np.eye(4, dtype=bool)].min() > 3.0
    assert not crystal.conflicts


def test_both_positions_listed_as_if_they_were_always_there(tmp_path):
    rows = [(f"C{k}", "C", p) for k, p in enumerate(ring(0, axis_only=True))]
    for name, angle in (("A", 0), ("B", 40)):
        rows += [
            (f"C{k}{name}", "C", p)
            for k, p in enumerate(ring(angle))
            if k not in (0, 3)
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert is_ring(crystal)
    assert not crystal.conflicts
    (warning,) = crystal.warnings
    assert "4 atoms are only 0.82 to 0.82" in warning


CRYSTALS = Path(__file__).parents[4] / "tests/data/core_mof_2019"


def test_a_linker_in_two_positions_stays_whole():
    # Some of its atoms are 0.55 angstrom from their second position and some 0.97,
    # which is far enough for a short bond.
    parts = pm.decompose(CRYSTALS / "KINMUR.cif")

    # Copper and TCNQF4, C12F4N4, on the net of tetrahedra and squares.
    formula = parts.crystal.atoms.symbols.formula.count()
    assert formula == {"Cu": 2, "C": 24, "F": 8, "N": 8}
    assert parts.net.names[0] == "pts"
    assert not parts.doubts


def test_rings_in_two_positions_stay_closed():
    # Next to a position that is in doubt, atoms seem to have all their neighbors.
    crystal = pm.decompose(CRYSTALS / "QUQQOJ.cif", ambiguous="accept").crystal

    around = defaultdict(list)
    for i, j in crystal.bonds[:, :2]:
        around[i].append(crystal.atoms.symbols[j])
        around[j].append(crystal.atoms.symbols[i])
    beside_nitrogen = [
        sorted(around[i])
        for i in np.flatnonzero(crystal.atoms.symbols == "C")
        if around[i].count("N") == 1 and "H" in around[i]
    ]
    assert beside_nitrogen == [["C", "H", "N"]] * 16


def cage(name, turn, twist, symbols="CCCCCC"):
    """Return three bridges of two atoms between two nitrogen atoms."""
    rows = []
    for k, symbol in enumerate(symbols):
        side = 1 - 2 * (k % 2)
        angle = np.radians(120 * (k // 2) + turn + side * twist)
        place = 1.39 * np.cos(angle), 1.39 * np.sin(angle), 0.77 * side
        rows.append((f"{symbol}{k}{name}", symbol, place))
    return rows


def test_equal_parts_that_do_not_match_atom_by_atom(tmp_path):
    # The cage is twisted to the left in one half of the crystal and to the
    # right in the other. The atoms that are close have different neighbors.
    rows = [("N1", "N", (0, 0, 1.28)), ("N2", "N", (0, 0, -1.28))]
    rows += cage("A", 0, 15) + cage("B", 60, -15)
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.atoms.symbols.formula.count() == {"N": 2, "C": 6}
    degrees = np.bincount(crystal.bonds.ravel()).tolist()
    assert degrees == [2, 2, 2, 2, 2, 2, 3, 3]
    assert not crystal.conflicts
    (warning,) = crystal.warnings
    assert "6 atoms are only 0.72 to 0.72" in warning


def test_parts_with_other_elements_are_a_conflict(tmp_path):
    rows = [("N1", "N", (0, 0, 1.28)), ("N2", "N", (0, 0, -1.28))]
    rows += cage("A", 0, 15) + cage("B", 60, -15, "OCCCCC")
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert len(crystal.conflicts) == 1


def test_parts_are_told_apart_without_their_hashes(tmp_path, equal_hashes):
    test_parts_with_other_elements_are_a_conflict(tmp_path)


def test_positions_that_seem_to_be_bonded_are_found(tmp_path):
    # Two positions of a ring are as far from each other as bonded atoms, but
    # then the atoms on its axis have five neighbors.
    ends = ring(0, axis_only=True)
    rows = [("C1", "C", ends[0]), ("C2", "C", ends[1])]
    rows += [
        ("N1", "N", ends[0] + (1.4, 0, 0)),
        ("N2", "N", ends[1] - (1.4, 0, 0)),
    ]
    for name, angle in (("A", 0), ("B", 70)):
        rows += [
            (f"C{k}{name}", "C", p)
            for k, p in enumerate(ring(angle))
            if k not in (0, 3)
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.atoms.symbols.formula.count() == {"C": 6, "N": 2}
    assert np.bincount(crystal.bonds.ravel()).max() == 3
    assert not crystal.conflicts
    (warning,) = crystal.warnings
    assert "4 atoms are only 1.38 to 1.38" in warning


def test_both_positions_of_a_group_at_one_atom(tmp_path):
    # The carbon atom between them has no second position.
    angles = np.radians(np.arange(0, 360, 60))
    rows = [("C1", "C", (0, 0, 0)), ("C2", "C", (0, 0, -1.5))]
    rows += [
        (f"F{k}", "F", (1.25 * np.cos(a), 1.25 * np.sin(a), 0.45))
        for k, a in enumerate(angles)
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert crystal.atoms.symbols.formula.count() == {"C": 2, "F": 3}
    assert not crystal.conflicts


def test_too_many_neighbors_are_a_conflict_and_stay(tmp_path):
    places = 1.45 * np.array(
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
    )
    rows = [("C1", "C", (0, 0, 0))]
    rows += [
        (f"{symbol}2", symbol, place)
        for symbol, place in zip(
            ["C", "N", "O", "F", "Si"], places, strict=True
        )
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert len(crystal.atoms) == 6
    ((atoms, text),) = crystal.conflicts
    assert atoms == [0]
    assert text.startswith("C1 has 5 neighbors, more than C can have.")


def test_an_atom_on_either_side_of_another_one_is_there_once(tmp_path):
    rows = [("Fe1", "Fe", (0, 0, 0), 1)]
    rows += [
        (f"N{k}", "N", p, 1)
        for k, p in enumerate([(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0)])
    ]
    ends = [("Cl1", "Cl", (0, 0, 2.2)), ("Cl2", "Cl", (0, 0, -2.2))]
    path = tmp_path / "a.cif"
    half = [(*end, 0.5) for end in ends]
    crystal = read_crystal(write(path, rows + half, ["occupancy"]))
    assert crystal.atoms.symbols.count("Cl") == 1
    assert not crystal.conflicts

    # Two that are missing now and then are both there in the others.
    most = [(*end, 0.8) for end in ends]
    crystal = read_crystal(write(path, rows + most, ["occupancy"]))
    assert crystal.atoms.symbols.count("Cl") == 2


def test_two_elements_at_one_place_are_a_conflict(tmp_path):
    rows = [
        ("C1", "C", (0, 0, 0)),
        ("N1", "N", (1.35, 0, 0)),
        ("O1", "O", (1.2, 0.5, 0)),
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    assert len(crystal.atoms) == 2
    assert len(crystal.conflicts) == 1


def test_equal_conflicts_are_described_once(tmp_path):
    rows = []
    for k in range(3):
        rows += [
            (f"C{k}", "C", (0, 0, 3 * k)),
            (f"N{k}", "N", (1.35, 0, 3 * k)),
            (f"O{k}", "O", (1.2, 0.5, 3 * k)),
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))

    ((atoms, text),) = crystal.conflicts
    assert Counter(crystal.atoms.symbols[i] for i in atoms).total() == 3
    assert "3 such places" in text


@pytest.mark.parametrize("turn", [40, 90])
def test_the_order_of_the_lines_does_not_decide(tmp_path, turn):
    rows = disordered_ring(turn, 0.5, labelled=False)
    columns = ["occupancy", "disorder_group"]
    found = []
    for seed in range(6):
        order = np.random.default_rng(seed).permutation(len(rows))
        path = write(tmp_path / "a.cif", [rows[i] for i in order], columns)
        crystal = read_crystal(path)
        found.append((crystal.labels, crystal.atoms.positions.tolist()))

    assert found == found[:1] * len(found)


@pytest.mark.parametrize("neighbor", ["O", "H", "partial"])
def test_a_split_position_still_links_the_metals(tmp_path, neighbor):
    # A chain of zinc atoms and N≡C–C–C–C≡N. Only C2 reaches C3. The
    # alternative C5 avoids a close contact, but would break every chain.
    rows = [
        ("Zn1", "Zn", (0, 0, 0)),
        ("N1", "N", (2, 0, 0)),
        ("C1", "C", (3.14, 0, 0)),
        ("C2", "C", (4.59, 0, 0)),
        ("C3", "C", (6.1, 0, 0)),
        ("C4", "C", (7.6, 0, 0)),
        ("N2", "N", (8.74, 0, 0)),
        ("C5", "C", (4.0, 0.6, 0)),
    ]
    columns = []
    match neighbor:
        case "O":
            rows.append(("O1", "O", (4.59, -1.96, 0)))
        case "H":
            # Too far away to be bonded to C2, too close to stay with it.
            rows += [
                ("H1", "H", (4.59, -1.36, 0)),
                ("C6", "C", (4.59, -2.4, 0)),
            ]
        case "partial":
            # The two alternatives add up to one. The more frequent one
            # would break the chain without leaving a count discrepancy.
            columns = ["occupancy"]
            shares = {"C2": 0.4, "C5": 0.6}
            rows = [(*row, shares.get(row[0], 1.0)) for row in rows]
    path = write(tmp_path / "chain.cif", rows, columns, size=10.74)

    parts = pm.decompose(path, ambiguous="accept")

    assert parts.net.periodicity == 1
    assert "C2" in parts.crystal.labels
    assert "C5" not in parts.crystal.labels
    assert "H1" not in parts.crystal.labels
    assert parts.doubts
    with pytest.raises(DecompositionError, match="does not tell which atoms"):
        pm.decompose(path)


def test_a_molecule_across_a_cell_face_stays_a_molecule(tmp_path):
    # Neither of two oxygen positions can reach the next copy of zinc.
    rows = [
        ("Zn1", "Zn", (0, 0, 0)),
        ("O1", "O", (-1.9, 0, 0)),
        ("N1", "N", (-2, 0.4, 0)),
    ]
    path = write(tmp_path / "finite.cif", rows, [], size=8)

    with pytest.raises(DecompositionError, match="consists of molecules"):
        pm.decompose(path, ambiguous="accept")


@pytest.mark.parametrize("shared_count", [False, True])
def test_when_an_expanded_region_can_share_its_solution(
    monkeypatch, shared_count
):
    # Two positions of each end of a bond. The second pair is just far
    # enough apart to look like another bond. Both positions of the first
    # end then close a triangle, so the choice must include all four.
    first = np.array(
        [(-0.35, 0, 0), (0.35, 0, 0), (-0.55, 1.25, 0), (0.55, 1.25, 0)]
    )
    second = first[::-1] + np.array([5, 0, 0])
    positions = np.vstack((first, second))
    if shared_count:
        # Each fixed atom has both positions of the first end as neighbors.
        # A count for its neighbors does not tell the rest of its surroundings.
        positions = np.vstack((positions, (0, -1.4, 0), (5, -1.4, 0)))
    n = len(positions)
    sizes = []

    def limited(problem):
        sizes.append(len(problem.value))
        return select(problem)[0], False

    monkeypatch.setattr(disorder, "select", limited)
    choice = disorder.choose_arrangement(
        [6] * n,
        (positions / 10) % 1,
        10 * np.eye(3),
        np.ones(n),
        [None] * n,
        [f"C{i}" for i in range(n)],
    )

    assert sizes == ([2, 2, 4, 4] if shared_count else [2, 2, 4])
    assert choice.kept[:4].sum() == 2
    if not shared_count:
        assert np.array_equal(choice.kept[:4], choice.kept[4:][::-1])


def test_only_unequally_occupied_partial_sites_weaken_a_bond():
    """A fully occupied site can bind either alternative of its neighbor."""
    atoms = ase.Atoms("CO", [(0, 0, 0), (1.4, 0, 0)], cell=[10] * 3, pbc=True)
    sites = positions_of(atoms)
    puzzle = Puzzle(sites, [0, 1])
    full = puzzle._gain(0, 1, 1.0)
    assert full > 0
    for shares in [(0.5, 0.5), (0.5, 0.519), (1, 0.3), (0.4, 1)]:
        sites.occupancies[:] = shares
        assert puzzle._gain(0, 1, 1.0) == full
    for shares in [(0.5, 0.521), (0.8, 0.2)]:
        sites.occupancies[:] = shares
        assert 0 < puzzle._gain(0, 1, 1.0) == puzzle._gain(1, 0, 1.0) < full


def test_exactly_one_of_the_alternative_positions_completes_a_site():
    """A missing site costs more than either position, and both cannot stay."""
    atoms = ase.Atoms("O2", [(0, 0, 0), (3, 0, 0)], cell=[12] * 3, pbc=True)
    puzzle = Puzzle(positions_of(atoms), [0, 1])
    problem = puzzle.problem
    one = np.array([True, False])
    neither = np.zeros(2, dtype=bool)
    before = cost_of(problem, one)
    empty = cost_of(problem, neither)
    puzzle.take_one_of_each([[1, 0, 1]])
    assert cost_of(problem, one) == cost_of(problem, ~one) == before
    assert cost_of(problem, neither) > empty
    assert np.isinf(cost_of(problem, ~neither))


@pytest.mark.parametrize("period", [3.0, 9.0])
def test_a_carbon_bridge_can_close_in_another_cell(period):
    """A path returns to the same atom only across a period of the chain."""
    n = 2 if period == 3 else 3
    atoms = ase.Atoms(
        "C" * n,
        [[1.5 * i, 0, 0] for i in range(n)],
        cell=[period, 10, 10],
        pbc=True,
    )
    paths = _Paths(positions_of(atoms), [1])
    ends = [(j, cell) for _, _, _, j, cell in paths._paths_from(0)]
    if n == 2:
        assert len(ends) == 1
        atom, (a, b, c) = ends[0]
        assert (atom, abs(a), b, c) == (0, 1, 0, 0)
    else:
        assert ends == [(2, (0, 0, 0))]


@pytest.mark.parametrize("n", [5, 6, 7, 9])
def test_a_shortened_site_list_counts_only_distinct_names(n):
    """Labels can occur repeatedly among the possible positions of one site."""
    labels = [f"C{k}" for k in range(n)]
    sites = Positions(
        [6] * n,
        np.column_stack([np.arange(n) / n, np.zeros((n, 2))]),
        np.diag([40, 10, 10]),
        np.ones(n),
        [None] * n,
        labels,
        None,
    )
    expected = ", ".join(labels[:6])
    if n > 6:
        expected += f" and {n - 6} more"
    assert sites.names_of([0, 0, *range(n), 1]) == expected


@pytest.mark.parametrize(
    "element, split, molecule",
    [("Cl", 1.45, 1.99), ("Br", 1.60, 2.28), ("I", 1.90, 2.67)],
)
def test_split_halogen_sites_are_not_dihalogen_molecules(
    tmp_path, element, split, molecule
):
    """Two full sites far shorter than a single bond describe only one atom."""
    sites = [(0, 0, 0), (split, 0, 0), (0, 5, 0), (molecule, 5, 0)]
    for order in (range(4), reversed(range(4))):
        rows = [(f"{element}{i}", element, sites[i]) for i in order]
        crystal = read_crystal(write(tmp_path / "halogen.cif", rows, []))
        assert len(crystal.atoms) == 3
        assert sum(entry.count for entry in crystal.set_aside) == 1
        assert np.linalg.norm(crystal.bond_vectors, axis=1) == pytest.approx(
            [molecule], abs=0.001
        )


def test_long_iodine_contact_cannot_displace_the_major_site(tmp_path):
    """A 3.24 Å contact would close a fictitious I–C–I triangle."""
    sites = [
        ("C1", "C", (0, 0, 0), 1),
        ("I1", "I", (2.1, 0, 0), 1),
        ("I2", "I", (-0.4, 2.06, 0), 0.8),
        ("I3", "I", (-1.8, 1.08, 0), 0.2),
    ]
    path = write(tmp_path / "sites.cif", sites, ["occupancy"])
    crystal = read_crystal(path)
    assert set(crystal.labels) == {"C1", "I1", "I2"}
    assert len(crystal.bonds) == 2


def test_nitrile_stays_with_its_ring(tmp_path):
    """The nitrile on a tilted ring must keep its 1.17 Å C–N bond."""
    rows = [
        ("C5", "C", (-1.35, 0, 1.2)),
        ("C6", "C", (-2.05, 0, 0)),
        ("C7", "C", (-1.35, 0, -1.2)),
    ]
    for tag, side in (("A", 1), ("B", -1)):
        rows += [
            ("C1" + tag, "C", (0, side * 0.42, 1.2)),
            ("C2" + tag, "C", (0, side * 0.42, -1.2)),
            ("C3" + tag, "C", (0.7, side * 0.55, 0)),
            ("C4" + tag, "C", (2.11, side * 0.83, 0)),
            ("N" + tag, "N", (3.22, side * 1.22, 0)),
        ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))
    assert crystal.atoms.symbols.formula.count() == {"C": 7, "N": 1}
    assert len(crystal.graph.whole) == 1
    assert (
        len({label[-1] for label in crystal.labels if label[-1] in "AB"}) == 1
    )


@pytest.mark.parametrize("offset", [0, -4])
def test_split_metal_at_an_acetylide(tmp_path, offset):
    """Three nearby silver atoms and a split fourth must not sever C≡C."""
    rows = [
        ("C1", "C", (0, 0, 0)),
        ("C2", "C", (-1.2, 0, 0)),
        ("C3", "C", (-2.65, 0, 0)),
        ("Ag1", "Ag", (0, 2.2, 0)),
        ("Ag2", "Ag", (0, -2.2, 0)),
        ("Ag3", "Ag", (0, 0, 2.2)),
        ("Ag4", "Ag", (0.7, 0, -2.1)),
        ("Ag5", "Ag", (1.5, 0, -1.7)),
    ]
    rows = [
        (label, s, np.mod(np.array(x) + (offset, 0, 0) + 4.8, 12) - 4.8)
        for label, s, x in rows
    ]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))
    assert crystal.atoms.symbols.formula.count() == {"C": 3, "Ag": 4}
    assert len(crystal.graph.whole) == 1


@pytest.mark.parametrize("partial_boron", [False, True])
@pytest.mark.parametrize("zinc", [False, True])
def test_boron_neighbors_alone_do_not_make_a_cage(
    tmp_path, partial_boron, zinc
):
    """A carbon bound to two separate boron atoms has two bonds left."""
    rows = [
        ("C1", "C", (0, 0, 0), 1),
        ("B1", "B", (1.28, 0, 0.9), 1),
        ("B2", "B", (-1.28, 0, 0.9), 1),
    ]
    for k, angle in enumerate(np.radians([-76, 0, 76])):
        point = (0, 1.09 * np.sin(angle), -1.09 * np.cos(angle))
        rows.append((f"H{k}", "H", point, 0.667))
    if zinc:
        rows[3] = ("Zn1", "Zn", (0, -2, -0.5), 1)
    if partial_boron:
        rows.append(("B3", "B", (0, 0.8, 1.4), 0.2))
    crystal = read_crystal(write(tmp_path / "a.cif", rows, ["occupancy"]))
    expected = {"C": 1, "B": 2, "H": 2}
    if zinc:
        expected.update(H=1, Zn=1)
    assert crystal.atoms.symbols.formula.count() == expected
    assert np.count_nonzero(crystal.bonds == crystal.labels.index("C1")) == 4


@pytest.mark.parametrize("symbols", ["BC2H", "OBC"])
def test_boron_alone_does_not_explain_overcoordination(symbols):
    """A square grid is not a boron cage, including across cell faces."""
    points = [(0, 0, 0), (1.5, 0, 0), (0, 1.5, 0), (0, 0, 1.16)]
    atoms = ase.Atoms(
        symbols, points[: len(symbols)], cell=[3, 3, 12], pbc=True
    )
    with pytest.raises(DecompositionError, match="neighbors, more than"):
        pm.decompose(atoms)


def test_boron_can_share_faces_with_two_separated_carbons():
    """In an icosahedron two carbons can be two edges apart on a pentagon."""
    phi = (1 + np.sqrt(5)) / 2
    points = np.array(
        [
            np.roll((0, a, b), shift)
            for shift in range(3)
            for a in (-1, 1)
            for b in (-phi, phi)
        ]
    )
    # The first two vertices share two neighbors but no edge.
    atoms = ase.Atoms("C2B10", 0.86 * points, cell=[12] * 3, pbc=True)
    crystal = read_crystal(atoms)
    assert len(crystal.bonds) == 30
    assert not crystal.warnings
    assert not crystal.conflicts


def test_two_turns_of_a_carborane(tmp_path):
    """Both carbon caps and one complete belt of BH groups must survive."""
    rows = [("C1", "C", (0, 0, 1.8)), ("C2", "C", (0, 0, -1.8))]
    for tag, turn in (("A", 0), ("B", 31)):
        for k in range(8):
            angle = np.radians(45 * k + turn)
            b = np.array(
                [1.28 * np.cos(angle), 1.28 * np.sin(angle), 0.78 * (-1) ** k]
            )
            rows += [(f"B{k}{tag}", "B", b), (f"H{k}{tag}", "H", 1.7 * b)]
    crystal = read_crystal(write(tmp_path / "a.cif", rows, []))
    assert crystal.atoms.symbols.formula.count() == {"B": 8, "C": 2, "H": 8}
    assert len({label[-1] for label in crystal.labels if label[0] != "C"}) == 1


@pytest.mark.parametrize(
    "left,right,base", [(1.237, 1.237, 1.392), (1.130, 1.162, 1.332)]
)
def test_a_short_carbon_triangle_alone_does_not_establish_disorder(
    left, right, base
):
    """A single unusually short side is insufficient to discard a site."""
    x = (left**2 + base**2 - right**2) / (2 * base)
    d = np.sqrt(left**2 - x**2)
    atoms = ase.Atoms(
        "C3",
        [(0, 0, 0), (base, 0, 0), (x, d, 0)],
        cell=[12] * 3,
        pbc=True,
    )
    crystal = read_crystal(atoms)
    assert len(crystal.atoms) == 3
    assert not crystal.set_aside


def test_overlaid_carbon_cannot_hide_a_side_on_pair():
    """Two simultaneous C–C lengths of 1.10 Å cannot close a triangle."""
    atoms = ase.Atoms(
        "MoC3",
        [(0, 1.5, 1.6), (-0.7, 0, 0), (0.7, 0, 0), (0, 0.85, 0)],
        cell=[12] * 3,
        pbc=True,
    )
    crystal = read_crystal(atoms)
    assert crystal.labels == ["Mo0", "C1", "C2"]
    assert crystal.bonds.tolist() == [[0, 1], [0, 2], [1, 2]]
    assert [site.label for site in crystal.set_aside] == ["C3"]
    assert any("C3" in warning for warning in crystal.warnings)
