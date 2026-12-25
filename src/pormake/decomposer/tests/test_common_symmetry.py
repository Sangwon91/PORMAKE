"""Copies of a disordered place are arranged by a subgroup of the crystal.

spglib, which knows nothing of the search, tells how much symmetry is left.
"""

import warnings
from collections import Counter

import numpy as np
import pytest
import spglib
from ase.geometry import cellpar_to_cell
from net_tools import DATA

from pormake.decomposer import common_symmetry
from pormake.decomposer.cif_file import read_cif
from pormake.decomposer.crystal import read_crystal

ZIF_8 = DATA / "crystals" / "ZIF-8.cif"
# Hall numbers of spglib.
P2_M, P21_C, R3 = 57, 81, 433
MONOCLINIC = (9.0, 10.0, 11.0, 90.0, 104.0, 90.0)
HEXAGONAL = (12.0, 12.0, 9.0, 90.0, 90.0, 120.0)


def operations_of(hall):
    """Return the operations of a space group."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        data = spglib.get_symmetry_from_database(hall)
    return data["rotations"], data["translations"]


def write(path, parameters, operations, rows):
    """Write atoms as (label, symbol, fractional position, occupancy, group)."""
    names = [f"length_{x}" for x in "abc"]
    names += [f"angle_{x}" for x in ("alpha", "beta", "gamma")]
    lines = ["data_x"]
    lines += [
        f"_cell_{name} {value:.8f}"
        for name, value in zip(names, parameters, strict=True)
    ]
    lines += ["loop_", "_symmetry_equiv_pos_as_xyz"]
    for rotation, shift in zip(*operations, strict=True):
        parts = [
            "".join(f"{n:+d}{x}" for n, x in zip(row, "xyz", strict=True) if n)
            + f"+{round(t * 24) % 24}/24"
            for row, t in zip(rotation.tolist(), shift, strict=True)
        ]
        lines.append(",".join(parts).replace("1x", "x").replace("1y", "y"))
        lines[-1] = lines[-1].replace("1z", "z")
    lines.append("loop_")
    tags = ["label", "type_symbol", "fract_x", "fract_y", "fract_z"]
    tags += ["occupancy", "disorder_group"]
    lines += [f"_atom_site_{tag}" for tag in tags]
    for label, symbol, position, occupancy, group in rows:
        x, y, z = position
        lines.append(
            f"{label} {symbol} {x:.8f} {y:.8f} {z:.8f} {occupancy} {group}"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def symmetry(atoms):
    """Return the symbol of the space group and its operations per cell."""
    cell = atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers
    data = spglib.get_symmetry_dataset(cell, symprec=0.01)
    return data.international, len(data.rotations)


def without(atoms, symbols):
    """Return a structure without some elements."""
    return atoms[[s not in symbols for s in atoms.symbols]]


def cartesian(parameters, *steps):
    """Return fractional coordinates of points given in angstrom."""
    return np.array(steps) @ np.linalg.inv(cellpar_to_cell(parameters))


def on_mirror(group):
    """Return an O atom on the mirror plane of P2/m, and C on both sides."""
    zn, o, c = cartesian(MONOCLINIC, (0, 0, 0), (1.9, 0, 0), (2.4, 0.6, 1.1))
    return [
        ("Zn1", "Zn", zn, 1, "."),
        ("O1", "O", o, 1, "."),
        ("C1", "C", c, 0.5, group),
    ]


def on_axis(group):
    """Return an N atom on a twofold axis of P2/m, and F on both sides."""
    n, f = cartesian(MONOCLINIC, (0, 3.2, 0), (0.7, 4.3, 0.2))
    half = np.array([0.5, 0, 0.5])
    return [("N1", "N", n + half, 1, "."), ("F1", "F", f + half, 0.5, group)]


def about_center(group, shift):
    """Return a bent molecule that lies on a center of inversion."""
    places = cartesian(
        MONOCLINIC, (1.0, 0, 0.45), (-0.9, 0, 0.45), (-1.9, 0, -1.3)
    )
    return [
        (f"{s}9", s, p + shift, 0.5, group)
        for s, p in zip(("S", "P", "Cl"), places, strict=True)
    ]


@pytest.mark.parametrize("group", [-1, "."])
class TestSmallCrystals:
    """One or two disordered places in groups with few operations."""

    def test_mirror_plane(self, tmp_path, group):
        path = tmp_path / "a.cif"
        write(path, MONOCLINIC, operations_of(P2_M), on_mirror(group))
        atoms = read_crystal(path).atoms

        assert atoms.symbols.formula.count() == {"Zn": 1, "O": 2, "C": 2}
        assert symmetry(without(atoms, "C")) == ("P2/m", 4)
        assert symmetry(atoms)[1] == 2

    def test_twofold_axis(self, tmp_path, group):
        rows = [("Zn1", "Zn", (0, 0, 0), 1, "."), *on_axis(group)]
        path = tmp_path / "a.cif"
        write(path, MONOCLINIC, operations_of(P2_M), rows)
        atoms = read_crystal(path).atoms

        assert atoms.symbols.formula.count() == {"Zn": 1, "N": 2, "F": 2}
        assert symmetry(atoms)[1] == 2

    def test_center_of_inversion(self, tmp_path, group):
        rows = [
            ("Zn1", "Zn", (0.31, 0.12, 0.4), 1, "."),
            *about_center(group, (0, 0, 0)),
        ]
        path = tmp_path / "a.cif"
        write(path, MONOCLINIC, operations_of(P21_C), rows)
        atoms = read_crystal(path).atoms

        assert atoms.symbols.formula.count() == {
            "Zn": 4,
            "S": 2,
            "P": 2,
            "Cl": 2,
        }
        name, order = symmetry(atoms)
        assert order == 2
        assert name in ("P2_1", "Pc")

    def test_threefold_axis(self, tmp_path, group):
        zn, n, o = cartesian(HEXAGONAL, (3, 1, 0.5), (0, 0, 0), (0.6, 0, 1.2))
        rows = [
            ("Zn1", "Zn", zn, 1, "."),
            ("N1", "N", n, 1, "."),
            ("O1", "O", o, 0.3333, group),
        ]
        path = tmp_path / "a.cif"
        write(path, HEXAGONAL, operations_of(R3), rows)
        atoms = read_crystal(path).atoms

        assert atoms.symbols.formula.count() == {"Zn": 9, "N": 3, "O": 3}
        assert symmetry(without(atoms, "O")) == ("R3", 9)
        # P1 with the small cell of R3 would keep as many operations.
        name, order = symmetry(atoms)
        assert order == 3
        assert name in ("P3_1", "P3_2")

    def test_two_places_agree_on_what_both_allow(self, tmp_path, group):
        # Neither the mirror plane nor the axis can stay.
        rows = on_mirror(group) + on_axis(group)
        path = tmp_path / "a.cif"
        write(path, MONOCLINIC, operations_of(P2_M), rows)
        atoms = read_crystal(path).atoms

        assert symmetry(without(atoms, "CF")) == ("P2/m", 4)
        assert symmetry(atoms) == ("P-1", 2)

    def test_two_places_with_nothing_in_common(self, tmp_path, group):
        # The molecule keeps nothing but the plane that the C atoms break.
        rows = on_mirror(group) + about_center(group, (0.5, 0.5, 0.5))
        path = tmp_path / "a.cif"
        write(path, MONOCLINIC, operations_of(P2_M), rows)
        atoms = read_crystal(path).atoms

        assert atoms.symbols.formula.count() == {
            "Zn": 1,
            "O": 2,
            "C": 2,
            "S": 1,
            "P": 1,
            "Cl": 1,
        }
        assert symmetry(atoms)[1] == 1
        assert symmetry(without(atoms, ["C"])) == ("Pm", 2)
        assert symmetry(without(atoms, ["S", "P", "Cl"]))[1] == 2


@pytest.mark.parametrize("groups", [(1, 2), (".", ".")])
def test_the_more_frequent_position_stays(tmp_path, groups):
    more, less = cartesian(MONOCLINIC, (2.4, 0, 1.1), (2.4, 0, -1.1))
    rows = [
        *on_mirror(".")[:2],
        ("C1A", "C", more, 0.7, groups[0]),
        ("C1B", "C", less, 0.3, groups[1]),
    ]
    path = tmp_path / "a.cif"
    write(path, MONOCLINIC, operations_of(P2_M), rows)
    crystal = read_crystal(path)

    assert Counter(crystal.labels) == {"Zn1": 1, "O1": 2, "C1A": 2}
    assert symmetry(crystal.atoms) == ("P2/m", 4)


def test_methyl_groups_of_zif_8():
    crystal = read_crystal(ZIF_8)

    # Zn(C4H5N2)2, twelve times.
    assert crystal.atoms.symbols.formula.count() == {
        "Zn": 12,
        "C": 96,
        "H": 120,
        "N": 48,
    }
    degrees = np.bincount(crystal.bonds.ravel())
    assert set(degrees[crystal.atoms.numbers == 1]) == {1}
    assert symmetry(without(crystal.atoms, "H")) == ("I-43m", 48)
    assert symmetry(crystal.atoms) == ("I23", 24)


def rewrite(path, content, basis, origin, seed):
    """Describe a crystal by another cell and origin, in another order."""
    rng = np.random.default_rng(seed)
    inverse = np.linalg.inv(basis)
    rotations, shifts = content.operations[0]
    turned = np.rint(inverse @ rotations @ basis).astype(int)
    shifts = (shifts + rotations @ origin - origin) @ inverse.T
    # Translations of the old cell can be lattice vectors of the new one.
    found = {}
    for r, t in zip(turned, shifts, strict=True):
        found[r.tobytes(), tuple(np.rint(t * 24).astype(int) % 24)] = r, t
    found = list(found.values())
    found = [found[i] for i in rng.permutation(len(found))]
    cell = basis.T @ content.cell
    lengths = np.linalg.norm(cell, axis=1)
    cosines = (cell @ cell.T) / np.outer(lengths, lengths)
    angles = np.degrees(np.arccos(cosines[[1, 0, 0], [2, 2, 1]]))
    rows = []
    for i in rng.permutation(len(content.sites)):
        site = content.sites[i]
        position = inverse @ (np.array(site.position) - origin)
        group = site.group[1] if site.group else "."
        # Any of the copies can be listed.
        r, t = found[rng.integers(len(found))]
        symbol = {1: "H", 6: "C", 7: "N", 30: "Zn"}[site.number]
        rows.append(
            (site.label, symbol, r @ position + t, site.occupancy, group)
        )
    return write(
        path, [*lengths, *angles], tuple(zip(*found, strict=True)), rows
    )


@pytest.mark.parametrize(
    ("basis", "origin"),
    [
        (np.eye(3), (0, 0, 0)),
        (np.eye(3), (0.25, 0.5, 0.125)),
        # The primitive cell of the body-centered lattice.
        ((np.ones((3, 3)) - 2 * np.eye(3)) / 2, (0, 0, 0)),
        ((np.ones((3, 3)) - 2 * np.eye(3)) / 2, (0.5, 0.25, 0.75)),
    ],
)
def test_the_description_of_zif_8_does_not_matter(tmp_path, basis, origin):
    basis, origin = np.array(basis), np.array(origin)
    content = read_cif(ZIF_8)
    wanted = read_crystal(ZIF_8).atoms
    wanted = wanted[wanted.numbers == 1].get_scaled_positions()
    for seed in range(2):
        path = rewrite(tmp_path / "a.cif", content, basis, origin, seed)
        atoms = read_crystal(path).atoms
        assert symmetry(atoms)[0] == "I23"
        assert len(atoms) == round(276 * np.linalg.det(basis))

        # In the old cell, an operation of the crystal lays one on the other.
        found = atoms[atoms.numbers == 1].get_scaled_positions()
        found = found @ basis.T + origin
        hits = 0
        for r, t in zip(*content.operations[0], strict=True):
            gaps = (found @ r.T + t)[:, None] - wanted
            gaps = np.linalg.norm(gaps - np.rint(gaps), axis=-1)
            hits += gaps.min(axis=1).max() < 1e-4
        assert hits


@pytest.mark.parametrize("limit", ["_MAX_SUBGROUPS", "_MAX_SEARCHES"])
def test_every_place_by_itself_if_the_search_is_given_up(monkeypatch, limit):
    best = read_crystal(ZIF_8)
    monkeypatch.setattr(common_symmetry, limit, 0)
    crystal = read_crystal(ZIF_8)

    assert symmetry(crystal.atoms)[1] < symmetry(best.atoms)[1]
    assert Counter(crystal.labels) == Counter(best.labels)
    assert crystal.warnings == best.warnings


# Operations per cell in the file, and at least so many in the arrangement.
@pytest.mark.parametrize(
    ("name", "full", "left"),
    [("DMA-Zn-formate", 36, 12), ("DUT-148", 192, 24), ("CFA-7", 36, 18)],
)
def test_other_crystals_keep_much_symmetry(name, full, left):
    path = DATA / "crystals" / f"{name}.cif"
    content = read_cif(path)

    assert len(content.operations[0][0]) == full
    assert symmetry(read_crystal(path).atoms)[1] >= left
