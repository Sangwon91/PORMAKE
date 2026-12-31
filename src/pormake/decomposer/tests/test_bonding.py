"""Bonds from distances, and what must not be taken for a bond."""

import ase
import numpy as np
import pytest

from pormake.decomposer.bonding import find_bonds
from pormake.decomposer.crystal import read_crystal
from pormake.decomposer.listed_bonds import _find_full_atoms

CELL = np.eye(3) * 15.0


def bonded(symbols, positions, cell=CELL):
    """Return the bonds as pairs of symbols with their numbers."""
    found = find_bonds(ase.Atoms(symbols).numbers, positions, cell)
    names = [f"{s}{k}" for k, s in enumerate(ase.Atoms(symbols).symbols)]
    return {(names[i], names[j]) for i, j in found.ends}, found


def test_carbon_behind_a_chelating_carboxylate():
    # La-O 2.5 and La-C 2.9 Å, which is below 1.2 times the radii.
    pairs, _ = bonded(
        "LaOOC", [(0, 0, 0), (2.25, 1.1, 0), (2.25, -1.1, 0), (2.85, 0, 0)]
    )

    assert pairs == {("La0", "O1"), ("La0", "O2"), ("O1", "C3"), ("O2", "C3")}


@pytest.mark.parametrize("fourth", ["C", "O"])
def test_phosphonate_or_phosphate_binds_through_oxygen(fourth):
    """Ba1 around P7 in CEBDOD, and the corresponding phosphate."""
    # The two Ba-O distances are 2.969 and 2.884 angstrom. Their common
    # phosphorus lies at 3.463 angstrom, just inside the distance limit.
    positions = np.array(
        [
            (-0.437842, 0.627445, 3.377770),
            (0, 0, 0),
            (0.925166, -1.123596, -0.428412),
            (-1.238413, -0.484197, 0.743369),
            (0.748056, 1.075560, 0.786925),
            (-0.594081, 0.814902, -1.515307),
        ]
    )
    if fourth == "O":
        positions[5] *= 1.52 / 1.82
    # The oxygen and the metal can lie across different cell faces.
    positions[3] += CELL[0]
    positions[0] -= CELL[1]
    pairs, found = bonded("BaPO3" + fourth, positions)
    assert pairs == {
        ("Ba0", "O3"),
        ("Ba0", "O4"),
        ("P1", "O2"),
        ("P1", "O3"),
        ("P1", "O4"),
        ("P1", fourth + "5"),
    }
    assert not found.contacts


def test_a_phosphine_still_binds_through_phosphorus():
    pairs, _ = bonded(
        "NiPH3",
        [
            (0, 0, 2.2),
            (0, 0, 0),
            (1.3, 0, -0.6),
            (-0.65, 1.13, -0.6),
            (-0.65, -1.13, -0.6),
        ],
    )
    assert pairs == {("Ni0", "P1"), ("P1", "H2"), ("P1", "H3"), ("P1", "H4")}


def test_ring_bonded_with_its_face_keeps_all_bonds():
    angles = 2 * np.pi * np.arange(5) / 5
    ring = [(1.2 * np.cos(a), 1.2 * np.sin(a), 1.66) for a in angles]
    pairs, _ = bonded("FeC5", [(0, 0, 0), *ring])

    assert sum("Fe0" in pair for pair in pairs) == 5


def test_unequal_bonds_to_a_ferrocene_ring():
    # One ring of BUCSEY. Fe-C distances vary from 1.92 to 2.11 Å.
    ring = [
        (-0.747, 0.445, 1.845),
        (-1.318, 1.169, 0.763),
        (-0.281, 1.898, 0.126),
        (0.933, 1.627, 0.814),
        (0.643, 0.728, 1.875),
    ]
    pairs, _ = bonded("FeC5", [(0, 0, 0), *ring])

    assert {("Fe0", f"C{i}") for i in range(1, 6)} <= pairs


def test_copper_beside_an_alkyne_and_beyond_its_end():
    # WAKTOS. The projection of Cu onto the alkyne lies between the carbons.
    alkyne = [(0, 0, 0), (0.849, -0.833, -0.391)]
    pairs, _ = bonded("C2Cu", [*alkyne, (-0.838, -1.447, -1.305)])
    assert {("C0", "Cu2"), ("C1", "Cu2")} <= pairs

    # Moving beyond the first carbon puts the second behind it, although
    # it is still just within the search radius of Cu.
    pairs, _ = bonded("C2Cu", [(0, 0, 0), (1.25, 0, 0), (-0.2, 2, 0)])
    assert pairs == {("C0", "C1"), ("C0", "Cu2")}


@pytest.mark.parametrize(
    "metal, length, cc, angle",
    [
        ("Ti", 2.11, 1.55, 82),
        ("Pt", 2.08, 1.54, 84),
        ("Zr", 2.30, 1.55, 82),
        ("W", 2.16, 1.53, 82),
        ("W", 1.95, 1.37, 82),
    ],
)
def test_no_diagonal_across_a_metallacycle(metal, length, cc, angle):
    # Reflect the first alpha carbon in the metal–beta diagonal.
    m = np.array([length, 0, 0])
    theta = np.radians(angle)
    beta = cc * np.array([np.cos(theta), np.sin(theta), 0])
    diagonal = beta - m
    other = 2 * (m - diagonal * (m @ diagonal) / (diagonal @ diagonal))
    pairs, _ = bonded(metal + "C3", [m, np.zeros(3), beta, other])

    assert {b for a, b in pairs if a == metal + "0"} == {"C1", "C3"}


@pytest.mark.parametrize("ratio, binds", [(1.099, True), (1.101, False)])
def test_unequal_carbon_distances_beside_a_metal(ratio, binds):
    # Move Ti along an alkene. Both projections fall inside the C-C bond.
    length, cc = 2.15, 1.36
    x = (cc**2 + length**2 * (1 - ratio**2)) / (2 * cc)
    y = np.sqrt(length**2 - x**2)
    pairs, _ = bonded("TiC2", [(x, y, 0), (0, 0, 0), (cc, 0, 0)])
    assert (("Ti0", "C2") in pairs) == binds


def test_beta_carbon_of_an_agostic_ethyl_is_not_a_second_donor():
    angle = np.radians(84.6)
    beta = 1.52 * np.array([np.cos(angle), np.sin(angle), 0])
    pairs, _ = bonded("TiC2", [(2.15, 0, 0), (0, 0, 0), beta])
    assert pairs == {("Ti0", "C1"), ("C1", "C2")}


@pytest.mark.parametrize("offset", [-0.02, 0.02])
def test_projection_at_the_end_of_an_acetylide(offset):
    # Both La–C distances are within ten percent even beyond the end.
    pairs, _ = bonded("LaC2", [(offset, 2.8, 0), (0, 0, 0), (1.2, 0, 0)])
    assert (("La0", "C2") in pairs) == (offset > 0)


def _off_center_metal(symbol="K", x=0.10, height=2.35, cc=1.35):
    """The two carbons of a planar ethene share a short edge."""
    y = np.sqrt(0.75)
    return ase.Atoms(
        symbol + "C2H4",
        [
            (x, 0, height),
            (0, 0, 0),
            (cc, 0, 0),
            (-0.5, y, 0),
            (-0.5, -y, 0),
            (cc + 0.5, y, 0),
            (cc + 0.5, -y, 0),
        ],
        cell=CELL,
        pbc=True,
    )


@pytest.mark.parametrize("symbol,height", [("K", 2.35), ("Ca", 2.12)])
def test_off_center_metal_names_the_omitted_contact(symbol, height):
    """The short contact at the far end remains uncertain in any image."""
    atoms = _off_center_metal(symbol, height=height)
    distance = np.hypot(height, 1.25)
    rng = np.random.default_rng(518)
    for _ in range(8):
        order = rng.permutation(len(atoms))
        shifts = rng.integers(-2, 3, (len(atoms), 3))
        moved = atoms.copy()
        moved.positions += shifts @ CELL
        crystal = read_crystal(moved[order])
        m, a, b = np.argsort(order)[:3]
        shell = {(j, shift) for j, shift, _ in crystal.graph.neighbors[m]}
        assert shell == {(a, tuple(shifts[0] - shifts[1]))}
        assert (b, tuple(shifts[1] - shifts[2])) in {
            (j, shift) for j, shift, _ in crystal.graph.neighbors[a]
        }
        assert len(crystal.warnings) == 1
        (warning,) = crystal.warnings
        assert f"{symbol}{m}–C{b}" in warning
        assert f"{distance:.3f} Å" in warning
        assert f"C{a}–C{b}" in warning
        assert "omitted" in warning and "Check" in warning


@pytest.mark.parametrize(
    "x,height,cc,retained",
    [
        (0.675, 2.35, 1.35, {1, 2}),  # Both ends are equally close.
        (-0.1, 2.25, 1.35, {1}),  # The first carbon screens the other.
        (0.1, 2.55, 1.35, {1}),  # The second lies beyond the radius sum.
        (0.1, 2.10, 1.35, {1}),  # The first is too close.
        (0.1, 2.35, 1.53, {1}),  # An ordinary single bond.
    ],
)
def test_no_possible_side_on_contact(x, height, cc, retained):
    """A known pair, a diagonal or a long contact needs no warning."""
    crystal = read_crystal(_off_center_metal("K", x, height, cc))
    assert {j for j, _, _ in crystal.graph.neighbors[0]} == retained
    assert not crystal.warnings


def test_no_possible_side_on_contact_at_saturated_carbon():
    """Four nonmetal neighbors rule out even an unusually short C–C bond."""
    atoms = _off_center_metal()
    atoms += ase.Atoms("H", [(1.35, 0, -1.1)])
    crystal = read_crystal(atoms)
    assert len(crystal.graph.neighbors[2]) == 4
    assert not crystal.warnings


def test_no_possible_side_on_contact_through_an_oxygen():
    """An oxygen on the farther carbon also screens the metal."""
    atoms = _off_center_metal()
    atoms[5].symbol = "O"
    atoms.positions[5] = [1.90, 0, 1.13]
    crystal = read_crystal(atoms)
    assert {j for j, _, _ in crystal.graph.neighbors[0]} == {1, 5}
    assert not crystal.warnings


def test_off_center_metal_needs_the_correct_carbon_image():
    """K sees opposite ends of different molecules across a skew cell."""
    atoms = _off_center_metal(x=-1.55, height=1.80)
    atoms.cell[2] = (-4.54, 0, 3.90)
    crystal = read_crystal(atoms)
    assert {(a, image) for a, image, _ in crystal.graph.neighbors[0]} == {
        (1, (0, 0, 0)),
        (2, (0, 0, 1)),
    }
    assert not crystal.warnings


def test_off_center_metal_respects_a_typed_bond_list(tmp_path):
    """A listed contact needs no inference unless distances are requested."""
    from pormake import Framework

    atoms = _off_center_metal()
    atoms.positions += 4
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    built = Framework(
        atoms,
        np.array(edges),
        ["S"] * len(edges),
        {},
        bond_images=np.zeros((len(edges), 3), dtype=int),
    )
    path = tmp_path / "typed.cif"
    built.write_cif(path)
    for mode in ("auto", "file"):
        crystal = read_crystal(path, bonds=mode)
        assert len(crystal.bonds) == len(edges)
        assert not crystal.warnings
    crystal = read_crystal(path, bonds="distances")
    assert len(crystal.bonds) == len(edges) - 1
    assert any("omitted" in w and "2.662 Å" in w for w in crystal.warnings)


def test_hydrogen_has_one_bond():
    pairs, _ = bonded("OHO", [(0, 0, 0), (1.05, 0, 0), (2.2, 0, 0)])
    assert pairs == {("O0", "H1")}

    pairs, _ = bonded("ZnOH", [(0, 0, 0), (1.9, 0, 0), (1.5, 0.85, 0)])
    assert pairs == {("Zn0", "O1"), ("O1", "H2")}


def test_hydride_between_metal_atoms_keeps_both():
    pairs, _ = bonded("ZrHZr", [(0, 0, 0), (1.7, 0.8, 0), (3.4, 0, 0)])

    assert {("Zr0", "H1"), ("H1", "Zr2")} <= pairs


def test_metal_atoms_of_an_oxide_cluster_are_not_bonded():
    pairs, _ = bonded("ZrOZr", [(0, 0, 0), (1.75, 1.2, 0), (3.5, 0, 0)])
    assert pairs == {("Zr0", "O1"), ("O1", "Zr2")}

    pairs, _ = bonded("CuCu", [(0, 0, 0), (2.63, 0, 0)])
    assert pairs == {("Cu0", "Cu1")}


@pytest.mark.parametrize(
    "metals, donor, distance, is_bond",
    [
        # Ions with a shared donor: sodium, magnesium, and tungsten of an oxide cluster.
        ("NaNa", "O", 3.395, False),
        ("MgMg", "O", 3.06, False),
        ("WW", "O", 3.30, False),
        ("CoNa", "O", 3.10, False),
        ("AlAl", "F", 2.70, False),
        # The bond of a molybdenum(V) oxide dimer, and copper with nothing or a larger
        # atom between.
        ("MoMo", "O", 2.60, True),
        ("CuCu", "", 2.63, True),
        ("CuCu", "I", 2.63, True),
    ],
)
def test_metals_that_share_a_donor(metals, donor, distance, is_bond):
    """What ions share holds them together, unless they are much closer."""
    # The second metal atom lies in the next cell, so that images count as well.
    positions = [(14.0, 5, 5), (distance - 1.0, 5, 5)]
    if donor:
        positions.append((14.0 + distance / 2, 6.4, 5))
    pairs, found = bonded(metals + donor, positions)
    first, second = (
        f"{symbol}{k}" for k, symbol in enumerate(ase.Atoms(metals).symbols)
    )

    assert ((first, second) in pairs) == is_bond
    assert len(pairs) == is_bond + 2 * bool(donor)
    assert not found.contacts


def test_long_contact_is_reported_but_not_that_of_a_chelate():
    _, found = bonded("CuO", [(0, 0, 0), (2.6, 0, 0)])
    assert [(i, j) for i, j, *_ in found.contacts] == [(0, 1)]
    assert len(found.ends) == 0

    symbols = "CuOCO"
    positions = [(0, 0, 0), (1.95, 0, 0), (2.4, 1.2, 0), (1.55, 2.1, 0)]
    _, found = bonded(symbols, positions)
    assert not found.contacts


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_stretched_chain_has_one_contact_per_period(axis):
    """The contacts to the preceding and following cells are the same pair."""
    cell = CELL.copy()
    cell[axis, axis] = 1.85
    _, found = bonded("C", [[0, 0, 0]], cell)
    (contact,) = found.contacts
    i, j, image, distance = contact
    assert i == j == 0
    np.testing.assert_array_equal(image, np.eye(3, dtype=int)[axis])
    assert distance == pytest.approx(1.85)


def test_the_bonds_of_methane_leave_no_open_sites():
    """Only the hydrogen whose bond was omitted can still be added."""
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    atoms = ase.Atoms(
        "CH4", np.vstack([[0, 0, 0], corners * 1.09 / np.sqrt(3)]), cell=CELL
    )
    bonds = [(0, i, (0, 0, 0)) for i in range(1, 5)]
    assert _find_full_atoms(atoms, bonds).all()
    assert _find_full_atoms(atoms, bonds[:-1]).tolist() == [
        False,
        True,
        True,
        True,
        False,
    ]


def test_stretched_bonds_without_metal_atoms_are_reported_once():
    _, found = bonded("CC", [(0, 0, 0), (1.85, 0, 0)])
    assert [(i, j) for i, j, *_ in found.contacts] == [(0, 1)]
    assert len(found.ends) == 0

    _, found = bonded("CC", [(0, 0, 0), (2.2, 0, 0)])
    assert not found.contacts

    # The atoms across a ring of four, and hydrogen atoms of neighbors.
    square = [(0, 0, 0), (1.45, 0, 0), (1.45, 1.45, 0), (0, 1.45, 0)]
    assert not bonded("CCCC", square)[1].contacts
    assert not bonded("CH", [(0, 0, 0), (1.4, 0, 0)])[1].contacts


def test_bonds_through_different_images_are_all_found():
    found = find_bonds([30, 8], [(0, 0, 0), (2.0, 0, 0)], np.diag([4, 15, 15]))

    images = {
        (int(i), int(j), *image)
        for (i, j), image in zip(found.ends, found.images.tolist(), strict=True)
    }
    assert images == {(0, 1, 0, 0, 0), (0, 1, -1, 0, 0)}


def test_atom_bonded_to_its_own_image():
    found = find_bonds([30], [(1.0, 0, 0)], np.diag([2.6, 15, 15]))

    assert found.images.tolist() == [[1, 0, 0]]


def test_bond_vectors_follow_the_images():
    atoms = ase.Atoms("CO", [(0.5, 0, 0), (14.4, 0, 0)], cell=CELL, pbc=True)
    crystal = read_crystal(atoms)

    np.testing.assert_allclose(crystal.bond_vectors, [[-1.1, 0, 0]])


@pytest.mark.parametrize(
    "metal, distance, is_bond",
    [("Cd", 2.65, True), ("Cd", 2.75, False), ("La", 3.4, False)],
)
def test_long_bonds_to_donors(metal, distance, is_bond):
    pairs, found = bonded([metal, "O"], [(0, 0, 0), (distance, 0, 0)])
    assert bool(pairs) == is_bond
    assert bool(found.contacts) != is_bond


def test_bromides_on_one_zinc_are_not_bonded_to_each_other():
    """Both 2.35 Å Zn–Br bonds survive a narrow Br–Zn–Br angle."""
    height = np.sqrt(2.35**2 - 1.4**2)
    pairs, _ = bonded("ZnBr2", [(0, height, 0), (-1.4, 0, 0), (1.4, 0, 0)])
    assert pairs == {("Zn0", "Br1"), ("Zn0", "Br2")}


def test_contact_between_iodine_molecules_is_not_a_covalent_bond():
    """Two I2 molecules touch across a cell face. A triiodide stays intact."""
    pairs, found = bonded(
        "I4", [(1.6, 0, 0), (4.3, 0, 0), (10.7, 0, 0), (13.4, 0, 0)]
    )
    assert pairs == {("I0", "I1"), ("I2", "I3")}
    assert len(found.contacts) == 1
    i, j, image, distance = found.contacts[0]
    assert (i, j, image) == (0, 3, (-1, 0, 0))
    assert distance == pytest.approx(3.2)

    pairs, _ = bonded("I3", [(-2.9, 0, 0), (0, 0, 0), (2.9, 0, 0)])
    assert pairs == {("I0", "I1"), ("I1", "I2")}


def test_projection_alone_does_not_establish_a_long_metal_bond():
    """Only the nearer oxygen lies in ordinary bonding range of Mo."""
    # The projection lies on O–O but the farther oxygen is 2.72 Å away.
    pairs, _ = bonded("MoO2", [(0.17, 2.45, 0), (0, 0, 0), (1.36, 0, 0)])
    assert pairs == {("Mo0", "O1"), ("O1", "O2")}
    # Two equally long contacts still get the usual allowance for donors.
    pairs, _ = bonded("MoO2", [(0.68, 2.61, 0), (0, 0, 0), (1.36, 0, 0)])
    assert pairs == {("Mo0", "O1"), ("Mo0", "O2"), ("O1", "O2")}


@pytest.mark.parametrize(
    "metal,donor,separation,height",
    [("V", "O", 1.4, 1.7), ("Zn", "I", 2.7, 1.9)],
)
def test_unequal_bonds_to_a_side_on_donor_pair(
    metal, donor, separation, height
):
    """Both donors face the metal even if it is nearer one end.

    Translate the second donor by a cell and exchange the ends. The projection
    lies inside the segment for positive offsets and beyond it for negative ones.
    """
    for offset in (0.25, -0.15):
        positions = [
            (offset, height, 0),
            (0, 0, 0),
            (separation - CELL[0, 0], 0, 0),
        ]
        for order in ([0, 1, 2], [2, 0, 1]):
            atoms = ase.Atoms(metal + donor + "2", positions)[order]
            found = find_bonds(atoms.numbers, atoms.positions, CELL)
            bonds = set()
            for (i, j), image in zip(found.ends, found.images, strict=True):
                if order[i] == 0:
                    bonds.add((order[j], *image))
                elif order[j] == 0:
                    bonds.add((order[i], *-image))
            expected = {(1, 0, 0, 0)}
            if offset > 0:
                expected.add((2, 1, 0, 0))
            assert bonds == expected


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 3, 1, 0]])
def test_a_short_metal_carbon_contact_cannot_hide_a_ligand_oxygen(order):
    """The oxygen belongs to another carbon beyond the zinc shell."""
    points = [[0, 0, 0], [1.45, 0, 0], [1.45, 1.40, 0], [1.45, 2.65, 0]]
    atoms = ase.Atoms("ZnCOC", points, cell=CELL, pbc=True)[order]
    atoms.positions[order.index(2)] -= CELL[1]
    found = find_bonds(atoms.numbers, atoms.positions, CELL)
    images = {
        (order[i], order[j]): tuple(step)
        for (i, j), step in zip(found.ends, found.images, strict=True)
    }
    if order.index(0) < order.index(2):
        assert images[0, 2] == (0, 1, 0)
    else:
        assert images[2, 0] == (0, -1, 0)
    crystal = read_crystal(atoms)
    assert any("competing" in w and "Zn" in w for w in crystal.warnings)


def test_a_screened_carbon_cannot_screen_an_oxygen_in_turn():
    """The nearer carbon screens the second one but is far from oxygen."""
    pairs, _ = bonded(
        "MnCCOC",
        [
            (0, 0, 0),
            (1.47, 0, 0),
            (0.90, 1.55, 0),
            (-0.55, 1.8, 0),
            (-1.7, 2.57, 0),
        ],
    )
    assert ("Mn0", "C1") in pairs
    assert ("Mn0", "C2") not in pairs
    assert ("Mn0", "O3") in pairs


@pytest.mark.parametrize("carbon,anchor", [(1.65, True), (1.45, False)])
def test_carbon_can_still_screen_a_distal_oxygen(carbon, anchor):
    """Keep an ordinary Zn–C bond, and require independent support for O."""
    points = [(0, 0, 0), (carbon, 0, 0), (carbon, 1.40, 0)]
    if anchor:
        points.append((carbon, 2.65, 0))
    pairs, _ = bonded("ZnCOC" if anchor else "ZnCO", points)
    assert ("Zn0", "C1") in pairs
    assert ("Zn0", "O2") not in pairs


def test_another_screening_atom_still_excludes_oxygen():
    """An unusually close carbon cannot excuse a second, ordinary blocker."""
    points = [
        (0, 0, 0),
        (1.45, 0, 0),
        (1.45, 1.4, 0),
        (1.45, 2.65, 0),
        (0.1, 1.6, 0),
    ]
    for order in ([0, 1, 2, 3, 4], [0, 4, 2, 3, 1]):
        atoms = ase.Atoms("ZnCOCN", points)[order]
        found = find_bonds(atoms.numbers, atoms.positions, CELL)
        assert [0, 2] not in found.ends.tolist()
        assert not found.competing


@pytest.mark.parametrize("mode", ["auto", "distances"])
def test_a_cif_names_the_competing_contact(tmp_path, mode):
    """The warning refers to the labels the reader can find in the file."""
    path = tmp_path / "ligand.cif"
    path.write_text(
        """data_ligand
_cell_length_a 15
_cell_length_b 15
_cell_length_c 15
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Zn8 Zn 0 0 0
C15 C 0.09667 0 0
O7 O 0.09667 0.09333 0
C28 C 0.09667 0.17667 0
"""
    )
    crystal = read_crystal(path, bonds=mode)
    assert any(
        all(word in w for word in ("Zn8", "O7", "C15", "competing"))
        for w in crystal.warnings
    )


def test_competition_names_the_retained_sites():
    """Duplicate sites can change the indices of all following atoms."""
    atoms = ase.Atoms(
        "ZnZnCOC",
        [[0, 0, 0], [0, 0, 0], [1.45, 0, 0], [1.45, 1.4, 0], [1.45, 2.65, 0]],
        cell=CELL,
        pbc=True,
    )
    crystal = read_crystal(atoms)
    warning = next(s for s in crystal.warnings if "competing" in s)
    assert "O3" in warning and "C2" in warning


@pytest.mark.parametrize(
    "x,dy,keep",
    [
        (1.584, 1.25, False),
        (1.58399, 1.25, True),
        (1.58401, 1.25, False),
        (1.45, 1.6756, True),
        (1.45, 1.67561, False),
        (1.45, 1.67559, True),
    ],
)
def test_oxygen_screening_is_periodic_at_a_cutoff(x, dy, keep):
    """An image change must not flip either inclusive distance boundary."""
    for shift in [0, 1, -1]:
        points = np.array([[0, 0, 0], [x, 0, 0], [x, 1.4, 0], [x, 1.4 + dy, 0]])
        points[1] += shift * CELL[0]
        points[3] += shift * CELL[1]
        pairs, _ = bonded("ZnCOC", points)
        assert (("Zn0", "O2") in pairs) == keep


@pytest.mark.parametrize("case", ["supported", "collision", "listed"])
def test_a_listed_graph_must_also_support_the_added_donor(tmp_path, case):
    """Check both the carbon that blocks and the one that supports oxygen."""
    if case == "listed":
        points = [
            [0, 0, 0],
            [1.47, 0, 0],
            [0.90, 1.55, 0],
            [-0.55, 1.8, 0],
            [-1.7, 2.57, 0],
        ]
        atoms = ase.Atoms("MnCCOC", points, cell=CELL, pbc=True)
        edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]
    else:
        last = [2.75, 0.75, 0] if case == "collision" else [1.45, 2.65, 0]
        points = [[0, 0, 0], [1.45, 0, 0], [1.45, 1.4, 0], last]
        atoms = ase.Atoms("ZnCOC", points, cell=CELL, pbc=True)
        edges = [(0, 1), (1, 2), (1 if case == "collision" else 2, 3)]
    atoms.positions += 4
    path = tmp_path / "typed.cif"
    labels = [f"{s}{i}" for i, s in enumerate(atoms.symbols)]
    atoms.write(path, labels=[labels])
    with path.open("a") as output:
        print(
            """
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_distance
_geom_bond_site_symmetry_2
_ccdc_geom_bond_type""",
            file=output,
        )
        for i, j in edges:
            print(
                labels[i],
                labels[j],
                atoms.get_distance(i, j),
                ". S",
                file=output,
            )
    for mode in ("file", "auto"):
        crystal = read_crystal(path, bonds=mode)
        want = mode == "auto" and case == "supported"
        pairs = {
            frozenset(crystal.atoms.symbols[[i, j]]) for i, j in crystal.bonds
        }
        assert (frozenset([atoms.symbols[0], "O"]) in pairs) == want
        assert any("competing" in w for w in crystal.warnings) == want


@pytest.mark.parametrize(
    "y,keep", [(2.37599, False), (2.376, False), (2.37601, True)]
)
def test_a_carbon_at_the_shell_boundary_is_inside(y, keep):
    """Image roundoff cannot move the anchor outside the candidate shell."""
    for shift in [0, 1, -1, 2]:
        points = [
            [0, 0, 0],
            [1.45, 0, 0],
            [1.2, 1.4, 0],
            [0, y + 15 * shift, 0],
        ]
        pairs, _ = bonded("ZnCOC", points)
        assert (("Zn0", "O2") in pairs) == keep


def test_rejected_oxygen_cannot_separate_metals(tmp_path):
    """A rejected bridge leaves the two zinc atoms close enough to bind."""
    path = tmp_path / "bridge.cif"
    path.write_text("""data_ligand
_cell_length_a 15
_cell_length_b 15
_cell_length_c 15
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Zn8 Zn 0 0 0
C15 C 0.0966666667 0 0
O7 O 0.0966666667 0.0933333333 0
C28 C 0.1833333333 0.024 0
Zn2 Zn 0.03 0.15466666666667 0.06666666666667
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_distance
_geom_bond_site_symmetry_2
_ccdc_geom_bond_type
Zn8 C15 1.450000 . S
C15 O7 1.400000 . S
C15 C28 1.34892550 . S
Zn2 O7 1.687128 . S
""")
    crystal = read_crystal(path)
    pairs = {
        frozenset((crystal.labels[i], crystal.labels[j]))
        for i, j in crystal.bonds
    }
    assert frozenset(["Zn8", "O7"]) not in pairs
    assert frozenset(["Zn8", "Zn2"]) in pairs
