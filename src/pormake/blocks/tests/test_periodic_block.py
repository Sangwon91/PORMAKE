"""The file format of rods and sheets, and how blocks are cut from crystals."""

import logging
import pickle

import ase
import numpy as np
import pytest

from pormake import Builder, BuildingBlock, Locator
from pormake.blocks.periodic_block import PeriodicBlock, cut_blocks
from pormake.blocks.periodic_index import load_periodic_block
from pormake.rods_sheets.periodic_builder import stack

# A chain -Mg-O-Mg-O- with two connection points on the metal. Both neighbors
# of an atom in the chain are images of the same atom.
CHAIN = """\
4
Lattice="9 0 0 0 9 0 0 0 4" pbc="F F T" source="made up"
Mg 0.0 0.0 0.0
O  0.0 0.0 2.0
X  1.0 0.0 0.0
X -1.0 0.0 0.0
"""

# These were cut before there was a program for it, unlike R1, S1 and so on.
_MADE_BY_HAND = [
    *("Al-MIL-53", "Zn-IRMOF-74", "Zn-MOF-74", "Zn-dobpdc", "Zn2-bdc2"),
    *("Zn2-bdc2-py2", "dabco", "dobdc-ring", "phenylene"),
]


def write(path, text):
    """Write a block file and return its path."""
    path.write_text(text)
    return path


def bond_lengths(block):
    """Return the sorted lengths of all bonds of a block."""
    return np.sort(np.linalg.norm(block.bond_vectors, axis=1))


@pytest.fixture
def chain():
    """Return a rod with a period of 4 angstrom."""
    atoms = ase.Atoms(
        ["Mg", "O", "X", "X"],
        [[0, 0, 0], [0, 0, 2], [1, 0, 0], [-1, 0, 0]],
        cell=[0, 0, 4],
        pbc=[False, False, True],
    )
    return PeriodicBlock.from_atoms(atoms, "chain")


def test_bonds_reach_into_the_next_period(chain):
    """A pair joined through two images gives two bonds of equal length."""
    assert sorted(chain.bonds.tolist()) == [[0, 1], [0, 1], [0, 2], [0, 3]]
    np.testing.assert_allclose(bond_lengths(chain), [1, 1, 2, 2])
    along = chain.bond_vectors[(chain.bonds == [0, 1]).all(axis=1), 2]
    assert sorted(along) == [-2, 2]


def test_a_rod_is_turned_onto_the_z_axis(tmp_path):
    """The repeating direction may point anywhere in the file."""
    along_x = """\
4
Lattice="0 9 0 0 0 9 4 0 0" pbc="F F T"
Mg 0.0 0.0  0.0
O  2.0 0.0  0.0
X  0.0 0.0  1.0
X  0.0 0.0 -1.0
"""
    rod = PeriodicBlock(write(tmp_path / "rod.xyz", along_x))
    np.testing.assert_allclose(rod.lattice, [[0, 0, 4]], atol=1e-12)
    np.testing.assert_allclose(rod.connection_points[:, 2], 0, atol=1e-12)
    np.testing.assert_allclose(bond_lengths(rod), [1, 1, 2, 2])


@pytest.mark.parametrize("name", ["Zn-MOF-74", "Al-MIL-53", "Zn2-bdc2"])
def test_a_written_block_is_read_back_unchanged(name, tmp_path):
    """Writing keeps atoms, lattice, bonds and the source."""
    block = load_periodic_block(name)
    block.write(tmp_path / f"{name}.xyz")
    again = PeriodicBlock(tmp_path / f"{name}.xyz")
    assert again.name == name
    assert again.atoms.info == block.atoms.info
    assert again.periodicity == block.periodicity
    np.testing.assert_allclose(again.lattice, block.lattice, atol=1e-4)
    np.testing.assert_allclose(
        again.atoms.positions, block.atoms.positions, atol=1e-5
    )
    np.testing.assert_array_equal(again.bonds, block.bonds)
    np.testing.assert_allclose(
        again.bond_vectors, block.bond_vectors, atol=2e-4
    )


def test_partial_charges_are_written(tmp_path):
    """They would get lost between two programs otherwise."""
    block = load_periodic_block("Zn-MOF-74")
    charges = np.linspace(-1, 1, block.n_atoms)
    block.atoms.set_initial_charges(charges)
    block.write(tmp_path / "rod.xyz")
    again = PeriodicBlock(tmp_path / "rod.xyz")
    np.testing.assert_allclose(
        again.atoms.get_initial_charges(), charges, atol=1e-5
    )


@pytest.mark.parametrize("name", _MADE_BY_HAND)
def test_every_bundled_block_loads_and_names_its_source(name):
    """Bonds found from distances agree with those listed in the files."""
    block = load_periodic_block(name)
    if isinstance(block, BuildingBlock):
        return
    assert "source" in block.atoms.info
    found = PeriodicBlock.from_atoms(block.atoms, name)
    assert sorted(map(sorted, found.bonds.tolist())) == sorted(
        map(sorted, block.bonds.tolist())
    )


def test_an_unknown_name_says_how_to_find_others():
    """There are too many names for a message."""
    with pytest.raises(KeyError, match="find_periodic_blocks"):
        load_periodic_block("MOF-74")


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('pbc="F F T"', 'pbc="T T T"', "rod or 'T T F' for a sheet"),
        ('Lattice="9 0 0 0 9 0 0 0 4"', "", "no Lattice entry"),
        ("9 0 0 0 4", "9 0 0 0 0", "vanish"),
        ("9 0 0 0 4", "9 0 0 0", "Lattice .* must be nine numbers"),
        ("9 0 0 0 4", "9 0 0 0 nan", "Lattice .* must be nine numbers"),
        ("F F T", "F T", "pbc .* must be three letters"),
        ("F F T", "no", "pbc .* must be three letters"),
        ("O  0.0 0.0 2.0", "O  0.0 2.0", "line 4 must be the symbol"),
        ("X  1.0 0.0 0.0", "X  9.0 0.0 0.0", "connection point 2 has 0 bonds"),
    ],
)
def test_a_file_that_is_no_rod_or_sheet_is_refused(old, new, message, tmp_path):
    """Each defect of a file is named."""
    path = write(tmp_path / "bad.xyz", CHAIN.replace(old, new))
    with pytest.raises(ValueError, match=message):
        PeriodicBlock(path)


@pytest.mark.parametrize(
    ("bonds", "said"),
    [
        ("0 1 S\n0 2 S\n0 3 S\n", "Atoms 0 (Mg) and 1 (O) are 5.39 angstrom"),
        ("0 2 S\n0 3 S\n", "There are unbonded atoms: odd, [(1, 'O')]"),
    ],
)
def test_an_atom_out_of_place_gives_a_warning(
    bonds, said, tmp_path, caplog, monkeypatch
):
    """The structure is built with it, and nothing else would say so."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    PeriodicBlock(write(tmp_path / "fine.xyz", CHAIN))
    assert not caplog.records
    text = CHAIN.replace("O  0.0 0.0 2.0", "O  5.0 0.0 2.0") + bonds
    PeriodicBlock(write(tmp_path / "odd.xyz", text))
    (record,) = caplog.records
    assert said in record.getMessage()


def test_given_images_turn_with_the_rod():
    atoms = ase.Atoms(
        "CN",
        positions=[[0, 0, 0], [1, 0, 0]],
        cell=[[0, 0, 0], [0, 0, 0], [3, 0, 0]],
        pbc=[False, False, True],
    )
    block = PeriodicBlock.from_atoms(atoms, "rod", [(0, 1)], bond_images=[[-1]])
    np.testing.assert_allclose(block.bond_vectors, [[0, 0, -2]], atol=1e-12)
    with pytest.raises(ValueError, match="explicit list"):
        PeriodicBlock.from_atoms(atoms, "rod", bond_images=[[-1]])
    for images in ([-1], [[1.5]], [[0, 1]], [[0], [1]]):
        with pytest.raises(ValueError, match="integer columns"):
            PeriodicBlock.from_atoms(atoms, "rod", [(0, 1)], bond_images=images)


def test_two_periods_of_a_block_are_the_same_infinite_rod(chain):
    """Repeating multiplies atoms and bonds and keeps all distances."""
    double = chain.fitted((2,), 2 * chain.lattice)
    assert double.n_atoms == 2 * chain.n_atoms
    np.testing.assert_allclose(double.lattice, [[0, 0, 8]])
    np.testing.assert_allclose(
        bond_lengths(double), np.repeat(bond_lengths(chain), 2)
    )
    # Every bond vector leads from the first atom to an image of the second.
    ends = double.atoms.positions[double.bonds]
    miss = ends[:, 0] + double.bond_vectors - ends[:, 1]
    np.testing.assert_allclose(miss[:, :2], 0, atol=1e-9)
    np.testing.assert_allclose(np.rint(miss[:, 2] / 8), miss[:, 2] / 8)


def test_a_repeated_sheet_keeps_its_bonds():
    """Bonds across both lattice vectors lead to the right copies."""
    sheet = load_periodic_block("Zn2-bdc2")
    large = sheet.fitted((3, 2), sheet.lattice * [[3], [2]])
    offsets = (
        large.atoms.positions[large.bonds[:, 1]]
        - large.atoms.positions[large.bonds[:, 0]]
        - large.bond_vectors
    ) @ np.linalg.pinv(large.lattice)
    np.testing.assert_allclose(offsets, np.rint(offsets), atol=1e-6)
    np.testing.assert_allclose(
        bond_lengths(large), np.sort(np.tile(bond_lengths(sheet), 6))
    )


def test_stretching_a_rod_leaves_its_cross_section_alone(chain):
    """Only the components along the period change."""
    longer = chain.fitted((1,), [[0, 0, 4.2]])
    np.testing.assert_allclose(longer.atoms.positions[1], [0, 0, 2.1])
    np.testing.assert_allclose(
        longer.connection_points, chain.connection_points
    )


@pytest.fixture
def crystal():
    """Return MgO chains along c, bridged by O2 dumbbells along a."""
    return ase.Atoms(
        ["Mg", "O", "O", "O"],
        [[0, 0, 0], [0, 0, 2], [2, 0, 0], [3.4, 0, 0]],
        cell=[5.4, 7, 4],
        pbc=True,
    )


def test_cutting_a_crystal_gives_rods_and_linkers(crystal):
    """Connection points are in the middle of the bonds that were cut."""
    rod, linker = cut_blocks(crystal, [(0, 2), (3, 0)], ["rod", "linker"])
    assert (rod.name, rod.periodicity) == ("rod", 1)
    np.testing.assert_allclose(rod.lattice, [[0, 0, 4]], atol=1e-12)
    np.testing.assert_allclose(
        np.sort(rod.connection_points, axis=0),
        [[-1, 0, 0], [1, 0, 0]],
        atol=1e-12,
    )
    assert isinstance(linker, BuildingBlock)
    assert linker.name == "linker"
    assert linker.atoms.get_chemical_formula() == "O2X2"
    assert linker.atoms.get_distance(2, 3) == pytest.approx(3.4)
    assert sorted(map(sorted, linker.bonds.tolist())) == [
        [0, 1],
        [0, 2],
        [1, 3],
    ]


def test_cutting_a_crystal_gives_its_guests_as_well(crystal):
    """A unit does not need connection points."""
    crystal += ase.Atoms("He", [[2.7, 3.5, 1.0]])
    *_, guest = cut_blocks(crystal, [(0, 2), (3, 0)])
    assert guest.atoms.get_chemical_formula() == "He"
    assert guest.n_connection_points == 0


@pytest.mark.parametrize("name", ["bdc/2", "../bdc", "", "bdc\n2"])
def test_units_can_have_any_name(crystal, name):
    """The name of a unit is not the name of a file."""
    rod, linker = cut_blocks(crystal, [(0, 2), (3, 0)], ["Mg/O", name])
    assert (rod.name, linker.name) == ("Mg/O", name)
    assert linker.atoms.info["name"] == name


def test_a_unit_that_repeats_twice_becomes_a_sheet(crystal):
    """The bonds that are left decide between rods and sheets."""
    (sheet,) = cut_blocks(crystal, [])
    assert sheet.periodicity == 2
    assert sheet.n_connection_points == 0
    np.testing.assert_allclose(
        np.sort(np.linalg.norm(sheet.lattice, axis=1)), [4.0, 5.4]
    )


def test_cutting_checks_what_it_is_given(crystal):
    """Atoms without a bond cannot be cut apart, nor is a network a block."""
    with pytest.raises(ValueError, match=r"not bonded: \[\[1, 2\]\]"):
        cut_blocks(crystal, [(1, 2)])
    for names in ("N16", ["rod"], ["rod", "linker", "guest"], []):
        with pytest.raises(ValueError, match="a list of 2 names"):
            cut_blocks(crystal, [(0, 2), (3, 0)], names)
    crystal.set_cell([5.4, 4.0, 4.0])
    crystal += ase.Atoms("O", [[0, 2, 0]])
    with pytest.raises(ValueError, match="in all three directions"):
        cut_blocks(crystal, [])


@pytest.mark.parametrize(
    ("name", "is_chiral"),
    [
        # Helices along a threefold screw axis.
        ("Zn-MOF-74", True),
        ("Zn-dobpdc", True),
        # Mirror planes.
        ("Al-MIL-53", False),
        ("Zn2-bdc2", False),
        ("Zn2-bdc2-py2", False),
    ],
)
def test_chiral_blocks_differ_from_their_mirror_images(name, is_chiral):
    """The answer does not depend on how the block lies in its frame."""
    block = load_periodic_block(name)
    assert block.is_chiral == is_chiral
    assert not block.stereocenters.size
    angle = 0.3
    turn = np.array(
        [
            [np.cos(angle), np.sin(angle), 0],
            [-np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    if block.periodicity == 1:
        moved = block.transformed(turn, (1.0, 2.0, 3.0))
        assert moved.is_chiral == is_chiral


def test_the_ordinary_builder_names_the_right_one(chain):
    """Rods and sheets have no local structure to match with a node."""
    net = stack()
    with pytest.raises(ValueError, match=r"chain is an infinite rod.*Periodic"):
        Builder().build_by_type(net, {0: chain})
    with pytest.raises(AttributeError, match="PeriodicBuilder"):
        Locator().calculate_rmsd(net.unique_local_structures[0], chain)
    with pytest.raises(AttributeError, match="no attribute 'colour'"):
        _ = chain.colour


def test_blocks_can_be_copied_and_pickled(chain):
    """Both create a block without its attributes first."""
    for twin in (chain.copy(), pickle.loads(pickle.dumps(chain))):
        assert twin.coincides_with(chain)


def test_only_centers_with_four_different_groups_are_stereocenters():
    """In CHFCl-Zn, the metal is no stereocenter, and CH2F has none."""
    tetrahedron = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    for symbols, expected in (("HFCl", [1]), ("HHF", [])):
        atoms = ase.Atoms(
            "ZnC" + symbols,
            positions=np.vstack([[2, 2, 2], [0, 0, 0], tetrahedron[1:]]),
            cell=[0, 0, 7],
            pbc=[False, False, True],
        )
        rod = PeriodicBlock.from_atoms(
            atoms, "rod", bonds=[(1, 0), (1, 2), (1, 3), (1, 4)]
        )
        assert rod.stereocenters.tolist() == expected


@pytest.mark.parametrize(
    ("symbols", "bonds", "expected"),
    [
        # Phosphonate, sulfonate and silicate, whose oxygen atoms hold no, one
        # and two metal atoms.
        ("PCO3Zn2", [(3, 5), (4, 5), (4, 6)], []),
        ("SCO3Zn2", [(3, 5), (4, 5), (4, 6)], []),
        ("SiO4Zn2C", [(2, 5), (3, 5), (3, 6), (4, 7)], []),
        # Methylmalonate with only one of its carboxylates on a metal atom.
        (
            "CHC3O4Zn",
            [(3, 5), (3, 6), (4, 7), (4, 8), (5, 9), (6, 9)],
            [],
        ),
        # Alaninate on metal atoms, and a phosphorus atom on S, O, C and F.
        ("CHC2NO2Zn", [(3, 5), (3, 6), (4, 7), (5, 7)], [0]),
        ("PSOCFZn2", [(1, 5), (2, 5), (2, 6)], [0]),
    ],
)
def test_bonds_to_metal_atoms_make_no_stereocenter(symbols, bonds, expected):
    """They rearrange, so an oxygen atom may take the place of another.

    The first atom is bonded to the next four, which differ in ``bonds``.
    """
    atoms = ase.Atoms(symbols, cell=[0, 0, 40], pbc=[False, False, True])
    atoms.positions[:, 2] = np.arange(len(atoms))
    bonds = [(0, 1), (0, 2), (0, 3), (0, 4), *bonds]
    rod = PeriodicBlock.from_atoms(atoms, "rod", bonds)
    assert rod.stereocenters.tolist() == expected


def test_partners_of_a_repeated_rod(crystal, tmp_path):
    rod, _ = cut_blocks(crystal, [(0, 2), (3, 0)])
    doubled = rod.copy().fitted([2], rod.lattice * 2)
    path = tmp_path / "double.xyz"
    doubled.write(path)
    assert path.read_text().splitlines()[1].count("-O.O") == 4
    saved = PeriodicBlock(path)
    saved.write(path)
    assert path.read_text().splitlines()[1].count("-O.O") == 4


def test_identity_leaves_the_rod_in_place(chain):
    """A rotation without a shift must preserve the origin of a rod."""
    result = chain.transformed(np.eye(3))
    np.testing.assert_allclose(result.atoms.positions, chain.atoms.positions)


def test_manganese_contacts_do_not_make_rods():
    """In ATIBUA, successive Mn sites 3.272 angstrom apart have separate ligands."""
    crystal = ase.Atoms(
        "MnO", [[0, 0, 0], [2.2, 0, 0]], cell=[10, 10, 3.272], pbc=True
    )
    blocks = cut_blocks(crystal, [(0, 1)])
    assert [block.atoms.get_chemical_formula() for block in blocks] == [
        "MnX",
        "OX",
    ]
    assert all(isinstance(block, BuildingBlock) for block in blocks)


def test_short_metal_bonds_still_join_the_atoms():
    """Two copper atoms at the paddlewheel distance in HKUST-1."""
    crystal = ase.Atoms(
        "Cu2", [[0, 0, 0], [2.63, 0, 0]], cell=[10] * 3, pbc=True
    )
    (pair,) = cut_blocks(crystal, [])
    assert pair.bonds.tolist() == [[0, 1]]
