"""Check the geometry and the bonds of every bundled building block.

Until 0.2.3 the hand-drawn blocks had 1.54 A for every bond, benzene rings and
triple bonds included, which made cells up to 5 % too large. The ranges here
are wide enough for blocks cut from crystal structures, with their noise and
disorder, and narrow enough to catch such a drawing.

The exceptions are blocks from disordered or poorly refined crystals, or with
a bond type that does not fit the distance. A test also fails when a listed
block no longer needs its exception.
"""

from pathlib import Path

import numpy as np
import pytest
from ase.data import atomic_numbers, covalent_radii

import pormake
from pormake.utils import METAL_LIKE

BBS = Path(pormake.__file__).parent / "database" / "bbs"

METALS = set(METAL_LIKE) - {"B", "Si", "Ge", "As"}

# Mean length of all bonds of one kind in a block, in angstrom.
MEAN_LENGTHS = {
    ("C", "C", "A"): (1.27, 1.45),
    ("C", "N", "A"): (1.24, 1.45),
    ("N", "N", "A"): (1.26, 1.42),
    ("C", "O", "A"): (1.13, 1.45),
    ("C", "C", "D"): (1.28, 1.45),
    ("N", "N", "D"): (1.20, 1.30),
    ("C", "C", "T"): (1.15, 1.25),
}
# Length of each single bond, whatever its type.
LENGTHS = {
    ("C", "C"): (1.15, 1.63),
    ("C", "N"): (1.10, 1.56),
    ("C", "O"): (1.10, 1.57),
    ("C", "H"): (0.80, 1.25),
}
LENGTH_EXCEPTIONS = {
    ("C", "C"): {"N207", "N404"},
    ("C", "N"): {"N207", "N595"},
    ("C", "O"): {"N52", "N696"},
}


@pytest.fixture(scope="module")
def blocks():
    return [pormake.BuildingBlock(path) for path in sorted(BBS.glob("*.xyz"))]


def bond_lengths(block):
    """Return (symbols in alphabetical order, bond type, length) per bond."""
    symbols = block.atoms.get_chemical_symbols()
    ends = block.atoms.positions[block.bonds]
    lengths = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    return [
        (tuple(sorted((symbols[i], symbols[j]))), bond_type, length)
        for (i, j), bond_type, length in zip(
            block.bonds, block.bond_types, lengths, strict=True
        )
    ]


@pytest.mark.parametrize(
    ("name", "between_nitrogens"),
    [
        ("pyrazine", 2.8),
        ("pyrimidine", 2.4),
        ("dichloroimidazolate", 2.2),
        ("bipyridine", 7.1),
        ("dipyridylethane", 9.4),
        ("dipyridylethylene", 9.4),
        ("dipyridylacetylene", 9.6),
        ("dipyridylbenzene", 11.4),
    ],
)
def test_linkers_for_single_metal_atoms_end_on_nitrogen(
    name, between_nitrogens
):
    block = pormake.BuildingBlock(BBS / f"E_{name}.xyz")
    symbols = np.array(block.atoms.get_chemical_symbols())
    ends = [
        [i for bond in block.bonds if x in bond for i in bond if i != x]
        for x in block.connection_point_indices
    ]
    first, second = (block.atoms.positions[atom] for (atom,) in ends)
    assert set(symbols[np.ravel(ends)]) == {"N"}
    assert np.linalg.norm(first - second) == pytest.approx(
        between_nitrogens, abs=0.15
    )
    # Two bonds in the ring and one to the metal.
    for (atom,) in ends:
        types = np.array(block.bond_types)[(block.bonds == atom).any(axis=1)]
        assert sorted(types) == ["A", "A", "S"]


def test_all_blocks_are_checked(blocks):
    assert len(blocks) == 903


@pytest.mark.parametrize(
    ("name", "elements", "donor_to_acceptor", "between_carbons"),
    # Means of these crystals, from the Crystallography Open Database.
    [
        # 1555266, 7134136, 4518592: trimesic acid and two larger acids
        ("E_carboxylic_acid_pair", "OO", 2.625, 3.81),
        # 2101332: benzamide at 123 K
        ("E_primary_amide_pair", "NO", 2.937, 4.173),
        # 7115824, 4124207: two frameworks with four such groups per molecule
        ("E_diaminotriazine_pair", "NN", 2.98, 8.60),
    ],
)
def test_hydrogen_bonded_pairs_are_those_of_crystals(
    blocks, name, elements, donor_to_acceptor, between_carbons
):
    [block] = [b for b in blocks if b.name == name]
    symbols, positions = block.atoms.symbols, block.atoms.positions
    distances = block.atoms.get_all_distances()
    labels = np.arange(block.n_atoms)
    for _ in labels:
        for i, j in block.bonds:
            labels[[i, j]] = min(labels[[i, j]])
    apart = labels != labels[:, np.newaxis]
    assert len(set(labels)) == 2

    hydrogen_bonds = [
        (int(d), int(h), int(a))
        for d, h in [*block.bonds, *block.bonds[:, ::-1]]
        for a in np.flatnonzero(apart[h] & (distances[h] < 2.1))
        if symbols[h] == "H" and symbols[d] in "NO" and symbols[a] in "NO"
    ]
    assert len(hydrogen_bonds) == 2
    for d, h, a in hydrogen_bonds:
        assert symbols[d] + symbols[a] == elements
        assert distances[d, a] == pytest.approx(donor_to_acceptor, abs=0.005)
        assert block.atoms.get_angle(d, h, a) > 170
    first, second = block.anchors
    assert distances[first, second] == pytest.approx(between_carbons, abs=0.005)
    # The pair has a center of symmetry and is flat.
    assert np.abs(positions[:, 2]).max() < 1e-3
    np.testing.assert_allclose(block.centroid, 0, atol=1e-3)


def test_every_bond_is_listed_once(blocks):
    def is_wrong(block):
        pairs = {frozenset(bond) for bond in block.bonds.tolist()}
        return len(pairs) != len(block.bonds) or min(map(len, pairs)) < 2

    assert [b.name for b in blocks if is_wrong(b)] == []


def test_connection_points_and_hydrogens_have_their_bonds(blocks):
    def is_wrong(block):
        n_bonds = np.bincount(block.bonds.ravel(), minlength=block.n_atoms)
        symbols = np.array(block.atoms.get_chemical_symbols())
        expected = 2 if block.has_several_bonds else 1
        return (n_bonds[symbols == "H"] != 1).any() or (
            n_bonds[symbols == "X"] != expected
        ).any()

    assert [b.name for b in blocks if is_wrong(b)] == []


@pytest.mark.parametrize("kind", MEAN_LENGTHS, ids="-".join)
def test_mean_length_fits_the_bond_type(blocks, kind):
    low, high = MEAN_LENGTHS[kind]
    wrong = set()
    for block in blocks:
        lengths = [
            d for pair, t, d in bond_lengths(block) if (*pair, t) == kind
        ]
        if lengths and not low <= np.mean(lengths) <= high:
            wrong.add(block.name)
    assert wrong == set()


@pytest.mark.parametrize("kind", LENGTHS, ids="-".join)
def test_each_bond_length_is_possible(blocks, kind):
    low, high = LENGTHS[kind]
    wrong = {
        block.name
        for block in blocks
        for pair, _, length in bond_lengths(block)
        if pair == kind and not low <= length <= high
    }
    assert wrong == LENGTH_EXCEPTIONS.get(kind, set())


def test_saturated_carbon_atoms_have_single_bonds(blocks):
    wrong = set()
    for block in blocks:
        n_bonds = np.bincount(block.bonds.ravel(), minlength=block.n_atoms)
        saturated = (block.atoms.symbols == "C") & (n_bonds == 4)
        # Ethylene on a metal also has four neighbours, but a double bond.
        single = np.array(block.bond_types) == "S"
        bonds = block.bonds[saturated[block.bonds].all(axis=1) & single]
        ends = block.atoms.positions[bonds]
        lengths = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
        if ((lengths < 1.42) | (lengths > 1.65)).any():
            wrong.add(block.name)
    assert wrong == {"N46"}


def lacks_a_neighbour(bonds):
    """Tell from its unit bond vectors if a carbon atom has too few of them."""
    if len(bonds) == 2:
        return bonds[0] @ bonds[1] > -0.8  # bent, so not a triple bond
    # Three bonds lie in a plane, or the fourth one of a tetrahedron is gone.
    return len(bonds) == 1 or (
        len(bonds) == 3 and np.linalg.norm(bonds.sum(axis=0)) > 0.9
    )


def test_no_carbon_atom_lacks_a_neighbour(blocks):
    """Hydrogen atoms are often missing in crystal structures."""
    wrong = set()
    for block in blocks:
        symbols = block.atoms.symbols
        for i in np.flatnonzero(symbols == "C"):
            pairs = block.bonds[(block.bonds == i).any(axis=1)]
            others = pairs[pairs != i]
            if METALS.intersection(symbols[others]):
                continue
            bonds = block.atoms.positions[others] - block.atoms.positions[i]
            bonds /= np.linalg.norm(bonds, axis=1)[:, None]
            if lacks_a_neighbour(bonds):
                wrong.add(block.name)
    # Their files do not tell what is missing.
    assert wrong == {"N207", "N546"}


def missing_bond(block, x):
    """Return the anchor of a connection point and where its bond should go.

    The bonds of an atom keep away from each other, so the missing one points
    away from the others. Its share of the bond is the covalent radius of the
    anchor, 0.75 A for carbon. None if the other bonds do not tell.
    """
    symbols = block.atoms.symbols
    pairs = block.bonds[(block.bonds == x).any(axis=1)]
    anchor = int(pairs[pairs != x][0])
    pairs = block.bonds[(block.bonds == anchor).any(axis=1)]
    others = [i for i in pairs[pairs != anchor] if symbols[i] != "X"]
    if symbols[anchor] != "N":
        others = [i for i in others if symbols[i] not in METALS]
    if not others:
        return None
    bonds = block.atoms.positions[others] - block.atoms.positions[anchor]
    lengths = np.linalg.norm(bonds, axis=1)
    bonds /= lengths[:, None]
    if len(others) == 1:
        # Only a triple bond has its continuation on the same line.
        if symbols[anchor] != "C" or lengths[0] > 1.26:
            return None
        if symbols[others[0]] not in "CN":
            return None
    if len(others) == 2 and not -0.87 < bonds[0] @ bonds[1] < -0.09:
        return None
    direction = -bonds.sum(axis=0)
    direction /= np.linalg.norm(direction)
    radius = covalent_radii[atomic_numbers[symbols[anchor]]]
    return anchor, direction, 0.75 if symbols[anchor] == "C" else radius


def test_connection_points_continue_the_missing_bond(blocks):
    """The halves of a joint add up to a real bond in the right direction.

    The limits are the 99th percentile of the crystals themselves. Up to 0.2.3
    most blocks from crystals with an oblique cell had them misplaced, by up
    to 1.2 A.
    """
    # The lengths are exact, and no oblique cell explains the angles: these
    # joints are bent in the crystal.
    bent = {"N129", "N141", "N32", "N493", "N520"}
    bent |= {"N564", "N568", "N599", "N671"}
    # The direction is right, but it is 0.67 A from its carbon atom.
    short = {"N356"}
    wrong = set()
    for block in blocks:
        if block.has_several_bonds:
            continue
        for x in block.connection_point_indices:
            expected = missing_bond(block, x)
            if expected is None:
                continue
            anchor, direction, radius = expected
            bond = block.atoms.positions[x] - block.atoms.positions[anchor]
            length = np.linalg.norm(bond)
            angle = np.degrees(np.arccos(min(bond @ direction / length, 1)))
            if abs(length - radius) > 0.061 or angle > 10.1:
                wrong.add(block.name)
    assert wrong == bent | short


def test_few_connection_points_have_an_unknown_direction(blocks):
    unknown = {
        block.name
        for block in blocks
        if not block.has_several_bonds
        and np.count_nonzero(block.atoms.numbers) > 1
        for x in block.connection_point_indices
        if missing_bond(block, x) is None
    }
    assert unknown == {"E223", "E27", "N514", "N546", "N595"}


def test_the_four_ethers_of_n514_are_equivalent(blocks):
    """The molecule has a fourfold improper axis, and so has its crystal.

    That symmetry tells where the oxygen atoms are connected, which their
    only neighbor does not.
    """
    block = next(block for block in blocks if block.name == "N514")
    positions = block.atoms.positions
    ends = block.connection_point_indices
    lengths, angles = [], []
    for x in ends:
        oxygen = int(next(sum(b) - x for b in block.bonds if x in b))
        carbon = int(
            next(
                sum(b) - oxygen
                for b in block.bonds
                if oxygen in b and x not in b
            )
        )
        bond = positions[x] - positions[oxygen]
        other = positions[carbon] - positions[oxygen]
        lengths.append(np.linalg.norm(bond))
        cosine = bond @ other / lengths[-1] / np.linalg.norm(other)
        angles.append(np.degrees(np.arccos(cosine)))
    assert lengths == pytest.approx([0.677] * 4, abs=2e-3)
    assert angles == pytest.approx([117.5] * 4, abs=0.2)
    distances = np.linalg.norm(positions[ends[1:]] - positions[ends[0]], axis=1)
    distances.sort()
    assert distances[1] == pytest.approx(distances[2], abs=2e-3)


def test_bonds_and_distances_fit_the_covalent_radii(blocks):
    """Bonded atoms touch, others do not overlap."""
    overlong, too_short, overlapping = set(), set(), set()
    for block in blocks:
        symbols = np.array(block.atoms.get_chemical_symbols())
        real = np.flatnonzero(symbols != "X")
        radii = covalent_radii[[atomic_numbers[s] for s in symbols[real]]]
        ratio = np.linalg.norm(
            block.atoms.positions[real, None] - block.atoms.positions[real],
            axis=-1,
        ) / (radii[:, None] + radii)
        bonded = np.zeros((block.n_atoms, block.n_atoms), dtype=bool)
        bonded[tuple(block.bonds.T)] = True
        bonded = (bonded | bonded.T)[np.ix_(real, real)]
        if (ratio[bonded] > 1.33).any():
            overlong.add(block.name)
        if (ratio[bonded] < 0.67).any():
            too_short.add(block.name)

        # Metals of a cluster are close to each other without a bond.
        metal = np.isin(symbols[real], METAL_LIKE)
        limit = np.where(metal[:, None] | metal, 0.8, 1.2)
        np.fill_diagonal(limit, 0)
        if (~bonded & (ratio < limit)).any():
            overlapping.add(block.name)
    assert overlong == set()
    assert too_short == {"N191", "N349"}
    assert overlapping == set()


def test_no_atom_is_on_a_foreign_connection_point(blocks):
    wrong = set()
    for block in blocks:
        distances = np.linalg.norm(
            block.connection_points[:, None] - block.atoms.positions, axis=-1
        )
        for x, row in zip(
            block.connection_point_indices, distances, strict=True
        ):
            bonded = block.bonds[(block.bonds == x).any(axis=1)].ravel()
            if np.delete(row, bonded).min() < 0.8:
                wrong.add(block.name)
    assert wrong == set()


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("E14", 4.30),
        ("E18", 4.21),
        ("E34", 8.65),
        ("E44", 2.70),
        ("N10", 3.72),
    ],
)
def test_size_of_common_blocks(blocks, name, size):
    """Largest distance between connection points, from measured molecules.

    Benzene has 1.397 A, the bond between the rings of biphenyl 1.49 A,
    acetylene 1.203 A, cubane 1.571 A; each connection point adds 0.75 A.
    """
    [block] = [b for b in blocks if b.name == name]
    points = block.connection_points
    distances = np.linalg.norm(points[:, None] - points, axis=-1)
    assert distances.max() == pytest.approx(size, abs=0.03)


# Usual length (angstrom) of the bond of a tetrahedral node. With imidazolates
# it is the median in crystals (COD 4104048, 4128653 and 4119762). With oxygen
# it is the sum of the radii by Shannon, Acta Cryst. A 32, 751 (1976), for four
# neighbors of the node and two of the oxygen.
NITROGEN_BONDS = {"Zn": 1.99, "Co": 1.99, "Cd": 2.20}
OXYGEN_BONDS = {"Si": 1.61, "Al": 1.74, "P": 1.52, "Ge": 1.74, "B": 1.46}

IMIDAZOLATES = {
    "E_imidazolate": "C3H3N2",
    "E_2-methylimidazolate": "C4H5N2",
    "E_2-nitroimidazolate": "C3H2N3O2",
    "E_benzimidazolate": "C7H5N2",
}


def arms(blocks, name):
    """Return the vectors from the atoms to their connection points."""
    [block] = [block for block in blocks if block.name == name]
    attached = block.atoms.positions[block.attached_atoms]
    return block.connection_points - attached


@pytest.mark.parametrize("symbol", [*NITROGEN_BONDS, *OXYGEN_BONDS])
def test_tetrahedral_nodes_make_bonds_of_the_usual_length(blocks, symbol):
    node = arms(blocks, f"N_tetrahedral_{symbol}")
    lengths = np.linalg.norm(node, axis=1)
    cosines = node @ node.T / np.outer(lengths, lengths)
    expected = np.full((4, 4), -1 / 3) + 4 / 3 * np.eye(4)
    np.testing.assert_allclose(cosines, expected, atol=1e-4)

    linkers = IMIDAZOLATES if symbol in NITROGEN_BONDS else ["E_oxide"]
    for name in linkers:
        reach = np.linalg.norm(arms(blocks, name), axis=1)
        bond = (NITROGEN_BONDS | OXYGEN_BONDS)[symbol]
        np.testing.assert_allclose(lengths[:2] + reach, bond, atol=5e-3)


@pytest.mark.parametrize("name", [*IMIDAZOLATES, "E_oxide"])
def test_bent_linkers(blocks, name):
    """The bonds to both neighbors enclose about 144 degrees."""
    [block] = [block for block in blocks if block.name == name]
    real = block.atoms[block.atoms.numbers != 0]
    assert real.get_chemical_formula() == IMIDAZOLATES.get(name, "O")
    first, second = arms(blocks, name)
    cosine = first @ second / np.linalg.norm(first) / np.linalg.norm(second)
    assert np.degrees(np.arccos(cosine)) == pytest.approx(144, abs=5)


@pytest.mark.parametrize(
    "name, formula, donor, bite, span",
    [
        ("E_oxalate", "C2O4", "O", 2.68, 2.23),
        ("E_dioxidobenzoquinone", "C6H2O4", "O", 2.63, 4.69),
        ("E_fluoranilate", "C6F2O4", "O", 2.66, 4.73),
        ("E_chloranilate", "C6Cl2O4", "O", 2.64, 4.71),
        ("E_bromanilate", "C6Br2O4", "O", 2.67, 4.74),
        ("E_bipyrimidine", "C8H6N4", "N", 2.67, 2.37),
    ],
)
def test_chelating_linkers(
    database, tmp_path, name, formula, donor, bite, span
):
    """Bite and distance between donor pairs from the cited crystals."""
    block = database.get_bb(name)
    path = tmp_path / "linker.xyz"
    block.write(path)
    copy = pormake.BuildingBlock(path)
    assert copy.holders == block.holders
    assert copy.atoms.info["donor_radii"]
    assert block.find_symmetry(1e-5).symbol == "D2h"
    atoms = block.atoms
    assert atoms[atoms.numbers != 0].get_chemical_formula() == formula
    assert len(block.holders) == 2
    for point, (i, j) in zip(
        block.connection_points, block.holders, strict=True
    ):
        assert atoms.symbols[i] == atoms.symbols[j] == donor
        assert atoms.get_distance(i, j) == pytest.approx(bite, abs=0.02)
        middle = atoms.positions[[i, j]].mean(axis=0)
        assert 2 * np.linalg.norm(middle) == pytest.approx(span, abs=0.02)
        length = 2.10 if donor == "O" else 2.12
        metal = middle + middle / np.linalg.norm(middle) * np.sqrt(
            length**2 - (atoms.get_distance(i, j) / 2) ** 2
        )
        radius = covalent_radii[atomic_numbers[donor]]
        expected = middle + (metal - middle) * radius / length
        np.testing.assert_allclose(point, expected, atol=1e-6)


@pytest.mark.parametrize(
    "name, formula, donor, length",
    [
        ("hexaiminotriphenylene", "C18H12N6", "N", 1.84),
        ("hexaoxidotriphenylene", "C18H6O6", "O", 1.95),
        ("hexathiolatotriphenylene", "C18H6S6", "S", 2.20),
        ("hexaiminobenzene", "C6H6N6", "N", 1.84),
        ("hexaoxidobenzene", "C6O6", "O", 1.95),
    ],
)
def test_three_donor_pairs(database, name, formula, donor, length):
    block = database.get_bb("N_" + name)
    atoms = block.atoms
    assert atoms[atoms.numbers != 0].get_chemical_formula() == formula
    assert block.find_symmetry(1e-4).symbol == "D3h"
    assert len(set(np.ravel(block.holders))) == 6
    for point, (i, j) in zip(
        block.connection_points, block.holders, strict=True
    ):
        assert atoms.symbols[i] == atoms.symbols[j] == donor
        radius = covalent_radii[atomic_numbers[donor]]
        middle = atoms.positions[[i, j]].mean(axis=0)
        metal = middle + (point - middle) * length / radius
        distances = np.linalg.norm(atoms.positions[[i, j]] - metal, axis=1)
        np.testing.assert_allclose(distances, length, atol=5e-6)
