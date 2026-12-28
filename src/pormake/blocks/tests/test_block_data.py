"""Check the geometry and the bonds of every bundled building block.

Until 0.2.3 the hand-drawn blocks had 1.54 A for every bond, benzene rings and
triple bonds included, which made cells up to 5 % too large. The ranges here
are wide enough for blocks cut from crystal structures, with their noise and
disorder, and narrow enough to catch such a drawing.

The exceptions are blocks from disordered or poorly refined crystals, or with
a bond type that does not fit the distance. A test also fails when a listed
block no longer needs its exception.
"""

from collections import defaultdict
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
    # Terminal azide bonds are shorter than azo bonds.
    ("N", "N", "D"): (1.13, 1.30),
    ("C", "N", "T"): (1.08, 1.23),
    ("C", "N", "D"): (1.11, 1.39),
    ("C", "O", "D"): (1.10, 1.41),
    ("N", "O", "A"): (1.16, 1.34),
    ("O", "P", "A"): (1.43, 1.65),
    ("O", "P", "D"): (1.43, 1.65),
    ("O", "S", "D"): (1.30, 1.56),
    ("O", "S", "A"): (1.35, 1.55),
    ("C", "C", "T"): (1.15, 1.25),
}
MEAN_EXCEPTIONS = {
    ("C", "C", "A"): {"R14"},  # Two ring bonds reach 1.56 and 1.58.
    ("C", "N", "A"): {"N207"},  # Distorted porphyrins, up to 1.62.
    ("N", "N", "A"): {"R729"},  # Pyrazolate drawn with N-N of 1.53.
    ("C", "O", "D"): {"N71", "R621"},  # Carbonyls at 1.49 and 1.43.
}
# Limits on individual bonds, even in distorted rings.
TYPE_LENGTHS = {
    ("C", "C", "T"): (1.12, 1.30),
    ("C", "C", "D"): (1.23, 1.46),
    ("C", "C", "A"): (1.16, 1.63),
    ("C", "N", "T"): (1.08, 1.28),
    ("C", "N", "D"): (1.10, 1.40),
    ("C", "N", "A"): (1.15, 1.56),
    ("C", "O", "D"): (1.10, 1.41),
    ("C", "O", "A"): (1.07, 1.46),
    ("N", "N", "D"): (1.10, 1.32),
    ("N", "N", "T"): (1.04, 1.16),
    ("N", "O", "A"): (1.14, 1.36),
    ("O", "P", "A"): (1.33, 1.70),
    ("O", "P", "D"): (1.40, 1.68),
    ("O", "S", "D"): (1.27, 1.59),
    ("O", "S", "A"): (1.33, 1.60),
}
# Length of each bond, whatever its type.
LENGTHS = {
    ("C", "C"): (1.15, 1.63),
    ("C", "N"): (1.10, 1.56),
    ("C", "O"): (1.10, 1.57),
    ("C", "H"): (0.80, 1.25),
}
LENGTH_EXCEPTIONS = {
    ("C", "C"): {"N207", "N404", "S433"},  # Ring substituent at 1.64.
    ("C", "N"): {
        "N207",
        "N595",
        "R276",
        "S34",
        "S373",
    },  # Cyanide at 1.09, amines up to 1.60.
    ("C", "O"): {
        "N52",
        "N696",
        "R1249",
        "R826",
        "R968",
    },  # Carboxylates below 1.10.
}


@pytest.fixture(scope="module")
def blocks():
    return [pormake.BuildingBlock(path) for path in sorted(BBS.glob("*.xyz"))]


@pytest.fixture(scope="module")
def all_blocks(blocks):
    """Include the three finite linkers filed with the rods and sheets."""
    folder = BBS.parent / "periodic_bbs"
    extra = [
        pormake.load_periodic_block(p.stem)
        for p in sorted(folder.glob("*.xyz"))
    ]
    assert len(extra) == 2104
    return blocks + extra


@pytest.fixture(scope="module")
def lengths_by_block(all_blocks):
    """Measure each bond once for all the length checks."""
    return {b.name: bond_lengths(b) for b in all_blocks}


def bond_lengths(block):
    """Return (symbols in alphabetical order, bond type, length) per bond."""
    symbols = block.atoms.get_chemical_symbols()
    if isinstance(block, pormake.PeriodicBlock):
        lengths = np.linalg.norm(block.bond_vectors, axis=1)
    else:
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
def test_mean_length_fits_the_bond_type(lengths_by_block, kind):
    """Check each block separately so a large family cannot hide a mistake."""
    low, high = MEAN_LENGTHS[kind]
    wrong = set()
    for name, rows in lengths_by_block.items():
        lengths = [d for pair, t, d in rows if (*pair, t) == kind]
        if lengths and not low <= np.mean(lengths) <= high:
            wrong.add(name)
    assert wrong == MEAN_EXCEPTIONS.get(kind, set())


@pytest.mark.parametrize("kind", LENGTHS, ids="-".join)
def test_each_bond_length_is_possible(lengths_by_block, kind):
    """Catch individual outliers that cancel in a mean."""
    low, high = LENGTHS[kind]
    wrong = {
        name
        for name, rows in lengths_by_block.items()
        for pair, _, length in rows
        if pair == kind and not low <= length <= high
    }
    assert wrong == LENGTH_EXCEPTIONS.get(kind, set())


def test_multiple_bond_lengths(lengths_by_block):
    """Check the individual lengths for each order."""
    wrong = defaultdict(set)
    for name, rows in lengths_by_block.items():
        for pair, t, d in rows:
            key = (*pair, t)
            if key in TYPE_LENGTHS:
                low, high = TYPE_LENGTHS[key]
                if not low <= d <= high:
                    wrong[key].add(name)
    assert wrong == {
        ("C", "C", "A"): {"N207"},  # Fused core with 1.78 contacts.
        ("C", "N", "A"): {"N207", "N595"},  # Distorted rings.
        ("C", "O", "A"): {"N52"},  # Disorder, 0.97.
        ("C", "O", "D"): {
            "N71",
            "R621",
            "R1527",
        },  # Long carbonyls, including bridging urea.
        ("O", "P", "A"): {"R1047"},  # Phosphate ranges from 1.34 to 1.99.
    }


def test_saturated_carbon_atoms_have_single_bonds(all_blocks, lengths_by_block):
    """Count only nonmetal neighbors to exclude metal-bound ethylene."""
    wrong = set()
    for block in all_blocks:
        symbols = block.atoms.get_chemical_symbols()
        degree = [0] * len(symbols)
        for i, j in block.bonds.tolist():
            degree[i] += symbols[j] not in METALS
            degree[j] += symbols[i] not in METALS
        for (i, j), (pair, t, d) in zip(
            block.bonds, lengths_by_block[block.name], strict=True
        ):
            if any(symbols[k] == "C" and degree[k] == 4 for k in (i, j)):
                assert t == "S", (block.name, i, j)
            if (
                pair == ("C", "C")
                and degree[i] == degree[j] == 4
                and not 1.42 <= d <= 1.65
            ):
                wrong.add(block.name)
    # Four neighbors each, even in the compressed ethyl groups.
    assert wrong == {"N46", "R607", "R1645", "S343", "S378", "S379", "S380"}


ORDERS = {"S": 1, "A": 1.5, "D": 2, "T": 3}


def environments(block):
    """Yield each atom with its nonmetal bonds and metal contacts."""
    symbols = block.atoms.get_chemical_symbols()
    rows = [[] for _ in symbols]
    metals = [0] * len(symbols)
    for (i, j), t in zip(block.bonds.tolist(), block.bond_types, strict=True):
        if {symbols[i], symbols[j]} & (METALS | {"X", "H"}):
            assert t == "S", (block.name, i, j)
        for a, b in ((i, j), (j, i)):
            if symbols[b] in METALS:
                metals[a] += 1
            else:
                rows[a].append((symbols[b], t, b))
    for i, row in enumerate(rows):
        yield i, symbols[i], metals[i], row


@pytest.fixture(scope="module")
def neighbors(all_blocks):
    """Inspect each pair only once for the valence checks."""
    return {b.name: list(environments(b)) for b in all_blocks}


def shared_carbon(i, row, atoms):
    """A third A bond must lead back into the conjugated core.

    A carbonate instead shares one double bond among three oxygens.
    The dipyrromethene ring in E213 closes through boron.
    """
    if all(a == "O" for a, _, _ in row):
        return True
    first, second, third = (j for _, _, j in row)
    reached = {i, first}
    pending = [first]
    while pending:
        j = pending.pop()
        for x, t, k in atoms[j][3]:
            if k not in reached and (
                t == "A" or x == "B" or atoms[j][1] == "B"
            ):
                reached.add(k)
                pending.append(k)
    return second in reached and third in reached


def test_carbon_orders(neighbors):
    """Metal contacts can be pi contacts or replace one sigma bond."""
    wrong = defaultdict(set)
    for name, atoms in neighbors.items():
        for i, x, m, row in atoms:
            if x != "C":
                continue
            types = sorted(t for _, t, _ in row)
            total = sum(ORDERS[t] for t in types)
            if total == 4 or (
                types == ["A"] * 3 and shared_carbon(i, row, atoms)
            ):
                continue
            if total == 3 and (m or row[0][:2] == ("O", "T")):
                continue
            if (
                len(row) == 2
                and all(a == "N" for a, _, _ in row)
                and total == 2
            ):
                continue  # carbene
            if sum(a == "B" for a, _, _ in row) >= 3:
                continue  # multicenter cage
            wrong[name].add(i)
    assert wrong == {
        "E122": {3},  # Likely nitrogen between two carbonyls.
        "N28": {27},
        "N353": {12},  # Triarylmethyl radicals.
        "N207": {
            13,
            23,
            35,
            42,
            53,
            56,
        },  # Missing substituents on the macrocycles.
        "N565": {
            i for i in range(12, 48) if (i - 12) % 6 >= 2
        },  # CH3O drawn as CH2O.
    }


def test_nitrogen_orders(neighbors):
    """Allow charged nitrogen, ring fusion, azides and coordinated donors."""
    wrong = set()
    for name, atoms in neighbors.items():
        for i, x, m, row in atoms:
            if x != "N":
                continue
            types = "".join(sorted(t for _, t, _ in row))
            if sum(a == "O" for a, _, _ in row) >= 2:
                assert all(t == "A" for a, t, _ in row if a == "O"), (name, i)
            if types in {
                "AA",
                "DS",
                "SSS",
                "T",
                "AAS",
                "SSSS",
                "ST",
                "DD",
                "DSS",
                "AAA",
            }:
                continue
            if types == "D" and row[0][0] == "N":
                continue  # terminal azide
            if m and types in {"", "D", "SS", "AS"}:
                continue
            wrong.add((name, i, types))
    assert not wrong


def test_oxygen_orders(neighbors):
    """An O-H or ether bond is single. A cut can stand for a metal."""
    wrong = defaultdict(set)
    for name, atoms in neighbors.items():
        for i, x, m, row in atoms:
            if x != "O":
                continue
            types = "".join(sorted(t for a, t, _ in row if a != "X"))
            if types == "T" and row[0][0] == "C":
                continue  # Carbon monoxide.
            if types in {"SS", "D", "AA", "A"}:
                continue
            if types in {"", "S"} and (m or any(a == "X" for a, _, _ in row)):
                continue
            if types == "SSS" and {a for a, _, _ in row} in ({"Ge"}, {"S"}):
                continue
            wrong[name].add(i)
    # Terminal phenolate or missing hydroxyl hydrogen.
    assert wrong == {"R1594": {52, 59, 66, 73}, "S322": {49, 55, 69, 75}}


def test_other_light_atom_orders(neighbors):
    """Only oxo groups and phosphazenes expand the usual valence here."""
    wrong = set()
    for name, atoms in neighbors.items():
        for i, x, _m, row in atoms:
            types = "".join(sorted(t for _, t, _ in row))
            if x in {"B", "Si"}:
                assert set(types) == {"S"} and (
                    len(row) == 4 or (x == "B" and len(row) in {3, 5, 6})
                )
            if x in {"H", "F", "Br", "I"} and len(row) > 1:
                wrong.add((name, i, types))
            if (
                x in {"S", "Se"}
                and all(a != "O" for a, _, _ in row)
                and types not in {"", "S", "SS", "D", "AA"}
            ):
                wrong.add((name, i, types))
            if (
                x == "P"
                and all(a != "O" for a, _, _ in row)
                and types not in {"SSS", "SSSS", "DSSS", "SSSSS"}
            ):
                wrong.add((name, i, types))
            if x in {"P", "As", "S", "Se"} and any(a == "O" for a, _, _ in row):
                if x == "As" and len(row) == 3:
                    continue
                if x in {"P", "As"}:
                    allowed = {"DSSS", "AASS", "AAAS", "AAAA"}
                else:
                    allowed = {
                        "DSS",
                        "AAA",
                        "DDSS",
                        "AADS",
                        "AAAS",
                        "AAAD",
                        "AAAA",
                    }
                if types not in allowed:
                    wrong.add((name, i, types))
    assert not wrong


def test_carboxylate_orders(neighbors):
    """Prefer the less coordinated oxygen, counting an O-X cut as a contact."""
    wrong = set()
    for name, atoms in neighbors.items():
        for i, x, _, row in atoms:
            oxy = [(j, t) for a, t, j in row if a == "O"]
            if x != "C" or len(oxy) != 2 or len(row) != 3:
                continue
            contacts = []
            for j, t in oxy:
                _, _, m, others = atoms[j]
                # A proton or an ester substituent fixes the single bond.
                if any(a != "X" and k != i for a, _, k in others):
                    contacts.append((np.inf, t))
                else:
                    contacts.append((m + len(others) - 1, t))
            (a, first), (b, second) = sorted(contacts)
            if (first, second) != (("A", "A") if a == b else ("D", "S")):
                wrong.add((name, i))
    assert not wrong


def test_cyanides_and_azides(neighbors):
    """Check short linear ligands, including the ends at a cut."""
    found = set()
    for name, atoms in neighbors.items():
        for i, x, m, row in atoms:
            if x == "C" and m and len(row) == 1 and row[0][0] == "N":
                found.add(name)
                assert row[0][1] == "T", (name, i)
            if (
                x == "N"
                and len(row) == 2
                and all(a == "N" for a, _, _ in row)
                and all(
                    sum(y != "X" for y, _, _ in atoms[j][3]) == 1
                    for _, _, j in row
                )
            ):
                assert all(t == "D" for _, t, _ in row), (name, i)
    assert "S14" in found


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
