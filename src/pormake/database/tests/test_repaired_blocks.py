"""Bundled blocks that lacked atoms up to 0.2 are complete, and nothing else moved.

The files that they replace are in ``bbs_before_repair``.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pymatgen.analysis.bond_valence import BV_PARAMS
from pymatgen.core import Element

import pormake
from pormake.blocks.metals import METAL_LIKE

DATABASE = Path(pormake.__file__).parent / "database"
OLDER = DATABASE / "bbs_before_repair"

METALS = set(METAL_LIKE) - {"B", "Si", "Ge", "As"}

# What was added, one symbol and number for all of these blocks.
ADDED = {
    "H1": "E76 E146 E213 N99 N403 N590 N651",
    "H2": "E119 E225 N33 N104 N286 N390 N423 N500 N572 N634 N635 N655 N663"
    " N684 N689",
    "H3": "E115",
    "H4": "E109 E111 E116 E170 E229 N17 N127 N190 N301 N342 N419 N475 N490 N510"
    " N576 N581 N659",
    "H6": "N9 N134 N354",
    "H8": "N45 N171 N379 N642 N656",
    "H12": "N138 N183",
    "H14": "N132",
    "H20": "N30 N373 N400 N421 N674",
    "H48": "N22",
    "O1": "N356",
    "O2": "N448",
}
ADDED = {
    name: atoms for atoms, names in ADDED.items() for name in names.split()
}

# Hydrogen atoms that were flat between two bonds, where a CH2 or CH3 group has
# them on both sides, or 0.57 A from their oxygen atom.
MOVED = {
    "E76": {2},
    "E111": {0, 4},
    "E119": {2, 3, 8, 9},
    "E225": {11, 24},
    "N99": {11},
    "N190": {0, 1, 6, 7},
    "N655": {3, 18},
}

# Those whose older files bond metal ions that only share an oxygen atom.
WITHOUT_METAL_BONDS = {"N138", "N510", "N634", "N659"}

# Something is wrong with these, but their files do not tell what is right. The
# Handbook lists them in data-sources.md.
DOUBTFUL = {
    "oxygen on metal atoms, oxide or hydroxide or water": """
        N18 N66 N69 N73 N95 N122 N169 N177 N179 N182 N226 N233 N268 N269 N272
        N275 N287 N305 N326 N329 N348 N380 N391 N401 N432 N478 N508 N541 N554
        N582 N583 N589 N602 N619 N624""",
    "hydrogen of acids and alcohols": "N209 N261 N273 N363",
    "molybdenum with an empty place": "N327 N332 N395 N428 N476",
    "rhodium or iridium without its other ligands": "E74 E103",
    "atoms of several positions at once": "N26 N320 N370 N647",
    "impossible lengths or distances": "N71 N191 N207 N565",
    "probably another element": "E122 N206 N293 N426 N640",
    "hydrogen on both nitrogen atoms of a ring": "N160",
    "unknown order of the bond to the next block": "E183",
}
DOUBTFUL = {
    name: why for why, names in DOUBTFUL.items() for name in names.split()
}


@pytest.fixture(scope="module")
def database():
    return pormake.Database(download=False)


@pytest.fixture(scope="module")
def older():
    return pormake.Database(download=False, repaired=False)


@pytest.fixture(scope="module")
def blocks(database):
    return [database.get_bb(name) for name in database.bb_list]


def neighbors(block):
    """Return the indices of the bonded atoms for every atom."""
    near = [[] for _ in range(block.n_atoms)]
    for i, j in block.bonds.tolist():
        near[i].append(j)
        near[j].append(i)
    return near


def test_the_folder_holds_what_was_repaired():
    assert {path.stem for path in OLDER.glob("*")} == set(ADDED)
    assert not set(ADDED) & set(DOUBTFUL)


@pytest.mark.parametrize("name", ADDED)
def test_only_the_missing_atoms_were_added(database, older, name):
    before, after = older.get_bb(name), database.get_bb(name)
    n = before.n_atoms
    symbols = after.atoms.get_chemical_symbols()
    assert symbols[:n] == before.atoms.get_chemical_symbols()
    ((symbol, count),) = Counter(symbols[n:]).items()
    assert f"{symbol}{count}" == ADDED[name]

    shifts = np.linalg.norm(
        after.atoms.positions[:n] - before.atoms.positions, axis=1
    )
    moved = set(np.flatnonzero(shifts).tolist())
    assert moved == MOVED.get(name, set())
    assert all(symbols[i] == "H" for i in moved)
    np.testing.assert_array_equal(
        after.connection_point_indices, before.connection_point_indices
    )

    # Bonds between metal ions that only share an oxygen atom went later.
    is_metal = np.isin(symbols, [*METALS])[before.bonds].all(axis=1)
    old = (
        before.bonds[~is_metal] if name in WITHOUT_METAL_BONDS else before.bonds
    )
    np.testing.assert_array_equal(after.bonds[: len(old)], old)
    # The new atoms have one bond each and follow the others.
    new = after.bonds[len(old) :]
    assert (new[:, 0] < n).all()
    np.testing.assert_array_equal(new[:, 1], np.arange(n, after.n_atoms))


@pytest.mark.parametrize("name", ADDED)
def test_the_added_atoms_have_room_and_usual_bonds(database, name):
    block = database.get_bb(name)
    symbols = np.array(block.atoms.get_chemical_symbols())
    distances = block.atoms.get_all_distances()
    near = neighbors(block)
    added = range(block.n_atoms - int(ADDED[name][1:]), block.n_atoms)
    for i in {*added, *MOVED.get(name, ())}:
        (partner,) = near[i]
        length = distances[i, partner]
        if symbols[i] == "H":
            # On carbon in E170 and E229, as long as the others there.
            assert 0.84 < length < (1.1 if symbols[partner] == "C" else 0.98)
        else:
            # Carboxylate and uranyl.
            usual = {"C": 1.25, "U": 1.77}[symbols[partner]]
            assert length == pytest.approx(usual, abs=1e-3)
        others = np.ones(block.n_atoms, dtype=bool)
        others[[i, partner]] = False
        others &= symbols != "X"
        hydrogen = symbols == "H"
        # Two of one water molecule are 1.38 apart. The shortest hydrogen bond
        # has 1.67, and carbon behind the partner is about as far.
        if symbols[i] == "H":
            assert distances[i, others & hydrogen].min(initial=9) > 1.35
            assert distances[i, others & ~hydrogen].min() > 1.6
        else:
            assert distances[i, others].min() > 2.1


def test_older_files_are_taken_only_on_request(database, older, tmp_path):
    assert older.bb_list == database.bb_list
    assert older.get_bb("N419").n_atoms == 62
    assert database.get_bb("N419").n_atoms == 66
    # The others are the same, and so are single atoms.
    np.testing.assert_array_equal(
        older.get_bb("N409").atoms.positions,
        database.get_bb("N409").atoms.positions,
    )
    assert older.get_bb("N_octahedral_Fe").n_atoms == 7

    # A folder of the user has nothing to do with it.
    text = (DATABASE / "bbs" / "E14.xyz").read_text()
    (tmp_path / "N419.xyz").write_text(text)
    own = pormake.Database(bb_dir=tmp_path, download=False, repaired=False)
    assert own.get_bb("N419").n_atoms == database.get_bb("E14").n_atoms
    with pytest.raises(pormake.database.BuildingBlockNotFoundError):
        own.get_bb("N17")


def test_the_hydroxides_of_a_zirconium_cluster_alternate(database):
    block = database.get_bb("N419")
    assert block.find_symmetry(1e-3).symbol == "Td"
    oxygen = [
        near[0]
        for i, near in enumerate(neighbors(block))
        if block.atoms.symbols[i] == "H"
    ]
    # Those of the same kind are at the corners of a tetrahedron.
    corners = block.atoms.positions[oxygen]
    distances = np.linalg.norm(corners[:, None] - corners, axis=-1)
    assert len(oxygen) == 4
    assert np.ptp(distances[np.triu_indices(4, 1)]) < 1e-3


def test_the_waters_of_a_paddle_wheel_are_images(database):
    block = database.get_bb("N17")
    assert block.find_symmetry(1e-3).symbol == "D2h"


def test_zirconium_clusters_have_four_hydroxides(blocks):
    """Six metal atoms of charge 4 hold four oxides and four hydroxides.

    Only if eight carboxylates are all that is around, eight oxides balance the
    charge.
    """
    wrong = set()
    for block in blocks:
        symbols, near = block.atoms.symbols, neighbors(block)
        central = [
            i
            for i, others in enumerate(near)
            if symbols[i] == "O"
            and sum(symbols[j] in ("Zr", "Hf") for j in others) == 3
        ]
        hydroxides = sum("H" in symbols[near[i]] for i in central)
        if central and (len(central), hydroxides) != (8, 4):
            wrong.add(block.name)
    assert wrong == {"N241", "N625"}


# Longer bonds are single: 1.54 A between saturated carbon atoms, 1.47 to
# nitrogen, 1.43 to oxygen, and up to 0.07 less next to rings and double bonds.
SINGLE = {"C": 1.47, "N": 1.41, "O": 1.335}


def lacks_hydrogen(block):
    """Tell if a carbon atom with hydrogen has three single bonds only."""
    symbols, positions = block.atoms.symbols, block.atoms.positions
    for i, others in enumerate(neighbors(block)):
        elements = [symbols[j] for j in others]
        if symbols[i] != "C" or len(others) != 3 or "H" not in elements:
            continue
        # The bond at a connection point is a single one, too.
        if all(
            element in "HX"
            or np.linalg.norm(positions[j] - positions[i])
            > SINGLE.get(element, np.inf)
            for j, element in zip(others, elements, strict=True)
        ):
            return True
    return False


def test_carbon_atoms_have_the_hydrogen_that_their_bonds_ask_for(blocks, older):
    # In these, a ring has bonds that are too long, but it is flat and its atoms
    # have all their partners.
    long_rings = {"N201", "N216", "N386", "N547"}
    # A CH2 group on oxygen in N565, see the Handbook. N213 holds an aldehyde.
    wrong = {block.name for block in blocks if lacks_hydrogen(block)}
    assert wrong == long_rings | {"N565", "N213"}

    found = {name for name in ADDED if lacks_hydrogen(older.get_bb(name))}
    assert found == {
        "E76", "E111", "E116", "E119", "E213", "E225", "N190"
    }  # fmt: skip


def valence(metal, length):
    """Return the valence of a bond from a metal atom to oxygen.

    O'Keeffe and Brese, J. Am. Chem. Soc. 113, 3226 (1991).
    """
    first, second = BV_PARAMS[Element(metal)], BV_PARAMS[Element("O")]
    r1, r2, c1, c2 = first["r"], second["r"], first["c"], second["c"]
    difference = (np.sqrt(c1) - np.sqrt(c2)) ** 2
    usual = r1 + r2 - r1 * r2 * difference / (c1 * r1 + c2 * r2)
    return np.exp((usual - length) / 0.37)


def lowest_valence_of_oxygen(block):
    """Return the lowest sum among oxygen atoms on metal atoms only."""
    symbols, positions = block.atoms.symbols, block.atoms.positions
    sums = [
        sum(
            valence(symbols[j], np.linalg.norm(positions[j] - positions[i]))
            for j in others
        )
        for i, others in enumerate(neighbors(block))
        if symbols[i] == "O" and METALS.issuperset(symbols[others])
    ]
    return min(sums, default=2)


def test_oxygen_atoms_without_hydrogen_are_held_by_their_metals(blocks, older):
    """An oxide has a valence sum of 2, a hydroxide 1.2 and water 0.4 or so.

    Between 0.8 and 1.8, the sums of oxides and hydroxides on several atoms
    overlap, so this finds only what is certain.
    """
    wrong = {b.name for b in blocks if lowest_valence_of_oxygen(b) < 0.8}
    assert wrong == {
        *("N18", "N26", "N122", "N169", "N269", "N272", "N320", "N370"),
        *("N391", "N432", "N478", "N541", "N602", "N619", "N624", "N647"),
    }
    assert wrong <= set(DOUBTFUL)

    names = {
        b for b in ADDED if lowest_valence_of_oxygen(older.get_bb(b)) < 0.8
    }
    assert len(names) == 29


def test_doubtful_blocks_are_in_the_handbook(database):
    assert set(DOUBTFUL) <= set(database.bb_list)
    root = Path(__file__).parents[4]
    page = root / "docs" / "handbook" / "data-sources.md"
    if not page.is_file():
        pytest.skip("the Handbook is only in the repository")
    text = page.read_text(encoding="utf-8")
    missing = {name for name in DOUBTFUL if f"`{name}`" not in text}
    assert missing == set()
