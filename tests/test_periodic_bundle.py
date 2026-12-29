"""The rules of .github/scripts for the rods and sheets that come with PORMAKE."""

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from ase.data import covalent_radii

import pormake as pm
from pormake.blocks.metals import is_metal
from pormake.blocks.periodic_block import PeriodicBlock, _nearest_images
from pormake.blocks.periodic_index import (
    load_periodic_block,
    periodic_block_index,
)
from pormake.decomposer.bonding import BRIDGED_BOND_SCALE, MAX_BRIDGED_BOND

SCRIPTS = Path(__file__).parents[1] / ".github" / "scripts"

if not SCRIPTS.is_dir():
    pytest.skip("a source archive has no scripts", allow_module_level=True)

sys.path.insert(0, str(SCRIPTS))
try:
    from hydrogen_twins import find_twins, judge_hydrogen
    from judge_blocks import Judge, complete
    from try_periodic_blocks import works
finally:
    sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def blocks():
    """Return all bundled rods, sheets and linkers by name."""
    index = periodic_block_index()
    return {name: load_periodic_block(name) for name in index}


def changed(block, *, without=(), swap=None, more=(), moved=None):
    """Return a block without some atoms, or with other, more or moved atoms.

    ``more`` has a symbol, a position and the atom that it is bonded to for each, and
    ``moved`` the new position by atom.
    """
    atoms, bonds = block.atoms.copy(), block.bonds.tolist()
    for atom, position in (moved or {}).items():
        atoms.positions[atom] = position
    for atom, symbol in (swap or {}).items():
        atoms[atom].symbol = symbol
    for symbol, position, owner in more:
        bonds.append([owner, len(atoms)])
        atoms.append(symbol)
        atoms.positions[-1] = position
    keep = [i for i in range(len(atoms)) if i not in without]
    new = {old: i for i, old in enumerate(keep)}
    bonds = [(new[i], new[j]) for i, j in bonds if i in new and j in new]
    return PeriodicBlock.from_atoms(atoms[keep], block.name, bonds)


def test_no_bundled_block_has_atoms_that_cannot_be(blocks):
    """Two places of one atom, wrong elements, and carbon without hydrogen."""
    wrong = {}
    for name, block in blocks.items():
        judge = Judge(block)
        if judge.faults or judge.lacks:
            wrong[name] = judge.faults, judge.lacks
    assert wrong == {}


def test_no_bundled_block_bonds_ions_that_share_a_donor(blocks):
    """The list of a file has only bonds that ``decompose`` would find as well."""
    database = pm.Database(download=False)
    finite = {name: database.get_bb(name) for name in database.bb_list}
    wrong = []
    for name, block in (finite | blocks).items():
        numbers, bonds = block.atoms.numbers, block.bonds
        vectors = bond_vectors(block)
        ends = [(i, j, v) for (i, j), v in zip(bonds, vectors, strict=True)]
        ends += [(j, i, -v) for i, j, v in ends]
        donors = defaultdict(list)
        for i, j, vector in ends:
            if is_metal(numbers[i]) and numbers[j] in (7, 8, 9):
                donors[i].append((j, vector))
        for i, j, vector in ends[: len(bonds)]:
            distance = np.linalg.norm(vector)
            limit = BRIDGED_BOND_SCALE * covalent_radii[numbers[[i, j]]].sum()
            if distance > min(limit, MAX_BRIDGED_BOND) and any(
                a == b and np.allclose(to_a, vector + to_b, atol=0.01)
                for a, to_a in donors[i]
                for b, to_b in donors[j]
            ):
                wrong.append((name, i, j))
    assert not wrong


def bond_vectors(block):
    """Return the vector of every bond that a block lists."""
    if isinstance(block, PeriodicBlock):
        return _nearest_images(block.atoms, block.bonds)
    first, second = np.reshape(block.bonds, (-1, 2)).astype(int).T
    return block.atoms.positions[second] - block.atoms.positions[first]


def test_the_index_knows_which_blocks_differ_by_hydrogen(blocks):
    """It says what the charge tells."""
    endless = {n: b for n, b in blocks.items() if isinstance(b, PeriodicBlock)}
    found = {}
    for names in find_twins(endless):
        states = judge_hydrogen([blocks[name] for name in names])
        for name, state in zip(names, states, strict=True):
            found[name] = state, set(names) - {name}
    index = periodic_block_index().items()
    assert found == {
        n: (e.hydrogen, set(e.twins)) for n, e in index if e.hydrogen
    }


def test_two_places_of_one_oxygen_atom_are_seen():
    """The rod of MIL-53 with a second place for an oxygen atom, 0.8 angstrom away."""
    rod = pm.load_periodic_block("Al-MIL-53")
    symbols = rod.atoms.get_chemical_symbols()
    bonds = rod.bonds.tolist()
    oxygen, carbon = next(
        (i, j) if symbols[i] == "O" else (j, i)
        for i, j in bonds
        if {symbols[i], symbols[j]} == {"C", "O"}
    )
    place = rod.atoms.positions[oxygen] + [0, 0, 0.8]
    (fault, *_) = Judge(changed(rod, more=[("O", place, carbon)])).faults
    assert fault == "O-O of 0.80 Å"


def test_an_oxygen_atom_inside_a_metal_atom_is_seen():
    """RAVVUH has Mg-O of 1.59 angstrom, and other crystals of this rod 1.93 to 2.07."""
    rod = pm.load_periodic_block("R14")
    symbols = rod.atoms.get_chemical_symbols()
    metal, vector = next(
        (i, v) if symbols[i] == "Mg" else (j, -v)
        for (i, j), v in zip(rod.bonds.tolist(), rod.bond_vectors, strict=True)
        if {symbols[i], symbols[j]} == {"Mg", "O"}
    )
    step = vector * (1 - 1.59 / np.linalg.norm(vector))
    place = rod.atoms.positions[metal] + step
    faults = Judge(changed(rod, moved={metal: place})).faults
    assert "Mg-O of 1.59 Å" in faults


def test_carbon_in_the_place_of_oxygen_is_seen():
    """In R357 and R358, files of MIL-53 have carbon instead of carboxylate oxygen."""
    rod = pm.load_periodic_block("Al-MIL-53")
    on_carbon = {
        i
        for bond in rod.bonds.tolist()
        for i in bond
        if {*rod.atoms.symbols[bond]} == {"C", "O"}
        and rod.atoms.symbols[i] == "O"
    }
    judge = Judge(changed(rod, swap=dict.fromkeys(on_carbon, "C")))
    assert judge.faults[0].startswith("C on a metal atom")


def carboxylate():
    """Return the rod of MIL-53, a carbon atom of it, its oxygen atoms and what is behind."""
    rod = pm.load_periodic_block("Al-MIL-53")
    symbols = rod.atoms.get_chemical_symbols()
    carbon = symbols.index("C")
    near = {"O": [], "X": []}
    for (i, j), vector in zip(
        rod.bonds.tolist(), rod.bond_vectors, strict=True
    ):
        if carbon in (i, j):
            other = j if i == carbon else i
            near[symbols[other]].append(
                (other, vector * (1 if i == carbon else -1))
            )
    return rod, carbon, near["O"]


@pytest.mark.parametrize(
    ("factor", "fault"), [(0.8, "C-O of 1.01 Å"), (1.2, "C-O of 1.52 Å")]
)
def test_a_carboxylate_with_impossible_bonds_is_seen(factor, fault):
    """In R913 and R1234, C-O is 1.01 and 1.04 angstrom, shorter than in carbon monoxide."""
    rod, _, ((oxygen, vector), _) = carboxylate()
    assert np.linalg.norm(vector) == pytest.approx(1.27, abs=0.01)
    place = rod.atoms.positions[oxygen] + (factor - 1) * vector
    judge = Judge(changed(rod, moved={oxygen: place}))
    assert judge.faults == [fault]


def test_a_carboxylate_a_little_off_is_right():
    """The atoms are there, and their places are for a calculation to correct."""
    rod, _, ((oxygen, vector), _) = carboxylate()
    place = rod.atoms.positions[oxygen] - 0.12 * vector
    assert Judge(changed(rod, moved={oxygen: place})).faults == []


def test_a_straight_carboxylate_is_seen():
    """In R603, one has an angle of 166 degrees."""
    rod, _, ((oxygen, first), (_, second)) = carboxylate()
    away = -second / np.linalg.norm(second) + 0.2 * first
    away *= np.linalg.norm(first) / np.linalg.norm(away)
    place = rod.atoms.positions[oxygen] - first + away
    faults = Judge(changed(rod, moved={oxygen: place})).faults
    assert any(re.fullmatch(r"O-C-O of 1[67]\d°", fault) for fault in faults)


def test_two_carboxylates_with_one_oxygen_atom_are_seen(blocks):
    """In R1735, two that lie on each other had become a ring of C, C and O."""
    rod, carbon, ((oxygen, vector), _) = carboxylate()
    side = np.cross(vector, [0, 0, 1.0])
    side *= 1.3 / np.linalg.norm(side)
    place = rod.atoms.positions[carbon] + vector / 2 + side * 0.87
    block = changed(rod, more=[("C", place, carbon)])
    bonds = [*block.bonds.tolist(), (oxygen, len(block.atoms) - 1)]
    block = PeriodicBlock.from_atoms(block.atoms, "ring", bonds)
    assert "ring of C, C and O with a bond of 1.27 Å" in Judge(block).faults
    # Cyclopropane has the bonds that it should have.
    assert Judge(blocks["S403"]).faults == []


def test_aromatic_ch_that_is_not_flat_is_seen(blocks):
    """In S84, two places of a pyridine ring had become one ring that is folded."""
    block = blocks["R1445"]
    symbols = block.atoms.get_chemical_symbols()
    carbon, hydrogen = next(
        (i, j) if symbols[j] == "H" else (j, i)
        for i, j in block.bonds.tolist()
        if sorted((symbols[i], symbols[j])) == ["C", "H"]
    )
    first, second = (
        vector * (1 if i == carbon else -1)
        for (i, j), vector in zip(
            block.bonds.tolist(), block.bond_vectors, strict=True
        )
        if carbon in (i, j) and hydrogen not in (i, j)
    )
    normal = np.cross(first, second)
    normal *= 0.9 / np.linalg.norm(normal)
    place = block.atoms.positions[hydrogen] + normal
    judge = Judge(changed(block, moved={hydrogen: place}))
    assert judge.faults == ["CH next to a double bond that is not flat"]


# CH2 with NH2, CH2 alone, aromatic rings, and phosphite.
@pytest.mark.parametrize("name", ["S14", "R617", "R1445", "S51"])
def test_missing_hydrogen_is_found_and_added_where_it_was(blocks, name):
    """Without the hydrogen on C, N and P, a block gets it back."""
    block = blocks[name]
    symbols = block.atoms.get_chemical_symbols()
    gone = {
        i if symbols[i] == "H" else j
        for i, j in block.bonds.tolist()
        if "H" in (symbols[i], symbols[j])
        and "O" not in (symbols[i], symbols[j])
    }
    bare = changed(block, without=gone)
    judge = Judge(bare)
    assert judge.faults == []
    assert sum(lack.count for lack in judge.lacks) == len(gone)
    full = complete(bare, judge.lacks)
    assert full is not None
    places = full.atoms.positions[len(bare.atoms) :]
    # The cell counts, as an atom can have got its neighbour from the next period.
    atoms = block.atoms[sorted(gone)]
    for place in places:
        atoms.append("H")
        atoms.positions[-1] = place
        assert min(atoms.get_distances(-1, range(len(gone)), mic=True)) < 0.3
        del atoms[-1]


def test_a_methyl_group_is_not_guessed():
    """It can turn, so that nobody knows where its hydrogen atoms are."""
    rod = pm.load_periodic_block("Al-MIL-53")
    (first, *_) = np.flatnonzero(rod.atoms.numbers == 0)
    judge = Judge(changed(rod, swap={int(first): "C"}))
    assert [lack.count for lack in judge.lacks] == [3]
    assert complete(judge.block, judge.lacks) is None


@pytest.mark.usefixtures("layers")
@pytest.mark.parametrize(
    "combination",
    [
        ("Al-MIL-53", "sql", "E14"),
        ("R1", "sql", "E34"),
        ("S14", "stack", "E14"),
    ],
    ids=["another collection", "rod", "sheet"],
)
def test_a_combination_of_the_index_can_be_built(combination):
    """`make check-combinations` builds all of them, once a week."""
    name, *pair = combination
    assert tuple(pair) in periodic_block_index()[name].combinations
    assert works(combination)


@pytest.mark.usefixtures("layers")
@pytest.mark.parametrize(
    "combination",
    [("R1274", "sql", "E14"), ("R919", "sql", "E25")],
    ids=["refused", "bent bonds"],
)
def test_a_combination_that_cannot_be_built_is_not_in_the_index(combination):
    """Crystals have the net and the linker, but not with this block alone."""
    name, net, linker = combination
    entry = periodic_block_index()[name]
    assert net in entry.nets
    assert linker in entry.linkers
    assert not entry.goes_with(net, linker)
    assert not works(combination)
