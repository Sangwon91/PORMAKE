"""The rules of .github/scripts for the rods and sheets that come with PORMAKE."""

import sys
from pathlib import Path

import numpy as np
import pytest

import pormake as pm
from pormake.blocks.periodic_block import PeriodicBlock
from pormake.blocks.periodic_index import (
    load_periodic_block,
    periodic_block_index,
)

SCRIPTS = Path(__file__).parents[1] / ".github" / "scripts"

if not SCRIPTS.is_dir():
    pytest.skip("a source archive has no scripts", allow_module_level=True)

sys.path.insert(0, str(SCRIPTS))
try:
    from hydrogen_twins import find_twins, judge_hydrogen
    from judge_blocks import Judge, complete
finally:
    sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def blocks():
    """Return all bundled rods, sheets and linkers by name."""
    index = periodic_block_index()
    return {name: load_periodic_block(name) for name in index}


def changed(block, *, without=(), swap=None, more=()):
    """Return a block without some atoms, with another element, or with more atoms.

    ``more`` has a symbol, a position and the atom that it is bonded to for each.
    """
    atoms, bonds = block.atoms.copy(), block.bonds.tolist()
    for atom, symbol in (swap or {}).items():
        atoms[atom].symbol = symbol
    for symbol, position, owner in more:
        bonds.append([owner, len(atoms)])
        atoms.append(symbol)
        atoms.positions[-1] = position
    keep = [i for i in range(len(atoms)) if i not in without]
    new = {old: i for i, old in enumerate(keep)}
    bonds = [(new[i], new[j]) for i, j in bonds if i in new and j in new]
    return PeriodicBlock.from_atoms(block.name, atoms[keep], bonds)


def test_no_bundled_block_has_atoms_that_cannot_be(blocks):
    """Two places of one atom, wrong elements, and carbon without hydrogen."""
    wrong = {}
    for name, block in blocks.items():
        judge = Judge(block)
        if judge.faults or judge.lacks:
            wrong[name] = judge.faults, judge.lacks
    assert wrong == {}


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
