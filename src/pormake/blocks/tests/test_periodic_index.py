"""Bundled rods and sheets are found by what they are made of."""

import dataclasses
import itertools
import re
from collections import Counter, defaultdict

import numpy as np
import pytest

import pormake as pm
from pormake.blocks.periodic_index import (
    BLOCK_DIR,
    find_periodic_blocks,
    periodic_block_index,
    removed_blocks,
)
from pormake.decomposer.matching import Colors
from pormake.decomposer.recognition import shape_of_block
from pormake.decomposer.units import lay_on


def names_its_source(block, entry):
    """Return whether a file names the crystal and the article of the index.

    The license of the crystals asks for it, and so does good practice.
    """
    source = block.atoms.info.get("source", "")
    if entry.kind == "linker":
        return True
    named = re.match(r"\S+ in CoRE MOF 2019|COD \d+ ", source)
    return (
        named
        and entry.refcode in source
        and entry.doi in source
        and source.startswith(entry.source)
    )


def test_the_index_agrees_with_every_file():
    """Nothing is in the index alone or in the folder alone."""
    index = periodic_block_index()
    assert set(index) == {path.stem for path in BLOCK_DIR.glob("*.xyz")}
    wrong = []
    for name, entry in index.items():
        block = entry.load()
        numbers = Counter(block.atoms.numbers.tolist())
        lattice = getattr(block, "lattice", np.zeros((0, 3)))
        lengths = np.linalg.norm(lattice, axis=1)
        rank = ("linker", "rod", "sheet").index(entry.kind)
        if (
            dict(numbers) != entry.atom_counts
            or block.n_connection_points != entry.n_connection_points
            or not len(entry.periods) == len(lengths) == rank
            or not np.allclose(lengths, entry.periods, atol=6e-5)
            or not names_its_source(block, entry)
        ):
            wrong.append(name)
    assert wrong == []


def test_bonds_hold_every_rod_and_sheet_together():
    """A row of metal atoms that only linkers join is no rod to build with."""
    loose = []
    for entry in pm.find_periodic_blocks():
        block = entry.load()
        n, k = len(block.atoms), block.periodicity
        # In three periods along each vector, bonds lead from an atom to its image.
        long = block.fitted([3] * k, 3 * block.lattice)
        reached, left = {0}, [0]
        near = [[] for _ in range(len(long.atoms))]
        for i, j in long.bonds.tolist():
            near[i].append(j)
            near[j].append(i)
        while left:
            new = set(near[left.pop()]) - reached
            reached |= new
            left += new
        if len(reached) < 3**k * n:
            loose.append(entry.name)
    assert loose == []


def test_no_block_has_two_names():
    """The decomposer would call a rod by one name today and by the other tomorrow."""
    alike = defaultdict(list)
    for entry in pm.find_periodic_blocks():
        alike[entry.kind, tuple(sorted(entry.atom_counts.items()))].append(
            entry
        )
    twins = []
    for entries in alike.values():
        colors = Colors()
        shapes = [
            colors.paint(shape_of_block(entry.load()))
            for entry in entries
            if len(entries) > 1
        ]
        twins += [
            (entries[i].name, entries[j].name)
            for i, j in itertools.combinations(range(len(shapes)), 2)
            if lay_on(shapes[i], shapes[j], within=1.0) is not None
        ]
    assert twins == []


def test_blocks_are_found_by_what_they_are_made_of():
    """Every condition narrows the result down."""
    rods = pm.find_periodic_blocks(kind="rod", metals="Al")
    assert "Al-MIL-53" in {entry.name for entry in rods}
    assert all("Al" in entry.metals for entry in rods)
    assert all(entry.kind == "rod" for entry in rods)
    few = pm.find_periodic_blocks(
        kind="rod", metals="Al", n_connection_points=4, net="sql", linker="E14"
    )
    assert 0 < len(few) < len(rods)
    assert {entry.n_connection_points for entry in few} == {4}
    counts = [entry.n_crystals for entry in rods]
    assert counts == sorted(counts, reverse=True)
    both = pm.find_periodic_blocks(metals=["Na", "Zn"])
    assert all({"Na", "Zn"} <= set(entry.metals) for entry in both)
    assert pm.find_periodic_blocks(metals="Tc", kind="sheet") == []


def test_combinations_are_among_the_nets_and_linkers_of_crystals():
    """Those that nobody saw in a crystal were not tried."""
    for entry in periodic_block_index().values():
        seen = set(itertools.product(entry.nets, entry.linkers))
        assert set(entry.combinations) <= seen
        assert len(set(entry.combinations)) == len(entry.combinations)
        assert entry.kind != "linker" or not entry.combinations


def test_a_block_knows_what_it_can_be_built_with():
    entry = dataclasses.replace(
        periodic_block_index()["R1"],
        combinations=(("sql", "E14"), ("hxl", "E34")),
    )
    assert entry.goes_with()
    assert entry.goes_with("sql")
    assert entry.goes_with(linker="E34")
    assert entry.goes_with("sql", "E14")
    assert not entry.goes_with("sql", "E34")
    assert not entry.goes_with("hcb")
    assert not dataclasses.replace(entry, combinations=()).goes_with()


@pytest.mark.parametrize(
    "given",
    [{"net": "sql"}, {"linker": "E14"}, {"net": "sql", "linker": "E14"}],
    ids=["net", "linker", "both"],
)
def test_blocks_that_can_be_built_come_first(given):
    """The first ones are what somebody tries."""
    found = pm.find_periodic_blocks(kind="rod", **given)
    good = [entry.goes_with(**given) for entry in found]
    assert good == sorted(good, reverse=True)
    assert True in good
    assert False in good


def test_without_a_net_or_linker_the_order_is_that_of_the_crystals():
    """What cannot be built with a bundled linker may be with another one."""
    found = pm.find_periodic_blocks(kind="rod", metals="Al")
    good = [entry.goes_with() for entry in found]
    assert good != sorted(good, reverse=True)


def test_sheets_are_found_by_the_net_that_builds_them():
    """RCSR has chains only as parts of nets on which no sheet can lie."""
    sheets = pm.find_periodic_blocks(net="stack")
    assert {entry.kind for entry in sheets} == {"sheet"}
    assert len(sheets) > 300
    names = {
        net for each in periodic_block_index().values() for net in each.nets
    }
    assert "qka" not in names


def test_every_block_names_its_crystal():
    """Many crystals have no refcode, only the name of a file or a COD number."""
    index = periodic_block_index()
    assert [name for name, entry in index.items() if not entry.source] == []
    assert index["R1"].source == index["R1"].refcode == "ASOHUL"
    assert index["R285"].source == "ic060771psi20060614"
    assert index["Al-MIL-53"].source == "COD 4002106"
    assert index["dabco"].source == "COD 7038645"


@pytest.mark.parametrize(
    ("complete", "incomplete"),
    [("R52", "R11"), ("R51", "R49"), ("Al-MIL-53", "R16"), ("R12", "R24")],
)
def test_a_rod_without_its_hydrogen_comes_after_the_complete_one(
    complete, incomplete
):
    """R11 and R52 are MIL-53(Fe): without hydrogen, it would need Fe(IV)."""
    index = periodic_block_index()
    assert index[complete].hydrogen == "complete"
    assert index[incomplete].hydrogen == "incomplete"
    assert incomplete in index[complete].twins
    assert complete in index[incomplete].hydrogen_note
    names = [
        entry.name
        for entry in find_periodic_blocks(metals=index[complete].metals)
    ]
    assert names.index(complete) < names.index(incomplete)


def test_vanadium_oxide_needs_no_hydrogen():
    """MIL-47 is V(IV) oxide, R402 is V(III) hydroxide: both exist."""
    index = periodic_block_index()
    assert "H" not in index["R1"].composition
    assert "R402" in index["R1"].twins
    assert {index[n].hydrogen for n in ("R1", "R402")} == {"complete"}


def test_where_the_charge_does_not_tell_the_index_says_so():
    """R1550 could have Co(II) and Co(III) side by side."""
    entry = periodic_block_index()["R1550"]
    assert entry.hydrogen == "unknown"
    assert "it is not known" in entry.hydrogen_note


def test_twins_name_each_other():
    """And only an incomplete block has to have a complete twin."""
    index = periodic_block_index()
    for name, entry in index.items():
        assert bool(entry.hydrogen) == bool(entry.twins)
        states = {index[twin].hydrogen for twin in entry.twins}
        assert all(name in index[twin].twins for twin in entry.twins)
        assert entry.hydrogen != "incomplete" or "complete" in states


def test_a_name_that_was_taken_out_says_why():
    """A script that used R664 or R55 has to learn what to do."""
    with pytest.raises(KeyError, match=r"wrong: O-O of 1\.64 Å"):
        pm.load_periodic_block("R664")
    with pytest.raises(KeyError, match="Use 'R13' instead"):
        pm.load_periodic_block("R55")
    index = periodic_block_index()
    removed = removed_blocks()
    assert not set(removed) & set(index)
    assert all(block.reason for block in removed.values())
    assert {b.instead for b in removed.values()} <= {"", *index}


def test_linkers_are_only_listed_if_asked_for():
    """The question is mostly for a node."""
    names = {entry.name for entry in pm.find_periodic_blocks()}
    linkers = {entry.name for entry in pm.find_periodic_blocks(kind="linker")}
    assert "dobdc-ring" in linkers
    assert not names & linkers


@pytest.mark.parametrize(
    ("given", "message"),
    [({"kind": "chain"}, "rod, sheet"), ({"metals": "Zinc"}, "Zinc")],
)
def test_a_condition_that_cannot_hold_is_refused(given, message):
    """A typing mistake would otherwise look like an empty library."""
    with pytest.raises(ValueError, match=message):
        pm.find_periodic_blocks(**given)
