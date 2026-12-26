"""Bundled rods and sheets are found by what they are made of."""

import itertools
import re
from collections import Counter, defaultdict

import numpy as np
import pytest

import pormake as pm
from pormake.blocks.periodic_index import BLOCK_DIR, periodic_block_index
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
    return named and entry.refcode in source and entry.doi in source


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
