"""Add the rods and sheets of libraries to those that come with PORMAKE.

A library is what pormake.decomposer.Library makes of many crystals:

    make data-rods ARGS="--dois dois.json library-1 library-2 \\
        --origin 'CoRE MOF 2019 (https://doi.org/10.5281/zenodo.3370144)'"

Only blocks are taken from which PORMAKE built the crystal again, and whose atoms are
held together by bonds without the linkers. New ones get the next
free numbers, R1, R2, ... for rods and S1, S2, ... for sheets, those of the most crystals
first. The JSON file has the DOI of the article for each crystal, by the name of its file up
to the first "_".

judge_blocks.py looks at every block, new or not. One whose atoms cannot be is left out. One
that only lacks hydrogen gets it if its place is certain, unless the complete block is there
already. The names of blocks that are taken out go to removed.tsv with the reason, and no other
block ever gets them. If you find a wrong block that the rules do not see, add a line there and
run the script. All other blocks keep their names and files. The index, by which
pormake.find_periodic_blocks finds them, is written again. hydrogen_twins.py tells for it
which blocks differ only by hydrogen.

The crystals must be others than those that the index counts already. Without a library,
the script only brings files into the index that somebody has put into the folder.
"""

import argparse
import json
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
from hydrogen_twins import are_twins, find_twins, judge_hydrogen
from judge_blocks import Judge, complete

from pormake.blocks.building_block import BuildingBlock
from pormake.blocks.periodic_block import PeriodicBlock, is_periodic_file
from pormake.blocks.periodic_index import (
    BLOCK_DIR,
    INDEX,
    REMOVED,
    PeriodicBlockEntry,
    RemovedBlock,
    periodic_block_index,
    removed_blocks,
)
from pormake.decomposer import Library
from pormake.decomposer.elements import formula
from pormake.decomposer.matching import Colors
from pormake.decomposer.recognition import shape_of_block
from pormake.decomposer.units import lay_on

# Where all bonds are those of the crystal, a linker that is turned about its axis
# does not count (angstrom), and the cell may differ by this share.
NEAR, CELL = 0.5, 0.02

# Blocks are equal if no atom is farther from its counterpart (angstrom), as in a library.
SAME_BLOCK = 1.0

# Blocks with more atoms are of little use for new structures.
MOST_ATOMS = 300

# Nets and linkers that the index names at most for a block.
MOST_NAMES = 5


def is_proven(entry):
    """Return whether the crystal of an entry was built again from its blocks."""
    if entry["status"] != "done" or entry.get("doubts"):
        return False
    if entry["reproduced"]:
        return True
    checks = [
        [check for check in group if check["kind"] == "own net"]
        for group in entry.get("proof") or ()
    ]
    return bool(checks) and all(
        any(
            not check["reason"]
            and check["without_twist"] is not None
            and check["without_twist"] <= NEAR
            and check["cell_change"] <= CELL
            for check in group
        )
        for group in checks
    )


def holds_together(block):
    """Return whether bonds alone join all atoms of a rod or sheet.

    Metal atoms whose oxygen atoms are all counted to the linkers only stand in line.
    """
    positions = block.atoms.positions
    near = defaultdict(list)
    for (i, j), vector in zip(
        block.bonds.tolist(), block.bond_vectors, strict=True
    ):
        near[i].append((j, vector))
        near[j].append((i, -vector))
    reached, left, periods = {0: positions[0]}, [0], [np.zeros(3)]
    while left:
        i = left.pop()
        for j, vector in near[i]:
            place = reached[i] + vector
            if j in reached:
                periods.append(place - reached[j])
            else:
                reached[j] = place
                left.append(j)
    goes_on = np.linalg.matrix_rank(np.array(periods), tol=0.1)
    return len(reached) == len(positions) and goes_on == block.periodicity


def find_twin(block, entries):
    """Return the name of an equal block that comes with PORMAKE already, or None.

    An older version may have read the crystal, which did not know the block.
    """
    new = described("", block)
    colors = Colors()
    shape = colors.paint(shape_of_block(block))
    for name, entry in entries.items():
        if (entry.kind, entry.atom_counts) == (new.kind, new.atom_counts):
            other = colors.paint(shape_of_block(entry.load()))
            if lay_on(other, shape, SAME_BLOCK) is not None:
                return name
    return None


def crystal(file):
    """Return the name of a crystal, without what others added to it."""
    return Path(file).stem.split("_")[0]


def refcode(name):
    """Return the name if it is one of the Cambridge Structural Database."""
    return name if re.fullmatch(r"[A-Z]{6}(\d\d)?", name) else ""


def family(file):
    """Return the letters of a refcode: digits count other measurements."""
    name = crystal(file)
    return name[:6] if refcode(name) else name


def crystal_in(path):
    """Return the name of the crystal from which the header of a file says it is."""
    header = path.read_text(encoding="utf-8").split("\n")[1]
    source = re.search(r'source="([^"]*)"', header)
    if source is None and "Lattice=" in header:
        return ""
    return re.split(r" in | \(", source[1] if source else header)[0]


def is_bundled_linker(name):
    """Return whether a linker comes with PORMAKE, also with the rods and sheets."""
    entry = periodic_block_index().get(name)
    return bool(re.fullmatch(r"E(\d+|_.+)", name)) or (
        entry is not None and entry.kind == "linker"
    )


def described(name, block, entries=(), known=None, source=("", "", "")):
    """Return what the index says about one block.

    ``known`` is what it said before about the block in other crystals, and ``source`` the
    refcode, the DOI and the name of the crystal that it is from.
    """
    nets, linkers = Counter(), Counter()
    for entry in entries:
        # Which net a block belongs to is only clear if there is one.
        if len(entry["nets"]) == 1:
            nets.update(entry["nets"][0]["names"][:1])
        linkers.update(
            {
                unit["block"]
                for unit in entry["units"]
                if unit["kind"] == "linker" and is_bundled_linker(unit["block"])
            }
        )
    count = len({family(entry["file"]) for entry in entries})
    names = [
        [each for each, _ in found.most_common()] for found in (nets, linkers)
    ]
    if known:
        count += known.n_crystals
        names = [
            list(dict.fromkeys([*old, *new]))
            for old, new in zip((known.nets, known.linkers), names, strict=True)
        ]
        source = known.refcode, known.doi, known.source
    kind, periods = "linker", ()
    if isinstance(block, PeriodicBlock):
        kind = {1: "rod", 2: "sheet"}[block.periodicity]
        periods = [
            sum(x * x for x in vector) ** 0.5 for vector in block.lattice
        ]
    return PeriodicBlockEntry(
        name,
        kind,
        formula(block.atoms.numbers[block.atoms.numbers > 0]),
        block.n_connection_points,
        tuple(round(float(x), 4) for x in periods),
        *(tuple(found[:MOST_NAMES]) for found in names),
        count,
        *source,
        # New nets and linkers are only tried by try_periodic_blocks.py.
        combinations=known.combinations if known else (),
    )


def write_index(entries):
    """Write the index."""
    write_table(INDEX, PeriodicBlockEntry, entries)
    periodic_block_index.cache_clear()


def write_table(path, kind, entries):
    """Write a file with a line for each entry, sorted by name."""
    # Two columns have a shorter name than in Python.
    short = {
        "n_connection_points": "connection_points",
        "n_crystals": "crystals",
    }
    names = [each.name for each in fields(kind)]
    lines = ["\t".join(short.get(name, name) for name in names)]
    for name in sorted(entries, key=in_order):
        values = [getattr(entries[name], each) for each in names]
        lines.append(
            "\t".join(
                " ".join(map(_written, v)) if isinstance(v, tuple) else str(v)
                for v in values
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _written(value):
    """Return a value of a column that has several, a pair with a colon."""
    return ":".join(value) if isinstance(value, tuple) else str(value)


def index_all_files():
    """Bring blocks into the index whose files somebody has put into the folder."""
    known = periodic_block_index() if INDEX.exists() else {}
    entries = {}
    for path in BLOCK_DIR.glob("*.xyz"):
        kind = PeriodicBlock if is_periodic_file(path) else BuildingBlock
        doi = re.search(r"doi:([^\s\")]+)", path.read_text(encoding="utf-8"))
        source = "", doi[1] if doi else "", crystal_in(path)
        name = path.stem
        entries[name] = replace(
            known.get(name) or described(name, kind(path), source=source),
            source=crystal_in(path),
        )
    write_index(entries)


def check(block):
    """Return a block with all its hydrogen, or None, and what was wrong with it."""
    judge = Judge(block)
    if judge.faults:
        return None, "; ".join(judge.faults[:3])
    if not judge.lacks:
        return block, ""
    count = sum(lack.count for lack in judge.lacks)
    on = " and ".join(sorted({lack.symbol for lack in judge.lacks}))
    fault = f"without {count} hydrogen atoms on {on}"
    full = complete(block, judge.lacks)
    return full, fault if full else f"{fault}, whose places are not certain"


def add_hydrogen(path, block):
    """Add the last atoms of a block, which are hydrogen, and their bonds to its file."""
    count, header, *lines = path.read_text(encoding="utf-8").splitlines()
    old, n = int(count), len(block.atoms)
    atoms = [
        f"H  {x:12.6f} {y:12.6f} {z:12.6f}"
        for x, y, z in block.atoms.positions[old:]
    ]
    bonds = [f"{i:4d} {j:4d} S" for i, j in block.bonds.tolist() if j >= old]
    header += f' note="{n - old} hydrogen atoms added on C, N or P"'
    lines = [str(n), header, *lines[:old], *atoms, *lines[old:], *bonds]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def right_twin(block, right, entries):
    """Return the name of the most common right block that a wrong one should be."""
    counts = Counter(block.atoms.numbers.tolist())
    n_hydrogen = counts.pop(1, 0)
    found = [
        name
        for name, other in right.items()
        if n_hydrogen <= entries[name].atom_counts.get(1, 0)
        and entries[name].atom_counts | {1: 0} == counts | {1: 0}
        and other.periodicity == block.periodicity
        and are_twins(block, other)
    ]
    return max(found, key=lambda n: entries[n].n_crystals, default=None)


def without_wrong_blocks(entries):
    """Complete the blocks that lack hydrogen, and take out those that are wrong."""
    removed = removed_blocks()
    blocks = {name: entry.load() for name, entry in entries.items()}
    checked = {
        name: (None, removed[name].reason) if name in removed else check(block)
        for name, block in blocks.items()
    }
    right = {
        name: block
        for name, block in blocks.items()
        if not checked[name][1] and isinstance(block, PeriodicBlock)
    }
    entries, counted = dict(entries), defaultdict(set)
    for name, (full, fault) in checked.items():
        if not fault:
            continue
        old, path = entries[name], BLOCK_DIR / f"{name}.xyz"
        twin = None
        if isinstance(blocks[name], PeriodicBlock):
            twin = right_twin(blocks[name], right, entries)
        if full and not twin:
            add_hydrogen(path, full)
            entries[name] = described(name, full, (), old)
            continue
        if twin:
            # The crystals of the wrong block have the right one.
            new = entries[twin]
            families = counted[twin] | {family(new.source)}
            counted[twin] = families | {family(old.source)}
            entries[twin] = replace(
                new,
                n_crystals=new.n_crystals
                + old.n_crystals
                - (family(old.source) in families),
                nets=tuple(dict.fromkeys(new.nets + old.nets))[:MOST_NAMES],
                linkers=tuple(dict.fromkeys(new.linkers + old.linkers))[
                    :MOST_NAMES
                ],
            )
        path.unlink()
        del entries[name]
        if name not in removed:
            removed[name] = RemovedBlock(name, fault, twin or "")
    write_table(REMOVED, RemovedBlock, removed)
    return entries


def with_twins(entries):
    """Say in the index which blocks differ only by hydrogen."""
    entries = {
        name: replace(entry, hydrogen="", twins=())
        for name, entry in entries.items()
    }
    blocks = {
        name: entry.load()
        for name, entry in entries.items()
        if entry.kind != "linker"
    }
    for names in find_twins(blocks):
        found = judge_hydrogen([blocks[name] for name in names])
        for name, state in zip(names, found, strict=True):
            others = sorted(set(names) - {name}, key=in_order)
            entries[name] = replace(
                entries[name], hydrogen=state, twins=tuple(others)
            )
    return entries


def sort_blocks(library, entries):
    """Return the new blocks of a library, and the crystals with blocks of the index."""
    proven = {
        name for name, entry in library.entries.items() if is_proven(entry)
    }
    print(len(library.entries), "crystals,", len(proven), "built again")
    new, again = {"R": [], "S": []}, defaultdict(list)
    for known in library.blocks:
        files = sorted(
            set(known.files) & proven, key=lambda f: (len(crystal(f)), f)
        )
        found = [library.entries[file] for file in files]
        is_periodic = isinstance(known.block, PeriodicBlock)
        twin = known.name if known.name in entries else None
        block, fault = known.block, ""
        if is_periodic and twin is None:
            block, fault = check(block)
            if block is None:
                print("left out:", fault)
                continue
            twin = find_twin(block, entries)
        if twin:
            again[twin] += found
        elif (
            found
            and is_periodic
            and known.block.n_atoms <= MOST_ATOMS
            and holds_together(known.block)
        ):
            new["RS"[block.periodicity - 1]].append(
                (known, found, block, fault)
            )
    return new, again


def main():
    """Write the files of the new blocks and the index."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("libraries", nargs="*", type=Path)
    parser.add_argument("--dois", type=Path)
    parser.add_argument(
        "--origin", help="where the crystals are from, with its DOI"
    )
    given = parser.parse_args()
    if given.libraries and not given.origin:
        parser.error("--origin is needed for the files of new blocks")
    dois = json.loads(given.dois.read_text()) if given.dois else {}

    index_all_files()
    entries = without_wrong_blocks(periodic_block_index())
    write_index(entries)
    with tempfile.TemporaryDirectory() as folder:
        library = Library(folder)
        for other in given.libraries:
            library.merge(other)
        new, again = sort_blocks(library, entries)
        for name, found in again.items():
            old = entries[name]
            entries[name] = described(name, old.load(), found, old)
        for letter, blocks in new.items():
            taken = [
                int(n[1:])
                for n in [*entries, *removed_blocks()]
                if re.fullmatch(rf"{letter}\d+", n)
            ]
            blocks.sort(
                key=lambda each: (
                    -len({family(entry["file"]) for entry in each[1]}),
                    each[0].block.n_atoms,
                    each[0].name,
                )
            )
            for number, (known, found, block, fault) in enumerate(
                blocks, max(taken, default=0) + 1
            ):
                name, source = f"{letter}{number}", crystal(found[0]["file"])
                doi = dois.get(source, "")
                entries[name] = described(
                    name, block, found, source=(refcode(source), doi, source)
                )
                where = f"{source} in {given.origin}"
                if doi:
                    where += f", structure from doi:{doi}"
                path = BLOCK_DIR / f"{name}.xyz"
                write(known.path, path, where)
                if fault:
                    add_hydrogen(path, block)
        write_index(entries)
    write_index(with_twins(entries))
    print({letter: len(blocks) for letter, blocks in new.items()}, "new blocks")


def in_order(name):
    """Return a key that sorts R2 before R10."""
    letters, digits = re.fullmatch(r"(.*?)(\d*)", name).groups()
    return letters, int(digits or 0)


def write(source, target, where):
    """Write a block with a header that says where it is from."""
    count, header, *atoms = source.read_text(encoding="utf-8").splitlines()
    text = "\n".join([count, f'{header} source="{where}"', *atoms]) + "\n"
    target.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
