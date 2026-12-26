"""Add the rods and sheets of libraries to those that come with PORMAKE.

A library is what pormake.decomposer.Library makes of many crystals:

    uv run python .github/scripts/add_periodic_blocks.py --dois dois.json \\
        --origin "CoRE MOF 2019 (https://doi.org/10.5281/zenodo.3370144)" \\
        library-1 library-2

Only blocks are taken from which PORMAKE built the crystal again, and whose atoms are
held together by bonds without the linkers. New ones get the next
free numbers, R1, R2, ... for rods and S1, S2, ... for sheets, those of the most crystals
first. Blocks that are there keep their names and files. The index, by which
pormake.find_periodic_blocks finds them, is written again. The JSON file has the DOI of
the article for each crystal, by the name of its file up to the first "_".

The crystals must be others than those that the index counts already. Without a library,
the script only brings files into the index that somebody has put into the folder.
"""

import argparse
import json
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import fields
from pathlib import Path

import numpy as np

from pormake.blocks.building_block import BuildingBlock
from pormake.blocks.periodic_block import PeriodicBlock, is_periodic_file
from pormake.blocks.periodic_index import (
    BLOCK_DIR,
    COLUMNS,
    INDEX,
    PeriodicBlockEntry,
    periodic_block_index,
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


def described(name, block, entries=(), known=None, source=("", "")):
    """Return what the index says about one block.

    ``known`` is what it said before about the block in other crystals, and ``source`` the
    refcode and the DOI of the crystal that it is from.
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
                if unit["kind"] == "linker"
                and re.fullmatch(r"E\d+", unit["block"])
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
        source = known.refcode, known.doi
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
    )


def write_index(entries):
    """Write the index, sorted by name."""
    lines = ["\t".join(COLUMNS)]
    for name in sorted(entries, key=in_order):
        values = [
            getattr(entries[name], each.name) for each in fields(entries[name])
        ]
        lines.append(
            "\t".join(
                " ".join(map(str, v)) if isinstance(v, tuple) else str(v)
                for v in values
            )
        )
    INDEX.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    periodic_block_index.cache_clear()


def index_all_files():
    """Bring blocks into the index whose files somebody has put into the folder."""
    known = periodic_block_index() if INDEX.exists() else {}
    entries = {}
    for path in BLOCK_DIR.glob("*.xyz"):
        kind = PeriodicBlock if is_periodic_file(path) else BuildingBlock
        doi = re.search(r"doi:([^\s\")]+)", path.read_text(encoding="utf-8"))
        source = "", doi[1] if doi else ""
        name = path.stem
        entries[name] = known.get(name) or described(
            name, kind(path), source=source
        )
    write_index(entries)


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
    entries = dict(periodic_block_index())
    with tempfile.TemporaryDirectory() as folder:
        library = Library(folder)
        for other in given.libraries:
            library.merge(other)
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
            if is_periodic and twin is None:
                twin = find_twin(known.block, entries)
            if twin:
                again[twin] += found
            elif (
                found
                and is_periodic
                and known.block.n_atoms <= MOST_ATOMS
                and holds_together(known.block)
            ):
                new["RS"[known.block.periodicity - 1]].append((known, found))
        for name, found in again.items():
            old = entries[name]
            entries[name] = described(name, old.load(), found, old)
        for letter, blocks in new.items():
            taken = [
                int(n[1:]) for n in entries if re.fullmatch(rf"{letter}\d+", n)
            ]
            blocks.sort(
                key=lambda each: (
                    -len({family(entry["file"]) for entry in each[1]}),
                    each[0].block.n_atoms,
                    each[0].name,
                )
            )
            for number, (known, found) in enumerate(
                blocks, max(taken, default=0) + 1
            ):
                name, source = f"{letter}{number}", crystal(found[0]["file"])
                doi = dois.get(source, "")
                entries[name] = described(
                    name, known.block, found, source=(refcode(source), doi)
                )
                where = f"{source} in {given.origin}"
                if doi:
                    where += f", structure from doi:{doi}"
                write(known.path, BLOCK_DIR / f"{name}.xyz", where)
        write_index(entries)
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
