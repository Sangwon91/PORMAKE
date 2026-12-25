"""Write the table of symmetry operations that pormake.nets.space_groups reads.

It was made once, with pymatgen 2026.10.24, and is not meant to change: the
order of the operations decides the numbers of the slots, which users write
into their scripts. Without arguments, this script compares the table with the
installed pymatgen; ``--write`` replaces it.

    uv run --with pymatgen python .github/scripts/list_space_groups.py
"""

import sys
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
from pymatgen.symmetry.groups import SpaceGroup

import pormake

HEADER = """\
# The symmetry operations of the space groups, one setting per line: its symbols,
# a tab, its operations. The order of the operations decides the numbers of the
# slots of every net. Never sort them. Symbols, operations and order are those of
# pymatgen (MIT license, see LICENSES/pymatgen.txt). Written by
# .github/scripts/list_space_groups.py.
"""


def symbols() -> list[str]:
    """Return every symbol that pymatgen lists, without blanks."""
    found = {*SpaceGroup.sg_encoding, *SpaceGroup.abbrev_sg_mapping}
    found.update(SpaceGroup.full_sg_mapping)
    for entry in SpaceGroup.SYMM_OPS:
        found.update(
            entry[key]
            for key in ("hermann_mauguin", "universal_h_m", "hermann_mauguin_u")
        )
    return sorted(symbol.replace(" ", "") for symbol in found)


def text(matrix: np.ndarray) -> str:
    """Write an operation like ``x+1/2,-y,z``."""
    rows = []
    for row in matrix[:3]:
        terms = [
            f"{'-' if factor < 0 else '+'}{axis}"
            for factor, axis in zip(row[:3], "xyz", strict=True)
            if factor
        ]
        shift = Fraction(row[3]).limit_denominator(24)
        if shift:
            terms.append(f"{'+' if shift > 0 else ''}{shift}")
        rows.append("".join(terms).removeprefix("+"))
    return ",".join(rows)


groups: dict[str, list[str]] = {}
for symbol in symbols():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        operations = SpaceGroup(symbol).symmetry_ops
    line = " ".join(text(op.affine_matrix) for op in operations)
    groups.setdefault(line, []).append(symbol)
table = HEADER + "".join(
    f"{' '.join(names)}\t{line}\n" for line, names in groups.items()
)
path = Path(pormake.__file__).parent / "nets" / "space_groups.txt"
if "--write" in sys.argv[1:]:
    path.write_text(table, newline="\n")
elif path.read_text() != table:
    raise SystemExit(f"{path} differs from the installed pymatgen")
print(f"{len(groups)} settings, {sum(map(len, groups.values()))} symbols")
