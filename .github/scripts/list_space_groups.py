"""Write the tables of space groups that pormake.nets.space_groups reads.

They were made once, with pymatgen 2026.10.24, and are not meant to change: the
order of the operations decides the numbers of the slots, which users write
into their scripts. Without arguments, this script compares the tables with the
installed pymatgen; ``--write`` replaces them.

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
SETTINGS_HEADER = """\
# The settings of the space groups, one per line: the number of the group, its Hall
# symbol, and its Hermann-Mauguin symbols, with tabs between the three. The first of the
# symbols is in space_groups.txt, too. Settings that are not in the International Tables
# come last, with this symbol only. From pymatgen (MIT license, see
# LICENSES/pymatgen.txt). Written by .github/scripts/list_space_groups.py.
"""

# Symbols of one setting in the editions of the International Tables. In newer ones, "e"
# stands for a plane with two glides at once. pymatgen has C2eb for C2ce.
EDITIONS = [
    set(symbols.split("="))
    for symbols in [
        "Abm2=Aem2",
        "Bma2=Bme2",
        "B2cm=B2em",
        "C2mb=C2me",
        "Cm2a=Cm2e",
        "Ac2m=Ae2m",
        "Aba2=Aea2",
        "Bba2=Bbe2",
        "B2cb=B2eb",
        "C2cb=C2ce=C2eb",
        "Cc2a=Cc2e",
        "Ac2a=Ae2a",
        "Cmca=Cmce",
        "Ccmb=Ccme",
        "Abma=Aema",
        "Acam=Aeam",
        "Bbcm=Bbem",
        "Bmab=Bmeb",
        "Cmma=Cmmb=Cmme",
        "Abmm=Acmm=Aemm",
        "Bmcm=Bmam=Bmem",
        "Ccca=Cccb=Ccce",
        "Abaa=Acaa=Aeaa",
        "Bbcb=Bbab=Bbeb",
    ]
]
# These cubic groups were written without the minus, as in "Fm3m".
WITH_INVERSION = {*range(200, 207), *range(221, 231)}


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


def operations_table() -> str:
    """Return the operations of every symbol."""
    groups: dict[str, list[str]] = {}
    for symbol in symbols():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            operations = SpaceGroup(symbol).symmetry_ops
        line = " ".join(text(op.affine_matrix) for op in operations)
        groups.setdefault(line, []).append(symbol)
    return HEADER + "".join(
        f"{' '.join(names)}\t{line}\n" for line, names in groups.items()
    )


def settings_table(operations: str) -> str:
    """Return the names of every setting."""
    same: dict[str, set[str]] = {}
    for line in operations.splitlines():
        if not line.startswith("#"):
            names = {
                name.partition(":")[0]
                for name in line.split("\t")[0].split(" ")
            }
            for name in names:
                same.setdefault(name, set()).update(names)
    usual, moved = [], []
    standard: dict[int, str] = {}
    for entry in SpaceGroup.SYMM_OPS:
        number, hall = entry["number"], entry["hall"].strip()
        symbol = entry["universal_h_m"].replace(" ", "")
        if "," in hall:
            # The axes were changed, and the other names mean the usual ones.
            moved.append(f"{number}\t{hall}\t{symbol}\n")
            continue
        name = symbol.partition(":")[0]
        names = {name}
        for edition in EDITIONS:
            names |= edition if name in edition else set()
        # The full symbol is listed for the first origin only.
        names = names.union(*(same.get(other, set()) for other in names))
        names.add(entry["short_h_m"])
        if number in WITH_INVERSION:
            names |= {other.replace("-3", "3") for other in names}
        if 3 <= number <= 15:
            # Files write P21/c for P21/n and P21/a as well.
            names.add(standard.setdefault(number, entry["short_h_m"]))
        names = {other.replace("_", "").replace(" ", "") for other in names}
        line = " ".join([symbol, *sorted(names - {name})])
        usual.append(f"{number}\t{hall}\t{line}\n")
    return SETTINGS_HEADER + "".join(usual + moved)


folder = Path(pormake.__file__).parent / "nets"
operations = operations_table()
for name, table in (
    ("space_groups.txt", operations),
    ("space_group_settings.txt", settings_table(operations)),
):
    path = folder / name
    if "--write" in sys.argv[1:]:
        path.write_text(table, newline="\n")
    elif path.read_text() != table:
        raise SystemExit(f"{path} differs from the installed pymatgen")
    print(f"{name}: {sum(line[0] != '#' for line in table.splitlines())} lines")
