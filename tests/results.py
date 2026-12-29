"""What PORMAKE makes of fixed inputs, as a few numbers per structure.

``tests/data/results.json`` is the record of it. It proves nothing about the
structures, which other tests compare with crystals. It shows that a change of
the code altered a result, wanted or not. ``make data-results`` writes it again.
"""

import json
import os
import re
import sys
import zlib
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from tempfile import TemporaryDirectory

import numpy as np
from net_tools import DATA
from numpy.typing import ArrayLike

import pormake as pm
from pormake.assembly.framework import bond_images_of

sys.path.append(str(DATA.parents[1] / ".github/scripts/stable"))

import materials
import systems

RECORD = DATA / "results.json"

#: What one structure or one search is described by.
type Result = dict[str, object]

# A number of a structure may differ by this much. Five computers with three
# operating systems placed the atoms within 0.00002 angstrom of each other, and an
# atom that moves by 0.01 angstrom changes the waves more.
TOLERANCE = 1e-4

# The numbers of ``info`` that describe how well the blocks fit.
MEASURES = (
    "misfit",
    "strain",
    "max_twist",
    "max_joint_length",
    "min_contact",
    "supercell",
)

# Rounding can change the last digit of these.
_ROUNDED = re.compile(r"-?\d+(\.\d+|(?=%))")


def _waves(framework: pm.Framework) -> list[float]:
    """Return sums over all atoms that depend on where each one is.

    Whole cells between two places do not count, as in a structure factor. Every
    atom has another weight, so an exchange of two atoms shows as well.
    """
    places = framework.atoms.get_scaled_positions(wrap=False)
    orders = np.arange(1, len(places) + 1)
    found = []
    for k, wave in enumerate(((1, 2, 3), (2, -1, 1), (3, 1, -2), (0, 3, 1))):
        weights = np.cos((k + 1.7) * orders) / np.sqrt(len(places))
        total = weights @ np.exp(2j * np.pi * places @ wave)
        found += [total.real, total.imag]
    return found


def _bonds(framework: pm.Framework) -> Result:
    """Return which atoms are bonded, how, and how long the bonds are."""
    i, j = pairs = np.sort(framework.bonds).T
    places = framework.atoms.positions
    images = bond_images_of(framework) @ framework.atoms.cell.array
    first, second = framework.bonds.T
    lengths = np.linalg.norm(places[second] + images - places[first], axis=1)
    listed = pairs[:, np.lexsort((j, i))].astype("<i8")
    return {
        "types": dict(sorted(Counter(framework.bond_types).items())),
        "pairs": zlib.crc32(listed.tobytes()),
        "lengths": [lengths.min(), lengths.mean(), lengths.max()],
    }


def describe(framework: pm.Framework) -> Result:
    """Return the numbers of a structure that a change would alter."""
    info = framework.info
    return {
        "formula": framework.atoms.get_chemical_formula(),
        "cell": framework.atoms.cell.cellpar(),
        "waves": _waves(framework),
        "bonds": _bonds(framework),
        "info": {name: info[name] for name in MEASURES if name in info},
        "doubts": [_ROUNDED.sub("#", d) for d in pm.find_doubts(framework)],
    }


def _crystal(name: str) -> Result:
    """Take a crystal apart and build it again."""
    parts = pm.decompose(systems.CRYSTALS / name, ambiguous="accept")
    lines = _ROUNDED.sub("#", parts.summary()).splitlines()
    # This line names a folder of the computer.
    lines = [line for line in lines if "RCSR was not searched" not in line]
    return {
        "summary": lines,
        **describe(parts.build()),
    }


def _framework(name: str) -> Result:
    """Build one of the structures that systems are compared by."""
    if name in materials.MATERIALS:
        return describe(materials.build(materials.MATERIALS[name]))
    return describe(systems.assemble(*name.split()))


def _build(net: str, node: str, linker: str) -> pm.Framework:
    """Build a net with one type of node and one type of edge."""
    database = pm.Database()
    topology = systems.topology(database, net)
    nodes = {0: database.get_bb(node)}
    return pm.Builder().build_by_type(
        topology, nodes, {(0, 0): database.get_bb(linker)}
    )


def _layers(net: str, node: str, linker: str, pattern: str) -> Result:
    """Stack a layer on itself."""
    layer = _build(net, node, linker)
    if pattern == "slipped":
        return describe(
            pm.stack_layers(
                layer, "serrated", slip=1.2, direction=30, spacing=3.6
            )
        )
    return describe(pm.stack_layers(layer, pattern))


def _copies(net: str, node: str, linker: str, n: int, inverted: bool) -> Result:
    """Put several copies of a framework into each other."""
    framework = _build(net, node, linker)
    return describe(pm.interpenetrate(framework, n, inverted=inverted))


def _most_copies(net: str, node: str, linker: str) -> Result:
    """Search for the largest number of copies."""
    found = pm.max_interpenetration(_build(net, node, linker), 6)
    return {"copies": found.copies, "inverted": found.inverted}


def _larger(net: str, node: str, linker: str) -> Result:
    """Repeat a finished framework."""
    return describe(pm.make_supercell(_build(net, node, linker), (1, 2, 1)))


def _gaps(cap: str | None, metal_cap: str | None) -> Result:
    """Take a cluster and some linkers out of a finished framework."""
    large = pm.make_supercell(_build("pcu", "N16", "E14"), 2)
    slots = pm.draw_blocks(large, {"E14": 5, "N16": 1}, seed=3)
    metal = metal_cap and pm.Database().get_bb(metal_cap)
    return {
        "slots": slots,
        **describe(pm.remove_blocks(large, slots, cap, metal)),
    }


def _ranking(blocks: tuple[str, ...], n_built: int) -> Result:
    """Rank the nets on which some blocks fit."""
    database = pm.Database(download=False)
    fits = pm.rank_nets(
        [database.get_bb(name) for name in blocks],
        database=database,
        n_stretched=10,
        n_built=n_built,
    )
    return {"nets": [fit.topology.name for fit in fits]}


def _nets(numbers: list[int]) -> Result:
    """Look for nets by the numbers of neighbors."""
    database = pm.Database(download=False)
    return {"nets": [net.name for net in database.find_topologies(numbers)]}


def _subgroups(net: str) -> Result:
    """Lower the symmetry of a net in all ways that keep its cell."""
    topology = pm.Database().get_topo(net)
    lower = [
        pm.lower_symmetry(topology, group)
        for group in pm.maximal_subgroups(topology)[:6]
    ]
    return {
        "types": [
            [len(one.unique_node_types), len(one.unique_edge_types)]
            for one in lower
        ],
    }


def _more_cases() -> dict[str, Callable[[], Result]]:
    """Return what the comparison of systems leaves out."""
    layers = (
        ("hcb", "N10", "E14"),
        ("hcb", "N19", "E33"),
        ("sql", "N12", "E14"),
        ("kgm", "N12", "E1"),
        ("hxl", "N5", "E14"),
    )
    patterns = (
        "eclipsed", "staggered", "serrated", "inclined", "abc", "slipped",
    )  # fmt: skip
    copies = (
        ("pcu", "N16", "E14", 2, False),
        ("pcu", "N16", "E33", 3, False),
        ("dia", "N600", "E14", 2, False),
        ("dia", "N600", "E33", 3, False),
        ("nbo", "N12", "E33", 2, False),
        ("srs", "N10", "E14", 2, False),
        ("srs", "N10", "E14", 2, True),
    )
    simple = sorted({one[:3] for one in copies})
    found: dict[str, Callable[[], Result]] = {
        f"{' '.join(layer)} {pattern}": partial(_layers, *layer, pattern)
        for layer in layers
        for pattern in patterns
    }
    for *names, n, inverted in copies:
        name = f"{' '.join(names)} times {n}" + " inverted" * inverted
        found[name] = partial(_copies, *names, n, inverted)
    for names in simple:
        found[f"{' '.join(names)} most copies"] = partial(_most_copies, *names)
        found[f"{' '.join(names)} (1, 2, 1)"] = partial(_larger, *names)
    for cap, metal_cap in (("H", None), ("F", "C_water"), (None, None)):
        found[f"gaps {cap} {metal_cap}"] = partial(_gaps, cap, metal_cap)
    for net in ("pcu", "dia", "tbo", "sod"):
        found[f"{net} subgroups"] = partial(_subgroups, net)
    return found | {
        "nets for N10": partial(_ranking, ("N10",), 3),
        "nets for N10, N153": partial(_ranking, ("N10", "N153"), 2),
        "nets 3, 4": partial(_nets, [3, 4]),
        "nets 6": partial(_nets, [6]),
    }


CASES: dict[str, Callable[[], Result]] = {
    **{
        name: partial(_crystal if name.endswith(".cif") else _framework, name)
        for name in systems.cases()
    },
    **_more_cases(),
}


def as_written(value: object) -> object:
    """Return what a file of JSON says about a result, with few digits."""
    match value:
        case dict():
            return {str(key): as_written(one) for key, one in value.items()}
        case np.ndarray() | list() | tuple():
            return [as_written(one) for one in value]
        case np.bool_() | np.integer():
            return value.item()
        case float() | np.floating():
            return None if np.isnan(value) else round(float(value), 5)
        case _:
            return value


def find_change(old: object, new: object, where: str = "") -> str:
    """Return the first difference between two results, or an empty string."""
    match old, new:
        case dict(), dict() if old.keys() == new.keys():
            pairs = [(old[key], new[key], f"{where} {key}") for key in old]
        case list(), list() if len(old) == len(new):
            pairs = [(a, b, where) for a, b in zip(old, new, strict=True)]
        case (int() | float(), int() | float()) if is_close(old, new):
            return ""
        case _:
            return "" if old == new else f"{where.strip()}: {old} is now {new}"
    return next(filter(None, (find_change(*pair) for pair in pairs)), "")


def is_close(old: ArrayLike, new: ArrayLike) -> bool:
    """Tell whether two numbers differ by no more than on another computer."""
    return bool(np.isclose(old, new, rtol=0, atol=TOLERANCE))


def find_result(name: str) -> object:
    """Return the result of a case as the record has it."""
    return as_written(CASES[name]())


def main() -> None:
    """Write the record again, and tell which entries are different."""
    old = json.loads(RECORD.read_text("utf-8")) if RECORD.exists() else {}
    lines = []
    # As in the tests, only the bundled nets are known.
    os.environ["PORMAKE_OFFLINE"] = "1"
    with (
        TemporaryDirectory() as folder,
        ProcessPoolExecutor(4, initializer=pm.log.disable_print) as pool,
    ):
        os.environ["PORMAKE_CACHE_DIR"] = folder
        for name, new in zip(CASES, pool.map(find_result, CASES), strict=True):
            lines.append(f"{json.dumps(name)}: {json.dumps(new)}")
            if name not in old:
                print(f"new: {name}", flush=True)
            elif change := find_change(old[name], new):
                print(f"changed: {name}, {change}", flush=True)
    RECORD.write_text("{\n" + ",\n".join(lines) + "\n}\n", "utf-8")


if __name__ == "__main__":
    main()
