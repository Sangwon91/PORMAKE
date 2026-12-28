"""Compare ten conventional cells and the cost of building them.

Five fresh processes per material. Measure CPU seconds and the increase in
peak resident bytes after importing the builder and database. On an Apple M4
with Python 3.12, 3 serial rounds and 10 with two builds running at once gave
worst ratios of 1.56 for single CPU times and 2.29 for memory. Across windows
of five, the medians differed by factors of at most 1.09 and 1.08 (1.12 for
elapsed time including startup). Import costs are reported separately.
Sustained load still matters. With a load average over eight, the five-run
record took up to 1.39 times the median CPU time of those 13 rounds.

No recipe here can legitimately be refused. A failed repeat costs one
material in both counts. The worst cell over all repeats counts.
"""

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import build_cases

SCRIPT = Path(__file__)
SPEED = SCRIPT.with_name("speed.json")
REPEATS = 5


class Material(NamedTuple):
    """One length for cubic cells, a and c for hexagonal axes, in Å."""

    net: str
    nodes: tuple[str, ...]
    linker: str | None
    lengths: tuple[float, ...]


ZN = ("N_tetrahedral_Zn",)
SI = ("N_tetrahedral_Si",)
MATERIALS = {
    "HKUST-1": Material("tbo", ("N10", "N409"), None, (26.34,)),
    "MOF-5": Material("pcu", ("N16",), "E14", (25.82,)),
    "UiO-66": Material("fcu", ("N419",), "E14", (20.75,)),
    "UiO-67": Material("fcu", ("N419",), "E34", (26.88,)),
    "ZIF-8": Material("sod", ZN, "E_2-methylimidazolate", (17.01,)),
    "ZIF-7": Material("sod", ZN, "E_benzimidazolate", (22.99, 15.76)),
    "Co(nIm)₂": Material(
        "rho", ("N_tetrahedral_Co",), "E_2-nitroimidazolate", (29.03,)
    ),
    "Faujasite, SiO₂": Material("fau", SI, "E_oxide", (24.26,)),
    "LTA, SiO₂": Material("lta", SI, "E_oxide", (11.86,)),
    "Quartz": Material("qtz", SI, "E_oxide", (4.91, 5.41)),
}


def build(material):
    """Build using the node type order in the Handbook."""
    import pormake as pm

    db = pm.Database()
    nodes = {i: db.get_bb(n) for i, n in enumerate(material.nodes)}
    edges = {(0, 0): db.get_bb(material.linker)} if material.linker else {}
    return pm.Builder().build_by_type(db.get_topo(material.net), nodes, edges)


def measure(name):
    """Measure one build in a newly started interpreter."""
    import resource

    def peak():
        """Return peak resident bytes on macOS or Linux."""
        scale = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale

    start = time.process_time()
    import pormake as pm

    _ = pm.Builder, pm.Database

    pm.log.disable_print()
    before = peak()
    ready = time.process_time()
    framework = build(MATERIALS[name])
    elapsed = time.process_time() - ready
    memory = peak() - before
    cell = framework.atoms.cell
    if name == "ZIF-7":
        from ase.cell import Cell

        a, b, c = cell
        cell = Cell.new([a - b, b - c, (a + b + c) / 2])
    return {
        "time": elapsed,
        "memory": memory,
        "import_time": ready - start,
        "import_memory": before,
        "cell": cell.cellpar().tolist(),
    }


def processor():
    """Read the CPU model without a hostname or user identifier."""
    if sys.platform == "darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    raise RuntimeError("cannot identify the CPU model for speed measurements")


def cell_error(lengths, cell):
    """Return the largest percent error, at least 100 for broken symmetry."""
    a, b, c, alpha, beta, gamma = cell
    if not all(map(math.isfinite, cell)):
        raise ValueError("nonfinite cell")
    cubic = len(lengths) == 1
    target = (lengths[0], lengths[0], lengths[-1])
    error = max(
        100 * abs(x / y - 1) for x, y in zip((a, b, c), target, strict=True)
    )
    equal = (a, b, c) if cubic else (a, b)
    angles = (alpha - 90, beta - 90, gamma - (90 if cubic else 120))
    if max(equal) - min(equal) > 0.001 or max(map(abs, angles)) > 0.01:
        return max(100, error)
    return error


def summarize(names, samples):
    """Keep a material only if all repeats succeeded, with notes for failures."""
    costs, errors, notes = {}, {}, []
    for name in names:
        rows = [samples[f"{i} {name}"] for i in range(REPEATS)]
        failures = [row["error"] for row in rows if "error" in row]
        if failures:
            notes.append(
                f"{name} — {len(failures)} failed, {', '.join(failures)}"
            )
            continue
        errors[name] = max(
            cell_error(MATERIALS[name].lengths, row["cell"]) for row in rows
        )
        costs[name] = {
            k: statistics.median(row[k] for row in rows)
            for k in ("time", "memory", "import_time", "import_memory")
        }
        if errors[name] >= 100:
            notes.append(
                f"{name} — check lengths and angles, {rows[0]['cell']}"
            )
    return costs, errors, notes


def ratios(costs, baseline):
    """Return each maximum over materials with a usable measurement."""
    return {
        f"{key} compared with the record": max(
            (row[key] / baseline[name][key] for name, row in costs.items()),
            default=0,
        )
        for key in ("time", "memory")
    }


def reference(cpu):
    """Refuse comparisons between different processor models."""
    previous = json.loads(SPEED.read_text("utf-8"))
    if previous["processor"] != cpu:
        raise ValueError(
            f"record for {previous['processor']} cannot measure {cpu}"
        )
    return previous


def main(arguments: Sequence[str]) -> None:
    """Write a reference on request, otherwise measure limits 3 and 8."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args(arguments)
    if args.limit is not None and (args.limit < 1 or args.record):
        parser.error("use a positive limit only for a trial without --record")
    cpu = processor()
    previous = None if args.record else reference(cpu)
    names = list(MATERIALS)[: args.limit]
    ids = [f"{i} {name}" for i in range(REPEATS) for name in names]
    key = build_cases.fingerprint(
        [SCRIPT],
        [build_cases.environment(), cpu, ids, args.processes, previous],
    )
    results = build_cases.collect(args.out, SCRIPT, ids, key, args.processes)
    costs, errors, notes = summarize(names, results)
    if args.record:
        if notes or any(row["memory"] <= 0 for row in costs.values()):
            raise ValueError(f"cannot record incomplete measurements {notes}")
        data = {
            "processor": cpu,
            "python": platform.python_version(),
            "materials": costs,
        }
        SPEED.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf-8"
        )
        return

    trial = args.limit is not None
    build_cases.report(
        args.out,
        3,
        {
            "materials": len(errors),
            "largest error of a cell length in %": max(
                errors.values(), default=0
            ),
        },
        notes + [f"{name} — {error:.5g} %" for name, error in errors.items()],
        trial,
    )
    baseline = previous["materials"]
    details = [f"{cpu}, record with Python {previous['python']}"]
    for name, row in costs.items():
        details.append(
            f"{name} — {row['time']:.4g} CPU s ({row['time'] / baseline[name]['time']:.3g}×), "
            f"{row['memory'] / 2**20:.3g} MiB ({row['memory'] / baseline[name]['memory']:.3g}×), "
            f"import {row['import_time']:.4g} CPU s, {row['import_memory'] / 2**20:.3g} MiB"
        )
    build_cases.report(
        args.out,
        8,
        {"materials": len(costs), **ratios(costs, baseline)},
        notes + details,
        trial,
    )


if __name__ == "__main__":
    print(json.dumps(measure(sys.argv[1].split(" ", 1)[1]), allow_nan=False))
