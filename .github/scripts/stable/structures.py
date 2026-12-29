"""Ask which missed errors change a result outside the tests."""

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from queue import Queue

import crystals
import record

SCRIPT = Path(__file__).resolve()
TESTS = record.ROOT / "tests"
SECONDS = 20


def crystal_id(name):
    """Match the short test names to cleaned and numbered CoRE files."""
    stem = Path(name).stem.casefold()
    return re.sub(r"^([a-z]{6})\d*(?:_.*)?$", r"\1", stem)


def development(data, known):
    """Pick the middle of each equal interval after removing test crystals."""
    used = {crystal_id(name) for name in known}
    for folder, dirs, files in os.walk(data):
        if Path(folder) == data:
            dirs.remove("samples")
        used.update(crystal_id(f) for f in files if f.lower().endswith(".cif"))
    for kind, count in (("mofs", 120), ("cofs", 30)):
        path = data / "samples" / f"{kind}-development.txt"
        names = path.read_text("utf-8").splitlines()
        names = [n for n in names if crystal_id(n) not in used]
        if len(set(names)) != len(names) or len(names) < count:
            raise ValueError(f"Repeated or too few crystals in {path.name}")
        for i in range(count):
            name = names[(2 * i + 1) * len(names) // (2 * count)]
            if Path(name).name != name or not name.lower().endswith(".cif"):
                raise ValueError(f"Invalid crystal name in {path.name}")
            yield kind, name


def locate(roots, kind, name):
    """Accept collection roots or separate folders without scanning them."""
    core = Path("core-mof-2019-asr")
    places = (
        ["curated-cofs"]
        if kind == "cofs"
        else [core / "structure_11660", core / "disorder_360"]
    )
    paths = [root / sub / name for root in roots for sub in [".", *places]]
    matches = [p.absolute() for p in paths if p.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one copy of {name}")
    return str(matches[0])


def package():
    """Draw from the same builds as limit four, independent of file order."""
    import builds

    import pormake as pm

    rng = random.Random(6)
    db = pm.Database(download=False)
    nets = rng.sample(sorted(db.topology_list), 40)
    entries = sorted(pm.find_periodic_blocks(), key=lambda e: e.name)
    periodic = [c for e in entries for c in builds.periodic_cases(e)]
    return [builds.Case("nets", n) for n in nets] + rng.sample(periodic, 20)


def cases(roots):
    """Keep the crystal files out of the saved names and the report."""
    import results

    # CASES includes the crystals from systems.cases() as well.
    known = [name for name in results.CASES if name.lower().endswith(".cif")]
    chosen = {
        name: locate(roots, kind, name)
        for kind, name in development(TESTS / "data", known)
    }
    for case in package():
        name = " ".join(filter(None, asdict(case).values()))
        chosen[name] = asdict(case)
    return chosen


def crystal(path):
    """Include refusals even when the second attempt succeeds."""
    import results

    import pormake as pm
    from pormake.rods_sheets.periodic_builder import PeriodicBuildError

    result = crystals.Result()
    parts = crystals._decompose(Path(path), result)
    answer = {"refusals": result.refused}
    if parts is not None:
        answer["build"] = results.describe(parts.build())
        for i, net in enumerate(parts.frameworks, 1):
            stage = f"by type {i}"
            try:
                b = net.blocks_by_type
                builder = pm.PeriodicBuilder() if net.has_rods else pm.Builder()
                built = builder.build_by_type(
                    b.topology, b.node_bbs, b.edge_bbs
                )
            except (pm.DecompositionError, PeriodicBuildError) as error:
                crystals._refusal(result, stage, error)
            else:
                answer[stage] = results.describe(built)
    elif not result.refused:
        raise ValueError("No answer from decompose")
    if result.defects:
        raise ValueError(result.defects[0])
    return answer


def build(recipe):
    """As in limit four, only a periodic build can refuse with a reason."""
    import builds
    import results
    import systems

    import pormake as pm

    case = builds.Case(**recipe)
    periodic = case.kind in ("rods", "sheets")
    if periodic:
        # Layer nets are absent from the bundled 3D net collection.
        db = builds.database()
        net = systems.topology(db, case.net)
        nodes = dict.fromkeys(
            net.unique_node_types.tolist(), db.get_bb(case.name)
        )
        linker = db.get_bb(case.linker)
    else:
        net, nodes, linker = builds.inputs(case)
    edges = dict.fromkeys(map(tuple, net.unique_edge_types.tolist()), linker)
    builder = pm.PeriodicBuilder() if periodic else pm.Builder()
    try:
        built = builder.build_by_type(net, nodes, edges, wrap=False)
    except builds.PeriodicBuildError as error:
        if not periodic or not str(error).strip():
            raise
        return {"refusal": str(error)}
    return results.describe(built)


def trace():
    """One clean case per interpreter makes each line event necessary once."""
    prefix = str(Path.cwd() / "src/pormake") + os.sep
    lines = defaultdict(set)
    imports = defaultdict(set)
    mon = sys.monitoring
    tool = mon.COVERAGE_ID

    def line(code, number):
        """Ignore libraries and store paths relative to the checkout."""
        if code.co_filename.startswith(prefix):
            inside = code.co_filename[len(prefix) :].replace(os.sep, "/")
            name = f"src/pormake/{inside}"
            lines[name].add(number)
            if code.co_name == "<module>":
                imports[name].add(number)
        return mon.DISABLE

    mon.use_tool_id(tool, "structure lines")
    mon.register_callback(tool, mon.events.LINE, line)
    mon.set_events(tool, mon.events.LINE)
    return lines, imports


def explain(why, old, new):
    """Name the changed part instead of dumping a framework or a long list."""
    if why.startswith(":"):
        if old.get("refusals") != new.get("refusals"):
            return "different refusal"
        if "refusal" in old or "refusal" in new:
            return "changed between build and refusal"
        return "different set of builds"
    field, _, text = why.partition(":")
    if len(why) > 100 or text.startswith((" [", " {")):
        return f"{field} changed"
    return why


def worker(tasks, clean):
    """Stop at the first difference so a broad change rarely needs all cases."""
    lines, imports = trace() if clean else ({}, {})
    import results

    import pormake as pm

    pm.log.disable_print()
    for name, numbers in lines.items():
        imports[name].update(numbers)
    for i, task in enumerate(tasks):
        start = time.monotonic()
        Path("progress").write_text(str(i))
        case = task["case"]
        value = crystal(case) if isinstance(case, str) else build(case)
        answer = results.as_written(value)
        if clean:
            return {
                "seconds": time.monotonic() - start,
                "answer": answer,
                "imports": {k: sorted(v) for k, v in imports.items()},
                "lines": {k: sorted(v) for k, v in lines.items()},
            }
        if why := results.find_change(task["answer"], answer):
            return {
                "case": task["name"],
                "why": explain(why, task["answer"], answer),
            }
    return {}


def watch(child, tasks, progress, clean):
    """Enforce deadlines from outside, even if native code hangs."""
    index = -1
    deadline = time.monotonic() + SECONDS
    while child.poll() is None:
        current = progress.read_text()
        if current and int(current) != index:
            index = int(current)
            extra = 0 if clean else 10 * tasks[index]["seconds"]
            deadline = time.monotonic() + SECONDS + extra
        if time.monotonic() >= deadline:
            child.kill()
            return "timeout"
        time.sleep(0.025)
    return f"exit {child.returncode}" if child.returncode else ""


def run(folder, tasks, clean=False):
    """Use the private package even when another copy is installed."""
    progress = folder / "progress"
    progress.write_text("")
    (folder / "tasks").write_text(json.dumps(tasks))
    output = folder / "answer"
    output.unlink(missing_ok=True)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(folder / "src"), str(TESTS)]),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        OPENBLAS_NUM_THREADS="1",
        PORMAKE_OFFLINE="1",
        PORMAKE_CACHE_DIR=str(folder / "cache"),
    )
    log = folder / "errors"
    with (
        log.open("w") as errors,
        subprocess.Popen(
            [sys.executable, str(SCRIPT), "clean" if clean else "changed"],
            cwd=folder,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=errors,
        ) as child,
    ):
        try:
            error = watch(child, tasks, progress, clean)
        finally:
            if child.poll() is None:
                child.kill()
    if error or not output.exists():
        last = progress.read_text()
        name = tasks[int(last or 0)]["name"]
        details = log.read_text(errors="replace").splitlines()
        if details and error != "timeout":
            error += " " + details[-1][:150]
        return {"case": name, "why": error or "missing answer"}
    return json.loads(output.read_text())


def copies(stack, processes):
    """Share only the unmodified test helpers, never installed bytecode."""
    pool = Queue()
    for _ in range(processes):
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        shutil.copytree(
            record.ROOT / "src/pormake",
            folder / "src/pormake",
            ignore=shutil.ignore_patterns("__pycache__", "tests"),
        )
        pool.put(folder.resolve())
    return pool


def baseline(pool, directory, cases):
    """Save each attempt separately so even the first pass can resume."""
    import checks
    import results

    directory.mkdir(parents=True, exist_ok=True)
    jobs = [
        (directory / f"{i}-{n}.json", [{"case": case, "name": name}])
        for n in range(2)
        for i, (name, case) in enumerate(cases.items())
    ]

    def attempt(folder, job):
        """Only a slow case may fail to return an answer."""
        path, tasks = job
        row = run(folder, tasks, clean=True)
        if "why" in row and row["why"] != "timeout":
            raise RuntimeError(f"Unchanged copy failed: {row}")
        checks.save(path, row)

    pending = [job for job in jobs if not job[0].exists()]
    for i, _ in enumerate(checks.parallel(pool, pending, attempt), 1):
        if i % 20 == 0:
            print(f"Finished {i}/{len(pending)} clean runs", flush=True)
    kept, notes = [], []
    for i, (name, case) in enumerate(cases.items()):
        pair = [
            json.loads((directory / f"{i}-{n}.json").read_text())
            for n in range(2)
        ]
        duration = max(r.get("seconds", SECONDS + 1) for r in pair)
        if duration > SECONDS:
            notes.append(f"Left out {name}: over {SECONDS} seconds")
        elif results.find_change(pair[0]["answer"], pair[1]["answer"]):
            notes.append(f"Left out {name}: different answers")
        else:
            kept.append(
                {"name": name, "case": case, "seconds": duration, "runs": pair}
            )
    if len(notes) * 10 > len(cases):
        raise ValueError("Over 10 % left out\n" + "\n".join(notes))
    return sorted(kept, key=lambda r: r["seconds"]), notes


def signature(cases):
    """Moving the collections should not invalidate identical inputs."""
    import build_cases
    import checks

    recipes = [
        (name, checks.digest(Path(c)) if isinstance(c, str) else c)
        for name, c in cases.items()
    ]
    inputs = [
        record.git("rev-parse", "HEAD"),
        build_cases.environment(),
        recipes,
    ]
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def edits(rows):
    """Use only IDs of possible changes, never a patch supplied in a review."""
    import checks

    wanted = {row["file"] for row in rows}
    files = {
        path.relative_to(record.ROOT).as_posix()
        for path in (record.ROOT / checks.PACKAGE).rglob("*.py")
        if "tests" not in path.relative_to(record.ROOT).parts
    }
    available = {
        checks.identifier(c): c
        for name in wanted & files
        for c in checks.Source(record.ROOT, name).changes()
    }
    chosen = {}
    for row in rows:
        key = row["id"]
        c = available.get(key)
        if not c or (c.file, c.line) != (row["file"], row["line"]):
            raise ValueError(f"Unknown change {key}")
        chosen[key] = c
    return chosen


def selection(change, kept):
    """Imports affect all cases, including those run in another process."""

    def reached(run, field):
        """Use the union of both passes to avoid losing a witness."""
        return change.line in run[field].get(change.file, ())

    shared = any(reached(r, "imports") for k in kept for r in k["runs"])
    return [
        {
            "name": k["name"],
            "case": k["case"],
            "seconds": k["seconds"],
            "answer": k["runs"][0]["answer"],
        }
        for k in kept
        if shared or any(reached(r, "lines") for r in k["runs"])
    ]


def try_change(folder, job):
    """Restore the private source even after a crash or timeout."""
    change, tasks = job
    if not tasks:
        return {"result": "unreached"}
    path = folder / change.file
    old = path.read_bytes()
    start = time.monotonic()
    try:
        path.write_bytes(change.apply(old))
        difference = run(folder, tasks)
    finally:
        path.write_bytes(old)
    return {
        "result": "changed" if difference else "same",
        "seconds": round(time.monotonic() - start, 3),
        **difference,
    }


def remaining(review, path, suite, changes, kept):
    """Reuse answers by ID without overwriting a more recent human review."""
    saved = {}
    if path.exists():
        previous = json.loads(path.read_text("utf-8"))
        if previous["origin"] == review["origin"]:
            saved = {r["id"]: r.get("structure") for r in previous["survivors"]}
    for row in review["survivors"]:
        key = row["id"]
        for answer in (row.pop("structure", None), saved.get(key)):
            if answer and answer.get("suite") == suite:
                row["structure"] = answer
                break
        else:
            change = changes[key]
            yield change, selection(change, kept)


def compare(pool, review, path, suite, changes, kept):
    """Save the entire review atomically after each completed survivor."""
    import checks

    jobs = list(remaining(review, path, suite, changes, kept))
    rows = {row["id"]: row for row in review["survivors"]}
    checks.save(path, review)
    for (change, _), result in checks.parallel(pool, jobs, try_change):
        key = checks.identifier(change)
        rows[key]["structure"] = dict(suite=suite, **result)
        checks.save(path, review)
        print(change.file, change.line, result, flush=True)


def measure(args, origin):
    """Allow a local machine to try a draw made by another interpreter."""
    review = json.loads(args.survivors.read_text("utf-8"))
    for field in ("commit", "sources", "program"):
        if review["origin"].get(field) != origin[field]:
            raise ValueError("Survivors from another commit or program")
    changes = edits(review["survivors"])
    sys.path.insert(0, str(TESTS))
    chosen = cases(args.crystals)
    key = signature(chosen)
    with ExitStack() as stack:
        pool = copies(stack, args.processes)
        kept, notes = baseline(pool, args.out / key, chosen)
        review["structure_notes"] = notes
        for note in notes:
            print(note, flush=True)
        suite = hashlib.sha256(json.dumps([key, notes]).encode()).hexdigest()
        path = args.out / "survivors.json"
        compare(pool, review, path, suite, changes, kept)


if __name__ == "__main__":
    tasks = json.loads(Path("tasks").read_text())
    Path("answer").write_text(json.dumps(worker(tasks, sys.argv[1] == "clean")))
