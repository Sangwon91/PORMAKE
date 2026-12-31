"""Measure jobs, Python line coverage and deliberate errors in Python."""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from queue import Queue

import coverage
import record
from _changes import Change, Source
from coverage.parser import PythonParser
from limits import LIMITS

from pormake.platform.bounded import memory_of

PACKAGE = Path("src/pormake")
SEED = 628019
PARTS = 24
# A lookup timed with a warm cache can be the first to decompose a crystal
# on a fresh worker. Allow a minute for that in addition to its usual cost.
COLD_START = 60
WORKER = Path(__file__).with_name("_check_tests.py")


def github(endpoint):
    """Read all pages, including jobs that never got a runner."""
    return json.loads(
        subprocess.check_output(
            [
                "gh",
                "api",
                "--paginate",
                "--slurp",
                f"repos/Sangwon91/PORMAKE/actions/{endpoint}",
            ]
        )
    )


def jobs(commit):
    """Take the newest run for this commit that requested macOS."""
    pages = github(f"workflows/test.yaml/runs?head_sha={commit}&per_page=100")
    eligible = [
        run
        for page in pages
        for run in page["workflow_runs"]
        if run["head_sha"] == commit
        and (
            run["event"] == "workflow_dispatch"
            or (run["event"] == "push" and run["head_branch"] == "main")
        )
    ]
    if not eligible:
        sys.exit(f"No test.yaml run with macOS for {commit}. Start make ci.")
    run = max(eligible, key=lambda r: r["run_number"])
    pages = github(f"runs/{run['id']}/jobs?filter=latest&per_page=100")
    results = [job for page in pages for job in page["jobs"]]
    passed = sum(job["conclusion"] == "success" for job in results)
    count = max(len(results), LIMITS[6]["jobs that passed"].bound)
    notes = [f"GitHub run {run['id']}"]
    notes += [
        f"{j['name']} {j['conclusion'] or j['status']}"
        for j in results
        if j["conclusion"] != "success"
    ]
    if count > len(results):
        notes.append(f"{count - len(results)} jobs missing")
    return passed, count - passed, notes


def digest(path):
    """Bind stored measurements to the bytes that produced them."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(folders):
    """Identify the package, tests, program and scope before doing any work."""
    if record.git(
        "status",
        "--porcelain",
        "--",
        "src",
        "tests",
        "conftest.py",
        "pyproject.toml",
        "uv.lock",
    ):
        sys.exit("Commit changes to the package and tests first.")
    return {
        "commit": record.git("rev-parse", "HEAD"),
        "sources": record.hash_sources(),
        "folders": folders,
        "program": [
            digest(path)
            for path in (
                Path(__file__),
                WORKER,
                WORKER.with_name("_changes.py"),
                WORKER.with_name("structures.py"),
            )
        ],
        "python": sys.version,
        "coverage": coverage.__version__,
    }


def save(path, value):
    """Replace a complete file only after writing its last byte."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def copies(stack, count):
    """Make one private source tree per slot, with the test data and docs."""
    pool = Queue()
    commit = record.git("rev-parse", "HEAD")
    for _ in range(count):
        folder = Path(
            stack.enter_context(tempfile.TemporaryDirectory())
        ).resolve()
        # Some tests read the committed tree, even on a shallow checkout.
        # Use a local file URL so Git copies only the measured revision.
        record.git(
            "clone",
            "--quiet",
            "--depth=1",
            "--no-tags",
            record.ROOT.as_uri(),
            str(folder),
        )
        if record.git("-C", str(folder), "rev-parse", "HEAD") != commit:
            raise RuntimeError("Worker copy belongs to another commit")
        pool.put(folder)
    return pool


def parallel(pool, tasks, function):
    """Run at most one child in each copy. Return results as they finish."""

    def run(task):
        """Return a slot even when its child fails."""
        folder = pool.get()
        try:
            return function(folder, task)
        finally:
            pool.put(folder)

    with ThreadPoolExecutor(pool.qsize()) as executor:
        work = {executor.submit(run, task): task for task in tasks}
        try:
            for future in as_completed(work):
                yield work[future], future.result()
        finally:
            for future in work:
                future.cancel()


def watch(child, progress, times):
    """Bound collection and each test separately. Return why the child ended."""
    deadline = time.monotonic() + 120
    last = ""
    pending = b""
    with progress.open("rb") as stream:
        while True:
            # Poll first so the final read includes even a very fast failure.
            finished = child.poll() is not None
            # The worker may still be writing the last test name.
            *lines, pending = (pending + stream.read()).split(b"\n")
            for line in lines:
                last = json.loads(line)
                normal = times.get(last, 120)
                deadline = time.monotonic() + COLD_START + 10 * normal
            if finished:
                break
            if time.monotonic() > deadline:
                return f"timeout {last}"
            if memory_of(child.pid) > 2 * 2**30:
                return f"memory limit {last}"
            time.sleep(0.05)
    if child.returncode:
        return f"exit {child.returncode} {last or 'during collection'}"
    if pending:
        raise ValueError(
            "Worker exited successfully with an incomplete test name"
        )
    return ""


def execute(folder, paths, times):
    """Run pytest with the private package ahead of the editable install."""
    progress = folder / "progress"
    progress.write_text("")
    save(folder / "selection", list(times))
    result = folder / "times.json"
    result.unlink(missing_ok=True)
    missing = folder / "missing"
    missing.unlink(missing_ok=True)
    env = dict(
        os.environ,
        PYTHONPATH=str(folder / "src"),
        COVERAGE_FILE=str(folder / ".coverage"),
        # The monitoring core ignores changes of context on Python 3.12.
        COVERAGE_CORE="ctrace",
        PORMAKE_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
    )
    env.pop("GH_TOKEN", None)
    log = folder / "worker.log"
    with (
        log.open("w") as output,
        subprocess.Popen(
            [sys.executable, str(WORKER), *paths],
            cwd=folder,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as child,
    ):
        try:
            error = watch(child, progress, times)
        finally:
            if child.poll() is None:
                child.kill()
    if child.returncode == 5 and times and missing.exists():
        return "missing " + missing.read_text("utf-8"), {}
    # A broken package import in conftest is also reported as a usage error.
    if child.returncode in (3, 5) or (
        child.returncode == 4 and "loading conftest" not in log.read_text()
    ):
        raise RuntimeError(log.read_text()[-3000:])
    if error:
        return error, {}
    return "", json.loads(result.read_text("utf-8"))


def baseline(folder, paths):
    """A single failure or an empty part invalidates the measurement."""
    error, times = execute(folder, paths, {})
    if error or not times:
        raise RuntimeError(
            f"Unchanged copy failed ({error})\n"
            + (folder / "worker.log").read_text()[-3000:]
        )
    return times


def collect(folder, task):
    """Save one independent, restartable part of the ordinary coverage run."""
    path, paths, origin = task
    times = baseline(folder, paths)
    data = path.with_suffix(".coverage")
    shutil.copyfile(folder / ".coverage", data)
    save(
        path,
        {
            "origin": origin,
            "part": path.name,
            "times": times,
            "setups": json.loads((folder / "setups.json").read_text("utf-8")),
            "root": str(folder),
            "sha256": digest(data),
        },
    )


def read_part(path, origin):
    """Reject a stale or incomplete pair of timings and coverage contexts."""
    part = json.loads(path.read_text("utf-8"))
    if part["origin"] != origin:
        raise ValueError(f"{path} belongs to another commit, program or scope")
    if part["part"] != path.name:
        raise ValueError(f"Wrong coverage part in {path}")
    data = path.with_suffix(".coverage")
    if digest(data) != part["sha256"]:
        raise ValueError(f"Coverage data changed for {path}")
    return part


def part_count(origin):
    """Use fewer parts for a selection of tests or folders."""
    return 3 if origin.get("tests") else 6 if origin["folders"] else PARTS


def context_files(pool, directory, origin, supplied, number=None):
    """Reuse finished parts on restart, but require a complete run."""
    folders = origin["folders"]
    paths = origin.get("tests") or [str(PACKAGE / f) for f in folders]
    count = part_count(origin)
    manifest = supplied or directory / "coverage.json"
    if (supplied or manifest.exists()) and json.loads(
        manifest.read_text("utf-8")
    ) != origin:
        raise ValueError("Coverage is from another commit, program or scope")
    parts = [manifest.parent / f"part-{i}.json" for i in range(1, count + 1)]
    if number is not None and not 1 <= number <= count:
        raise ValueError(f"Choose a coverage part from 1 to {count}")
    if not supplied:
        todo = [
            (
                p,
                ["--part", f"{i}/{count}", *(paths or ["src", "tests"])],
                origin,
            )
            for i, p in enumerate(parts, 1)
            if not p.exists() and number in (None, i)
        ]
        for task, _ in parallel(pool, todo, collect):
            print(f"Completed {task[0].name}", flush=True)
    if number is not None:
        parts = [parts[number - 1]]
    results = {p: read_part(p, origin) for p in parts}
    if not supplied and number in (None, 1):
        save(manifest, origin)
    return results


@dataclass
class Tests:
    """Tests of the unchanged package and the lines they exercised."""

    times: dict[str, float]
    reached: dict
    percent: float
    setups: dict[str, float] = field(default_factory=dict)

    def selection(self, change):
        """An import can affect any test. Unexecuted lines have no witnesses."""
        names = self.reached.get((change.file, change.line), set())
        direct = names & self.times.keys()
        modules = {n[:-7] for n in names if n.endswith("|module")}
        related = {k for k in self.times if k.partition("::")[0] in modules}
        if "" in names or (names and change.shared):
            names = self.times.keys()
        else:
            names = direct | related

        # A browser, for example, starts again whenever pytest returns
        # to its module. Run each expensive group together, fastest first.
        def order(name):
            """Order groups by startup time, then tests by measured time."""
            path = name.partition("::")[0]
            setup = self.setups.get(path)
            cost = setup if setup else self.times[name]
            return name not in direct, cost, path, self.times[name], name

        return {k: self.times[k] for k in sorted(names, key=order)}

    def budgets(self, times):
        """Allow the first selected case to pay for its shared fixture."""
        return {
            k: t + self.setups.get(k.partition("::")[0], 0)
            for k, t in times.items()
        }


def contexts(parts, files, changes):
    """Merge physical lines of multiline statements using coverage's rules."""
    analysis = coverage.Coverage(data_file=None, config_file=False)
    wanted = defaultdict(set)
    for change in changes:
        wanted[change.file].add(change.line)
    parsers = {}
    for file in files:
        parser = PythonParser(filename=str(record.ROOT / file))
        parser.parse_source()
        parsers[file] = parser
    times = {}
    setups = {}
    reached = defaultdict(set)
    for path, part in parts.items():
        if times.keys() & part["times"].keys():
            raise ValueError("Test repeated across parts")
        times.update(part["times"])
        for module, duration in part["setups"].items():
            if duration >= 0.1:
                setups[module] = max(setups.get(module, 0), duration)
        data = coverage.CoverageData(
            basename=str(path.with_suffix(".coverage"))
        )
        data.read()
        if not any("|" in name for name in data.measured_contexts()):
            raise ValueError(f"No per-test coverage contexts in {path}")
        for file, parser in parsers.items():
            name = str(Path(part["root"]) / file)
            lines = data.lines(name) or []
            analysis.get_data().add_lines({str(record.ROOT / file): set(lines)})
            if wanted[file] and lines:
                add_names(data, name, file, parser, wanted[file], reached)
    if not times:
        raise ValueError("No test contexts for the selected package")
    total = missed = 0
    for file in files:
        _, statements, _, missing, _ = analysis.analysis2(
            str(record.ROOT / file)
        )
        total += len(statements)
        missed += len(missing)
    return Tests(times, reached, 100 * (total - missed) / total, setups)


def add_names(data, name, file, parser, wanted, reached):
    """Match test setup, body and teardown to the same test."""
    by_line = defaultdict(set)
    for line, names in data.contexts_by_lineno(name).items():
        witnesses = by_line[parser.first_line(line)]
        witnesses.update(n.rpartition("|")[0] for n in names)
        if any(n.endswith("|shared") for n in names):
            witnesses.add("")
        for n in names:
            if n.endswith("|module"):
                witnesses.add(n.partition("::")[0] + "|module")
    for line in wanted:
        reached[file, line].update(by_line[parser.first_line(line)])


def try_change(folder, task):
    """Only a failure that the same tests avoid on clean code counts."""
    change, times = task
    if not times:
        return "unreached"
    target = folder / change.file
    source = target.read_bytes()
    try:
        target.write_bytes(change.apply(source))
        error, _ = execute(folder, [], times)
    finally:
        target.write_bytes(source)
    if error:
        # Reproduce the order and fixtures up to the first failing test.
        ran = [
            json.loads(line)
            for line in (folder / "progress").read_text().splitlines()
        ]
        prefix = ran or [
            error.removeprefix("missing ")
            if error.startswith("missing ")
            else next(iter(times))
        ]
        check = {name: times[name] for name in prefix}
        problem, clean = execute(folder, [], check)
        if problem or list(clean) != prefix:
            raise RuntimeError(
                f"Unchanged copy failed ({problem})\n"
                + (folder / "worker.log").read_text()[-3000:]
            )
    return error


def measure(pool, directory, changes, tests):
    """Append completed cases immediately, including crashes and timeouts."""
    log = directory / "results.jsonl"
    done = {}
    if log.exists():
        with log.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    # The process stopped in the middle of its last write.
                    stream.truncate(stream.tell() - len(line))
                    break
                row = json.loads(line)
                done[Change(**row["change"])] = row["result"]
    todo = [(c, tests.selection(c)) for c in changes if c not in done]
    # Start broad changes (especially at import) while all slots are free.
    todo.sort(key=lambda task: -sum(task[1].values()))
    with log.open("a", encoding="utf-8") as stream:
        tasks = ((c, tests.budgets(times)) for c, times in todo)
        for (change, _), result in parallel(pool, tasks, try_change):
            done[change] = result
            row = {"change": asdict(change), "result": result}
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(change.file, change.line, result or "survived", flush=True)
    return {c: done[c] for c in changes}


def identifier(change):
    """Identify the exact edit a reviewer saw."""
    return hashlib.sha256(repr(change).encode()).hexdigest()


def divide(changes, tests, count):
    """Give the longest remaining case to the least loaded worker."""
    costs = {c: sum(tests.selection(c).values()) for c in changes}
    groups = [[] for _ in range(count)]
    loads = [0.0] * count
    for change in sorted(changes, key=costs.__getitem__, reverse=True):
        i = min(range(count), key=loads.__getitem__)
        groups[i].append(change)
        # Even an easy failure needs to start a Python interpreter.
        loads[i] += 1 + costs[change]
    return groups


def join(folder, run, groups, changes):
    """Require every expected result, then restore the original draw order."""
    results = {}
    for i, group in enumerate(groups, 1):
        path = folder / f"share-{i}.json"
        if not path.is_file():
            raise ValueError(f"Missing share {i} of {len(groups)}")
        data = json.loads(path.read_text("utf-8"))
        if data["run"] != run or data["share"] != [i, len(groups)]:
            raise ValueError(f"{path} belongs to another run")
        rows = data["results"]
        if rows.keys() != {identifier(c) for c in group}:
            raise ValueError(f"Incomplete or unexpected results in {path}")
        for change in group:
            value = rows[identifier(change)]
            if value not in ("", "unreached") and not value.startswith(
                ("exit ", "timeout ", "memory limit ", "missing ")
            ):
                raise ValueError(f"Unknown result in {path}")
            results[change] = value
    return {c: results[c] for c in changes}


def share_number(value):
    """Read a one-based share number and the number of workers."""
    i, count = map(int, value.split("/"))
    if not 1 <= i <= count:
        raise argparse.ArgumentTypeError("Give a share such as 1/18")
    return i, count


def run_cases(args, origin, scope, files, changes, reasons):
    """Use the same coverage and selection rules locally and on GitHub."""
    key = hashlib.sha256(json.dumps(origin).encode()).hexdigest()
    directory = args.out / f"checks-{key}"
    with ExitStack() as stack:
        pool = (
            None
            if args.join or (args.coverage_only and args.coverage)
            else copies(stack, args.processes)
        )
        if not args.coverage:
            directory.mkdir(parents=True, exist_ok=True)
        parts = context_files(pool, directory, origin, args.coverage)
        tests = contexts(parts, files, changes)
        if args.coverage_only:
            return tests, {}
        # The timing files determine test order as well as share boundaries.
        inputs = [scope, *(digest(path) for path in parts)]
        key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
        if args.share or args.join:
            count = args.join or args.share[1]
            groups = divide(changes, tests, count)
            run = [key, sorted(reasons)]
            if args.join:
                return tests, join(args.out, run, groups, changes)
            number, _ = args.share
            changes = groups[number - 1]
        cases = directory / key
        cases.mkdir(parents=True, exist_ok=True)
        results = measure(pool, cases, changes, tests)
        if args.share:
            save(
                args.out / f"share-{number}.json",
                {
                    "run": run,
                    "share": args.share,
                    "results": {identifier(c): v for c, v in results.items()},
                },
            )
    return tests, results


def survivors(results, tests, root):
    """Give the reviewer a stable ID and the evidence for each miss."""
    return [
        {
            "id": identifier(change),
            "file": change.file,
            "line": change.line,
            "diff": change.diff(root),
            "tests": list(tests.selection(change)),
        }
        for change, result in results.items()
        if result in ("", "unreached")
    ]


def check_exclusion(key, result):
    """A witness outweighs a reviewer's judgement, even before a rerun."""
    if result == "changed":
        raise ValueError(f"{key} changes a structure, cannot exclude")


def reviewed(path, origin):
    """Keep the evidence together with the reasons for exclusions."""
    if not path:
        return {}, {}, []
    review = json.loads(path.read_text("utf-8"))
    if review["origin"] != origin:
        raise ValueError("Review is for another measurement")
    reasons = {}
    answers = {}
    for row in review["survivors"]:
        if "structure" in row:
            answers[row["id"]] = row["structure"]
        if "reason" in row or "reviewer" in row:
            reason = row.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("An equivalent change needs a reason")
            reviewer = row.get("reviewer")
            if not isinstance(reviewer, str) or not reviewer.strip():
                raise ValueError("An equivalent change needs a named reviewer")
            reasons[row["id"]] = (reviewer.strip(), reason.strip())
    for key in reasons.keys() & answers.keys():
        check_exclusion(key, answers[key]["result"])
    return reasons, answers, review.get("structure_notes", [])


def impact(misses, reasons, count):
    """Report a conservative estimate including untried misses."""
    totals = Counter()
    details = []
    for row in misses:
        key = row["id"]
        answer = row.get("structure", {})
        result = answer.get("result", "missing")
        if result not in ("changed", "same", "unreached", "missing"):
            raise ValueError(f"Unknown structure result for {key}")
        if key in reasons:
            check_exclusion(key, result)
            continue
        totals[result] += 1
        if result == "changed":
            details.append(
                f"{row['file']} line {row['line']} ({key}) "
                f"{answer['case']} {answer['why']}"
            )
    notes = [
        f"Misses that changed a structure: {totals['changed']}. "
        f"Changed nothing: {totals['same']}. "
        f"On lines no structure ran: {totals['unreached']}. "
        f"Untried, counted as changed: {totals['missing']}.",
        *details,
    ]
    return 100 * (totals["changed"] + totals["missing"]) / count, notes


def scores(results, misses, reasons):
    """Exclude only reviewed equivalents. Show both denominators."""
    if reasons.keys() - {row["id"] for row in misses}:
        raise ValueError("Review contains an unknown survivor")
    if any(not row["tests"] and row["id"] in reasons for row in misses):
        raise ValueError("An unreached line cannot be excused")
    raw = len(results)
    count = raw - len(reasons)
    if not count:
        raise ValueError("No errors left to count")
    found = raw - len(misses)
    notes = [
        f"Found {found}/{raw} ({100 * found / raw:.2f} %) before review and "
        f"{found}/{count} ({100 * found / count:.2f} %) after review.",
        f"{len(reasons)} equivalent, {len(misses) - len(reasons)} missed, "
        f"{sum(not row['tests'] for row in misses)} unreached before review.",
    ]
    kinds = Counter(c.kind for c in results if identifier(c) not in reasons)
    notes.append(
        "Python only, excluding JavaScript. Counted "
        + ", ".join(f"{n} {kind}" for kind, n in sorted(kinds.items()))
    )
    for row in misses:
        if row["id"] in reasons:
            reviewer, reason = reasons[row["id"]]
            notes.append(
                f"{row['file']} line {row['line']} excluded by "
                f"{reviewer}. {reason}"
            )
    notes += [
        f"{c.file} line {c.line} {why}"
        for c, why in results.items()
        if why.startswith(("memory", "timeout", "exit -"))
    ]
    changed, evidence = impact(misses, reasons, count)
    return count, 100 * found / count, changed, notes + evidence


def package_files(folders):
    """Use the same Python sources for coverage and deliberate changes."""
    roots = [PACKAGE / f for f in folders] or [PACKAGE]
    return sorted(
        p.relative_to(record.ROOT).as_posix()
        for root in roots
        for p in (record.ROOT / root).rglob("*.py")
        if "tests" not in p.relative_to(record.ROOT).parts
    )


def sample(folders, seed, count, reviewed_ids=()):
    """Draw without replacement, capping each kind at a quarter."""
    files = package_files(folders)
    choices = [c for file in files for c in Source(record.ROOT, file).changes()]
    random.Random(seed).shuffle(choices)
    chosen = []
    kinds = Counter()
    counted = 0
    for change in choices:
        if kinds[change.kind] >= max(1, count // 4):
            continue
        chosen.append(change)
        kinds[change.kind] += 1
        counted += 1
        # Finish the original draw before opening places for replacements.
        if len(chosen) == count and reviewed_ids:
            for c in chosen:
                if identifier(c) in reviewed_ids:
                    kinds[c.kind] -= 1
                    counted -= 1
        elif len(chosen) > count and identifier(change) in reviewed_ids:
            kinds[change.kind] -= 1
            counted -= 1
        if counted == count:
            break
    if kinds.total() != count:
        raise ValueError(f"Only {kinds.total()} changes available")
    for change in chosen:
        data = (record.ROOT / change.file).read_bytes()
        compile(change.apply(data), change.file, "exec")
    return files, chosen


def options(arguments):
    """Require complete coverage for a share or a join."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--errors", type=int, default=200)
    parser.add_argument("--processes", type=int)
    parser.add_argument("--crystals", type=Path, action="append")
    parser.add_argument(
        "--draw",
        type=int,
        default=1,
        help="take the next sample after tests were written for the last one",
    )
    parser.add_argument("--seed", type=int, help="trial only")
    parser.add_argument("--folders", nargs="+", default=[], help="trial only")
    parser.add_argument(
        "--sample", type=Path, help="trial test paths, one per line"
    )
    parser.add_argument(
        "--coverage", type=Path, help="saved coverage.json beside its parts"
    )
    parser.add_argument(
        "--reviewed", type=Path, help="annotated survivors.json"
    )
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--coverage-only", action="store_true", help="skip deliberate changes"
    )
    stage.add_argument("--try", dest="survivors", type=Path)
    stage.add_argument("--part", type=int, help="collect coverage part N only")
    stage.add_argument("--share", type=share_number, help="run share I/N")
    stage.add_argument("--join", type=int, help="join N shares in --out")
    args = parser.parse_args(arguments)
    if args.processes is None:
        args.processes = 4 if args.survivors else 2
    if bool(args.survivors) != bool(args.crystals):
        parser.error("Give --try FILE and --crystals FOLDER together")
    if args.join is not None and args.join < 1:
        parser.error("Give a positive number of shares")
    if (args.join or args.share) and not args.coverage:
        parser.error("Give --coverage FILE with --join or --share")
    if args.part is not None and args.coverage:
        parser.error("A coverage part cannot use --coverage")
    if min(args.processes, args.errors, args.draw) < 1:
        parser.error("Give positive numbers for processes, errors and draw")
    args.folders = sorted(set(args.folders))
    if any(
        not f.isidentifier() or not (record.ROOT / PACKAGE / f).is_dir()
        for f in args.folders
    ):
        parser.error("Give folder names under src/pormake")
    origin = identity(args.folders)
    if args.sample:
        paths = args.sample.read_text("utf-8").splitlines()
        if not paths or any(
            not p.startswith(("src/", "tests/")) or ".." in Path(p).parts
            for p in paths
        ):
            parser.error("Supply test paths under src/ or tests/")
        origin["tests"] = paths
    return args, origin


def annotate(misses, reasons, answers):
    """Keep previous answers and leave new replacements visibly untried."""
    for miss in misses:
        key = miss["id"]
        if key in answers:
            miss["structure"] = answers[key]
        if key in reasons:
            miss["reviewer"], miss["reason"] = reasons[key]


def main(arguments: Sequence[str]) -> None:
    """Run limit six. A smaller sample, other seed or folder is a trial."""
    args, origin = options(arguments)
    if args.survivors:
        import structures

        structures.measure(args, origin)
        return
    seed = SEED + args.draw - 1 if args.seed is None else args.seed
    folders = args.folders
    trial = bool(
        folders or args.sample or args.seed is not None or args.errors < 200
    )
    passed, failed, notes = 0, 0, ["Trial without GitHub"]
    if not trial and not args.share and args.part in (None, 1):
        passed, failed, notes = jobs(origin["commit"])
    scope = dict(**origin, seed=seed, errors=args.errors)
    reasons, answers, exclusions = reviewed(args.reviewed, scope)
    if args.part is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        if args.part == 1 and args.reviewed:
            shutil.copyfile(args.reviewed, args.out / "reviewed.json")
        with ExitStack() as stack:
            pool = copies(stack, 1)
            context_files(pool, args.out, origin, None, args.part)
        return
    if args.coverage_only:
        files, changes = package_files(folders), []
    else:
        files, changes = sample(folders, seed, args.errors, reasons)
    tests, results = run_cases(args, origin, scope, files, changes, reasons)
    if args.share:
        return
    if identity(folders) != {k: v for k, v in origin.items() if k != "tests"}:
        sys.exit("Commit or files changed during measurement")
    notes.append(f"{len(tests.times)} tests passed on unchanged code.")
    if not args.coverage_only:
        misses = survivors(results, tests, record.ROOT)
        annotate(misses, reasons, answers)
        count, percent, changed, summary = scores(results, misses, reasons)
        save(
            args.out / "survivors.json",
            {
                "origin": scope,
                "survivors": misses,
                "structure_notes": exclusions,
            },
        )
        notes += [
            f"Draw {args.draw}, seed {seed}.",
            f"Errors found: {percent:g} % of {count}. "
            f"Missed errors that change a structure: {changed:g} % of {count}.",
            *summary,
            *exclusions,
        ]
    values = {
        "jobs that passed": passed,
        "jobs that did not": failed,
        "coverage in %": tests.percent,
    }
    record.write_outcome(args.out, 6, values, notes, is_trial=trial)
