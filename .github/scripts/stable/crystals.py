"""Measure errors and accuracy on crystals (limits 1 and 2).

Only decompose and the by-type builder can refuse with a reason:
DecompositionError for an unreadable, ambiguous or unsuitable crystal
or net, PeriodicBuildError for incompatible periodic blocks. An ordinary
ValueError, an exception in a comparison, and a dead worker all count.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields
from fractions import Fraction
from importlib import metadata
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import limits
import record
import sealed_sample

SAMPLES = record.ROOT / "tests/data/samples"
FINITE = "finite"
PERIODIC = "rods or sheets"
DEVELOPMENT = "development"
MOF = "unknown MOFs"
COF = "COFs"


@dataclass
class Result:
    """One crystal, including the first refusal even if a retry worked."""

    kind: str = ""
    accurate: bool = False
    refused: list[str] = field(default_factory=list)
    defects: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    distances: list = field(default_factory=list)
    seconds: float = 0.0
    crashed: bool = False
    collection: str = ""


def _refusal(result, stage, error):
    """An empty message cannot explain a refusal."""
    text = f"{stage} {type(error).__name__}: {error}"
    if str(error).strip():
        result.refused.append(text)
    else:
        result.defects.append(text + "no reason given")
        result.crashed = True


def _decompose(path, result):
    """Try the recommended ambiguity option once and no other change."""
    import pormake as pm

    try:
        return pm.decompose(path)
    except pm.DecompositionError as error:
        _refusal(result, "default", error)
        if error.options != {"ambiguous": "accept"}:
            return None
    try:
        return pm.decompose(path, ambiguous="accept")
    except pm.DecompositionError as error:
        _refusal(result, "retry", error)
        return None


def _attempt(result, stage, operation):
    """Run an independent check and retain failures from the other stages."""
    from crystal_checks import Difference

    try:
        operation()
    except Exception as error:  # noqa: BLE001 - every exception is a defect
        result.defects.append(f"{stage} {type(error).__name__}: {error}")
        result.crashed |= not isinstance(error, Difference)


def _build(result, folder, parts, net=None, stage="build"):
    """Build the whole crystal, or one framework from the types of its net."""
    import crystal_checks as checks
    from larger_cells import larger_cell

    import pormake as pm
    from pormake.rods_sheets.periodic_builder import PeriodicBuildError

    if net is None:
        built = parts.build()
    else:
        try:
            b = net.blocks_by_type
            builder = pm.PeriodicBuilder() if net.has_rods else pm.Builder()
            built = builder.build_by_type(b.topology, b.node_bbs, b.edge_bbs)
        except (pm.DecompositionError, PeriodicBuildError) as error:
            _refusal(result, stage, error)
            return
    doubts = pm.find_doubts(built)
    result.warnings.extend(doubts)
    edges = checks.check_output(
        built, folder / "rebuilt.cif", doubts, parts, net
    )
    larger_cell(built)
    if net is None:
        chosen = [
            i for f in parts.frameworks for i in f.network.part.piece.cells
        ]
        checks.same_crystal(
            built,
            list(range(len(built.atoms))),
            parts.net.crystal,
            chosen,
            0.001,
        )
    else:
        checks.by_type(built, net, doubts, edges)


def measure(path, folder):
    """Measure one file without importing any PORMAKE code in the parent."""
    import crystal_checks as checks
    from crystal_accuracy import accuracy

    import pormake as pm

    pm.log.disable_print()
    result = Result()
    parts = _decompose(path, result)
    if parts is None:
        if not result.refused and not result.defects:
            result.defects.append("decompose returned no answer")
            result.crashed = True
        return result
    result.kind = (
        PERIODIC if any(f.has_rods for f in parts.frameworks) else FINITE
    )
    result.warnings.extend(parts.warnings)
    _attempt(
        result,
        "CIF",
        lambda: checks.distances(checks.source(path, parts), parts.crystal),
    )
    _attempt(result, "units and net", lambda: checks.decomposition(parts))
    _attempt(result, "build", lambda: _build(result, folder, parts))
    for i, net in enumerate(parts.frameworks):
        stage = f"by type {i + 1}"
        _attempt(
            result,
            stage,
            lambda net=net, stage=stage: _build(
                result, folder, parts, net, stage
            ),
        )
    _attempt(result, "verify", lambda: accuracy(parts, result))
    return result


def _memory(pid):
    """Return physical footprint on macOS, resident plus swap on Linux."""
    if sys.platform == "darwin":
        # rusage_info_v0 begins with a UUID and ten uint64 fields.
        usage = (ctypes.c_uint64 * 12)()
        library = ctypes.CDLL("/usr/lib/libproc.dylib")
        if library.proc_pid_rusage(pid, 0, ctypes.byref(usage)) == 0:
            return usage[9]
        return 0
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except ProcessLookupError:
        return 0
    except FileNotFoundError:
        if not Path("/proc/self/status").exists():
            raise RuntimeError(
                "memory monitoring requires macOS or Linux"
            ) from None
        return 0
    return sum(
        int(line.split()[1]) * 1024
        for line in status.splitlines()
        if line.startswith(("VmRSS:", "VmSwap:"))
    )


def _start_worker(command, **options):
    """Let the collector handle Ctrl+C while active workers finish."""
    if os.name == "nt":
        return subprocess.Popen(
            command,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            **options,
        )
    # Inherit the mask but stay in the group monitored for memory and time.
    before = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        return subprocess.Popen(command, **options)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


def supervise(command, folder, seconds=600, memory=4 * 1024**3):
    """Give one child a wall time and memory budget, and always reap it."""
    start = time.monotonic()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PORMAKE_OFFLINE="1")
    with (
        (folder / "log").open("w") as log,
        _start_worker(
            command,
            cwd=Path(__file__).parent,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        ) as process,
    ):
        try:
            while process.poll() is None:
                if time.monotonic() - start > seconds:
                    return Result(
                        defects=[f"time limit {seconds:g} s"], crashed=True
                    )
                if _memory(process.pid) > memory:
                    return Result(
                        defects=[f"memory limit {memory / 1024**3:g} GB"],
                        crashed=True,
                    )
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    output = folder / "result.json"
    if process.returncode or not output.exists():
        lines = (folder / "log").read_text(errors="replace").splitlines()
        message = lines[-1][:400] if lines else "no result"
        return Result(
            defects=[f"worker exited {process.returncode}, {message}"],
            crashed=True,
        )
    return Result(**json.loads(output.read_text()))


def run(path):
    """Return the measured outcome including startup and teardown time."""
    start = time.monotonic()
    with TemporaryDirectory() as directory:
        result = supervise(
            [sys.executable, __file__, str(path.resolve()), directory],
            Path(directory),
        )
    result.seconds = round(time.monotonic() - start, 3)
    result.collection = path.parent.name
    return result


def _files(data, name, group):
    """Resolve just the listed names, without scanning either collection."""
    lines = (SAMPLES / f"{name}.txt").read_text().splitlines()
    if not lines or len(set(lines)) != len(lines):
        raise ValueError(f"empty or repeated sample in {name}")
    core = data / "core-mof-2019-asr"
    for line in lines:
        if Path(line).name != line or not line.lower().endswith(".cif"):
            raise ValueError(f"invalid file name in {name}")
        folders = (
            [data / "curated-cofs"]
            if group == COF
            else [core / "structure_11660", core / "disorder_360"]
        )
        matches = [p / line for p in folders if (p / line).is_file()]
        if len(matches) != 1:
            raise ValueError(f"expected one copy of {line}")
        yield group, matches[0]


def cases(options):
    """Read only test fixtures or development files for a rehearsal."""
    if options.sample == "tests":
        return [
            ("tests", p)
            for p in sorted((SAMPLES.parent / "crystals").glob("*.cif"))
        ]
    if options.sample == COF:
        files = _files(options.data, "cofs-development", COF)
        return list(islice(files, options.limit))
    if options.sample == DEVELOPMENT:
        files = _files(options.data, "mofs-development", DEVELOPMENT)
        return list(islice(files, options.limit))
    raise ValueError("expected a development or test sample")


def signature(sample):
    """Bind checkpoints to this commit, package, program and sample."""
    if record.git(
        "status", "--porcelain", "--", "src/pormake", "pyproject.toml"
    ):
        raise RuntimeError("commit the changes of the package first")
    digest = hashlib.sha256()
    for name in (
        sample,
        record.git("rev-parse", "HEAD"),
        record.hash_sources(),
        sys.version,
        platform.platform(),
    ):
        digest.update(name.encode())
    if sample == limits.SIXTH.name:
        for package in (
            "ase",
            "networkx",
            "numpy",
            "pymatgen",
            "pymatgen-core",
            "scipy",
            "spglib",
        ):
            try:
                version = metadata.version(package)
            except metadata.PackageNotFoundError:
                # Older versions of pymatgen included the core in one distribution.
                if package != "pymatgen-core":
                    raise
                version = "bundled"
            digest.update(f"{package}={version}\n".encode())
        for key in ("OPENBLAS_NUM_THREADS", "PORMAKE_OFFLINE"):
            digest.update(f"{key}={os.getenv(key)}\n".encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _checkpoint(data):
    """A missing field must never turn a recorded defect into a success."""
    if (
        not isinstance(data, dict)
        or set(data) != {f.name for f in fields(Result)}
        or data["kind"] not in ("", FINITE, PERIODIC)
        or not all(type(data[k]) is bool for k in ("accurate", "crashed"))
        or not all(
            isinstance(data[k], list)
            for k in ("defects", "refused", "warnings", "distances")
        )
        or (data["crashed"] and not data["defects"])
    ):
        raise ValueError("invalid crystal result in the journal")
    return Result(**data)


def _resume(path, expected=None, progress=None):
    """Parse the verified bytes, recovering only an interrupted final line."""
    if progress is not None:
        data = progress.verify(resuming=True)
    elif path.exists():
        data = path.read_bytes()
    else:
        return {}
    done = {}
    for line in data.splitlines(keepends=True):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if line.endswith(b"\n"):
                raise
            data = data[: -len(line)]
            with path.open("rb+") as stream:
                stream.truncate(len(data))
            break
        if row["key"] in done:
            raise ValueError("duplicate checkpoint in the crystal journal")
        if expected is not None:
            if expected.get(row["key"]) != (row.get("group"), row.get("name")):
                raise ValueError("checkpoint from another assessment")
            result = _checkpoint(row["result"])
        else:
            result = Result(**row["result"])
        done[row["key"]] = result
        if not line.endswith(b"\n"):
            data += b"\n"
            with path.open("ab") as stream:
                stream.write(b"\n")
    if progress is not None:
        if progress.verify(resuming=True) != data:
            raise ValueError("the journal changed during recovery")
        progress.remember(data)
    return done


def collect(jobs, out, sample, processes, progress=None):
    """Run the missing cases and append each result as soon as it arrives."""
    if not jobs:
        raise ValueError("empty sample")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "crystals.jsonl"
    program = signature(sample)
    keyed = {}
    for group, file in jobs:
        key = hashlib.sha256(
            f"{program}:{group}:{file.parent.name}:{file.name}".encode()
            + file.read_bytes()
        ).hexdigest()
        keyed[key] = group, file
    expected = None
    if sample == limits.SIXTH.name:
        expected = {k: (group, f.name) for k, (group, f) in keyed.items()}
        if len(set(expected.values())) != len(jobs):
            raise ValueError("duplicate crystal in the sixth sample")
    done = _resume(path, expected, progress)
    can_advance = progress is not None
    rows = {}
    lock = Lock()

    def measure_one(group, file, key):
        nonlocal can_advance
        # The collector may receive an interrupt before it reads a future.
        # Finish the journal entry in the worker before returning the result.
        result = run(file)
        row = {
            "group": group,
            "name": file.name,
            "key": key,
            "result": asdict(result),
        }
        with lock:
            data = (json.dumps(row, allow_nan=False) + "\n").encode()
            # Once a flush or receipt fails, leave the last good prefix
            # in place. Other completed rows will be checked on resume.
            advance = can_advance
            can_advance = False
            stream.write(data)
            stream.flush()
            if advance and progress is not None:
                os.fsync(stream.fileno())
                progress.remember(data)
                can_advance = True
        return result

    with path.open("ab") as stream:
        pool = ThreadPoolExecutor(processes)
        try:
            pending = {}
            for key, (group, file) in keyed.items():
                if key in done:
                    rows[group, file.name] = done[key]
                else:
                    task = pool.submit(measure_one, group, file, key)
                    pending[task] = group, file.name
            for future in as_completed(pending):
                rows[pending[future]] = future.result()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    if signature(sample) != program:
        raise RuntimeError("the package or measurement changed during the run")
    return {job: rows[job] for job in sorted(rows)}


def _score(hits, total):
    """Return the two distances from a share to its Wilson 95% limits."""
    z = 1.959964
    p = hits / total
    center = (hits + z * z / 2) / (total + z * z)
    half = z * math.sqrt(hits * (1 - p) + z * z / 4) / (total + z * z)
    return p - max(0, center - half), min(1, center + half) - p


def _interval(hits, total):
    """Return a share and its 95% interval with the underlying counts."""
    if not total:
        return "0/0, no observations"
    p = hits / total
    below, above = _score(hits, total)
    return (
        f"{hits}/{total} ({p:.2%}, 95% interval "
        f"{p - below:.2%} to {p + above:.2%})"
    )


def _notes(group, rows):
    """Report all refusals, group sizes, accuracies and individual defects."""
    results = list(rows.values())
    size = len(results)
    notes = []
    for label, count in (
        (
            "default refused",
            sum(
                any(s.startswith("default ") for s in r.refused)
                for r in results
            ),
        ),
        ("still refused", sum(bool(r.refused) and not r.kind for r in results)),
        (
            "build refused",
            sum(
                any(s.startswith("build ") for s in r.refused) for r in results
            ),
        ),
        (
            "by type refused",
            sum(
                any(s.startswith("by type ") for s in r.refused)
                for r in results
            ),
        ),
        ("within 0.5 Å", sum(r.accurate for r in results)),
        ("serious defects", sum(bool(r.defects) for r in results)),
    ):
        notes.append(f"{group}, {label} {_interval(count, size)}")
    for kind in (FINITE, PERIODIC):
        subset = [r for r in results if r.kind == kind]
        good = sum(r.accurate for r in subset)
        notes.append(
            f"{group}, {kind} {_interval(len(subset), size)}. "
            f"Within 0.5 Å {_interval(good, len(subset))}"
        )
    for name, r in rows.items():
        retry = (
            " (ambiguous='accept')"
            if r.kind and any(s.startswith("default ") for s in r.refused)
            else ""
        )
        notes.extend(
            f"{group}, {name}{retry}, {' '.join(error.split())}"
            for error in r.defects
        )
    return notes


def gap(unknown, development, notes=None):
    """Standardize to the unknown mix. Every trial is in the denominator.

    A refusal before decomposition has no kind. Count it as a miss on
    the higher reference share for unknowns. Allocate development misses
    proportionally. A development crash gets full credit so that it
    cannot lower the comparison. Use exact fractions up to the final
    conversion, since 5 points is itself an allowed result.

    For a descriptive 95% interval conditional on the group sizes, combine
    the Wilson distances in quadrature (Newcombe's method), reversing the
    two sides for a quantity that enters with a minus sign.
    """
    if not unknown or not development:
        raise ValueError("empty comparison sample")
    scale = Fraction(sum(bool(r.kind) for r in development), len(development))
    extra = Fraction(
        sum(r.crashed and not r.kind for r in development), len(development)
    )
    reference = {}
    for kind in (FINITE, PERIODIC):
        group = [r for r in development if r.kind == kind]
        if not group:
            raise ValueError(f"no development measurements for {kind}")
        reference[kind] = (
            sum(r.accurate or r.crashed for r in group),
            len(group),
        )
    higher = max(reference, key=lambda k: Fraction(*reference[k]))
    difference = Fraction()
    lower, upper = [], []
    for kind, (hits, total) in reference.items():
        subset = [r for r in unknown if (r.kind or higher) == kind]
        if not subset:
            continue
        good = sum(r.accurate for r in subset)
        weight = Fraction(100 * len(subset), len(unknown))
        difference += weight * (
            scale * Fraction(hits, total) + extra - Fraction(good, len(subset))
        )
        left, right = _score(hits, total)
        low, high = _score(good, len(subset))
        lower.extend([weight * scale * left, weight * high])
        upper.extend([weight * scale * right, weight * low])
    value = float(difference)
    if notes is not None:
        credited = sum(r.crashed and not r.accurate for r in development)
        if credited:
            notes.append(
                f"The comparison credits {credited} development crashes "
                "as successes in addition to the measured shares."
            )
        notes.append(
            f"Difference {value:.2f} points, approximate 95% interval "
            f"{value - math.hypot(*lower):.2f} to "
            f"{value + math.hypot(*upper):.2f} at the observed mix."
        )
    return value


def _same_source(unknown, development):
    """Give the comparison without the extra disordered collection."""
    name = "structure_11660"
    sample = [r for r in unknown if r.collection == name]
    controls = [r for r in development if r.collection == name]
    if not sample or not all(
        any(r.kind == k for r in controls) for k in (FINITE, PERIODIC)
    ):
        return []
    value = gap(sample, controls)
    return [
        f"Within {name} only ({len(sample)} unknown and {len(controls)} "
        f"development MOFs), the difference is {value:.2f} points."
    ]


def summarize(rows, final, sample=None):
    """Return the two sets of values and notes without deciding the verdict."""
    if not rows:
        raise ValueError("empty sample")
    groups = {
        k: {n: r for (g, n), r in rows.items() if g == k}
        for k in (MOF, COF, DEVELOPMENT, "tests")
    }
    unknown = list(groups[MOF].values())
    cofs = list(groups[COF].values())
    development = list(groups[DEVELOPMENT].values())
    if final and not cofs:
        raise ValueError("empty COF sample")
    first, second = [], []
    if final and sample == limits.SIXTH.name:
        raw = 100 * (
            sum(r.accurate for r in development) / len(development)
            - sum(r.accurate for r in unknown) / len(unknown)
        )
        second.append(f"Raw gap {raw:.3f} percentage points before adjustment.")
        first.append(
            f"All {len(cofs)} eligible COFs in the sealed sixth sample were used. "
            "The original target was 250. Report uncertainty by material class. "
            "Sampling and shared publications limit generalization."
        )
    if final:
        first.append(f"Sample {sample}, final run.")
        second.append(f"Sample {sample}, final run.")
        second.extend(_same_source(unknown, development))
    for group, subset in groups.items():
        if subset:
            notes = second if group == DEVELOPMENT else first
            notes.extend(_notes(group, subset))
    examined = unknown + cofs if final else list(rows.values())
    errors = sum(bool(r.defects) for r in examined)
    if not final:
        first = [
            "Trial only. The comparison needs both MOF samples.",
            *first,
            *second,
        ]
    return [
        (
            1,
            {
                "MOFs": len(unknown) if final else len(development),
                "COFs": len(cofs),
                "serious defects": errors,
            },
            first,
        ),
        (
            2,
            {
                "unknown MOFs": len(unknown),
                "MOFs of the development": len(development),
                "points below the development": gap(
                    unknown, development, second
                )
                if final
                else None,
            },
            second,
        ),
    ]


def _assess(options):
    """Require the complete agreed sample and report both criteria together."""
    out = options.out
    commit = sealed_sample.prerequisites(out)
    with (
        sealed_sample.opening(
            options.sealed, out, signature(options.sample)
        ) as progress,
        TemporaryDirectory() as temp,
    ):
        jobs = sealed_sample.snapshot(
            options.sealed,
            Path(temp),
            _files(options.data, "mofs-development", DEVELOPMENT),
            MOF,
            COF,
        )
        rows = collect(jobs, out, options.sample, options.processes, progress)
        progress.verify()
        if len(rows) != len(jobs) or sealed_sample.prerequisites(out) != commit:
            raise ValueError("incomplete or changed sixth assessment")
        for number, values, notes in summarize(rows, True, options.sample):
            record.write_outcome(
                out, number, values, notes, sample=limits.SIXTH.identity
            )


def main(arguments: Sequence[str]) -> None:
    """Keep rehearsals separate from the sealed sixth assessment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--sealed", type=Path)
    parser.add_argument(
        "--sample",
        choices=[
            DEVELOPMENT,
            COF,
            "tests",
            "third",
            "fourth",
            "fifth",
            limits.SIXTH.name,
        ],
        default=DEVELOPMENT,
    )
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--processes", type=int, default=2)
    options = parser.parse_args(arguments)
    if options.sample in ("third", "fourth", "fifth") or (
        options.sample == limits.SIXTH.name
        and limits.SIXTH.identity in limits.RETIRED_SAMPLES
    ):
        parser.error(
            f"{options.sample} was already measured. See the sample history."
        )
    if options.sample == limits.SIXTH.name:
        if not (
            options.final
            and options.data
            and options.sealed
            and options.limit is None
            and options.processes > 0
        ):
            parser.error(
                "use the complete sixth sample with --data, --sealed and --final"
            )
        try:
            _assess(options)
        except (OSError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        return
    if options.final or options.sealed:
        parser.error("a final run needs an unused sealed sample")
    if options.sample != "tests" and not options.data:
        parser.error("--data is required for the MOF and COF collections")
    if options.processes < 1 or (
        options.limit is not None and options.limit < 1
    ):
        parser.error("--limit and --processes must be positive")
    if options.sample in (DEVELOPMENT, COF) and options.limit is None:
        options.limit = 60
    jobs = cases(options)
    out = options.out
    rows = collect(
        jobs[: options.limit], out, options.sample, options.processes
    )
    for number, values, notes in summarize(rows, False, options.sample):
        record.write_outcome(out, number, values, notes, is_trial=True)


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    answer = measure(Path(sys.argv[1]), folder)
    (folder / "result.json").write_text(json.dumps(asdict(answer)))
