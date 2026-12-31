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
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields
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
MOF = "MOFs"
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


def known_files(data, retired, temporary):
    """Verify each manifest before measuring any file. Use only the bytes checked."""
    jobs = []
    seen = set()

    def keep(group, path, raw):
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen:
            raise ValueError("repeated known crystal")
        seen.add(digest)
        target = temporary / path.parent.name / path.name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
        jobs.append((group, target))
        return digest

    for name, expected in limits.LISTS.items():
        group = COF if name.startswith("cofs") else MOF
        if name == "mofs-development":
            group = DEVELOPMENT
        lines = []
        for _, path in _files(data, name, group):
            digest = keep(group, path, path.read_bytes())
            lines.append(f"{digest}  {path.name}\n")
        if (
            hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()
            != expected
        ):
            raise ValueError(f"unexpected {name} manifest")
    for (folder, kind), expected in limits.RETIRED.items():
        for path, raw in sealed_sample.verified_files(
            retired / folder, kind, expected
        ):
            keep(MOF if kind == "mofs" else COF, path, raw)
    return jobs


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
    if sample in ("seventh", "known"):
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
    path = out / ("known.jsonl" if sample == "known" else "crystals.jsonl")
    program = signature(sample)
    keyed = {}
    for group, file in jobs:
        key = hashlib.sha256(
            f"{program}:{group}:{file.parent.name}:{file.name}".encode()
            + file.read_bytes()
        ).hexdigest()
        keyed[key] = group, file
    expected = None
    if sample in ("seventh", "known"):
        expected = {k: (group, f.name) for k, (group, f) in keyed.items()}
        if len(set(expected.values())) != len(jobs):
            raise ValueError("duplicate crystal in the sample")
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
    """Keep individual names and worker messages in the private journal."""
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
    return notes


def summarize(rows, sample):
    """Keep every row in the denominator, including refusals and worker failures."""
    if not rows:
        raise ValueError("empty sample")
    groups = defaultdict(dict)
    for (group, name), result in rows.items():
        groups[group][name] = result
    errors = sum(bool(r.defects) for r in rows.values())
    rate = 100 * errors / len(rows)
    notes = [f"Serious defects in {errors}/{len(rows)} crystals."]
    for group, subset in groups.items():
        notes.extend(_notes(group, subset))
    if sample == "seventh":
        from scipy.stats import binomtest

        upper = (
            binomtest(errors, len(rows), alternative="less")
            .proportion_ci(confidence_level=0.95, method="exact")
            .high
        )
        notes.append(
            f"Exact one-sided 95% upper bound for serious defects: {upper:.4%}."
        )
        for group in ("2D", "3D"):
            subset = groups[group]
            count = sum(bool(r.defects) for r in subset.values())
            notes.append(
                f"{group}, serious defects in {count}/{len(subset)} crystals."
            )
        return (
            1,
            {
                "new crystals": len(rows),
                "three-dimensional ones": len(groups["3D"]),
                "serious defects in %": rate,
            },
            notes,
        )

    losses = []
    for group, (original, total) in limits.REFERENCE.items():
        subset = groups[group]
        if sample == "known" and len(subset) != total:
            raise ValueError(f"incomplete known sample for {group}")
        if len(subset) == total:
            hits = sum(r.accurate for r in subset.values())
            loss = 100 * (original - hits) / total
            losses.append(loss)
            notes.append(
                f"{group}, within 0.5 Å first {original}/{total}, now {hits}/{total}. "
                f"Loss {loss:.3f} percentage points."
            )
    if sample != "known":
        notes.insert(
            0, "Trial only. Incomplete groups have no accuracy comparison."
        )
    return (
        2,
        {
            "known crystals": len(rows),
            "serious defects in %": rate,
            "largest loss of accuracy in points": max(losses, default=None),
        },
        notes,
    )


def _assess(options):
    """Open just the new sample after the six prerequisites pass."""
    out = options.out
    commit = sealed_sample.prerequisites(out)
    with (
        sealed_sample.opening(
            options.sealed, out, signature(options.sample)
        ) as progress,
        TemporaryDirectory() as temp,
    ):
        jobs = sealed_sample.snapshot(options.sealed, Path(temp))
        rows = collect(jobs, out, options.sample, options.processes, progress)
        progress.verify()
        if (
            len(rows) != limits.SEVENTH.count
            or sealed_sample.prerequisites(out) != commit
        ):
            raise ValueError("incomplete or changed seventh assessment")
        record.write_outcome(
            out,
            *summarize(rows, options.sample),
            sample=limits.SEVENTH.identity,
        )


def main(arguments: Sequence[str]) -> None:
    """Keep rehearsals separate from both measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--retired", type=Path)
    parser.add_argument("--sealed", type=Path)
    parser.add_argument(
        "--sample",
        choices=[DEVELOPMENT, COF, "tests", "known", "seventh"],
        default=DEVELOPMENT,
    )
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--processes", type=int, default=2)
    options = parser.parse_args(arguments)
    if options.processes < 1 or (
        options.limit is not None and options.limit < 1
    ):
        parser.error("--limit and --processes must be positive")
    if options.sample == "seventh":
        if not (options.final and options.sealed and options.limit is None):
            parser.error(
                "use the complete seventh sample with --sealed and --final"
            )
        try:
            _assess(options)
        except OSError as exc:
            parser.error(f"cannot access assessment files: {exc.strerror}")
        except (ValueError, TypeError) as exc:
            parser.error(str(exc))
        return
    if options.final or options.sealed:
        parser.error("a final run needs an unused sealed sample")
    if options.sample != "tests" and not options.data:
        parser.error("--data is required for the MOF and COF collections")
    with TemporaryDirectory() as temp:
        if options.sample == "known":
            if not options.retired:
                parser.error("--retired is required for the known sample")
            jobs = known_files(options.data, options.retired, Path(temp))
        else:
            if options.sample != "tests" and options.limit is None:
                options.limit = 60
            jobs = cases(options)
        rows = collect(
            jobs[: options.limit],
            options.out,
            options.sample,
            options.processes,
        )
    trial = options.sample != "known" or options.limit is not None
    record.write_outcome(
        options.out,
        *summarize(rows, "trial" if trial else options.sample),
        is_trial=trial,
        sample="" if trial else limits.KNOWN,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    answer = measure(Path(sys.argv[1]), folder)
    (folder / "result.json").write_text(json.dumps(asdict(answer)))
