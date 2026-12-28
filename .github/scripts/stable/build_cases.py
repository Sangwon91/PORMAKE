"""Run independent builds in fresh interpreters and resume interrupted runs."""

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import record


def environment():
    """Identify versions without recording the machine name."""
    return {
        "os": platform.system(),
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "scipy", "ase")},
    }


def fingerprint(files, inputs):
    """Bind work to the package, measurement code and inputs across OSes."""
    if record.git(
        "status", "--porcelain", "--", "src/pormake", "pyproject.toml"
    ):
        raise RuntimeError("commit the changes of the package first")
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode())
    digest.update(record.hash_sources().encode())
    for path in [Path(__file__), *files]:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def resident_kib(pid):
    """Read the worker's resident memory, or zero if it has exited."""
    if sys.platform == "win32":
        import ctypes as c

        api = c.windll.kernel32
        api.OpenProcess.restype = c.c_void_p
        handle = c.c_void_p(api.OpenProcess(0x0410, False, pid))
        if not handle:
            return 0
        try:
            # PROCESS_MEMORY_COUNTERS starts with two DWORDs, then
            # PeakWorkingSetSize, WorkingSetSize and six other SIZE_Ts.
            counters = (c.c_size_t * 10)()
            if not c.windll.psapi.GetProcessMemoryInfo(
                handle, counters, c.sizeof(counters)
            ):
                return 0
            return counters[8 // c.sizeof(c.c_size_t)] // 1024
        finally:
            api.CloseHandle(handle)
    result = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True
    )
    return int(result.stdout.strip() or 0)


def run(command, seconds=300, mib=2048):
    """Read one JSON answer. Any exception, crash or timeout counts as an error."""
    import time

    with (
        tempfile.TemporaryFile() as output,
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(command, stdout=output, stderr=errors) as worker,
    ):
        end = time.monotonic() + seconds
        while worker.poll() is None:
            if time.monotonic() >= end:
                worker.kill()
                return {"error": f"exceeded {seconds} seconds"}
            if resident_kib(worker.pid) > mib * 1024:
                worker.kill()
                return {"error": f"exceeded {mib} MiB"}
            try:
                worker.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                continue
        errors.seek(0)
        output.seek(0)
        if not worker.returncode:
            try:
                return json.load(output)
            except ValueError:
                return {"error": "worker returned no valid result"}
        lines = errors.read().decode(errors="replace").splitlines()
        reason = lines[-1] if lines else "worker stopped"
        return {"error": f"{reason} (exit {worker.returncode})"}


def collect(out, script, names, key, processes):
    """Append one line per case. Ignore an interrupted last line on restart."""
    if processes < 1 or not names:
        raise ValueError("give at least one process and one case")
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"{script.stem}-{key}.jsonl"
    done = {}
    if log.exists():
        with log.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                name, result = json.loads(line)
                done[name] = result
    with (
        log.open("a", encoding="utf-8") as stream,
        ThreadPoolExecutor(processes) as pool,
    ):
        pending = {
            pool.submit(run, [sys.executable, str(script), name]): name
            for name in names
            if name not in done
        }
        for task in as_completed(pending):
            name = pending[task]
            done[name] = task.result()
            print(json.dumps([name, done[name]]), file=stream, flush=True)
    return {name: done[name] for name in names}


def report(out, limit, values, notes, trial):
    """Use the standard record format without leaving a limit from a trial."""
    if not trial:
        record.write_outcome(out, limit, values, notes)
        return
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        record.write_outcome(Path(folder), limit, values, notes)
        (Path(folder) / f"limit-{limit}.json").replace(
            out / f"trial-{limit}.json"
        )
