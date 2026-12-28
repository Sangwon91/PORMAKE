"""Try the package outside the checkout and count all nine jobs."""

import argparse
import contextlib
import hashlib
import http.client
import io
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPECTED = {
    (system, python)
    for system in ("Linux", "Windows", "Darwin")
    for python in ("3.12", "3.13", "3.14")
}
INSTALLERS = ("pip", "uv")
# The wheel excludes tests and three redundant files. Database reads the
# unpacked .cgd files directly and builds the lists from their names.
OMITTED_NET_FILES = {
    "database/topologies/RCSR_topology.zip",
    "database/topologies/cgd_list.txt",
    "database/topologies/rcsr_list.txt",
}


def files_hash(names: Iterable[str], read: Callable[[str], bytes]) -> str:
    """Hash the same paths and bytes in the same order on every system."""
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(read(name)).digest())
    return digest.hexdigest()


def committed_hash(root: Path, commit: str) -> str:
    """Read committed bytes independently of the checkout's line endings."""
    archive = subprocess.check_output(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "archive",
            "--format=zip",
            "-0",
            f"{commit}:src/pormake",
        ],
        cwd=root,
    )
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        names = (
            name
            for name in files.namelist()
            if not name.endswith("/")
            and "tests" not in name.split("/")
            and name not in OMITTED_NET_FILES
        )
        return files_hash(names, files.read)


def installed_hash(package: Path) -> str:
    """Include all files except bytecode generated at installation."""
    names = (
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file()
        and not (path.parent.name == "__pycache__" and path.suffix == ".pyc")
    )
    return files_hash(names, lambda name: (package / name).read_bytes())


def check_version(expected: str, installed: str) -> None:
    """Require the requested version even when installing a local wheel."""
    if expected != installed:
        raise ValueError(f"wanted {expected}, installed {installed}")


def restrict_build(repository: Path, package: Path) -> list[str]:
    """Refuse network access, repository reads and writes into the package."""
    violations = []

    def deny(reason):
        """Remember failures even if the build catches the exception."""
        violations.append(reason)
        raise PermissionError(reason)

    def audit(event, args):
        """Check Python file operations as well as socket connections."""
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            deny(event)
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(repository):
                deny(f"used {path}")
            flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC
            if args[2] & flags and path.is_relative_to(package):
                deny(f"wrote {path}")
        if event in {
            "os.mkdir",
            "os.rename",
            "os.remove",
            "os.rmdir",
            "os.link",
            "os.symlink",
        }:
            for value in args[:2]:
                if isinstance(value, (str, bytes)) and Path(
                    os.fsdecode(value)
                ).resolve().is_relative_to(package):
                    deny(f"{event} in {package}")

    sys.addaudithook(audit)
    return violations


def installed_build(repository: Path, version: str) -> None:
    """Run the wheel check and first example in the new environment."""
    import importlib.metadata as metadata
    import runpy

    dist = metadata.distribution("pormake")
    check_version(version, dist.version)
    package = Path(dist.locate_file("pormake")).resolve()
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"outside the environment: {package}")
    Path(__file__).with_name("installed.sha256").write_text(
        installed_hash(package), "ascii"
    )
    violations = restrict_build(repository, package)
    checked = runpy.run_path(str(Path(__file__).with_name("check_wheel.py")))
    if checked["package"].resolve() != package:
        raise RuntimeError("another copy of pormake was imported")
    readme = Path(__file__).with_name("README.md").read_text("utf-8")
    first = readme.split("```python\n", 1)[1]
    code, output = first.split("```", 1)
    expected = output.split("```text\n", 1)[1].split("```", 1)[0]

    with contextlib.redirect_stdout(io.StringIO()) as printed:
        exec(code, {})
    if not expected.strip() or printed.getvalue() != expected:
        raise ValueError(f"README printed {printed.getvalue()!r}")
    if violations:
        raise RuntimeError(str(violations))


def web(command: Path, env: dict, cwd: Path) -> None:
    """Request the local page, then stop the server and its Windows launcher."""
    host = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((host, 0))
        port = sock.getsockname()[1]
    args = [command, "web", "--no-browser", "--port", str(port)]
    with subprocess.Popen(args, env=env, cwd=cwd) as server:
        try:
            deadline = time.monotonic() + 40
            while server.poll() is None and time.monotonic() < deadline:
                with contextlib.closing(
                    http.client.HTTPConnection(host, port, timeout=5)
                ) as client:
                    try:
                        client.request("GET", "/")
                    except ConnectionRefusedError:
                        time.sleep(0.2)
                        continue
                    response = client.getresponse()
                    if (
                        response.status != 200
                        or b"PORMAKE" not in response.read()
                    ):
                        raise RuntimeError(
                            f"unexpected page: {response.status}"
                        )
                    return
            raise RuntimeError(f"web did not start (exit {server.poll()})")
        finally:
            if server.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(server.pid)],
                        check=True,
                        timeout=10,
                    )
                else:
                    server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    raise


def run_install(
    root: Path, folder: Path, installer: str, args
) -> tuple[str, str]:
    """Return the checked version and the digest of the installed files."""
    folder = folder.resolve()
    if folder.is_relative_to(root):
        raise ValueError("the temporary folder is inside the repository")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PYTHON", "UV_", "VIRTUAL_ENV", "PIP_"))
    }
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PORMAKE_OFFLINE="1")
    venv = folder / "env"
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / ("python.exe" if os.name == "nt" else "python")
    cli = bin_dir / ("pormake.exe" if os.name == "nt" else "pormake")

    def run(*command, seconds=120, cwd=folder):
        """Report a failed command with its output."""
        result = subprocess.run(
            command,
            env=env,
            cwd=cwd,
            timeout=seconds,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode:
            message = (result.stdout + result.stderr).strip()[-1500:]
            raise RuntimeError(
                f"{command[0]} exited {result.returncode}: {message}"
            )
        return result.stdout.strip()

    if installer == "pip":
        run(sys.executable, "-I", "-m", "venv", venv)
        pip, target = [python, "-m", "pip", "--isolated", "--no-cache-dir"], []
    else:
        uv = ["uv", "--no-config", "--no-cache"]
        run(*uv, "venv", "--python", sys.executable, venv)
        pip, target = [*uv, "pip"], ["--python", python]
    source = args.wheel.resolve() if args.wheel else f"pormake=={args.version}"
    index = ["--index-url", args.index] if args.index else []
    run(*pip, "install", *target, *index, source, seconds=300)
    run(*pip, "check", *target)
    for path in (
        Path(__file__),
        root / ".github/scripts/check_wheel.py",
        root / "README.md",
    ):
        shutil.copy(path, folder)
    work = folder / "empty"
    work.mkdir()
    run(
        python,
        "-I",
        "-B",
        "-X",
        "utf8",
        folder / "installation.py",
        root,
        args.version,
        cwd=work,
    )
    if "build" not in run(cli, "--help"):
        raise ValueError("no build command in --help")
    run(cli, "build", "tbo", "-n", "0=N10", "-n", "1=N409", "-o", "cli.cif")
    if "_atom_site_" not in (folder / "cli.cif").read_text("utf-8"):
        raise ValueError("no atoms in cli.cif")
    web(cli, env, folder)
    return args.version, (folder / "installed.sha256").read_text("ascii")


def attempt(args) -> None:
    """Keep the other installer's evidence even if one installation fails."""
    import record

    system = platform.system()
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    report = {
        "system": system,
        "python": python,
        "version": args.version,
        "commit": record.git("rev-parse", "HEAD"),
        "trial": bool(args.wheel or args.index or args.installer),
        "installed": {},
        "hashes": {},
        "errors": {},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{system}-{python}.json"

    def try_one(installer):
        """Never share an environment between installers."""
        with tempfile.TemporaryDirectory() as folder:
            return run_install(record.ROOT, Path(folder), installer, args)

    installers = [args.installer] if args.installer else INSTALLERS
    with ThreadPoolExecutor(max_workers=args.processes) as pool:
        jobs = {
            installer: pool.submit(try_one, installer)
            for installer in installers
        }
        for installer, job in jobs.items():
            try:
                version, digest = job.result()
                report["installed"][installer] = version
                report["hashes"][installer] = digest
            except Exception as error:  # noqa: BLE001 - count every error
                report["errors"][installer] = f"{type(error).__name__}: {error}"
            path.write_text(json.dumps(report, indent=2), "utf-8")
    print(path.read_text("utf-8"))


def compare(reports: list[dict], version: str, commit: str):
    """Both installers must get the requested version and committed files."""
    import record

    expected = committed_hash(record.ROOT, commit)
    seen = set()
    failed = set()
    notes = [
        f"Requested pormake=={version} with pip and uv.",
        f"Expected package hash (SHA-256): {expected}",
    ]
    for report in reports:
        key = report["system"], report["python"]
        if key not in EXPECTED:
            raise ValueError(f"unexpected environment {key}")
        errors = list(report["errors"].items())
        if key in seen:
            errors.append(("duplicate", key))
        seen.add(key)
        if report["commit"] != commit or report["version"] != version:
            errors.append(("different commit or version", report["version"]))
        for installer in INSTALLERS:
            actual = report["installed"].get(installer)
            if actual != version:
                errors.append((installer, f"installed {actual}"))
            digest = report.get("hashes", {}).get(installer)
            if digest != expected:
                errors.append((installer, f"unexpected package hash {digest}"))
        if errors:
            failed.add(key)
            notes.append(f"{' '.join(key)}: {errors}")
    missing = EXPECTED - seen
    notes.extend(f"{' '.join(key)}: no report" for key in sorted(missing))
    return {
        "installations": len(seen),
        "operating systems": len({s for s, _ in seen}),
        "versions of Python": len({p for _, p in seen}),
        "installations that failed": len(failed | missing),
    }, notes


def collect(args) -> None:
    """Only a two-installer PyPI run can supply release evidence."""
    import record
    from trial_outcome import write_trial

    project = tomllib.loads((record.ROOT / "pyproject.toml").read_text("utf-8"))
    files = [
        file
        for path in args.files
        for file in (sorted(path.glob("*.json")) if path.is_dir() else [path])
    ]
    reports = [
        json.loads(file.read_text("utf-8")) for file in files if file.is_file()
    ]
    values, notes = compare(
        reports, project["project"]["version"], record.git("rev-parse", "HEAD")
    )
    if any(report["trial"] for report in reports):
        write_trial(args.out, 9, values, notes)
    else:
        record.write_outcome(args.out, 9, values, notes)
    print(values, *notes, sep="\n")


def main(arguments: Sequence[str]) -> None:
    """Try this machine or compare the reports for the checked-out candidate."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    trial = commands.add_parser("try")
    trial.add_argument("--version", required=True)
    trial.add_argument("--processes", type=int, default=1)
    trial.add_argument("--with", dest="installer", choices=INSTALLERS)
    source = trial.add_mutually_exclusive_group()
    source.add_argument("--wheel", type=Path)
    source.add_argument("--index")
    trial.set_defaults(action=attempt)
    summary = commands.add_parser("compare")
    summary.add_argument("files", type=Path, nargs="*")
    summary.set_defaults(action=collect)
    for command in (trial, summary):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(arguments)
    if args.action == attempt and not re.fullmatch(r"\d+[.\w]*", args.version):
        parser.error("expected a version number")
    args.action(args)


if __name__ == "__main__":
    installed_build(Path(sys.argv[1]), sys.argv[2])
