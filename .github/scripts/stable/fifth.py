"""Open the privately held fifth sample on one commit, after limits 3–8."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

import limits
import record


def prerequisites(out: Path) -> str:
    """Check the six outcomes before reading any unknown crystal."""
    if record.git(
        "status",
        "--porcelain",
        "--",
        "src/pormake",
        "pyproject.toml",
        ".github/scripts/stable",
        "tests/data/samples",
    ):
        raise ValueError("uncommitted assessment changes")
    commit = record.git("rev-parse", "HEAD")
    sources = record.hash_sources()
    # Only the six prerequisites and, on resume, partial crystal reports belong here.
    canonical = {out / f"limit-{n}.json" for n in range(1, 9)}
    if set(out.glob("limit-*.json")) - canonical:
        raise ValueError("unexpected assessment record")
    for n in range(3, 9):
        outcome = record.Outcome(
            **json.loads((out / f"limit-{n}.json").read_bytes())
        )
        if (
            outcome.limit != n
            or outcome.commit != commit
            or outcome.sources != sources
            or outcome.failures()
        ):
            raise ValueError(f"limit {n} has not passed on this commit")
    return commit


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _verified_files(folder: Path, group: str, count: int, expected: str):
    """Use only canonical, content-addressed filenames in the sealed directory."""
    manifest = (folder / f"{group}.sha256").read_bytes()
    if count < 1 or _digest(manifest) != expected:
        raise ValueError(f"unexpected {group} manifest")
    root = folder / group
    if root.is_symlink():
        raise ValueError(f"unexpected {group} directory")
    files = sorted(root.iterdir())
    if len(files) != count:
        raise ValueError(f"expected {count} {group}")
    lines = []
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected a regular {group} file")
        raw = path.read_bytes()
        digest = _digest(raw)
        if not raw or path.name != f"{digest}.cif":
            raise ValueError(f"changed {group} file")
        lines.append(f"{digest}  {group}/{path.name}\n")
        yield path, raw
    if "".join(lines).encode() != manifest:
        raise ValueError(f"files do not match the {group} manifest")


def snapshot(folder, temporary, development, mof_group, cof_group):
    """Copy the bytes checked against each digest for the workers to use."""
    sample = limits.FIFTH
    files = []
    seen = set()

    def keep(group, path, raw):
        digest = _digest(raw)
        if digest in seen:
            raise ValueError("repeated crystal across the three lists")
        seen.add(digest)
        target = temporary / path.parent.name / path.name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
        files.append((group, target))
        return digest

    rows = []
    for group, path in development:
        digest = keep(group, path, path.read_bytes())
        rows.append(f"{digest}  {path.name}\n")
    if (
        len(rows) != sample.development
        or _digest("".join(sorted(rows)).encode()) != sample.development_digest
    ):
        raise ValueError("unexpected development sample")
    for group, name, count, expected in [
        (mof_group, "mofs", sample.mofs, sample.mof_digest),
        (cof_group, "cofs", sample.cofs, sample.cof_digest),
    ]:
        for path, raw in _verified_files(folder, name, count, expected):
            keep(group, path, raw)
    return files


@contextmanager
def opening(folder: Path, out: Path, signature: str):
    """An interruption may resume only this journal on this program."""
    # The OS drops the exclusive lock when the parent process exits,
    # even on a signal that bypasses Python cleanup.
    with (folder / "fifth.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = folder / "fifth.opened"
        end = folder / "fifth.completed"
        journal = out / "crystals.jsonl"
        identity = json.dumps(
            [str(out.resolve()), signature, limits.FIFTH.identity]
        )
        if end.exists():
            raise ValueError("the fifth sample was already measured")
        if start.exists():
            if start.read_text() != identity or not journal.is_file():
                raise ValueError("cannot resume a different fifth assessment")
        else:
            if journal.exists() or any(
                (out / f"limit-{i}.json").exists() for i in (1, 2)
            ):
                raise ValueError("the fifth sample needs a new journal")
            journal.touch(exist_ok=False)
            start.write_text(identity)
        yield
        end.write_text(identity)
