"""Open the privately held sample on one commit, after limits 3–8."""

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
    sample = limits.SIXTH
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


class Journal:
    """Keep an independent receipt for each flushed prefix in the sealed folder."""

    def __init__(self, path: Path, receipt: Path):
        self.path = path
        self.receipt = receipt
        stat = path.stat()
        self.file = [stat.st_dev, stat.st_ino]
        self.digest = hashlib.sha256()
        self.size = 0

    def remember(self, data: bytes):
        """Replace the receipt only after the corresponding bytes are durable."""
        self.digest.update(data)
        self.size += len(data)
        state = [self.file, self.size, self.digest.hexdigest()]
        temporary = self.receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        temporary.replace(self.receipt)

    def verify(self, *, resuming=False):
        """Check the saved prefix before validating any pending rows."""
        file, size, digest = json.loads(self.receipt.read_bytes())
        stat = self.path.stat()
        if self.path.is_symlink() or file != [stat.st_dev, stat.st_ino]:
            raise ValueError("the crystal journal was replaced")
        data = self.path.read_bytes()
        if len(data) == size - 1 and _digest(data + b"\n") == digest:
            with self.path.open("ab") as stream:
                stream.write(b"\n")
            data += b"\n"
        if len(data) < size or _digest(data[:size]) != digest:
            raise ValueError("the completed crystal records changed")
        # Workers can finish after the first failed receipt write. On resume
        # the collector checks every pending row against the frozen job list.
        if not resuming and len(data) != size:
            raise ValueError("unexpected additional crystal records")
        return data


@contextmanager
def opening(folder: Path, out: Path, signature: str):
    """An interruption may resume only this journal on this program."""
    # The OS drops the exclusive lock when the parent process exits,
    # even on a signal that bypasses Python cleanup.
    sample = limits.SIXTH
    with (folder / f"{sample.name}.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = folder / f"{sample.name}.opened"
        end = folder / f"{sample.name}.completed"
        journal = out / "crystals.jsonl"
        identity = json.dumps([str(out.resolve()), signature, sample.identity])
        receipt = folder / f"{sample.name}.progress"
        if end.exists():
            raise ValueError("the sample was already measured")
        if start.exists():
            if start.read_text() != identity or not journal.is_file():
                raise ValueError("cannot resume a different assessment")
        else:
            if (
                receipt.exists()
                or journal.exists()
                or any((out / f"limit-{i}.json").exists() for i in (1, 2))
            ):
                raise ValueError("the sample needs a new journal")
            journal.touch(exist_ok=False)
            Journal(journal, receipt).remember(b"")
            start.write_text(identity)
        progress = Journal(journal, receipt)
        progress.verify(resuming=True)
        yield progress
        progress.verify()
        end.write_text(identity)
