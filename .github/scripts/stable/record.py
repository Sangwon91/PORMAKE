"""Write down what was measured, and read it back.

Every program writes one file for each of its limits into the folder that ``--out`` names:

    write_outcome(out, 3, {"materials": 10, "largest error of a cell length in %": 1.02})

It gives the values only. Whether they are good enough is decided by ``limits.py`` whenever
somebody asks, so that no file can claim it.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import limits
from limits import LIMITS, Exactly

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Outcome:
    """What one run found out about one limit.

    ``sources`` stands for the files of the package that was measured, see `hash_sources`.
    ``notes`` are for readers: each failure in a line, and shares that have no limit.
    """

    limit: int
    values: dict[str, float]
    commit: str
    sources: str
    command: str
    python: str
    platform: str
    date: str
    notes: list[str] = field(default_factory=list)
    sample: str = ""

    def rules(self):
        """Apply each fixed count to its own assessment, including past reports."""
        for sample in (limits.FIFTH, limits.SIXTH):
            if self.sample != sample.identity or sample.cofs < 1:
                continue
            if self.limit == 1:
                return {
                    **LIMITS[1],
                    "MOFs": Exactly(sample.mofs),
                    "COFs": Exactly(sample.cofs),
                }
            if self.limit == 2:
                return {
                    **LIMITS[2],
                    "unknown MOFs": Exactly(sample.mofs),
                    "MOFs of the development": Exactly(sample.development),
                }
        return LIMITS[self.limit]

    def failures(self) -> list[str]:
        """Return a line for every value that is missing or misses its limit."""
        wanted = self.rules()
        return [
            f"limit {self.limit}: {name} is {self.values.get(name)}, not {rule}"
            for name, rule in wanted.items()
            if name not in self.values or not rule.allows(self.values[name])
        ]


def git(*arguments: str) -> str:
    """Return what git says about this repository."""
    return subprocess.run(
        ["git", "-C", str(ROOT), *arguments],
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout.strip()


def hash_sources() -> str:
    """Return a hash of all that a user of the present commit gets."""
    return hash_files(
        git("ls-tree", "-r", "HEAD", "src/pormake"),
        git("show", "HEAD:pyproject.toml"),
    )


def hash_files(listed: str, project: str) -> str:
    """Return a hash of the files of the package and of the libraries that it needs.

    ``listed`` is what ``git ls-tree -r`` prints, and ``project`` the text of
    pyproject.toml. Tests and the version leave the hash as it is, so that what was
    measured for a candidate stays valid for the version with the same code.
    """
    files = [line for line in listed.splitlines() if "/tests/" not in line]
    start = project.index("requires-python")
    needs = project[start : project.index("[project.scripts]")]
    text = "\n".join([*files, needs])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_outcome(
    out: Path,
    limit: int,
    values: dict[str, float],
    notes: list[str] = (),
    *,
    is_trial: bool = False,
    sample: str = "",
) -> Outcome:
    """Write the values of a limit into ``out`` and return them with their origin.

    A trial, with fewer cases or on something that nobody can install, goes into a file of
    another name, which the report of a version does not read.

    Raises ``ValueError`` if a value has a name that the limit does not know or if one is
    missing, and ``RuntimeError`` if the files of the package are not those of a commit.
    """
    if set(values) != set(LIMITS[limit]):
        different = sorted(set(values) ^ set(LIMITS[limit]))
        raise ValueError(f"limit {limit} has other values: {different}")
    if git("status", "--porcelain", "--", "src/pormake", "pyproject.toml"):
        raise RuntimeError("commit the changes of the package first")
    outcome = Outcome(
        limit=limit,
        values={name: values[name] for name in LIMITS[limit]},
        commit=git("rev-parse", "HEAD"),
        sources=hash_sources(),
        command=f'make stable ARGS="{" ".join(sys.argv[1:])}"',
        python=platform.python_version(),
        platform=platform.platform(),
        date=datetime.datetime.now(datetime.UTC).date().isoformat(),
        notes=list(notes),
        sample=sample,
    )
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(asdict(outcome), indent=2, ensure_ascii=False)
    name = "trial" if is_trial else "limit"
    (out / f"{name}-{limit}.json").write_text(text + "\n", "utf-8")
    return outcome


def read_outcomes(text: str) -> dict[int, Outcome]:
    """Return the outcomes in a file of `docs/releases`, by the number of their limit."""
    outcomes = [Outcome(**each) for each in json.loads(text)]
    indexed = {outcome.limit: outcome for outcome in outcomes}
    if len(indexed) != len(outcomes):
        raise ValueError("duplicate limit in the release records")
    return indexed
