"""Keep partial runs and local wheels separate from the release measurements."""

import datetime
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import record


def write_trial(out: Path, limit: int, values: dict, notes: list[str]) -> None:
    """Use the release record's fields without creating a release artifact."""
    if record.git(
        "status", "--porcelain", "--", "src/pormake", "pyproject.toml"
    ):
        raise RuntimeError("commit the changes of the package first")
    outcome = record.Outcome(
        limit=limit,
        values=values,
        commit=record.git("rev-parse", "HEAD"),
        sources=record.hash_sources(),
        command=f'make stable ARGS="{" ".join(sys.argv[1:])}"',
        python=platform.python_version(),
        platform=platform.platform(),
        date=datetime.datetime.now(datetime.UTC).date().isoformat(),
        notes=notes,
    )
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(asdict(outcome), indent=2, ensure_ascii=False)
    (out / f"trial-{limit}.json").write_text(text + "\n", "utf-8")
