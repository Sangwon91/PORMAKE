"""Collect what was measured for a version, and tell whether the version may be released.

``make stable-report VERSION=1.0.0 OUT=FOLDER`` writes ``docs/releases/1.0.0.json``, which
``make release-check`` reads, and ``docs/releases/1.0.0.md`` for people. On GitHub this runs
without the dependencies of PORMAKE.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path

import limits
from limits import (
    FOR_CANDIDATE,
    FOR_CORRECTIONS,
    FOR_FEATURES,
)
from record import ROOT, Outcome, hash_sources, read_outcomes

RELEASES = ROOT / "docs" / "releases"
VERSION = re.compile(r"v?((\d+)\.(\d+)\.(\d+))(rc\d+)?")


def find_reasons(
    tag: str, outcomes: Mapping[int, Outcome], sources: str
) -> list[str]:
    """Return why a tag may not be released, or nothing.

    ``sources`` is the hash of the package that would be released.
    """
    match = VERSION.fullmatch(tag)
    if match is None:
        return [f"{tag} is neither a version nor a candidate"]
    if int(match[2]) < 1:
        return []
    if match[5]:
        needed = FOR_CANDIDATE
    elif int(match[4]):
        needed = FOR_CORRECTIONS
    else:
        needed = FOR_FEATURES if int(match[3]) else frozenset(limits.LIMITS)
    reasons = []
    for limit in sorted(needed):
        outcome = outcomes.get(limit)
        if outcome is None:
            reasons.append(f"limit {limit} was not measured")
        elif outcome.sources != sources:
            reasons.append(
                f"limit {limit} was measured with other files of the package, "
                f"in commit {outcome.commit[:8]}"
            )
        else:
            reasons += outcome.failures()
    reasons += sample_failures(needed, outcomes)
    commits = {outcomes[i].commit for i in needed - {9} if i in outcomes}
    if len(commits) > 1 or "" in commits:
        reasons.append("the assessment needs one frozen commit")
    return reasons


def sample_failures(
    needed: frozenset[int], outcomes: Mapping[int, Outcome]
) -> list[str]:
    """The minimum sizes never authorize dropping files from a registered sample."""
    reasons = []
    if 1 in needed and 1 in outcomes:
        sample = limits.SEVENTH
        first = outcomes[1]
        if (
            first.sample != sample.identity
            or first.values.get("new crystals") != sample.count
            or first.values.get("three-dimensional ones")
            != sample.three_dimensional
        ):
            reasons.append(
                "limit 1 needs the complete registered seventh sample"
            )
    if 2 in needed and 2 in outcomes:
        known = outcomes[2]
        if (
            known.sample != limits.KNOWN
            or known.values.get("known crystals") != limits.KNOWN_COUNT
        ):
            reasons.append("limit 2 needs the complete known sample")
    return reasons


def write_page(version: str, outcomes: Mapping[int, Outcome]) -> str:
    """Return the page about a version: every value beside its limit."""
    lines = [
        f"# What was measured for {version}",
        "",
        "Written by `make stable-report`. The Handbook explains [the limits]"
        "(../handbook/stable.md).",
        "",
        "| Limit | Value | Allowed | Measured | Met |",
        "| ---: | --- | --- | ---: | --- |",
    ]
    for number, outcome in sorted(outcomes.items()):
        for name, rule in limits.LIMITS[number].items():
            value = outcome.values[name]
            met = "yes" if rule.allows(value) else "**no**"
            lines.append(f"| {number} | {name} | {rule} | {value:g} | {met} |")
    lines += ["", "## Where the numbers come from", ""]
    for number, outcome in sorted(outcomes.items()):
        lines += [
            f"### Limit {number}",
            "",
            f"Commit `{outcome.commit}`, {outcome.date}, Python {outcome.python}, "
            f"{outcome.platform}:",
            "",
            "```bash",
            outcome.command,
            "```",
            "",
        ]
        if outcome.sample:
            lines += [f"Sample commitment `{outcome.sample}`", ""]
        if outcome.notes:
            lines += [*(f"- {note}" for note in outcome.notes), ""]
    return "\n".join(lines).rstrip() + "\n"


def report(version: str, out: Path) -> None:
    """Write the two files of a version from the outcomes in a folder.

    The files are public, so commands name the home folder as ``~``.
    """
    files = sorted(out.glob("limit-*.json"))
    outcomes = {
        number: replace(
            outcome, command=outcome.command.replace(str(Path.home()), "~")
        )
        for number, outcome in read_outcomes(
            "[" + ",".join(path.read_text("utf-8") for path in files) + "]"
        ).items()
    }
    RELEASES.mkdir(exist_ok=True)
    whole = [asdict(outcomes[number]) for number in sorted(outcomes)]
    (RELEASES / f"{version}.json").write_text(
        json.dumps(whole, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    page = write_page(version, outcomes)
    (RELEASES / f"{version}.md").write_text(page, "utf-8")
    print(f"docs/releases/{version}.md has {len(outcomes)} limits")


def check(tag: str) -> None:
    """End with an error that lists every reason not to release a tag."""
    match = VERSION.fullmatch(tag)
    path = RELEASES / f"{match[1] if match else tag}.json"
    outcomes = read_outcomes(path.read_text("utf-8")) if path.exists() else {}
    reasons = find_reasons(tag, outcomes, hash_sources())
    if reasons:
        sys.exit("\n".join([f"error: {tag} is not stable", *reasons]))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2], Path(sys.argv[3]))
    else:
        check(sys.argv[2])
