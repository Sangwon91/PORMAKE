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
from dataclasses import asdict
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
    if match[4] != "0":
        needed = FOR_CORRECTIONS
    else:
        needed = FOR_CANDIDATE if match[5] else FOR_FEATURES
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
    if match[1] == "1.0.0" or any(
        outcomes[i].sample for i in (1, 2) if i in outcomes and i in needed
    ):
        retired = {
            outcomes[i].sample.split("/", 1)[0]
            for i in (1, 2)
            if i in outcomes and outcomes[i].sample in limits.RETIRED_SAMPLES
        }
        if retired:
            reasons.extend(
                f"the {name} crystal sample is retired"
                for name in sorted(retired)
            )
        elif match[1] != "1.0.0" or not all(
            i in outcomes and outcomes[i].sample == limits.SIXTH.identity
            for i in (1, 2)
        ):
            reasons.append(
                "1.0.0 needs both crystal results from an eligible sample"
            )
        if len({outcomes[i].commit for i in needed - {9} if i in outcomes}) > 1:
            reasons.append("the crystal assessment needs one frozen commit")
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
        for name, rule in outcome.rules().items():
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
    """Write the two files of a version from the outcomes in a folder."""
    files = sorted(out.glob("limit-*.json"))
    outcomes = read_outcomes(
        "[" + ",".join(path.read_text("utf-8") for path in files) + "]"
    )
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
