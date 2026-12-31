"""A version is released only if every limit was reached with the files in it."""

import dataclasses
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
FOLDER = ROOT / ".github" / "scripts" / "stable"


@pytest.fixture(scope="module", autouse=True)
def scripts():
    """Let the tests import the scripts by name, as they import each other."""
    sys.path.insert(0, str(FOLDER))
    yield
    sys.path.remove(str(FOLDER))
    for name in ("limits", "record", "release"):
        sys.modules.pop(name, None)


@pytest.fixture
def outcomes():
    """Return outcomes that reach every limit exactly, for the sources ``abc``."""
    from limits import LIMITS
    from record import Outcome

    return {
        number: Outcome(
            limit=number,
            values={name: rule.bound for name, rule in rules.items()},
            commit="0123456789",
            sources="abc",
            command="make stable",
            python="3.12.0",
            platform="Linux",
            date="2026-12-28",
            notes=["a note"],
        )
        for number, rules in LIMITS.items()
    }


@pytest.fixture
def reasons(outcomes):
    """Return a function that says why a tag may not be released."""
    from release import find_reasons

    return lambda tag, sources="abc": find_reasons(tag, outcomes, sources)


@pytest.mark.parametrize("tag", ["v1.1.0", "v1.1.0rc1", "v1.0.1", "v2.3.0"])
def test_a_version_that_reaches_its_limits_exactly_is_stable(reasons, tag):
    assert not reasons(tag)


def test_every_value_that_misses_its_limit_stops_a_release(outcomes, reasons):
    """Each value by itself, and the reason names it."""
    from limits import LIMITS, AtLeast

    for number, rules in LIMITS.items():
        for name, rule in rules.items():
            right = outcomes[number]
            worse = -0.01 if isinstance(rule, AtLeast) else 0.01
            for bad in (
                rule.bound + worse,
                math.nan,
                math.inf,
                -math.inf,
                False,
            ):
                values = {**right.values, name: bad}
                outcomes[number] = dataclasses.replace(right, values=values)
                (reason,) = reasons("v1.1.0")
                assert f"limit {number}: {name}" in reason
            outcomes[number] = right


def test_a_value_that_is_missing_stops_a_release(outcomes, reasons):
    del outcomes[4].values["nets"]
    assert len(reasons("v1.1.0")) == 1


@pytest.mark.parametrize(
    ("tag", "needed"),
    [
        ("v1.0.0", set(range(1, 11))),
        ("v1.1.0", set(range(1, 11))),
        ("v1.0.0rc1", set(range(1, 11)) - {9}),
        ("v1.0.1", set(range(3, 10))),
        ("v0.2.4", set()),
    ],
)
def test_a_limit_that_was_not_measured_stops_a_release(
    outcomes, tag, needed, monkeypatch
):
    """The kind of the version decides which limits it needs."""
    from release import find_reasons

    if tag.startswith("v1.0.0"):
        import limits

        # Exercise the missing-limit check with a fictional, unused sample.
        sample = dataclasses.replace(limits.SIXTH, cofs=3)
        monkeypatch.setattr(limits, "SIXTH", sample)
        for n in (1, 2):
            outcomes[n] = dataclasses.replace(
                outcomes[n], sample=sample.identity
            )
        outcomes[1].values["COFs"] = sample.cofs
    assert not find_reasons(tag, outcomes, "abc")
    missing = {
        number
        for number in outcomes
        if find_reasons(
            tag, {k: v for k, v in outcomes.items() if k != number}, "abc"
        )
    }
    assert missing == needed


def test_other_files_of_the_package_stop_a_release(reasons):
    """What was measured says nothing about another package."""
    assert len(reasons("v1.1.0", sources="other")) == 10


@pytest.mark.parametrize("tag", ["1.0", "v1.0.0.dev0", "v1.0.0-final", ""])
def test_a_tag_that_is_no_version_is_refused(reasons, tag):
    assert reasons(tag)


def test_the_handbook_has_the_numbers_of_the_programs():
    """Every bound other than zero is in the row of its limit."""
    from limits import LIMITS

    text = (ROOT / "docs/handbook/stable.md").read_text("utf-8")
    rows = dict(re.findall(r"^\| (\d+) \| (.*) \|$", text, re.M))
    assert set(rows) == {str(number) for number in LIMITS}
    lost = [
        (number, name)
        for number, rules in LIMITS.items()
        for name, rule in rules.items()
        if rule.bound
        and f"{rule.bound:g}"
        not in re.findall(r"\d+(?:\.\d+)?", rows[str(number)])
    ]
    assert not lost


def test_every_limit_has_one_program():
    from limits import LIMITS, PROGRAMS

    measured = [limit for limits in PROGRAMS.values() for limit in limits]
    assert sorted(measured) == sorted(LIMITS)


def test_what_is_written_is_read_again(tmp_path, monkeypatch, outcomes):
    """The report of all limits holds what the programs wrote, for programs and people."""
    import release

    monkeypatch.setattr(release, "RELEASES", tmp_path / "releases")
    for number, outcome in outcomes.items():
        text = json.dumps(dataclasses.asdict(outcome))
        (tmp_path / f"limit-{number}.json").write_text(text, "utf-8")
    release.report("1.0.0", tmp_path)
    page = (tmp_path / "releases/1.0.0.md").read_text("utf-8")
    assert "**no**" not in page
    assert page.count("- a note") == len(outcomes)
    written = (tmp_path / "releases/1.0.0.json").read_text("utf-8")
    assert release.read_outcomes(written) == outcomes
    with pytest.raises(SystemExit, match="other files of the package"):
        release.check("v1.0.0")


def test_a_program_cannot_leave_out_a_value(tmp_path):
    from record import write_outcome

    with pytest.raises(ValueError, match="materials"):
        write_outcome(tmp_path, 3, {"largest error of a cell length in %": 1.0})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("is_trial", [True, False])
def test_a_trial_is_no_outcome_of_the_limit(tmp_path, monkeypatch, is_trial):
    import record
    from limits import LIMITS

    monkeypatch.setattr(record, "git", lambda *_: "")
    monkeypatch.setattr(record, "hash_sources", lambda: "present")
    values = dict.fromkeys(LIMITS[3], 1.0)
    record.write_outcome(tmp_path, 3, values, is_trial=is_trial)
    (path,) = tmp_path.iterdir()
    assert path.name == ("trial-3.json" if is_trial else "limit-3.json")


LISTED = "100644 blob aaa\tsrc/pormake/log.py"
PROJECT = """version = "1.0.0rc1"
requires-python = ">=3.12"
dependencies = ["ase>=3.23.0"]

[project.scripts]
"""


@pytest.mark.parametrize(
    ("listed", "project", "same"),
    [
        (
            LISTED + "\n100644 blob b\tsrc/pormake/nets/tests/a.py",
            PROJECT,
            True,
        ),
        (LISTED, PROJECT.replace("1.0.0rc1", "1.0.0"), True),
        (LISTED + "\n100644 blob bbb\tsrc/pormake/a.py", PROJECT, False),
        (LISTED.replace("aaa", "bbb"), PROJECT, False),
        (LISTED, PROJECT.replace("3.23.0", "3.24.0"), False),
        (LISTED, PROJECT.replace("3.12", "3.13"), False),
    ],
)
def test_only_what_a_user_gets_makes_a_measurement_invalid(
    listed, project, same
):
    """The version and the tests may change after the measurement, and nothing else."""
    from record import hash_files

    before = hash_files(LISTED, PROJECT)
    assert (hash_files(listed, project) == before) is same


def test_the_check_needs_no_library():
    """On GitHub it runs before anything is installed."""
    run = subprocess.run(
        [sys.executable, "-S", str(FOLDER / "release.py"), "check", "x"],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert "x is neither a version nor a candidate" in run.stderr


def test_reduced_cof_count_is_only_for_the_sealed_pair(outcomes, monkeypatch):
    """A short ordinary run and a mixed pair cannot use the sixth count."""
    import limits
    from release import find_reasons, write_page

    def reasons(tag, data):
        return find_reasons(tag, data, "abc")

    monkeypatch.setattr(
        limits, "SIXTH", dataclasses.replace(limits.SIXTH, cofs=3)
    )
    rows = dict(outcomes)
    rows[1] = dataclasses.replace(
        rows[1], values={**rows[1].values, "COFs": limits.SIXTH.cofs}
    )
    assert reasons("v1.0.0", rows)
    for number in (1, 2):
        rows[number] = dataclasses.replace(
            rows[number], sample=limits.SIXTH.identity
        )
    assert "| COFs | exactly 3 | 3 | yes |" in write_page("1.0.0", rows)
    assert not reasons("v1.0.0rc1", rows)
    assert not reasons("v1.0.0", rows)
    assert reasons("v1.1.0", rows)
    for number, field, value in [
        (1, "sample", "other"),
        (2, "sample", limits.FIFTH.identity),
        (2, "sample", ""),
        (3, "commit", "other"),
        (10, "commit", "other"),
    ]:
        mixed = {
            **rows,
            number: dataclasses.replace(rows[number], **{field: value}),
        }
        assert reasons("v1.0.0rc1", mixed)
    for name, value in [
        ("COFs", limits.SIXTH.cofs - 1),
        ("COFs", limits.SIXTH.cofs + 1),
        ("serious defects", 1),
        ("MOFs", 949),
    ]:
        bad = dataclasses.replace(
            rows[1], values={**rows[1].values, name: value}
        )
        assert reasons("v1.0.0", {**rows, 1: bad})


def test_passing_duplicate_cannot_replace_a_failure(tmp_path, outcomes):
    import release
    from record import read_outcomes

    passing = dataclasses.asdict(outcomes[1])
    failed = dataclasses.asdict(outcomes[1])
    failed["values"]["serious defects"] = 1
    with pytest.raises(ValueError, match="duplicate limit"):
        read_outcomes(json.dumps([failed, passing]))
    (tmp_path / "limit-1.json").write_text(json.dumps(failed))
    (tmp_path / "limit-old-1.json").write_text(json.dumps(passing))
    with pytest.raises(ValueError, match="duplicate limit"):
        release.report("1.0.0", tmp_path)


def test_fifth_commitments_match_the_published_sample():
    """The real count and commitments must be fixed before the assessment."""
    from limits import FIFTH

    assert FIFTH.mofs == 950 and FIFTH.development == 1000
    assert 0 < FIFTH.cofs <= 250
    digests = {FIFTH.mof_digest, FIFTH.cof_digest, FIFTH.development_digest}
    assert len(digests) == 3
    assert all(re.fullmatch("[0-9a-f]{64}", d) for d in digests)
    handbook = (ROOT / "docs/handbook/stable.md").read_text("utf-8")
    assert f"{FIFTH.mofs} MOFs and {FIFTH.cofs} COFs" in handbook


@pytest.mark.parametrize("tag", ["v1.0.0rc1", "v1.0.0"])
@pytest.mark.parametrize("name,count", [("fifth", 89), ("sixth", 58)])
def test_retired_sample_cannot_qualify_even_with_passing_values(
    outcomes, tag, name, count
):
    """The original denominators still belong in the historical report."""
    from limits import FIFTH, SIXTH
    from release import find_reasons, write_page

    sample = {"fifth": FIFTH, "sixth": SIXTH}[name]
    for number in (1, 2):
        outcomes[number] = dataclasses.replace(
            outcomes[number], sample=sample.identity
        )
    outcomes[1].values["COFs"] = count
    report = write_page("1.0.0", outcomes)
    assert f"| COFs | exactly {count} | {count} | yes |" in report
    assert find_reasons(tag, outcomes, "abc") == [
        f"the {name} crystal sample is retired"
    ]


def test_sixth_uses_new_unknowns_and_the_same_development_files():
    from limits import FIFTH, SIXTH

    assert SIXTH.mofs == 950 and SIXTH.development == 1000
    assert 0 < SIXTH.cofs <= 250
    assert SIXTH.development_digest == FIFTH.development_digest
    commitments = {SIXTH.mof_digest, SIXTH.cof_digest}
    assert len(commitments) == 2
    assert not commitments & {
        FIFTH.mof_digest,
        FIFTH.cof_digest,
        FIFTH.development_digest,
    }
    handbook = (ROOT / "docs/handbook/stable.md").read_text("utf-8")
    assert f"{SIXTH.mofs} MOFs and {SIXTH.cofs} COFs" in handbook
    for digest in commitments:
        assert re.fullmatch("[0-9a-f]{64}", digest)
        assert digest in handbook


@pytest.mark.parametrize("tag", ["v1.0.0rc1", "v1.0.0"])
def test_an_unlabelled_pair_cannot_qualify_the_first_release(outcomes, tag):
    """Dropping both identifiers must not restore an unsealed assessment."""
    from release import find_reasons

    assert find_reasons(tag, outcomes, "abc")
    outcomes[3] = dataclasses.replace(outcomes[3], commit="different")
    assert find_reasons(tag, outcomes, "abc")
