"""All nine fresh installations must use the intended version."""

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / ".github/scripts/stable"


@pytest.fixture(scope="module")
def installation():
    """Import as the stable runner does."""
    sys.path.insert(0, str(SCRIPTS))
    import installation

    yield installation
    sys.path.remove(str(SCRIPTS))
    sys.modules.pop("installation", None)


@pytest.fixture
def reports():
    """Represent the nine combinations independently of the program."""
    return [
        {
            "system": system,
            "python": python,
            "version": "1.0.0rc1",
            "commit": "abc",
            "installed": {"pip": "1.0.0rc1", "uv": "1.0.0rc1"},
            "errors": {},
            "trial": False,
        }
        for system in ("Linux", "Darwin", "Windows")
        for python in ("3.12", "3.13", "3.14")
    ]


def test_missing_environment(installation, reports):
    """A skipped runner counts even if all three systems are represented."""
    complete, _ = installation.compare(reports, "1.0.0rc1", "abc")
    assert complete["installations"] == 9
    assert complete["installations that failed"] == 0
    values, notes = installation.compare(reports[:-1], "1.0.0rc1", "abc")
    assert values["installations"] == 8
    assert values["installations that failed"] == 1
    assert "Windows 3.14: no report" in notes


def test_wrong_version_in_wheel(installation):
    """The wheel filename alone says nothing about what was imported."""
    with pytest.raises(ValueError, match=r"installed 0.2.3"):
        installation.check_version("1.0.0rc1", "0.2.3")


@pytest.mark.parametrize(
    "field", ["version", "commit", "pip", "uv", "errors", "duplicate"]
)
def test_invalid_pair(installation, reports, field):
    """One bad installer or a report for another version spoils the pair."""
    row = reports[0]
    if field in ("pip", "uv"):
        row["installed"][field] = "0.2.3"
    elif field == "errors":
        row[field]["uv"] = "timeout"
    elif field == "duplicate":
        reports.append(row)
    else:
        row[field] = "old"
    values, _ = installation.compare(reports, "1.0.0rc1", "abc")
    assert values["installations that failed"] == 1


def test_no_reports(installation):
    """Even a run with no artifacts records every missing machine."""
    values, _ = installation.compare([], "1.0.0rc1", "abc")
    assert values["installations"] == 0
    assert values["installations that failed"] == 9


def test_trial_stays_separate(installation, reports, tmp_path, monkeypatch):
    """No local wheel qualifies as a PyPI installation."""
    import record

    monkeypatch.setattr(record, "git", lambda *args: "")
    monkeypatch.setattr(record, "hash_sources", lambda: "sources")
    row = reports[0]
    row["trial"] = True
    report = tmp_path / "one.json"
    report.write_text(json.dumps(row), "utf-8")
    installation.main(["compare", "--out", str(tmp_path), str(report)])
    assert (tmp_path / "trial-9.json").is_file()
    assert not (tmp_path / "limit-9.json").exists()


def test_offline_and_read_only(installation, monkeypatch, tmp_path):
    """A build cannot rely on the checkout, cache writes or the network."""
    import os

    hooks = []
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    package = tmp_path.resolve() / "site-packages" / "pormake"
    root = tmp_path.resolve() / "repository"
    violations = installation.restrict_build(root, package)
    (audit,) = hooks
    audit("open", (str(package / "net"), "r", os.O_RDONLY))
    for event, args in [
        ("open", (str(root / "net"), "r", os.O_RDONLY)),
        ("open", (str(package / "cache"), "w", os.O_CREAT)),
        ("os.rename", ("temporary", str(package / "net"))),
        ("socket.connect", ()),
    ]:
        with pytest.raises(PermissionError):
            audit(event, args)
    assert len(violations) == 4


def test_second_installer_runs_after_error(installation, tmp_path, monkeypatch):
    """One exception leaves evidence for both installers."""

    def run(root, folder, installer, args):
        """Simulate a crash of pip without contacting an index."""
        if installer == "pip":
            raise RuntimeError("crash")
        return args.version

    monkeypatch.setattr(installation, "run_install", run)
    installation.main(["try", "--version", "1.0.0rc1", "--out", str(tmp_path)])
    (report,) = tmp_path.glob("*.json")
    data = json.loads(report.read_text("utf-8"))
    assert data["installed"] == {"uv": "1.0.0rc1"}
    assert data["errors"] == {"pip": "RuntimeError: crash"}
