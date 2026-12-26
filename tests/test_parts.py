"""Tests for the parts in which the tests run on GitHub."""

import shutil
import subprocess
import sys
from itertools import chain
from pathlib import Path

import pytest
from parts import take_part

ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize("count", [1, 2, 3, 7, 12])
def test_every_test_is_in_exactly_one_part(count):
    tests = [f"test_{k}" for k in range(10)]
    parts = [take_part(tests, f"{k}/{count}") for k in range(1, count + 1)]
    assert sorted(chain.from_iterable(parts)) == tests
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_a_group_is_in_one_part_and_counts_as_one_test():
    tests = ["a", "x1", "x2", "x3", "y1", "y2", "b", "c"]

    def group_of(test):
        return test[0] if test[0] in "xy" else None

    parts = [take_part(tests, f"{k}/3", group_of) for k in (1, 2, 3)]
    assert parts == [["a", "b"], ["x1", "x2", "x3", "c"], ["y1", "y2"]]


@pytest.mark.parametrize(
    "part", ["0/3", "4/3", "1/0", "1", "a/b", "1/3/3", "-1/3", ""]
)
def test_a_part_that_does_not_exist_is_refused(part):
    with pytest.raises(ValueError, match="no part"):
        take_part(["test"], part)


def collect(*options, path=__file__):
    """List what pytest would run of one file or folder."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", *options]
    run = subprocess.run(
        [*command, "-p", "no:cacheprovider", path],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return run.returncode, [
        line for line in run.stdout.splitlines() if "::" in line
    ]


def test_pytest_runs_the_part_it_is_asked_for():
    _, everything = collect()
    parts = [collect("--part", f"{k}/2")[1] for k in (1, 2)]
    assert len(everything) > 10
    assert parts == [everything[::2], everything[1::2]]


def test_every_browser_opens_in_one_part_only():
    """Each of them needs minutes, whatever the number of its tests is."""
    folder = ROOT / "src" / "pormake" / "web" / "tests"
    parts_of = {}
    for part in ("1/3", "2/3", "3/3"):
        for name in ("test_web_page.py", "test_web_render.py"):
            for test in collect("--part", part, path=folder / name)[1]:
                function = test.partition("[")[0]
                parts_of.setdefault(function, set()).add(part)
    assert len(parts_of) == 4
    assert all(len(parts) == 1 for parts in parts_of.values())


def test_a_group_runs_in_one_process(tmp_path):
    """Pytest-xdist 3.8 with pytest 9.2 ignored the groups without a word."""
    path = tmp_path / "test_group.py"
    path.write_text("""
import os
from pathlib import Path
import pytest

@pytest.mark.xdist_group("any name")
@pytest.mark.parametrize("k", range(8))
def test(k):
    Path(__file__).with_name(os.environ["PYTEST_XDIST_WORKER"]).touch()
""")
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    command = [sys.executable, "-m", "pytest", "-n", "2", path]
    subprocess.run(command, cwd=tmp_path, check=True)
    assert len(list(tmp_path.glob("gw*"))) == 1


def test_pytest_refuses_a_part_that_does_not_exist():
    """Without an error, the machine would report success and have run nothing."""
    code, tests = collect("--part", "4/3")
    assert code == pytest.ExitCode.USAGE_ERROR
    assert not tests
