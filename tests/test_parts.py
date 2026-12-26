"""Tests for the parts in which the tests run on GitHub."""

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


@pytest.mark.parametrize(
    "part", ["0/3", "4/3", "1/0", "1", "a/b", "1/3/3", "-1/3", ""]
)
def test_a_part_that_does_not_exist_is_refused(part):
    with pytest.raises(ValueError, match="no part"):
        take_part(["test"], part)


def collect(*options):
    """List what pytest would run of this file."""
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", *options]
    run = subprocess.run(
        [*command, "-p", "no:cacheprovider", Path(__file__)],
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


def test_pytest_refuses_a_part_that_does_not_exist():
    """Without an error, the machine would report success and have run nothing."""
    code, tests = collect("--part", "4/3")
    assert code == pytest.ExitCode.USAGE_ERROR
    assert not tests
