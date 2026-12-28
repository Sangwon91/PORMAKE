"""Tasks of the web page run in processes of their own, within limits."""

import time

import pytest

from pormake.web import processes
from pormake.web.messages import Failure
from pormake.web.processes import Runner


def arrive_late(seconds):
    """Return what the new process unpacks before it starts with its task."""
    time.sleep(seconds)
    return "here"


class Late:
    """An argument that takes long to reach the new process.

    So does the package itself on a busy computer.
    """

    def __reduce__(self):
        """Unpack it slowly."""
        return arrive_late, (1.5,)


def say(word):
    """Return the word at once."""
    return word


@pytest.fixture
def runner():
    """Give every task one second."""
    return Runner(1, 2**31, 1.0)


def test_time_of_a_task_starts_with_the_task(runner):
    """Else a busy computer would stop tasks that have not begun."""
    assert runner.run(say, Late()) == "here"


def test_task_is_stopped_after_its_time(runner):
    outcome = runner.run(time.sleep, 60)
    assert isinstance(outcome, Failure)
    assert "after 1 seconds" in str(outcome)


def test_process_that_never_starts_is_given_up(runner, monkeypatch):
    monkeypatch.setattr(processes, "_START_SECONDS", 0.5)
    outcome = runner.run(say, Late())
    assert isinstance(outcome, Failure)
    assert "did not start within 0.5 seconds" in str(outcome)
