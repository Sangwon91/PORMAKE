"""Tasks in a process of their own, with limits."""

import multiprocessing
import os
import subprocess
import sys
import time

import pytest

from pormake.platform.bounded import BoundedWorker, TaskError, memory_of


def work(what):
    """Return, or do one of the things that a task must not do."""
    if what == "fail":
        raise ValueError("no such crystal")
    if what == "loop":
        while True:
            pass
    if what == "swell":
        kept = []
        while True:
            kept.append(b"x" * 20_000_000)
            time.sleep(0.01)
    if what == "crash":
        os._exit(3)
    return what, os.getpid()


def test_one_process_does_many_tasks():
    with BoundedWorker(work, seconds=30, gigabytes=1) as worker:
        results = [worker.run(k) for k in range(3)]
    assert [k for k, _ in results] == [0, 1, 2]
    assert len({pid for _, pid in results}) == 1
    assert results[0][1] != os.getpid()


@pytest.mark.parametrize(
    ("what", "reason"),
    [
        ("fail", "ValueError: no such crystal"),
        ("loop", "stopped after 1.5 seconds"),
        ("swell", "stopped at 0.3 GB of memory"),
        ("crash", r"crashed \(exit code 3\)"),
    ],
)
def test_a_task_that_goes_wrong_does_not_stop_the_next(what, reason):
    seconds = 1.5 if what == "loop" else 30
    with BoundedWorker(work, seconds=seconds, gigabytes=0.3) as worker:
        with pytest.raises(TaskError, match=reason):
            worker.run(what)
        worker.seconds = 30
        assert worker.run("next")[0] == "next"


def test_an_end_between_two_looks_is_noticed(monkeypatch):
    """Windows then fails when it is asked whether there is a message."""
    pipe = type(multiprocessing.Pipe()[0])
    look = pipe.poll

    def look_too_late(self, seconds):
        assert look(self, 30)
        raise BrokenPipeError

    with BoundedWorker(work, seconds=30, gigabytes=0.3) as worker:
        with monkeypatch.context() as patch:
            patch.setattr(pipe, "poll", look_too_late)
            with pytest.raises(TaskError, match=r"crashed \(exit code 3\)"):
                worker.run("crash")
        assert worker.run("next")[0] == "next"


def hold_memory(connection):
    """Fill 200 MB, and keep them until something is sent."""
    held = b"x" * 200_000_000
    connection.send(len(held))
    connection.recv()


def test_memory_of_another_process_is_known():
    """The limit depends on it, and the systems tell it in different ways.

    A process of ``subprocess`` would not do. In a virtual environment on
    Windows, it is a small program that starts Python in one of its own.
    """
    processes = multiprocessing.get_context("spawn")
    here, there = processes.Pipe()
    process = processes.Process(target=hold_memory, args=(there,))
    process.start()
    try:
        assert here.poll(60)
        used = memory_of(process.pid)
    finally:
        process.kill()
        process.join()
    # Python and what pytest imports take less than 150 MB.
    assert 200_000_000 < used < 350_000_000
    assert memory_of(process.pid) == 0


def test_a_plain_script_can_use_it(tmp_path):
    """A script needs no ``if __name__ == "__main__":`` and runs only once."""
    script = tmp_path / "script.py"
    script.write_text(
        "import math\n"
        "from pormake.platform.bounded import BoundedWorker\n"
        "print('started')\n"
        "with BoundedWorker(math.sqrt, seconds=60, gigabytes=1) as worker:\n"
        "    print(worker.run(4.0))\n"
    )
    done = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.stdout.split() == ["started", "2.0"], done.stderr
