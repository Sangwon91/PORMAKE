"""Tasks in a process of their own, with limits."""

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
    if what == "swell" and sys.platform not in ("linux", "darwin"):
        pytest.skip("the memory is unknown here")
    seconds = 1.5 if what == "loop" else 30
    with BoundedWorker(work, seconds=seconds, gigabytes=0.3) as worker:
        with pytest.raises(TaskError, match=reason):
            worker.run(what)
        worker.seconds = 30
        assert worker.run("next")[0] == "next"


@pytest.mark.skipif(
    sys.platform not in ("linux", "darwin"), reason="the memory is unknown"
)
def test_memory_of_another_process_is_known():
    """The limit depends on it, and the systems tell it in different ways."""
    code = "x = b'x' * 200_000_000; print(1, flush=True); input()"
    with subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        process.stdout.readline()
        used = memory_of(process.pid)
        process.communicate(b"\n")
    assert 200_000_000 < used < 300_000_000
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
