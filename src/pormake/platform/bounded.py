"""Run tasks in a process of their own, with limits on time and memory.

Whatever goes wrong in such a task, an endless loop, a crash of a library or a
structure that fills the memory, the program that asked for it goes on.
"""

import ctypes
import logging
import multiprocessing
import os
import signal
import sys
import threading
import time
import types
import warnings
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .log import console_log_handler

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess

# Pause between two looks at the limits (seconds).
_PAUSE = 0.1

# Copying this process instead would copy its threads' locks as they are.
_PROCESSES = multiprocessing.get_context("spawn")

# The right to ask Windows about a process: PROCESS_QUERY_LIMITED_INFORMATION.
_MAY_ASK = 0x1000
#: STILL_ACTIVE, what Windows gives as the exit code of a process that runs.
_RUNNING = 259


class _WindowsMemory(ctypes.Structure):
    """What Windows tells about the memory: ``PROCESS_MEMORY_COUNTERS_EX``."""

    _fields_ = (
        ("size_of_this", ctypes.c_uint32),
        ("page_faults", ctypes.c_uint32),
        ("working_sets_and_pools", ctypes.c_size_t * 8),
        # Includes what was swapped out.
        ("private", ctypes.c_size_t),
    )


class Connection(Protocol):
    """An end of a pipe to another process, which has a class of its own on Windows."""

    def send(self, obj: Any, /) -> None:
        """Send an object."""

    def recv(self) -> Any:
        """Wait for an object and return it."""

    def poll(self, timeout: float | None = ..., /) -> bool:
        """Wait for some seconds, and return whether there is an object."""
        ...

    def close(self) -> None:
        """Close this end."""


class TaskError(RuntimeError):
    """A task gave no result. The message says why."""


class BoundedWorker[Result]:
    """A process that does one task after another, each within limits.

    A task that exceeds a limit is stopped, and the next one gets a new process.
    Use it in a ``with`` statement.

    Parameters
    ----------
    task : callable
        A function on the top level of a module, but not of the script that is
        being run, because the process does not load that.
    seconds : float
        Longest time for one task.
    gigabytes : float
        Most memory of the process. It is not limited on systems other than Linux,
        macOS and Windows.
    """

    def __init__(
        self,
        task: Callable[..., Result],
        *,
        seconds: float,
        gigabytes: float,
    ) -> None:
        """Remember the limits. The process starts with the first task."""
        self.task = task
        self.seconds = seconds
        self.gigabytes = gigabytes
        self._process: BaseProcess | None = None
        self._connection: Connection | None = None

    def __enter__(self) -> "BoundedWorker[Result]":
        """Return the worker itself."""
        return self

    def __exit__(self, *exception: object) -> None:
        """End the process."""
        self.close()

    def run(self, *arguments: object) -> Result:
        """Do the task and wait for its result.

        Parameters
        ----------
        *arguments
            What to call the function with.

        Returns
        -------
        object
            What the function returned.

        Raises
        ------
        TaskError
            If the function raised an error, exceeded a limit or crashed.
        """
        process, connection = self._process, self._connection
        if process is None or connection is None or not process.is_alive():
            self.close()
            process, connection = self._start()
        # A process that was started has a number.
        assert process.pid is not None
        connection.send(arguments)
        deadline = time.monotonic() + self.seconds
        while not has_message(connection, _PAUSE):
            if memory_of(process.pid) > self.gigabytes * 2**30:
                self.close()
                raise TaskError(f"stopped at {self.gigabytes:g} GB of memory")
            if time.monotonic() > deadline:
                self.close()
                raise TaskError(f"stopped after {self.seconds:g} seconds")
        try:
            succeeded, outcome = connection.recv()
        except (EOFError, ConnectionError):
            # Usually a library, or the system ran out of memory.
            process.join()
            code = process.exitcode
            self.close()
            raise TaskError(f"crashed (exit code {code})") from None
        if not succeeded:
            raise TaskError(outcome)
        result: Result = outcome
        return result

    def close(self) -> None:
        """End the process. A further task starts a new one."""
        if self._process is not None:
            self._process.kill()
            self._process.join()
            self._process = None
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def _start(self) -> tuple["BaseProcess", Connection]:
        """Start the process, and return it with the connection to it."""
        ours, theirs = _PROCESSES.Pipe()
        process = _PROCESSES.Process(
            target=_serve, args=(theirs, self.task), daemon=True
        )
        self._process, self._connection = process, ours
        with _script_hidden():
            process.start()
        # The process now holds the only one, so its end is noticed.
        theirs.close()
        return process, ours


@contextmanager
def _script_hidden() -> Generator[None]:
    """Keep a new process from running the script of the user again.

    Python loads it in the new process in case the task is defined there. Without
    ``if __name__ == "__main__":`` in it, everything in it would be done twice.
    """
    script = sys.modules["__main__"]
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        yield
    finally:
        sys.modules["__main__"] = script


def _serve(connection: Connection, task: Callable[..., object]) -> None:
    """Do the tasks that arrive, in the new process."""
    # Ctrl+C in the terminal reaches this process, too. The other one ends it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    console_log_handler.setLevel(logging.ERROR)
    warnings.simplefilter("ignore")
    threading.Thread(target=_end_with_parent, daemon=True).start()
    while True:
        try:
            arguments = connection.recv()
        except EOFError:
            return
        try:
            outcome = True, task(*arguments)
        except Exception as error:  # noqa: BLE001 - it is sent to who asked
            outcome = False, f"{type(error).__name__}: {error}"
        connection.send(outcome)


def has_message(connection: Connection, seconds: float) -> bool:
    """Wait for a message of another process, or for the end of that process.

    Parameters
    ----------
    connection : multiprocessing.connection.Connection
        Our end of the pipe.
    seconds : float
        How long to wait.

    Returns
    -------
    bool
        Also true if nobody is left to send one. To receive it then raises
        ``EOFError`` or ``ConnectionError``.
    """
    try:
        return connection.poll(seconds)
    except ConnectionError:
        # Windows says so if the process ended while nobody was waiting.
        return True


def _end_with_parent() -> None:
    """End this process when the other one is gone, however that ended."""
    parent = multiprocessing.parent_process()
    # Only the process of the program itself has none.
    assert parent is not None
    parent.join()
    os._exit(0)


def memory_of(pid: int) -> int:
    """Return the bytes of memory that a process occupies.

    Linux, macOS and Windows tell it without a further package.

    Parameters
    ----------
    pid : int
        Number of the process.

    Returns
    -------
    int
        0 if it is unknown or the process has ended.
    """
    if sys.platform == "linux":
        try:
            pages = (
                Path(f"/proc/{pid}/statm")
                .read_text(encoding="utf-8")
                .split()[1]
            )
        except OSError:  # it has ended
            return 0
        return int(pages) * os.sysconf("SC_PAGE_SIZE")
    if sys.platform == "darwin":
        # struct rusage_info_v0: a 16-byte identifier, then ten numbers. The
        # eighth, the footprint, includes what was compressed or swapped out.
        usage = (ctypes.c_uint64 * 12)()
        failed = ctypes.CDLL(None).proc_pid_rusage(pid, 0, usage)
        return 0 if failed else usage[9]
    if sys.platform == "win32":
        system = ctypes.WinDLL("kernel32")
        system.OpenProcess.restype = ctypes.c_void_p
        process = ctypes.c_void_p(system.OpenProcess(_MAY_ASK, False, pid))
        memory, state = _WindowsMemory(), ctypes.c_uint32()
        # Without the process, both fail and leave everything at zero.
        system.K32GetProcessMemoryInfo(
            process, ctypes.byref(memory), ctypes.sizeof(memory)
        )
        # An ended process keeps some kilobytes for a while.
        system.GetExitCodeProcess(process, ctypes.byref(state))
        system.CloseHandle(process)
        return int(memory.private) if state.value == _RUNNING else 0
    return 0
