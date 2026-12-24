"""Run tasks in processes of their own: bounded, observable, cancellable.

Unlike a thread, a process can be stopped at any moment, and whatever goes
wrong in it leaves the page running.
"""

import ctypes
import logging
import multiprocessing
import os
import signal
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

from ..log import console_log_handler, logger
from .messages import allow_more

#: Pause between signs of life, at each of which the limits are checked. A
#: visitor who left is noticed at the second one.
_HEARTBEAT_SECONDS = 0.1

# Copying this process instead would copy its threads' locks as they are.
_PROCESSES = multiprocessing.get_context("spawn")


class BusyError(Exception):
    """Every place for a task is taken."""


@dataclass(frozen=True)
class Failure:
    """The outcome of a task that did not end by itself.

    Attributes
    ----------
    what : str
        What happened, to go on after "The build".
    option : str
        The option of ``pormake web`` that sets the limit it ran into, if
        there is one.
    """

    what: str
    option: str = ""

    @property
    def advice(self) -> str:
        """str: How to allow more, as a sentence to append."""
        return allow_more(self.option) if self.option else ""


class _End:
    """What a task of several parts sends after the last one."""


class Runner:
    """Run a limited number of tasks, each in a process of its own.

    Parameters
    ----------
    places : int
        How many tasks may run at the same time.
    max_bytes, max_seconds : float
        Limits for each of them.
    patience : float, optional
        Seconds to wait for a place. The default is long enough for a task
        that was just cancelled to end.
    """

    def __init__(
        self,
        places: int,
        max_bytes: float,
        max_seconds: float,
        patience: float = 1.5,
    ):
        """Start with all places free."""
        self._patience = patience
        self._places = threading.BoundedSemaphore(places)
        self._max_bytes = max_bytes
        self._max_seconds = max_seconds

    def start(
        self, task: Callable, *arguments: Any, in_parts: bool = False
    ) -> Iterator:
        """Start a task and return its events.

        Parameters
        ----------
        task : callable
            Function of a module, which the new process finds by its name.
        *arguments
            What to call it with.
        in_parts : bool, optional
            Whether the task is a generator, whose parts are to be yielded
            as they come. The limit of time then holds for each part.

        Returns
        -------
        iterator
            Yields ``None`` as a sign of life several times a second, then
            what the task returned, or a :class:`Failure`. Closing the
            iterator stops the task at once.

        Raises
        ------
        BusyError
            If the limit is reached.
        """
        if not self._places.acquire(timeout=self._patience):
            raise BusyError
        try:
            receiver, sender = _PROCESSES.Pipe(duplex=False)
            process = _PROCESSES.Process(
                target=_work, args=(sender, task, arguments), daemon=True
            )
            process.start()
            # The task now holds the only one, so its end is noticed.
            sender.close()
        except BaseException:
            self._places.release()
            raise
        events = self._watch(process, receiver, in_parts)
        # Closing a generator that never ran would skip its ``finally``.
        next(events)
        return events

    def run(self, task: Callable, *arguments: Any) -> Any:
        """Run a task to its end and return what :meth:`start` yields last."""
        *_, outcome = self.start(task, *arguments)
        return outcome

    def _watch(
        self, process: BaseProcess, receiver: Connection, in_parts: bool
    ) -> Iterator:
        """Yield signs of life, and parts, until the task ends."""
        try:
            yield None
            outcome = yield from self._await(process, receiver)
            while in_parts and not isinstance(outcome, Failure | _End):
                yield outcome
                outcome = yield from self._await(process, receiver)
        finally:
            process.kill()
            process.join()
            receiver.close()
            self._places.release()
        if not isinstance(outcome, _End):
            yield outcome

    def _await(self, process: BaseProcess, receiver: Connection) -> Iterator:
        """Yield signs of life until the task sends something; return it.

        The limits are enforced from here, because no thread of the task can
        run while a library holds its interpreter lock.
        """
        deadline = time.monotonic() + self._max_seconds
        while not receiver.poll(_HEARTBEAT_SECONDS):
            if _memory_of(process.pid) > self._max_bytes:
                size = self._max_bytes / 2**30
                return Failure(
                    f"was stopped at {size:.3g} GB of memory", "--max-memory"
                )
            if time.monotonic() > deadline:
                return Failure(
                    f"was stopped after {self._max_seconds:g} seconds",
                    "--max-seconds",
                )
            yield None
        return _receive(process, receiver)


def _receive(process: BaseProcess, receiver: Connection) -> Any:
    """Return what a task sent, or how it ended without a word."""
    try:
        return receiver.recv()
    except EOFError:
        # Usually a crash of a library, or the system ran out of memory.
        process.join()
        return Failure(f"crashed (exit code {process.exitcode})")


def _memory_of(pid: int) -> int:
    """Return the bytes of memory that a process occupies, 0 if unknown.

    Only Linux and macOS tell it without a further package. Elsewhere a task
    is limited in time alone.
    """
    if sys.platform == "linux":
        try:
            pages = Path(f"/proc/{pid}/statm").read_text().split()[1]
        except OSError:  # it has ended
            return 0
        return int(pages) * os.sysconf("SC_PAGE_SIZE")
    if sys.platform == "darwin":
        # struct rusage_info_v0: a 16-byte identifier, then ten numbers. The
        # eighth, the footprint, includes what was compressed or swapped out.
        usage = (ctypes.c_uint64 * 12)()
        failed = ctypes.CDLL(None).proc_pid_rusage(pid, 0, usage)
        return 0 if failed else usage[9]
    return 0


def _work(sender: Connection, task: Callable, arguments: tuple) -> None:
    """Run ``task`` in this new process and send what comes out of it."""
    # Ctrl+C in the terminal reaches this process, too. The page ends it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    console_log_handler.setLevel(logging.WARNING)
    warnings.simplefilter("ignore")
    threading.Thread(target=_end_with_page, daemon=True).start()
    try:
        outcome = task(*arguments)
        if isinstance(outcome, Iterator):
            for part in outcome:
                sender.send(part)
            outcome = _End()
    except Exception as error:
        logger.exception("A task of the web page failed")
        outcome = Failure(f"failed: {error}")
    sender.send(outcome)


def _end_with_page() -> None:
    """End this process when the page is gone, however that ended."""
    multiprocessing.parent_process().join()
    os._exit(0)
