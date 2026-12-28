"""Run tasks in processes of their own: bounded, observable, cancellable.

Unlike a thread, a process can be stopped at any moment, and whatever goes
wrong in it leaves the page running.
"""

import logging
import multiprocessing
import os
import signal
import threading
import time
import warnings
from collections.abc import Callable, Generator, Iterator
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any, Literal, overload

from ..platform.bounded import has_message, memory_of
from ..platform.log import console_log_handler, logger
from .messages import BusyError, Failure

#: Pause between signs of life, at each of which the limits are checked. A
#: visitor who left is noticed at the second one.
_HEARTBEAT_SECONDS = 0.1

#: How long a new process may take to load the package, which does not count as
#: time of its task. It takes about a second, and more on a busy computer.
_START_SECONDS = 60.0

# Copying this process instead would copy its threads' locks as they are.
_PROCESSES = multiprocessing.get_context("spawn")


# What a task sends has no type here: it comes out of a pipe. That is why it is
# Any in this module. :meth:`Runner.start` says that it is what the task returns.
type Events[Result] = Generator[Result | Failure | None, None, None]


class _Start:
    """What a new process sends when it begins with its task."""


class _End:
    """What a task of several parts sends after the last one."""


class Runner:
    """Run a limited number of tasks, each in a process of its own.

    Parameters
    ----------
    places : int
        How many tasks may run at the same time.
    max_bytes, max_seconds : float
        Limits for each of them. The time starts with the task, not with the
        process.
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
    ) -> None:
        """Start with all places free."""
        self._patience = patience
        self._places = threading.BoundedSemaphore(places)
        self._max_bytes = max_bytes
        self._max_seconds = max_seconds

    @overload
    def start[*Arguments, Result](
        self,
        task: Callable[[*Arguments], Result],
        *arguments: *Arguments,
        in_parts: Literal[False] = False,
    ) -> Events[Result]: ...

    @overload
    def start[*Arguments, Result](
        self,
        task: Callable[[*Arguments], Iterator[Result]],
        *arguments: *Arguments,
        in_parts: Literal[True],
    ) -> Events[Result]: ...

    def start(
        self,
        task: Callable[..., object],
        *arguments: object,
        in_parts: bool = False,
    ) -> Events[Any]:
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
        # On Windows it is another class, which has the same methods.
        events = self._watch(process, receiver, in_parts)  # pyright: ignore[reportArgumentType]
        # Closing a generator that never ran would skip its ``finally``.
        next(events)
        return events

    def run[*Arguments, Result](
        self, task: Callable[[*Arguments], Result], *arguments: *Arguments
    ) -> Result | Failure:
        """Run a task to its end and return what :meth:`start` yields last."""
        events = self.start(task, *arguments)
        # None is a sign of life and no result, so tasks return something else.
        [outcome] = [event for event in events if event is not None]
        return outcome

    def _watch(
        self, process: BaseProcess, receiver: Connection, in_parts: bool
    ) -> Events[Any]:
        """Yield signs of life, and parts, until the task ends."""
        try:
            yield None
            seconds = _START_SECONDS
            late = Failure(f"did not start within {seconds:g} seconds")
            while True:
                outcome = yield from self._await(
                    process, receiver, seconds, late
                )
                match outcome:
                    case _Start():
                        seconds = self._max_seconds
                        late = Failure(
                            f"was stopped after {seconds:g} seconds",
                            "--max-seconds",
                        )
                    case _End():
                        return
                    case Failure():
                        break
                    case _:
                        if not in_parts:
                            break
                        yield outcome
        finally:
            process.kill()
            process.join()
            receiver.close()
            self._places.release()
        yield outcome

    def _await(
        self,
        process: BaseProcess,
        receiver: Connection,
        seconds: float,
        late: Failure,
    ) -> Generator[None, None, Any]:
        """Yield signs of life until the task sends something; return it.

        If nothing came after some seconds, ``late`` is returned.

        The limits are enforced from here, because no thread of the task can
        run while a library holds its interpreter lock.
        """
        deadline = time.monotonic() + seconds
        while not has_message(receiver, _HEARTBEAT_SECONDS):
            # A process that was started has a number.
            if process.pid and memory_of(process.pid) > self._max_bytes:
                size = self._max_bytes / 2**30
                return Failure(
                    f"was stopped at {size:.3g} GB of memory", "--max-memory"
                )
            if time.monotonic() > deadline:
                return late
            yield None
        return _receive(process, receiver)


def _receive(process: BaseProcess, receiver: Connection) -> Any:
    """Return what a task sent, or how it ended without a word."""
    try:
        return receiver.recv()
    except (EOFError, ConnectionError):
        # Usually a crash of a library, or the system ran out of memory.
        process.join()
        return Failure(f"crashed (exit code {process.exitcode})")


def _work(
    sender: Connection,
    task: Callable[..., object],
    arguments: tuple[object, ...],
) -> None:
    """Run ``task`` in this new process and send what comes out of it."""
    # Ctrl+C in the terminal reaches this process, too. The page ends it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    console_log_handler.setLevel(logging.WARNING)
    warnings.simplefilter("ignore")
    threading.Thread(target=_end_with_page, daemon=True).start()
    sender.send(_Start())
    try:
        outcome = task(*arguments)
        if isinstance(outcome, Iterator):
            for part in outcome:
                sender.send(part)
            outcome = _End()
    except Exception as error:  # noqa: BLE001 - it is sent to the page
        logger.exception("A task of the web page failed")
        outcome = Failure(f"failed: {error}")
    sender.send(outcome)


def _end_with_page() -> None:
    """End this process when the page is gone, however that ended."""
    if page := multiprocessing.parent_process():
        page.join()
        os._exit(0)
