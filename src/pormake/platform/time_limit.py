"""A limit of time for a search deep inside of another call.

A search that belongs to a build, such as that for the places where the blocks
settle, has no argument for a limit. Whoever has only so much time sets it around
the whole call, and the search asks at every step whether it is over.
"""

import math
import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

_DEADLINE = ContextVar("deadline", default=math.inf)


class TimeIsOver(TimeoutError):
    """The time that was given is over, and there is no result."""


@contextmanager
def until(deadline: float) -> Generator[None]:
    """Give up searches that are not finished at a certain time.

    Parameters
    ----------
    deadline : float
        On the clock of :func:`time.monotonic`. A limit that was set around
        this one holds as well.

    Raises
    ------
    TimeIsOver
        From the search that ran at that time.
    """
    token = _DEADLINE.set(min(deadline, _DEADLINE.get()))
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def check_time() -> None:
    """Raise :class:`TimeIsOver` if a limit was set and is over."""
    if time.monotonic() > _DEADLINE.get():
        raise TimeIsOver("the time that was given is over")
