"""What a user has to be told: errors in plain words, and warnings."""

import logging
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import override

from ..platform.log import logger

#: An object of JSON for the page, or a part of one. Its script knows what is in it.
type Facts = dict[str, object]


class SelectionError(ValueError):
    """The chosen net and building blocks cannot be used as asked.

    Parameters
    ----------
    message : str
        A sentence for the user.
    choices : dict, optional
        What the user can choose from to go on, by the name of the field.

    Attributes
    ----------
    choices : dict
        As given; empty if no choice helps.
    """

    def __init__(self, message: object, choices: Facts | None = None) -> None:
        """Keep the choices next to the message."""
        super().__init__(message)
        self.choices = choices or {}


class UnknownNameError(SelectionError):
    """No net or building block has the given name."""


class NetUnavailableError(SelectionError):
    """The net is not in the package and RCSR's data cannot be reached.

    ``__cause__`` says why. It names directories of this computer.
    """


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


class _WarningCollector(logging.Handler):
    """Collect the warnings of the thread that creates it."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []
        self._thread = threading.get_ident()

    @override
    def emit(self, record: logging.LogRecord) -> None:
        """Keep a record of the own thread."""
        if record.thread == self._thread:
            self.messages.append(record.getMessage())


@contextmanager
def collect_warnings() -> Generator[list[str], None, None]:
    """Collect what PORMAKE warns about in this thread."""
    handler = _WarningCollector()
    logger.addHandler(handler)
    try:
        yield handler.messages
    finally:
        logger.removeHandler(handler)


def allow_more(option: str) -> str:
    """Say how whoever runs the page raises a limit, to append to a message."""
    return f" To allow more, start the page with 'pormake web {option}'."
