"""PORMAKE's logger and the switches that control its output.

Every module logs through the ``pormake`` logger. Importing the package
creates no file. ``INFO`` messages are printed with a ``>>>`` prefix so
that scripts and notebooks see the progress of a build without any setup.
:func:`disable_print` turns that off.

An application that prints log records itself (the root logger has a
handler other than a file) receives them through its own handlers instead,
so nothing appears twice. A file trace is written only after
:func:`start_file_log` (or :func:`enable_file_print`).
"""

import contextlib
import logging
import threading
from collections.abc import Generator
from pathlib import Path

logger = logging.getLogger("pormake")


def _application_does_not_print(_record: logging.LogRecord) -> bool:
    """Return whether the root logger has no handler that shows records."""
    silent = (logging.FileHandler, logging.NullHandler)
    return all(isinstance(h, silent) for h in logging.getLogger().handlers)


console_log_handler = logging.StreamHandler()
console_log_handler.setLevel(logging.INFO)
#: Format of the messages on the console.
formatter = logging.Formatter(fmt=">>> %(message)s")
console_log_handler.setFormatter(formatter)
console_log_handler.addFilter(_application_does_not_print)
logger.addHandler(console_log_handler)

#: Handler of the active file log. Without one, a handler that writes nothing:
#: published scripts call ``log.file_log_handler.close()``.
file_log_handler: logging.Handler = logging.NullHandler()


def _has_file_log() -> bool:
    """Return whether messages are being written to a file."""
    return not isinstance(file_log_handler, logging.NullHandler)


def _refresh_logger_level() -> None:
    """Let through exactly what the most verbose pormake handler wants.

    The logger level also limits what reaches an application's handlers,
    so it is what makes :func:`disable_print` effective there. Warnings
    always reach them.
    """
    level = min(console_log_handler.level, logging.WARNING)
    if _has_file_log():
        level = min(level, file_log_handler.level)
    logger.setLevel(level)


_refresh_logger_level()


def disable_print() -> None:
    """Print only warnings and errors on the console from now on.

    A warning means that a structure may not be usable, so even scripts that
    build thousands of them should show it. To hide warnings as well, use
    ``log.console_log_handler.setLevel(logging.ERROR)``.
    """
    console_log_handler.setLevel(logging.WARNING)
    _refresh_logger_level()


def enable_print() -> None:
    """Print console messages of the ``INFO`` level and above again."""
    console_log_handler.setLevel(logging.INFO)
    _refresh_logger_level()
    logger.warning("Console logs are enabled.")


def start_file_log(
    path: str | Path = "runtime.log", level: int = logging.DEBUG
) -> None:
    """Append PORMAKE's messages to a file.

    Only one file log is active at a time; calling this again closes the
    previous one. PORMAKE's own console output keeps its level, but the
    handlers of an application that configures :mod:`logging` see every
    record the file gets, unless they set a level of their own.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Log file. It is created if needed and never truncated.
    level : int, optional
        Lowest level written, ``logging.DEBUG`` by default.
    """
    global file_log_handler  # noqa: PLW0603 - a program has one log

    handler = logging.FileHandler(Path(path), encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter(
            fmt="[%(asctime)s (%(levelname)s) %(filename)s:%(lineno)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    stop_file_log()
    file_log_handler = handler
    logger.addHandler(handler)
    _refresh_logger_level()


def stop_file_log() -> None:
    """Close the active file log, if there is one."""
    global file_log_handler  # noqa: PLW0603 - a program has one log

    if not _has_file_log():
        return
    logger.removeHandler(file_log_handler)
    file_log_handler.close()
    file_log_handler = logging.NullHandler()
    _refresh_logger_level()


def disable_file_print() -> None:
    """Keep only warnings and errors in the active file log."""
    if not _has_file_log():
        return
    file_log_handler.setLevel(logging.WARNING)
    _refresh_logger_level()
    logger.warning("File logs (under WARNING level) are disabled.")


def enable_file_print() -> None:
    """Write every level to the file log.

    Starts a log in ``runtime.log`` of the working directory when none is
    active.
    """
    if not _has_file_log():
        start_file_log()
    file_log_handler.setLevel(logging.DEBUG)
    _refresh_logger_level()
    logger.warning("File logs (all levels) are enabled.")


def only_warnings() -> contextlib.AbstractContextManager[None]:
    """Drop progress messages of this thread for a while.

    Loading a net tells what was corrected in its source, which nobody wants
    to know of nets that were not asked for. Warnings stay.
    """
    return only_messages_from(logging.WARNING)


@contextlib.contextmanager
def only_messages_from(level: int) -> Generator[None]:
    """Drop the messages of this thread below a level for a while.

    Parameters
    ----------
    level : int
        The lowest that stays, such as ``logging.ERROR`` where structures are only
        built to be compared, and their faults are what is compared.
    """
    thread = threading.get_ident()

    def matters(record: logging.LogRecord) -> bool:
        return record.thread != thread or record.levelno >= level

    logger.addFilter(matters)
    try:
        yield
    finally:
        logger.removeFilter(matters)
