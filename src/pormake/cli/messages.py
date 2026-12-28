"""What every command tells the user in the same way."""

import logging
import warnings


class UsageError(Exception):
    """A mistake that is reported in one line, without a traceback."""


def explain(error: Exception) -> UsageError:
    """Turn a problem with the selection into a message for the terminal."""
    from ..web.messages import NetUnavailableError, SelectionError

    match error:
        case NetUnavailableError():
            return UsageError(f"{error} Reason: {error.__cause__}")
        case SelectionError() if "copies" in error.choices:
            return UsageError(f"{error} Pass the number with --copies.")
        case _:
            return UsageError(error)


def show_only_warnings() -> None:
    """Hide progress messages and warnings meant for developers."""
    from ..platform.log import console_log_handler

    console_log_handler.setLevel(logging.WARNING)
    warnings.simplefilter("ignore")
