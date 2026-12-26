"""Give up a search for an arrangement of the blocks after a while."""

import time

from .block_net import PeriodicBuildError


def time_limit(seconds):
    """Return a function that raises an error once the time is over."""
    if seconds is None:
        return lambda: None
    deadline = time.monotonic() + seconds

    def check():
        if time.monotonic() > deadline:
            raise PeriodicBuildError(
                "the search for an arrangement of the blocks was given up "
                f"after {seconds:.0f} s"
            )

    return check
