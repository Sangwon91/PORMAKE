"""Give up a search for an arrangement of the blocks after a while."""

import time
from collections.abc import Callable

from .block_net import PeriodicBuildError


def time_limit(seconds: float | None) -> Callable[[], None]:
    """Return a function that raises an error once the time is over."""
    if seconds is None:
        return lambda: None
    deadline = time.monotonic() + seconds

    def check() -> None:
        if time.monotonic() > deadline:
            raise PeriodicBuildError(
                "the search for an arrangement of the blocks did not finish "
                f"within {seconds:.0f} s"
            )

    return check
