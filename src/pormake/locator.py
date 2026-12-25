"""The old place of :mod:`pormake.assembly.locator`, for scripts written for 0.2."""

import sys

from .assembly import locator

sys.modules[__name__] = locator
