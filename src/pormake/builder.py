"""The old place of :mod:`pormake.assembly.builder`, for scripts written for 0.2."""

import sys

from .assembly import builder

sys.modules[__name__] = builder
