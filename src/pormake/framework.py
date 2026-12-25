"""The old place of :mod:`pormake.assembly.framework`, for scripts written for 0.2."""

import sys

from .assembly import framework

sys.modules[__name__] = framework
