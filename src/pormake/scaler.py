"""The old place of :mod:`pormake.assembly.scaler`, for scripts written for 0.2."""

import sys

from .assembly import scaler

sys.modules[__name__] = scaler
