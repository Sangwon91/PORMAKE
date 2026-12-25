"""The old place of :mod:`pormake.nets.topology`, for scripts written for 0.2."""

import sys

from .nets import topology

sys.modules[__name__] = topology
