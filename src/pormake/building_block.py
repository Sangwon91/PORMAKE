"""The old place of :mod:`pormake.blocks.building_block`, for scripts written for 0.2."""

import sys

from .blocks import building_block

sys.modules[__name__] = building_block
