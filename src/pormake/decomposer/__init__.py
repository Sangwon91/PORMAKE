"""Take a crystal apart into building blocks, prove it, and change it.

:func:`decompose` is the entrance. It reads a CIF file, finds the building blocks and
their net, and accounts for every other atom in the file::

    parts = pormake.decompose("HKUST-1.cif")
    print(parts.summary())
    parts.verify()                                  # builds it again
    parts.rank_blocks("N10")                        # which others fit there
    parts.replace({"N10": other}).build()           # a new material

:class:`Library` does this for a folder of files and collects their blocks.
"""

from .decomposition import Decomposition, decompose
from .errors import DecompositionError
from .exchanges import BlockFit
from .library import Library
from .options import (
    Ambiguous,
    Convention,
    Hydrogen,
    Solvent,
    StartingNet,
)
from .redesign import Design

__all__ = [
    "Ambiguous",
    "BlockFit",
    "Convention",
    "Decomposition",
    "DecompositionError",
    "Design",
    "Hydrogen",
    "Library",
    "Solvent",
    "StartingNet",
    "decompose",
]
