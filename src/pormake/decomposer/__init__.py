"""Take a crystal apart into building blocks, prove it, and change it.

:func:`decompose` is the entrance. It reads a CIF file, finds the building blocks and
their net, and accounts for every other atom in the file::

    parts = pormake.decompose("HKUST-1.cif")
    print(parts.summary())
    parts.verify()                                  # builds it again
    parts.replace({"N10": other}).build()           # a new material
"""

from .decomposition import Decomposition, decompose
from .errors import DecompositionError
from .redesign import Design

__all__ = ["Decomposition", "DecompositionError", "Design", "decompose"]
