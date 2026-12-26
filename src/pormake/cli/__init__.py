"""Command line of PORMAKE: ``pormake build``, ``topology``, ``nets`` and ``web``.

A thin client of the Python API. Each command has a module with its options and with
what it does. Everything that needs the rest of the package is imported when a command
runs, so that ``--help`` stays fast.
"""

from .program import main
from .web import DEFAULT_PORT

__all__ = ["DEFAULT_PORT", "main"]
