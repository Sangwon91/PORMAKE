"""Measure whether a version is stable, one limit after the other.

    make stable ARGS="builds --out FOLDER"     # one of the programs in limits.py

Each program is a module beside this file with a function ``main(arguments)``.
"""

import importlib
import sys

from limits import PROGRAMS


def main() -> None:
    """Run the program that the first argument names."""
    if not sys.argv[1:] or sys.argv[1] not in PROGRAMS:
        sys.exit(f"{__doc__}\nPrograms: {', '.join(PROGRAMS)}")
    importlib.import_module(sys.argv[1]).main(sys.argv[2:])


if __name__ == "__main__":
    main()
