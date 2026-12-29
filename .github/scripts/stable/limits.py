"""What a stable version has to reach, fixed before anything is measured.

``docs/handbook/stable.md`` explains every limit, and ``tests/test_stable.py`` compares the
numbers there with these. After the first measurement for a version, no limit changes for it.

``release.py`` reads this on GitHub without the dependencies of PORMAKE, so this file and
``record.py`` need the standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AtLeast:
    """A number that must not be smaller."""

    bound: float

    def allows(self, value: float) -> bool:
        """Return whether a value reaches the limit. Not a number never does."""
        return value >= self.bound

    def __str__(self) -> str:
        return f"at least {self.bound:g}"


@dataclass(frozen=True)
class AtMost:
    """A number that must not be larger."""

    bound: float

    def allows(self, value: float) -> bool:
        """Return whether a value stays within the limit. Not a number never does."""
        return value <= self.bound

    def __str__(self) -> str:
        return f"at most {self.bound:g}"


NONE = AtMost(0)

# How much was measured is a limit as well: a program that measures nothing finds nothing.
LIMITS = {
    1: {
        "MOFs": AtLeast(950),
        "COFs": AtLeast(250),
        "serious defects": NONE,
    },
    2: {
        "unknown MOFs": AtLeast(950),
        "MOFs of the development": AtLeast(1000),
        "points below the development": AtMost(5),
    },
    3: {
        "materials": AtLeast(10),
        "largest error of a cell length in %": AtMost(1.5),
    },
    4: {
        "nets": AtLeast(2404),
        "building blocks": AtLeast(903),
        "rods": AtLeast(1694),
        "sheets": AtLeast(405),
        "nets that were built in %": AtLeast(95),
        "building blocks that were built in %": AtLeast(95),
        "serious defects": NONE,
        "longest build in minutes": AtMost(10),
        "largest memory in GB": AtMost(4),
    },
    5: {
        "builds": AtLeast(100),
        "crystals": AtLeast(35),
        "environments": AtLeast(5),
        "operating systems": AtLeast(3),
        "structures with other atoms or bonds": NONE,
        "largest difference of a cell length in Å": AtMost(0.001),
    },
    6: {
        "jobs that passed": AtLeast(22),
        "jobs that did not": NONE,
        "coverage in %": AtLeast(95),
        "errors put in": AtLeast(200),
        "errors found in %": AtLeast(80),
        "missed errors that change a structure in %": AtMost(2),
    },
    7: {
        "pieces of old code": AtLeast(38),
        "broken and not in the changelog": NONE,
        "losses in the interface": NONE,
    },
    8: {
        "materials": AtLeast(10),
        "time compared with the record": AtMost(1.5),
        "memory compared with the record": AtMost(1.5),
    },
    9: {
        "installations": AtLeast(9),
        "operating systems": AtLeast(3),
        "versions of Python": AtLeast(3),
        "installations that failed": NONE,
    },
    10: {
        "rounds in succession without a serious defect": AtLeast(2),
        "tasks in the smallest of them": AtLeast(60),
    },
}

# The program in this folder that measures each limit.
PROGRAMS = {
    "crystals": (1, 2),
    "materials": (3, 8),
    "builds": (4,),
    "systems": (5,),
    "checks": (6,),
    "old_code": (7,),
    "installation": (9,),
    "testers": (10,),
}

# A candidate is on PyPI so that the installation can be measured.
FOR_CANDIDATE = frozenset(LIMITS) - {9}
# A version with corrections only repeats what needs no unknown crystals and no testers.
FOR_CORRECTIONS = frozenset(range(3, 10))
FOR_FEATURES = frozenset(LIMITS)
