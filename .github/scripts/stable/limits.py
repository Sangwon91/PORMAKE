"""What a stable version has to reach, fixed before anything is measured.

``docs/handbook/stable.md`` explains every limit, and ``tests/test_stable.py`` compares the
numbers there with these. Decision 0019 separates new and known crystals.

``release.py`` reads this on GitHub without the dependencies of PORMAKE, so this file and
``record.py`` need the standard library only.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AtLeast:
    """A number that must not be smaller."""

    bound: float

    def allows(self, value: float) -> bool:
        """Return whether a value reaches the limit. Not a number never does."""
        return (
            type(value) in (float, int)
            and math.isfinite(value)
            and value >= self.bound
        )

    def __str__(self) -> str:
        return f"at least {self.bound:g}"


@dataclass(frozen=True)
class AtMost:
    """A number that must not be larger."""

    bound: float

    def allows(self, value: float) -> bool:
        """Return whether a value stays within the limit. Not a number never does."""
        return (
            type(value) in (float, int)
            and math.isfinite(value)
            and value <= self.bound
        )

    def __str__(self) -> str:
        return f"at most {self.bound:g}"


NONE = AtMost(0)

# First measurements within 0.5 Å and totals, by material and use in development.
REFERENCE = {
    "MOFs": (2525, 3800),
    "COFs": (340, 647),
    "development": (735, 1000),
}
KNOWN_COUNT = sum(total for _, total in REFERENCE.values())

# How much was measured is a limit as well: a program that measures nothing finds nothing.
LIMITS = {
    1: {
        "new crystals": AtLeast(700),
        "three-dimensional ones": AtLeast(150),
        "serious defects in %": AtMost(1),
    },
    2: {
        "known crystals": AtLeast(KNOWN_COUNT),
        "serious defects in %": AtMost(0.5),
        "largest loss of accuracy in points": AtMost(1),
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
        "slowest build in seconds": AtMost(10),
    },
    9: {
        "installations": AtLeast(9),
        "operating systems": AtLeast(3),
        "versions of Python": AtLeast(3),
        "installations that failed": NONE,
    },
    10: {
        "tasks": AtLeast(60),
        "serious defects found": AtMost(3),
        "serious defects not corrected": NONE,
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
FOR_FEATURES = frozenset(LIMITS) - {1}


@dataclass(frozen=True)
class Sample:
    """The complete draw and its independent connectivity screen."""

    count: int
    three_dimensional: int
    mof_digest: str
    strata_digest: str

    @property
    def identity(self) -> str:
        return f"seventh/{self.mof_digest}/{self.strata_digest}"


SEVENTH = Sample(
    757,
    163,
    "d2d19dc73aeb15a1de21922a6ad918a56b11a8c096b3bf65be73f9681cba67aa",
    "aaff833136d6d532403e8f474a48ec1adb228d46dedafce4c5c60dc2b28f19e8",
)

# SHA-256 of the sorted manifest of file digests and names for each list.
LISTS = {
    "mofs-development": "711cffba10cb6bfb0de0fa600a730b7bbf89f525b24982692514c9f8de2f46f2",
    "mofs-third": "2eff596d923e180313da0fad71d28c5aeaff48f8e3e40a5d55bb3e3ae634b46a",
    "mofs-fourth": "4179404502f1c1ab7d83837b9d086fdb318f11299442e6bb9d47f1b81e8db501",
    "cofs-third": "b01951724197d187dca8d687939220d85d93b68fa571abdf41cbe163f6ca4887",
    "cofs-fourth": "ef8bec6766be317ba42b055d0de7143544cd72633873df0a67bce4d281e16ef3",
}
RETIRED = {
    (
        "qualification-3",
        "mofs",
    ): "a5bf3f903d0a1037daf9123c489ac6a49a0a3fc6c9df91797b611ea944898668",
    (
        "qualification-3",
        "cofs",
    ): "4f0fff91ad7547b252a5547b5c310e90ef57be5f15935bdcd77182363617d1f9",
    (
        "qualification-4",
        "mofs",
    ): "af2b5d85efe61a1fb72c77b8628222da90566a51d7e9309024612cbec8397776",
    (
        "qualification-4",
        "cofs",
    ): "76a3841b8596445c686eca20cc2f60d26d1b8874fa7b6d6cc7335525fbed6f91",
}
KNOWN = (
    "known/"
    + hashlib.sha256(
        "".join([*LISTS.values(), *RETIRED.values()]).encode()
    ).hexdigest()
)
