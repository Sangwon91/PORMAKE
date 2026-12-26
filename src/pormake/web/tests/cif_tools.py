"""Get structures out of answers, and compare CIF files of the same one."""

import re

import pytest

# Two units of the last digit of a coordinate. With NumPy 1.26 the same
# calculation is not rounded in the same way every time.
TOLERANCE = 2e-5


def best_of(result):
    """Return the facts about a structure, or about the best way to join rods."""
    return result | result.get("arrangements", [{}])[0]


def assert_same_file(cif, expected):
    """Check that two files have the same text and nearly the same numbers."""
    words, numbers = _split(cif)
    expected_words, expected_numbers = _split(expected)
    assert words == expected_words
    assert numbers == pytest.approx(expected_numbers, abs=TOLERANCE)


def _split(cif):
    """Return the text of a file without decimal numbers, and the numbers."""
    pattern = r"-?\d+\.\d+"
    return re.sub(pattern, "#", cif), [*map(float, re.findall(pattern, cif))]
