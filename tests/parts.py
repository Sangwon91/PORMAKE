"""Splitting of the tests into parts, which run on several machines at once."""

import re


def no_group(test):
    """Tell that a test can run without any other."""
    return None


def take_part(tests, part, group_of=no_group):
    """Return the tests of one part, in their order.

    Neighbours go to different parts. Slow tests are often neighbours, because they are
    cases of one function, so the parts take about the same time.

    Args:
        tests: All tests, in the same order on every machine.
        part: Which part of how many, as in ``"2/3"``.
        group_of: Gives the name of the group of a test, or None. A group counts as one
            test and stays together.

    Raises:
        ValueError: If there is no such part.
    """
    match = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", part)
    if not match or int(match[1]) > int(match[2]):
        raise ValueError(
            f"{part!r} is no part of the tests, such as 1/3 or 3/3"
        )
    number, count = int(match[1]), int(match[2])
    groups = {}
    for k, test in enumerate(tests):
        groups.setdefault(group_of(test) or k, []).append(test)
    chosen = list(groups.values())[number - 1 :: count]
    return [test for group in chosen for test in group]
