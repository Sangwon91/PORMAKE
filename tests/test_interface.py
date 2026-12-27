"""Scripts that were written for one version run with every later one.

The next major version may break this, with a table in CHANGELOG.md that tells how to
change a script. The records then begin anew.
"""

import json

import pytest
from interface import (
    BLOCK_NAMES,
    INNER_CLASSES,
    INNER_MEMBERS,
    RECORD,
    find_breaks,
    read_block_names,
    read_interface,
)

ADVICE = "`make data-interface` records what is new"


@pytest.fixture(scope="module")
def now():
    """Return the interface of the package as it is."""
    return read_interface()


def test_nothing_that_scripts_use_is_gone_or_different(now):
    """The record is right, and the package has to follow it."""
    assert not find_breaks(json.loads(RECORD.read_text("utf-8")), now)


def test_what_is_new_is_recorded(now):
    """Otherwise it could be lost again without a test that fails."""
    assert json.loads(RECORD.read_text("utf-8")) == now, ADVICE


def test_every_building_block_keeps_its_name():
    recorded = BLOCK_NAMES.read_text("utf-8").split()
    assert not set(recorded) - set(read_block_names())
    assert recorded == read_block_names(), ADVICE


def test_no_inner_member_is_promised(now):
    """An entry of the lists that nothing uses any more would only mislead."""
    assert not INNER_MEMBERS & set(now)
    assert not {name.split(".")[0] for name in now} & set(INNER_CLASSES)


OLD = ["net", "blocks", "turns=None", "*", "gap=3.4", "wrap=True"]


@pytest.mark.parametrize(
    "new",
    [
        OLD,
        [*OLD, "seed=1"],
        ["net", "blocks", "turns=None", "seed=1", "*", "gap=3.4", "wrap=True"],
        ["net", "blocks", "turns=None", "gap=3.4", "wrap=True"],
    ],
    ids=["same", "new option", "new last argument", "place for an option"],
)
def test_additions_break_nothing(new):
    assert not find_breaks({"build": OLD}, {"build": new, "other": []})


@pytest.mark.parametrize(
    "new",
    [
        ["net", "blocks", "turns=None", "*", "gap=3.4"],
        ["net", "blocks", "turns=None", "*", "gap=3.0", "wrap=True"],
        ["blocks", "net", "turns=None", "*", "gap=3.4", "wrap=True"],
        ["net", "parts", "turns=None", "*", "gap=3.4", "wrap=True"],
        ["net", "blocks", "*", "gap=3.4", "turns=None", "wrap=True"],
        [*OLD, "seed"],
        ["net", "blocks", "turns=None", "seed", "*", "gap=3.4", "wrap=True"],
    ],
    ids=[
        "option gone",
        "other default",
        "other order",
        "other name",
        "needs its name now",
        "new option without default",
        "new argument without default",
    ],
)
def test_what_breaks_a_script_is_found(new):
    assert len(find_breaks({"build": OLD}, {"build": new})) == 1


def test_a_missing_name_is_found():
    assert find_breaks({"build": OLD}, {}) == ["build is gone"]
