"""``docs/features.md`` lists every public function, and nothing that is gone.

Somebody who looks for a function looks there first. Without this test, a new one would
be known only to those who read the pull request.
"""

import re
from pathlib import Path

import pytest
from interface import read_interface

import pormake as pm

ROOT = Path(__file__).parents[1]
TEXT = (ROOT / "docs/features.md").read_text("utf-8")
PURPOSE = (ROOT / "docs/handbook/purpose.md").read_text("utf-8")
README = (ROOT / "README.md").read_text("utf-8")
HEAD = ["What it does", "Since", "Python", "Command", "Web page", "More"]
# Whoever calls one of these chooses among all its options, so each option is listed.
WITH_ALL_OPTIONS = [
    "Builder.build",
    "PeriodicBuilder.build",
    "Database",
    "decompose",
]
COMMANDS = ["build", "nets", "topology", "web"]
# These are the question itself, not options of the answer.
NOT_OPTIONS = {"topology", "bbs", "source", "*", "--help=", "--version="}


def _rows():
    """Yield the cells of every row, and check that all tables are alike."""
    for table in re.findall(r"(?:^\|.*\n)+", TEXT, re.M):
        head, _, *rows = [
            [cell.strip() for cell in line.strip("|\n").split("|")]
            for line in table.splitlines()
        ]
        assert head == HEAD
        assert all(len(row) == len(HEAD) for row in rows)
        yield from rows


ROWS = list(_rows())


def _names(column):
    """Return everything in code marks in a column."""
    cells = [row[HEAD.index(column)] for row in ROWS]
    return {name for cell in cells for name in re.findall(r"`([^`]+)`", cell)}


def _is_known(name, interface):
    """Whether scripts can use what a cell of the column Python names."""
    if key := re.fullmatch(r'info\["\w+"\]', name):
        return f"Builder.build().{key.group()}" in interface
    if option := re.fullmatch(r"([\w.]+)\((\w+)=\)", name):
        function, argument = option.groups()
        return any(
            each.split("=")[0] == argument for each in interface[function]
        )
    return name in interface or name in pm.__all__


def test_every_public_name_is_listed():
    assert set(pm.__all__) <= _names("Python")


@pytest.mark.parametrize("function", WITH_ALL_OPTIONS)
def test_every_option_is_listed(function):
    options = {
        f"{function}({each.split('=')[0]}=)"
        for each in set(read_interface()[function]) - NOT_OPTIONS
    }
    assert options <= _names("Python")


@pytest.mark.parametrize("command", COMMANDS)
def test_every_option_of_the_command_is_listed(command):
    options = {
        each.rstrip("=")
        for each in set(read_interface()[f"pormake {command}"]) - NOT_OPTIONS
        if each.startswith("--")
    }
    listed = " ".join(_names("Command"))
    assert options <= set(re.findall(r"--[\w-]+", listed))


def test_everything_that_is_listed_exists():
    """What looks like Python is public. Names of blocks and nets are looked up."""
    interface = read_interface()
    database = pm.Database(download=False)
    unknown = set()
    for name in _names("Python"):
        if name.startswith(("N_", "E_")):
            assert database.get_bb(name)
        elif name != "net * 2" and not _is_known(name, interface):
            unknown.add(name)
    offered = {
        option.rstrip("=")
        for command in COMMANDS
        for option in interface[f"pormake {command}"]
    }
    listed = re.findall(r"--[\w-]+", " ".join(_names("Command")))
    assert not unknown
    assert set(listed) <= offered


def test_every_function_says_where_it_is_explained():
    assert not [row[0] for row in ROWS if "](" not in row[-1]]


def test_the_six_questions_are_the_same_everywhere():
    """``docs/handbook/purpose.md`` owns their words and their order."""
    questions = re.findall(r"^\| (\d) \| (.+?\?) \|", PURPOSE, re.M)
    assert len(questions) == 6
    assert re.findall(r"^## (\d)\. (.+)$", TEXT, re.M) == questions
    assert re.findall(r"^(\d)\. \*\*(.+?)\*\*", README, re.M) == questions
