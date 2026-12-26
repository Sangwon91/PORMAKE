"""The package uses the libraries that it declares, and no others.

A library that comes along with another one is there until that one drops it. One that
nobody uses any more is still installed on every computer.
"""

import ast
import re
import sys
import tomllib
from pathlib import Path

import pormake

PACKAGE = Path(pormake.__file__).parent
PROJECT = tomllib.loads(
    (Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8")
)["project"]

# Libraries that only a part of the package uses, and why.
ONLY_IN = {
    "networkx": (
        {"experimental"},
        "the older decomposer returns its graphs, so scripts depend on it",
    ),
}
# Modules that only a type checker loads.
ONLY_FOR_TYPES = {"_typeshed"}


def _libraries():
    """Return the folders that use each library from outside of Python."""
    found = {}
    for path in PACKAGE.rglob("*.py"):
        if "tests" in (parts := path.relative_to(PACKAGE).parts):
            continue
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module]
            else:
                continue
            for name in names:
                found.setdefault(name.split(".")[0], set()).add(parts[0])
    known = {*sys.stdlib_module_names, *ONLY_FOR_TYPES, "pormake"}
    return {name: used for name, used in found.items() if name not in known}


def test_what_is_used_is_declared():
    declared = {
        re.match(r"[\w-]+", line).group() for line in PROJECT["dependencies"]
    }
    assert set(_libraries()) == declared


def test_some_libraries_stay_in_their_folder():
    used = _libraries()
    for name, (folders, _) in ONLY_IN.items():
        assert used[name] == folders
