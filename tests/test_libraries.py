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

# Modules that only a type checker loads.
ONLY_FOR_TYPES = {"_typeshed"}


def _libraries():
    """Return the libraries from outside of Python that the package imports."""
    found = set()
    for path in PACKAGE.rglob("*.py"):
        if "tests" in path.relative_to(PACKAGE).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module]
            else:
                continue
            found.update(name.split(".")[0] for name in names)
    return found - {*sys.stdlib_module_names, *ONLY_FOR_TYPES, "pormake"}


def test_what_is_used_is_declared():
    declared = {
        re.match(r"[\w-]+", line).group() for line in PROJECT["dependencies"]
    }
    assert _libraries() == declared
