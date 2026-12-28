"""What the examples in the docstrings show is what comes out.

Somebody who asks ``help()`` copies them, so each begins with its imports and needs
nothing from outside but the crystals of ``tests/data/crystals``, by name.
"""

import doctest
import importlib
import pkgutil
import shutil
from pathlib import Path

import pytest

import pormake as pm

CRYSTALS = Path(__file__).parent / "data" / "crystals"

# What people meet first, and what cannot be guessed from the arguments.
NEED_AN_EXAMPLE = (
    pm.Builder.build_by_type,
    pm.BuildingBlock.from_atoms,
    pm.Decomposition.rank_blocks,
    pm.Decomposition.replace,
    pm.Decomposition.verify,
    pm.cut_blocks,
    pm.decompose,
    pm.draw_linkers,
    pm.interpenetrate,
    pm.lower_symmetry,
    pm.remove_linkers,
    pm.stack_layers,
)


def _examples():
    """Find all docstrings of the package that have examples."""
    finder = doctest.DocTestFinder()
    for found in pkgutil.walk_packages(pm.__path__, "pormake."):
        if "tests" in found.name.split(".") or found.name.endswith("__main__"):
            continue
        module = importlib.import_module(found.name)
        yield from (test for test in finder.find(module) if test.examples)


EXAMPLES = {test.name: test for test in _examples()}


@pytest.mark.parametrize("name", EXAMPLES)
def test_an_example_shows_what_comes_out(name, tmp_path, monkeypatch, layers):
    """It runs in a folder of its own, and knows nothing but what it imports."""
    example = EXAMPLES[name]
    for crystal in CRYSTALS.glob("*.cif"):
        if f'"{crystal.name}"' in example.docstring:
            shutil.copy(crystal, tmp_path)
    monkeypatch.chdir(tmp_path)
    example.globs = {}
    report = []
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    result = runner.run(example, out=report.append)
    assert result.attempted
    assert not result.failed, "".join(report)


@pytest.mark.parametrize(
    "function", NEED_AN_EXAMPLE, ids=lambda function: function.__qualname__
)
def test_functions_that_are_hard_to_guess_have_an_example(function):
    """Their arguments are blocks, slots or steps that other functions return."""
    assert f"{function.__module__}.{function.__qualname__}" in EXAMPLES
