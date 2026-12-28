"""Scripts for version 0.2 find every module where it was."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

# Every module of version 0.2.3 but the older decomposer, and where it is now. Written
# down here once more, so that an address that disappears from the package fails a test.
RELEASED = {
    "builder": "pormake.assembly.builder",
    "building_block": "pormake.blocks.building_block",
    "database": "pormake.database",
    "framework": "pormake.assembly.framework",
    "local_structure": "pormake.platform.local_structure",
    "locator": "pormake.assembly.locator",
    "log": "pormake.platform.log",
    "neighbor_list": "pormake.nets.neighbor_list",
    "scaler": "pormake.assembly.scaler",
    "topology": "pormake.nets.topology",
    "utils": "pormake.compat.utils",
}
# A class, function or variable of each.
NAME_IN = {
    "builder": "Builder",
    "building_block": "BuildingBlock",
    "database": "Database",
    "framework": "Framework",
    "local_structure": "LocalStructure",
    "locator": "Locator",
    "log": "logger",
    "neighbor_list": "NeighborList",
    "scaler": "Scaler",
    "topology": "Topology",
    "utils": "read_cgd",
}
# The ways to ask for a module. Each has to define ``found``, the module or what
# ``{name}`` is in it.
FORMS = {
    "import": "import pormake.{old}; found = sys.modules['pormake.{old}']",
    "import as": "import pormake.{old} as found",
    "from the module": "from pormake.{old} import {name} as found",
    "from the package": "from pormake import {old} as found",
    "import_module": "found = importlib.import_module('pormake.{old}')",
    "attribute": "import pormake; found = pormake.{old}",
    "pickle": "found = pickle.loads(b'cpormake.{old}\\n{name}\\n.')",
}


def run(code):
    """Run code in a fresh interpreter, which has not imported pormake; return the JSON it prints."""
    result = subprocess.run(
        [sys.executable, "-c", "import importlib, json, pickle, sys\n" + code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("form", FORMS)
def test_old_addresses_are_the_same_modules(form):
    """Whichever way a script asks, it gets the module and not a copy.

    It may replace something in the module, which has to have an effect.
    """
    code = ["results = {}"]
    for old, new in RELEASED.items():
        code.append(FORMS[form].format(old=old, name=NAME_IN[old]))
        code.append(
            f"new = importlib.import_module({new!r})\n"
            f"if {form in ('from the module', 'pickle')}:\n"
            f"    new = new.{NAME_IN[old]}\n"
            f"results[{old!r}] = found is new"
        )
    results = run("\n".join([*code, "print(json.dumps(results))"]))
    assert len(results) == len(RELEASED)
    assert [old for old, same in results.items() if not same] == []


def test_the_modules_keep_their_own_names():
    """Reloading, pickling and tracebacks go by what a module says of itself."""
    said = run(
        f"""
said = {{}}
for old in {list(RELEASED)}:
    module = importlib.import_module("pormake." + old)
    said[old] = [
        module.__name__, module.__spec__.name, module.__spec__.origin, module.__file__
    ]
print(json.dumps(said))
"""
    )
    for old, new in RELEASED.items():
        name, spec_name, origin, file = said[old]
        assert name == spec_name == new
        assert origin == file
        stem = new.replace(".", "/")
        path = Path(file).as_posix()
        assert path.endswith((f"{stem}.py", f"{stem}/__init__.py"))


def test_a_script_can_look_for_an_old_module_without_loading_it():
    """``find_spec`` answers before and after the import, and loads nothing."""
    found = run(
        f"""
import importlib.util
import pormake
names = ["pormake." + old for old in {list(RELEASED)}]
missing = [name for name in names if importlib.util.find_spec(name) is None]
loaded = [name for name in {list(RELEASED.values())} if name in sys.modules]
for name in names:
    importlib.import_module(name)
    if importlib.util.find_spec(name) is None:
        missing.append(name)
print(json.dumps([missing, loaded, "numpy" in sys.modules]))
"""
    )
    assert found == [[], [], True]


def test_the_import_of_pormake_loads_next_to_nothing():
    """The old addresses must not cost time in scripts that do not use them."""
    loaded = run(
        "import pormake\n"
        "print(json.dumps([m for m in sys.modules if m.startswith('pormake')"
        " or m in ('ase', 'numpy', 'scipy')]))"
    )
    assert set(loaded) == {
        "pormake",
        "pormake.compat",
        "pormake.compat.old_addresses",
        "pormake.platform",
        "pormake.platform.version",
    }


@pytest.mark.parametrize(
    "statement",
    [
        "from pormake.experimental.decomposer import MOFDecomposer",
        "import pormake.experimental.decomposer",
        "from pormake import experimental",
    ],
)
def test_the_older_decomposer_names_its_successor(statement):
    """A script for version 0.2 has to be told what to use instead."""
    message = run(
        f"""
try:
    {statement}
except ImportError as error:
    print(json.dumps(str(error)))
"""
    )
    assert "removed in version 1.0" in message
    assert "pormake.decompose" in message


def test_reloading_does_not_install_the_addresses_twice():
    """A notebook reloads the package again and again."""
    count = run(
        """
import pormake
for _ in range(3):
    importlib.reload(pormake)
import pormake.builder
names = [type(finder).__name__ for finder in sys.meta_path]
print(json.dumps([names.count("OldAddresses"), pormake.builder.__name__]))
"""
    )
    assert count == [1, "pormake.assembly.builder"]


@pytest.mark.parametrize(
    "name", ["contacts", "metals", "cif", "bounded", "time_limit", "nonsense"]
)
def test_what_was_never_released_has_no_old_address(name):
    """A name that nothing answers for is an ordinary error."""
    errors = run(
        f"""
import pormake
errors = []
try:
    importlib.import_module("pormake.{name}")
except ModuleNotFoundError as error:
    errors.append(error.name)
try:
    pormake.{name}
except AttributeError as error:
    errors.append(str(error))
print(json.dumps(errors))
"""
    )
    assert errors == [
        f"pormake.{name}",
        f"module 'pormake' has no attribute '{name}'",
    ]


def test_small_names_of_the_release_are_still_there(database):
    """The format of the console and the last slot of a neighbor list."""
    from pormake.log import console_log_handler, formatter

    assert console_log_handler.formatter is formatter
    net = database.get_topo("pcu")
    assert net.neighbor_list.max_index == net.n_slots - 1 == 3
