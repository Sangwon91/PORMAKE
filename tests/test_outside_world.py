"""Calculations touch nothing but their arguments, and the exceptions are listed here.

A result that depends on a file, on the clock or on the network cannot be repeated by
calling the function again. So there are few modules that do such a thing, and they do
little else. ``web`` and ``cli`` are not looked at, because this is what they are for.
"""

import ast
from pathlib import Path

import pytest

import pormake

PACKAGE = Path(pormake.__file__).parent
FOLDERS = (
    "platform",
    "nets",
    "blocks",
    "database",
    "assembly",
    "rods_sheets",
    "packing",
    "ranking",
    "decomposer",
)

# What a module touches, and why it is there.
ALLOWED = {
    "platform/bounded.py": {
        "processes": "runs tasks in processes that can be stopped",
        "clock": "stops them in time",
        "files": "reads how much memory they use from /proc",
    },
    "platform/cif.py": {"files": "writes CIF files"},
    "platform/local_structure.py": {"windows": "shows itself on request"},
    "platform/log.py": {"processes": "holds messages back, for each thread"},
    "platform/time_limit.py": {"clock": "says when time is over"},
    "nets/cgd.py": {"files": "reads nets"},
    "nets/rcsr.py": {
        "network": "downloads nets of RCSR",
        "files": "keeps them",
        "clock": "waits before it tries again",
        "processes": "downloads once if several threads ask",
    },
    "nets/space_groups.py": {"files": "reads the table of symmetry operations"},
    "nets/topology.py": {
        "files": "writes a net for other programs",
        "windows": "shows itself on request",
    },
    "blocks/block_file.py": {"files": "reads and writes blocks"},
    "blocks/building_block.py": {"windows": "shows itself on request"},
    "blocks/periodic_block.py": {
        "files": "reads and writes rods and sheets",
        "windows": "shows itself on request",
    },
    "blocks/periodic_index.py": {"files": "reads the list of bundled ones"},
    "database/__init__.py": {
        "files": "finds nets and blocks by their names",
        "processes": "creates one client if several threads ask",
    },
    "database/net_identity.py": {"files": "reads the list of known nets"},
    "database/net_search.py": {"files": "looks through a folder of nets"},
    "assembly/framework.py": {"windows": "shows itself on request"},
    "assembly/net_symmetry.py": {"processes": "guards a cache"},
    "rods_sheets/given_time.py": {"clock": "stops refining after a while"},
    "decomposer/cif_file.py": {"files": "reads CIF files"},
    "decomposer/comparison.py": {"clock": "gives up a search after a while"},
    "decomposer/decomposition.py": {"files": "writes blocks and nets"},
    "decomposer/library.py": {
        "files": "keeps what was read in a folder",
        "clock": "shares out the time for a file",
    },
    "decomposer/library_index.py": {"files": "reads such a folder"},
    "decomposer/proof.py": {"clock": "gives up a proof after a while"},
}

MODULES = {
    "ase.io": "files",
    "gzip": "files",
    "shutil": "files",
    "tempfile": "files",
    "zipfile": "files",
    "http": "network",
    "socket": "network",
    "urllib": "network",
    "webbrowser": "network",
    "datetime": "clock",
    "time": "clock",
    "concurrent": "processes",
    "multiprocessing": "processes",
    "signal": "processes",
    "subprocess": "processes",
    "threading": "processes",
    "ase.visualize": "windows",
}
METHODS = {
    "exists",
    "glob",
    "is_dir",
    "is_file",
    "iterdir",
    "mkdir",
    "open",
    "read_bytes",
    "read_text",
    "rglob",
    "stat",
    "unlink",
    "write_bytes",
    "write_text",
}


def touched(source):
    """Return what a module touches besides its arguments: the kinds in ``MODULES``."""
    kinds = set()
    for node in ast.walk(ast.parse(source)):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names = [node.module]
        elif isinstance(node, ast.Call):
            called = node.func
            if isinstance(called, ast.Name) and called.id == "open":
                kinds.add("files")
            if isinstance(called, ast.Attribute) and called.attr in METHODS:
                kinds.add("files")
        for name in names:
            for module, kind in MODULES.items():
                if f"{name}.".startswith(f"{module}."):
                    kinds.add(kind)
    return kinds


def draws_without_seed(source):
    """Return the calls of a module that draw numbers nobody can draw again."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if not name.startswith(("random.", "np.random.", "numpy.random.")):
            continue
        seeded = name.endswith((".Random", ".default_rng")) and node.args
        if not seeded:
            found.append(name)
    return found


def depends_on_the_system(source):
    """Return the calls that read or write text in the way of the system.

    Unless it is told, Python takes another encoding on Windows, and ends the lines
    that it writes in another way.
    """
    wanted = {
        "open": {"encoding"},
        "read_text": {"encoding"},
        "write_text": {"encoding", "newline"},
    }
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        # A function of that name, unlike the method, is one of our own.
        if not isinstance(node.func, ast.Attribute):
            continue
        name = node.func.attr
        given = {keyword.arg for keyword in node.keywords}
        if node.args and name == "read_text":
            given.add("encoding")
        # Bytes, or no file at all: the first argument is a mode with a "b", or no mode.
        if node.args and name == "open":
            mode = ast.unparse(node.args[0]).strip("'")
            if "b" in mode or not set(mode) <= set("rwax+t"):
                continue
        if not wanted.get(name, set()) <= given:
            found.append(ast.unparse(node))
    return found


def _sources():
    """Return the text of every module of the calculations, without the tests."""
    return {
        path.relative_to(PACKAGE).as_posix(): path.read_text("utf-8")
        for folder in FOLDERS
        for path in sorted((PACKAGE / folder).glob("*.py"))
    }


def test_calculations_touch_only_what_is_listed():
    """A new entry needs a reason. Often the module can be given the content."""
    found = {path: touched(source) for path, source in _sources().items()}
    assert {path: kinds for path, kinds in found.items() if kinds} == {
        path: set(kinds) for path, kinds in ALLOWED.items()
    }


def test_random_numbers_can_be_drawn_again():
    found = {
        path: draws_without_seed(text) for path, text in _sources().items()
    }
    assert not {path: calls for path, calls in found.items() if calls}


def test_files_are_the_same_on_every_system():
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        inside = path.relative_to(PACKAGE)
        if "tests" not in inside.parts:
            found[inside] = depends_on_the_system(path.read_text("utf-8"))
    assert len(found) > 100
    assert not {path: calls for path, calls in found.items() if calls}


@pytest.mark.parametrize(
    ("source", "kinds"),
    [
        ("import time", {"clock"}),
        ("from urllib.request import urlopen", {"network"}),
        ("import ase.io", {"files"}),
        ("def f(p):\n    return p.read_text()", {"files"}),
        ("def f():\n    import subprocess", {"processes"}),
        ("import timeit, ase, numpy", set()),
        ("from ..platform.time_limit import check_time", set()),
    ],
)
def test_the_check_sees_what_it_should(source, kinds):
    assert touched(source) == kinds


@pytest.mark.parametrize(
    ("source", "n_found"),
    [
        ("random.Random(seed)", 0),
        ("np.random.default_rng(seed)", 0),
        ("np.random.default_rng()", 1),
        ("random.shuffle(x)", 1),
        ("np.random.rand(3)", 1),
    ],
)
def test_the_check_sees_numbers_without_a_seed(source, n_found):
    assert len(draws_without_seed(source)) == n_found


@pytest.mark.parametrize(
    ("source", "n_found"),
    [
        ('path.read_text("utf-8")', 0),
        ("path.read_text()", 1),
        ('path.write_text(text, encoding="utf-8")', 1),
        ('path.write_text(text, encoding="utf-8", newline="")', 0),
        ("path.open()", 1),
        ("path.open('w')", 1),
        ("path.open('ab+')", 0),
        ("path.open(encoding='utf-8')", 0),
        ("webbrowser.open(url)", 0),
    ],
)
def test_the_check_sees_what_depends_on_the_system(source, n_found):
    assert len(depends_on_the_system(source)) == n_found
