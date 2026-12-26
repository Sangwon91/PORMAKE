"""Every folder of the package may use only certain others, and only what they offer.

``docs/handbook/architecture.md`` says what the folders are for.
"""

import ast
import importlib
from functools import cache
from graphlib import TopologicalSorter
from pathlib import Path

import pormake

PACKAGE = Path(pormake.__file__).parent

# Which folders a folder may use, and why.
USES = {
    "platform": {},
    "nets": {
        "platform": "it writes CIF files and messages",
    },
    "blocks": {
        "platform": "it writes CIF files and messages",
    },
    "database": {
        "nets": "it loads nets and recognizes them",
        "blocks": "it loads building blocks",
        "platform": "it writes messages",
    },
    "assembly": {
        "nets": "blocks are put on the slots of a net",
        "blocks": "blocks are what is put there",
        "platform": "it writes CIF files and messages, and ends when time is over",
    },
    "rods_sheets": {
        "nets": "rods and sheets are nodes of a net",
        "blocks": "it places rods, sheets and linkers",
        "assembly": "it turns linkers and makes frameworks like the builder",
        "platform": "it writes messages",
    },
    "packing": {
        "nets": "copies are arranged by the symmetry of the net",
        "blocks": "rods and sheets go on across the cell",
        "database": "a packing says which net its copies form",
        "assembly": "it takes finished frameworks and returns new ones",
        "platform": "it writes messages",
    },
    "decomposer": {
        "nets": "a crystal is taken apart into a net",
        "blocks": "and into building blocks",
        "database": "both are looked up",
        "assembly": "the answer is proved by building the crystal again",
        "rods_sheets": "also with rods and sheets",
        "platform": "every crystal has a limit on time and memory",
    },
    "web": {
        "nets": "the page shows nets",
        "blocks": "and blocks",
        "database": "from the database",
        "assembly": "builds with them",
        "rods_sheets": "also with rods and sheets",
        "packing": "packs the result",
        "decomposer": "and takes crystals apart",
        "platform": "every build has a limit on time and memory",
    },
    "cli": {
        "platform": "it sets which messages the terminal shows",
        "blocks": "it lists rods and sheets",
        "database": "it finds nets and blocks by name",
        "assembly": "it builds",
        "rods_sheets": "also with rods and sheets",
        "web": "it reads a choice like the page, and opens the page",
    },
    "experimental": {
        "nets": "it finds bonds like the first version did",
        "blocks": "and cuts them at the metals",
    },
    "compat": {
        "nets": "scripts for 0.2 read nets and find bonds with it",
        "blocks": "and read building blocks",
        "platform": "and write CIF files",
    },
}
# A module of more lines than this has more than one task.
MAX_LINES = 1000
# Modules that were longer already, and how many lines they may have. Lower the
# number when a module gets shorter, and add none.
LONG_MODULES = {
    "assembly/equivalence.py": 1300,
    "assembly/rigid_blocks.py": 1800,
    "assembly/settling.py": 1400,
    "assembly/twist.py": 1250,
    "nets/connectivity.py": 1300,
    "nets/topology.py": 1100,
    "packing/packing.py": 1850,
}
# So much shorter than its number a listed module may be.
SPARE_LINES = 100

# These put the parts together.
ENTRIES = {"__init__", "__main__"}


def _files():
    """Return every source file of the package, without the tests."""
    paths = [p.relative_to(PACKAGE) for p in PACKAGE.rglob("*.py")]
    return sorted(p for p in paths if "tests" not in p.parts)


@cache
def _modules():
    """Return the module of every source file, such as nets.cgd."""
    names = (".".join(path.with_suffix("").parts) for path in _files())
    return {
        name.removesuffix(".__init__"): path
        for name, path in zip(names, _files(), strict=True)
    }


def _part_of(parts):
    """Return the folder that a module is in, or its own name at the top."""
    return parts[0] if parts else "__init__"


def _imports(path):
    """Yield the module, as parts below pormake, and the name of each import."""
    package = path.parts[:-1]
    for node in ast.walk(ast.parse((PACKAGE / path).read_text("utf-8"))):
        if isinstance(node, ast.ImportFrom):
            module = tuple(node.module.split(".")) if node.module else ()
            if node.level:
                module = (*package[: len(package) - node.level + 1], *module)
            elif module[0] == "pormake":
                module = module[1:]
            else:
                continue
            for alias in node.names:
                yield module or (alias.name,), alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                first, *rest = alias.name.split(".")
                if first == "pormake":
                    yield tuple(rest) or ("__init__",), alias.name


def _surface(folder):
    """Return the modules and names that a folder offers to the others."""
    return set(
        getattr(importlib.import_module(f"pormake.{folder}"), "__all__", ())
    )


def _module_of(parts, name):
    """Return the module that gives a name, which can be a module itself."""
    own = ".".join((*parts, name))
    return own if own in _modules() else ".".join(parts)


def _crossings():
    """Return what every part imports of others: (file, part, name)."""
    found = []
    for path in _files():
        own = _part_of(path.with_suffix("").parts)
        for module, name in _imports(path):
            if (other := _part_of(module)) != own:
                found.append((path, own, other, name))
    return found


def test_only_the_entries_lie_loose_at_the_top():
    """Everything else has a folder that says what it is for."""
    files = {path.name for path in PACKAGE.iterdir() if path.is_file()}
    hidden = {name for name in files if name.startswith(".")}
    assert files - hidden == {f"{name}.py" for name in ENTRIES} | {"py.typed"}


def test_all_folders_are_listed():
    folders = {path.parts[0] for path in _files() if len(path.parts) > 1}
    assert folders == set(USES)


def _count_lines():
    """Return the number of lines of every source file."""
    return {
        path.as_posix(): len((PACKAGE / path).read_text("utf-8").splitlines())
        for path in _files()
    }


def test_no_module_gets_too_long():
    """A module that does one thing is short enough to be read as a whole."""
    wrong = {
        f"{path} has {n} lines, not at most {limit}"
        for path, n in _count_lines().items()
        if n > (limit := LONG_MODULES.get(path, MAX_LINES))
    }
    assert not wrong


def test_the_limits_of_long_modules_only_shrink():
    """What was gained once must not be lost again."""
    lines = _count_lines()
    assert set(LONG_MODULES) <= set(lines)
    wrong = {
        f"{path} has only {lines[path]} lines, so lower or remove {limit}"
        for path, limit in LONG_MODULES.items()
        if lines[path] <= MAX_LINES or limit - lines[path] > SPARE_LINES
    }
    assert not wrong


def test_folders_use_only_the_listed_ones():
    """A new dependency needs a reason in ``USES``.

    What is no folder is wrong as well: a class of ``pormake`` itself, or an old
    address, would hide which folder it comes from.
    """
    wrong = {
        f"{path} uses {other}"
        for path, own, other, _ in _crossings()
        if own in USES and other not in {*USES[own], *ENTRIES}
    }
    assert not wrong


def test_the_list_holds_no_dependency_that_is_gone():
    used = {(own, other) for _, own, other, _ in _crossings()}
    listed = {(own, other) for own, others in USES.items() for other in others}
    assert listed <= used


def test_no_folder_depends_on_itself_through_others():
    TopologicalSorter(
        {own: set(others) for own, others in USES.items()}
    ).prepare()


def test_nothing_uses_what_is_above_it():
    """What puts the parts together is known to none of them."""
    wrong = {
        f"{path} uses {other}"
        for path, own, other, _ in _crossings()
        if own not in ENTRIES and other in ENTRIES
    }
    assert not wrong


def test_folders_meet_only_at_what_they_declare():
    """What others may use is in ``__all__`` of the folder.

    A module that is not there can be changed without looking at other folders.
    """
    wrong = set()
    for path in _files():
        own = _part_of(path.with_suffix("").parts)
        for module, name in _imports(path):
            other = _part_of(module)
            if other == own or other not in USES:
                continue
            used = module[1] if len(module) > 1 else name
            if used not in _surface(other):
                wrong.add(f"{path} uses {used} of {other}")
    assert not wrong


def test_folders_declare_no_module_that_nobody_uses():
    """Otherwise the lists only grow, and say less and less."""
    used = {
        _module_of(module, name)
        for path in _files()
        for module, name in _imports(path)
        if _part_of(module) != _part_of(path.with_suffix("").parts)
    }
    declared = {
        f"{folder}.{name}"
        for folder in USES
        for name in _surface(folder)
        if f"{folder}.{name}" in _modules()
    }
    assert declared <= used


def test_no_module_depends_on_itself_through_others():
    """Not even by an import inside of a function, which only hides it."""
    graph = {
        own: {_module_of(*each) for each in _imports(path)} - {own}
        for own, path in _modules().items()
    }
    TopologicalSorter(graph).prepare()


def test_private_names_stay_in_their_folder():
    wrong = {
        f"{path} uses {name} of {other}"
        for path, _, other, name in _crossings()
        if name.startswith("_") and not name.startswith("__")
    }
    assert not wrong


def _private_names(node):
    """Return the private methods and attributes that a class sets."""
    names = set()
    for part in node.body:
        if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(part.name)
        elif isinstance(part, (ast.Assign, ast.AnnAssign)):
            names |= {x.id for x in ast.walk(part) if _is_set(x, ast.Name)}
    names |= {
        x.attr
        for x in ast.walk(node)
        if _is_set(x, ast.Attribute) and ast.unparse(x.value) == "self"
    }
    return {n for n in names if n.startswith("_") and not n.startswith("__")}


def _is_set(node, kind):
    """Return whether a node of a kind gets a value there."""
    return isinstance(node, kind) and isinstance(node.ctx, ast.Store)


def _folder_of(module):
    """Return the folder of a module that is given with its package."""
    return module.split(".")[:2]


def test_no_class_replaces_private_parts_of_another_folder():
    """The base class would change and forget the replacement without a word."""
    private = {
        (f"pormake.{module}", node.name): _private_names(node)
        for module, path in _modules().items()
        if len(path.parts) > 1
        for node in ast.parse((PACKAGE / path).read_text("utf-8")).body
        if isinstance(node, ast.ClassDef)
    }
    wrong = {
        f"{name} in {module} replaces {part} of {base.__module__}"
        for (module, name), names in private.items()
        if names
        for base in getattr(importlib.import_module(module), name).__mro__[1:]
        if _folder_of(module) != _folder_of(base.__module__)
        for part in names
        & private.get((base.__module__, base.__qualname__), set())
    }
    assert not wrong
