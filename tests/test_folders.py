"""Every folder of the package may use only certain others, and only what they offer.

``docs/handbook/architecture.md`` says what the folders are for.
"""

import ast
from graphlib import TopologicalSorter
from pathlib import Path

import pytest

import pormake

PACKAGE = Path(pormake.__file__).parent

# Which folders a folder may use, and why. The files at the top of the package
# that are not listed below as entries may be used by all of them.
USES = {
    "nets": {},
    "blocks": {},
    "database": {
        "nets": "it loads nets and recognizes them",
        "blocks": "it loads building blocks",
    },
    "assembly": {
        "nets": "blocks are put on the slots of a net",
        "blocks": "blocks are what is put there",
    },
    "rods_sheets": {
        "nets": "rods and sheets are nodes of a net",
        "blocks": "it places rods, sheets and linkers",
        "assembly": "it turns linkers and makes frameworks like the builder",
    },
    "packing": {
        "nets": "copies are arranged by the symmetry of the net",
        "blocks": "rods and sheets go on across the cell",
        "database": "a packing says which net its copies form",
        "assembly": "it takes finished frameworks and returns new ones",
    },
    "decomposer": {
        "nets": "a crystal is taken apart into a net",
        "blocks": "and into building blocks",
        "database": "both are looked up",
        "assembly": "the answer is proved by building the crystal again",
        "rods_sheets": "also with rods and sheets",
    },
    "web": {
        "nets": "the page shows nets",
        "blocks": "and blocks",
        "database": "from the database",
        "assembly": "builds with them",
        "rods_sheets": "also with rods and sheets",
        "packing": "packs the result",
        "decomposer": "and takes crystals apart",
    },
    "experimental": {},
}
# These put the parts together, or keep the addresses of version 0.2.
ENTRIES = {
    "__init__",
    "__main__",
    "builder",
    "building_block",
    "cli",
    "framework",
    "locator",
    "scaler",
    "topology",
    "utils",
}


def _files():
    """Return every source file of the package, without the tests."""
    paths = [p.relative_to(PACKAGE) for p in PACKAGE.rglob("*.py")]
    return sorted(p for p in paths if "tests" not in p.parts)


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
                if first == "pormake" and rest:
                    yield tuple(rest), rest[-1]


def _crossings():
    """Return what every part imports of others: (file, part, name)."""
    found = []
    for path in _files():
        own = _part_of(path.with_suffix("").parts)
        for module, name in _imports(path):
            if (other := _part_of(module)) != own:
                found.append((path, own, other, name))
    return found


def test_all_folders_are_listed():
    folders = {path.parts[0] for path in _files() if len(path.parts) > 1}
    assert folders == set(USES)


def test_folders_use_only_the_listed_ones():
    """A new dependency needs a reason in ``USES``."""
    wrong = {
        f"{path} uses {other}"
        for path, own, other, _ in _crossings()
        if own in USES and other in USES and other not in USES[own]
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


def test_shared_files_and_folders_do_not_use_what_is_above_them():
    """What all folders may use must not know any of them."""
    wrong = {
        f"{path} uses {other}"
        for path, own, other, _ in _crossings()
        if (own not in USES and own not in ENTRIES and other in USES)
        or (own not in ENTRIES and other in ENTRIES - {"__init__"})
    }
    assert not wrong


def test_private_names_stay_in_their_folder():
    wrong = {
        f"{path} uses {name} of {other}"
        for path, _, other, name in _crossings()
        if name.startswith("_") and not name.startswith("__")
    }
    assert not wrong


@pytest.mark.parametrize("name", ["builder", "locator", "scaler", "topology"])
def test_old_addresses_are_the_same_modules(name):
    """Scripts for 0.2 import from them, and may replace something in them."""
    namespace = {}
    exec(f"import pormake.{name} as old", namespace)
    folder = "nets" if name == "topology" else "assembly"
    exec(f"import pormake.{folder}.{name} as new", namespace)
    assert namespace["old"] is namespace["new"]
