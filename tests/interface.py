"""What scripts may use of PORMAKE and what has to stay the same about it.

The interface is read from the package itself: the names that ``pormake`` exports, what
the objects have that they return, what ``info`` tells about a structure, and the options
of the command. ``tests/data/interface.json`` is the record of it, and
``tests/data/block_names.txt`` that of the building blocks. Within one major version,
entries are added to them, and none is changed or removed.

``make data-interface`` adds what is new. It refuses to write anything if something in the
record is missing or different.
"""

import argparse
import ast
import dataclasses
import importlib
import importlib.util
import inspect
import json
import re
import sys
import textwrap
import typing
from collections.abc import Iterator
from pathlib import Path
from types import FunctionType, ModuleType

from net_tools import HEXAGONAL, layer_net

import pormake
from pormake.cli import program

RECORD = Path(__file__).with_name("data") / "interface.json"
BLOCK_NAMES = RECORD.with_name("block_names.txt")

#: Every name with its arguments; "attribute" if it takes none.
type Interface = dict[str, list[str]]

# Classes that users meet but that may change, and what they are for.
INNER_CLASSES = {
    "BondGraph": "how decompose walks along bonds",
    "Caps": "how a block remembers its caps",
    "Crystal": "the file as decompose read it",
    "Member": "how a copy of a unit lies in the crystal",
    "NetIdentity": "how a net got its name",
    "OperationArrays": "a group of symmetry operations",
    "Network": "how the units are connected, before it is a Topology",
    "PeriodicGraph": "a net as it is compared with others",
    "RcsrClient": "how Database downloads nets",
    "Shape": "how units are compared",
}
# Members that are steps of a build. A block has them because the builders ask it.
INNER_MEMBERS = {
    "BuildingBlock.anchors",
    "BuildingBlock.attached_atoms",
    "BuildingBlock.open_ends",
    "BuildingBlock.parts",
    "BuildingBlock.replaces",
    "BuildingBlock.transformed",
    "Design.rank_blocks_in_steps",
    "ExtensionNet.rank",
    "FrameworkNet.blocks_on_crystal",
    "PeriodicBlock.anchors",
    "PeriodicBlock.coincides_with",
    "PeriodicBlock.find_anchors",
    "PeriodicBlock.fitted",
    "PeriodicBlock.open_ends",
    "PeriodicBlock.parts",
    "PeriodicBlock.replaces",
    "PeriodicBlock.stereocenters",
    "PeriodicBlock.transformed",
    "Scaler.collect_spokes",
}

# Methods with a name of Python that users call through an operator or ``for``.
OPERATORS = {"__mul__", "__len__", "__iter__", "__getitem__", "__contains__"}


def read_interface() -> Interface:
    """Return what the package offers."""
    return {**_read_python(), **_read_info(), **_read_command()}


def read_block_names() -> list[str]:
    """Return the names of the bundled building blocks."""
    return pormake.Database(download=False).building_block_list


def find_breaks(record: Interface, now: Interface) -> list[str]:
    """Tell what a script that follows the record can no longer do."""
    breaks = []
    for name, old in record.items():
        if (new := now.get(name)) is None:
            breaks.append(f"{name} is gone")
        elif not _accepts(old, new):
            breaks.append(
                f"{name} was ({', '.join(old)}), is ({', '.join(new)})"
            )
    return breaks


def _accepts(old: list[str], new: list[str]) -> bool:
    """Tell whether every call that suits the old arguments suits the new ones."""
    old_places, old_names = _split(old)
    new_places, new_names = _split(new)
    if new_places[: len(old_places)] != old_places:
        return False
    added = new_places[len(old_places) :]
    return set(old_names) <= {*new_names, *added} and all(
        "=" in argument or argument.startswith("*")
        for argument in {*added, *new_names} - set(old_names)
    )


def _split(arguments: list[str]) -> tuple[list[str], list[str]]:
    """Separate the arguments that have a place from those that need a name."""
    if "*" not in arguments:
        return arguments, []
    star = arguments.index("*")
    return arguments[:star], arguments[star + 1 :]


def _read_python() -> Interface:
    """List the exported names, and what the objects that they return have."""
    entries: Interface = {}
    waiting: list[type] = []
    for name in pormake.__all__:
        value = getattr(pormake, name)
        if isinstance(value, ModuleType):
            for each in _names_in(value):
                entries[f"{name}.{each}"] = _arguments(getattr(value, each))
        elif not isinstance(value, type):
            entries[name] = _arguments(value)
            waiting += _returned(value)
        elif issubclass(value, Exception):
            entries[name] = [f"is a {value.__base__.__name__}"]
        else:
            waiting.append(value)
            # Nobody but ``decompose`` makes the objects that it returns.
            if not dataclasses.is_dataclass(value):
                entries[name] = _arguments(value)
    seen: set[type] = set()
    while waiting:
        cls = waiting.pop()
        if cls in seen:
            continue
        seen.add(cls)
        for member, arguments, returned in _members(cls):
            name = f"{cls.__name__}.{member}"
            if name not in INNER_MEMBERS and not any(
                each.__name__ in INNER_CLASSES for each in returned
            ):
                entries[name] = arguments
                waiting += returned
    return entries


def _names_in(module: ModuleType) -> list[str]:
    """Return the names that a module offers."""
    names = getattr(module, "__all__", None) or [
        name
        for name, value in vars(module).items()
        if isinstance(value, FunctionType)
        and value.__module__ == module.__name__
    ]
    return [name for name in names if not name.startswith("_")]


def _imported(module: ModuleType) -> dict[str, str]:
    """Return the module that each imported name comes from, those for types included."""
    source = ast.parse(inspect.getsource(module))
    package = module.__package__ or ""
    return {
        alias.asname or alias.name: importlib.util.resolve_name(
            "." * node.level + (node.module or ""), package
        )
        for node in ast.walk(source)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }


def _members(cls: type) -> Iterator[tuple[str, list[str], list[type]]]:
    """Yield the public members of a class, their arguments and what they return."""
    if issubclass(cls, tuple) and (fields := getattr(cls, "_fields", None)):
        yield "(in this order)", list(fields), []
    for base in cls.__mro__:
        if not base.__module__.startswith("pormake"):
            continue
        module = sys.modules[base.__module__]
        source = ast.parse(textwrap.dedent(inspect.getsource(base))).body[0]
        assert isinstance(source, ast.ClassDef)
        for name, annotation in _attributes(source).items():
            yield name, ["attribute"], _named_in(annotation, module)
        for node in source.body:
            if not isinstance(node, ast.FunctionDef) or (
                node.name.startswith("_") and node.name not in OPERATORS
            ):
                continue
            value = inspect.getattr_static(cls, node.name)
            is_call = isinstance(
                value, FunctionType | classmethod | staticmethod
            )
            yield (
                node.name,
                _arguments(getattr(cls, node.name))
                if is_call
                else ["attribute"],
                _named_in(node.returns, module),
            )


def _attributes(source: ast.ClassDef) -> dict[str, ast.expr | None]:
    """Return what the class body and its methods assign, with annotations."""
    found: dict[str, ast.expr | None] = {}
    for node in ast.walk(source):
        match node:
            case ast.AnnAssign(target=ast.Name(id=name), annotation=type_):
                if node in source.body:
                    found[name] = type_
            case ast.AnnAssign(
                target=ast.Attribute(value=ast.Name(id="self"), attr=name),
                annotation=type_,
            ):
                found[name] = type_
            case ast.Assign(
                targets=[ast.Attribute(value=ast.Name(id="self"), attr=name)]
            ):
                found.setdefault(name, None)
            case _:
                pass
    return {n: t for n, t in found.items() if not n.startswith("_")}


def _returned(function: object) -> list[type]:
    """Return the classes of the package that a function says it returns."""
    assert isinstance(function, FunctionType)
    source = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    assert isinstance(source, ast.FunctionDef)
    return _named_in(source.returns, sys.modules[function.__module__])


def _named_in(annotation: ast.expr | None, module: ModuleType) -> list[type]:
    """Return the classes of the package that an annotation in a module names."""
    if annotation is None:
        return []
    imported = _imported(module)
    found = []
    for word in re.findall(r"\w+", ast.unparse(annotation)):
        home = imported.get(word, module.__name__)
        if home.startswith("pormake"):
            value = getattr(importlib.import_module(home), word, None)
            if isinstance(value, type) and value.__module__ != "builtins":
                found.append(value)
    return [
        each
        for each in found
        if each.__module__.startswith("pormake")
        and not each.__name__.startswith("_")
        and not issubclass(each, Exception)
    ]


def _arguments(function: object) -> list[str]:
    """Describe the arguments of a call, those of ``**options`` one by one."""
    if not callable(function):
        return ["attribute"]
    found, named = [], []
    for name, parameter in inspect.signature(function).parameters.items():
        if name == "self":
            continue
        default = (
            ""
            if parameter.default is parameter.empty
            else f"={_describe(parameter.default)}"
        )
        match parameter.kind:
            case parameter.VAR_KEYWORD:
                named += _options(parameter)
            case parameter.VAR_POSITIONAL:
                found.append(f"*{name}")
            case parameter.KEYWORD_ONLY:
                named.append(name + default)
            case _:
                found.append(name + default)
    return [*found, "*", *sorted(named)] if named else found


def _options(parameter: inspect.Parameter) -> list[str]:
    """Return the keys of ``**options: Unpack[SomeOptions]``, if it is one."""
    match typing.get_args(parameter.annotation):
        case [options]:
            return [f"{key}=..." for key in options.__annotations__]
        case _:
            return [f"**{parameter.name}"]


def _describe(default: object) -> str:
    """Write a default value so that it reads the same on every run."""
    if isinstance(default, FunctionType | type):
        return default.__name__
    return re.sub(r" at 0x[0-9a-f]+", "", repr(default))


def _read_info() -> Interface:
    """List what ``Framework.info`` holds after a build."""
    database = pormake.Database(download=False)
    block, etb = database.get_bb, database.get_topo("etb")
    hcb = layer_net("hcb", HEXAGONAL, 3**0.5, 3, (1 / 3, 2 / 3, 0.0))
    rod, linker = block("Zn-MOF-74"), block("dobdc-ring")
    build = pormake.PeriodicBuilder().build_by_type
    info = {
        "Builder": pormake.Builder().build_by_type(hcb, {0: block("N10")}).info,
        # Some keys are only there for nets in three directions.
        "PeriodicBuilder": {
            **build(hcb, {0: rod}, {(0, 0): linker}).info,
            **build(etb, {0: rod}, {-2: rod, -1: linker}).info,
        },
    }
    return {
        f'{builder}.build().info["{key}"]': ["attribute"]
        for builder, keys in info.items()
        for key in keys
    }


def _read_command() -> Interface:
    """List the options of every command of ``pormake``."""
    entries = {}
    waiting = [("pormake", program._make_parser())]
    while waiting:
        name, parser = waiting.pop()
        places, named = [], []
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                waiting += [
                    (f"{name} {word}", each)
                    for word, each in action.choices.items()
                ]
            elif action.option_strings:
                given = "" if action.required else "="
                named += [option + given for option in action.option_strings]
            else:
                places.append(action.dest)
        entries[name] = [*places, "*", *sorted(named)]
    return entries


def main() -> None:
    """Add to the records what is new in the package."""
    now, names = read_interface(), read_block_names()
    breaks = find_breaks(json.loads(RECORD.read_text("utf-8")), now)
    gone = set(BLOCK_NAMES.read_text("utf-8").split()) - set(names)
    if breaks or gone:
        sys.exit("error: scripts would break:\n" + "\n".join([*breaks, *gone]))
    lines = [f"{json.dumps(n)}: {json.dumps(now[n])}" for n in sorted(now)]
    RECORD.write_text("{\n" + ",\n".join(lines) + "\n}\n", "utf-8")
    BLOCK_NAMES.write_text(textwrap.fill(" ".join(names), 88) + "\n", "utf-8")


if __name__ == "__main__":
    main()
