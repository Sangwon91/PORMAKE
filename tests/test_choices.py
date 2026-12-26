"""A choice among kinds is a ``match`` that names all of them.

``if isinstance(block, PeriodicBlock): ... else: ...`` treats every later kind like the
last one, and nobody notices. A ``match`` without ``case _`` names the kinds, and
``make types`` points to each one that misses a new kind. The type checker cannot tell
whether there should have been a ``match``. This is what the tests here look at.
"""

import ast
from functools import cache
from pathlib import Path

import pytest

import pormake

PACKAGE = Path(pormake.__file__).parent
FILES = sorted(
    path.relative_to(PACKAGE)
    for path in PACKAGE.rglob("*.py")
    if "tests" not in path.relative_to(PACKAGE).parts
)

# Texts that others write, so there is no list of all of them. By module, what is
# compared, and why it can be anything.
OPEN_TEXTS: dict[str, dict[str, str]] = {
    # assembly
    "assembly/doubts.py": {"symbols[hydrogen]": "any element"},
    # blocks
    "blocks/block_file.py": {"symbol": "a chemical symbol in a file"},
    # cli
    # database
    # decomposer
    "decomposer/cif_file.py": {
        "str(flag).strip().lower()": "the flag of a site in the file",
        "name": "an element symbol in the file",
        "one": "the first letter of a name in the file",
        "name[-1:]": "the last letter of a space group in the file",
        "code": "a symmetry code in the file",
    },
    "decomposer/contents.py": {
        "each.symbol": "an element of the crystal, empty if unknown",
    },
    "decomposer/library.py": {
        "inner.suffix.lower()": "a file in the folder of the user",
    },
    # nets
    "nets/cgd.py": {"word": "the first word of a line in a file"},
    "nets/rcsr.py": {
        "sys.platform": "Python names the platforms",
        "last_words": "the end of a file from RCSR",
    },
    "nets/rcsr_format.py": {"record[0]": "a line of a file from RCSR"},
    "nets/topology.py": {"path.suffix.lower()": "the user names the file"},
    # packing
    "packing/supercells.py": {
        "given.dtype.kind": "NumPy has a letter for every kind of values",
    },
    # platform
    "platform/bounded.py": {"sys.platform": "any operating system"},
    "platform/cif.py": {"path.suffix.lower()": "the end of a file name"},
    # ranking
    # rods_sheets
    # web
    "web/app.py": {
        "site": "a browser says in its own words who caused a request",
    },
    "web/request_body.py": {
        "content_type.lower()": "whoever asks says what the body is",
    },
}

# Modules in which a ``match`` has a last case for everything else, and why there is
# no list of what that can be.
OPEN_MATCHES: dict[str, str] = {
    # assembly
    # blocks
    # cli
    # database
    # decomposer
    # nets
    # packing
    "packing/packing.py": "offsets come as anything that NumPy makes an array of",
    "packing/supercells.py": "whatever is no number is refused with a sentence",
    # platform
    # ranking
    # rods_sheets
    # web
    "web/processes.py": "a task sends whatever its function returns",
}


@cache
def _tree(path):
    """Return the syntax tree of a module."""
    return ast.parse((PACKAGE / path).read_text("utf-8"))


def _members(node):
    """Return the parts of an annotation such as ``A | B``, or of ``(A, B)``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _members(node.left) + _members(node.right)
    if isinstance(node, ast.Tuple):
        return [x for part in node.elts for x in _members(part)]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return _members(ast.parse(node.value, mode="eval").body)
        except SyntaxError:
            return []
    if isinstance(node, ast.Subscript):
        return _members(node.value)
    return [node]


def _name(node):
    """Return the last name of something like ``module.Name``."""
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


@cache
def _classes():
    """Return the names of the classes of the package, and of those that are enums."""
    classes = [
        node
        for path in FILES
        for node in ast.walk(_tree(path))
        if isinstance(node, ast.ClassDef)
    ]
    enums = {
        node.name
        for node in classes
        if any(_name(base).endswith("Enum") for base in node.bases)
    }
    return {node.name for node in classes}, enums


@cache
def _kinds():
    """Return the classes that stand beside others in a type, as in ``A | B``."""
    classes, _ = _classes()
    found = set()
    for path in FILES:
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
                names = {_name(part) for part in _members(node)} - {""}
                if len(names) > 1:
                    found |= names & classes
    return found


def _questions(test):
    """Yield the single questions of a condition such as ``a and not b``."""
    if isinstance(test, ast.BoolOp):
        for part in test.values:
            yield from _questions(part)
    elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        yield from _questions(test.operand)
    else:
        yield test


def _types_asked(question):
    """Return the subject and the types of a call of ``isinstance``."""
    if (
        isinstance(question, ast.Call)
        and _name(question.func) == "isinstance"
        and len(question.args) == 2
    ):
        subject, types = question.args
        return _unparse(subject), {_name(part) for part in _members(types)}
    return None


def _words_asked(question):
    """Return the subject and the texts that it is compared with."""
    if not isinstance(question, ast.Compare) or len(question.ops) != 1:
        return None
    [other] = question.comparators
    several = isinstance(other, (ast.Tuple, ast.List, ast.Set))
    values = other.elts if several else [other]
    if values and all(
        isinstance(x, ast.Constant) and isinstance(x.value, str) for x in values
    ):
        return _unparse(question.left), {x.value for x in values}
    return None


def _is_start_of_a_script(question):
    """Return whether it is ``__name__ == "__main__"``."""
    return ast.unparse(question) == "__name__ == '__main__'"


def _unparse(node):
    """Return the code of a subject, without a name that it is given there."""
    return ast.unparse(node.value if isinstance(node, ast.NamedExpr) else node)


def _branches():
    """Yield the module, the line and the condition of every branch."""
    for path in FILES:
        for node in ast.walk(_tree(path)):
            if isinstance(node, (ast.If, ast.IfExp, ast.While)):
                yield path.as_posix(), node.lineno, node.test


def _own_unions():
    """Yield the modules, and by function the parameters with a type like ``A | B``."""
    for path in FILES:
        for node in ast.walk(_tree(path)):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = node.args
            several = set()
            for each in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                if each.annotation is None:
                    continue
                kinds = {ast.unparse(x) for x in _members(each.annotation)}
                if len(kinds - {"None"}) > 1:
                    several.add(each.arg)
            if several:
                yield path.as_posix(), node, several


def test_classes_are_told_apart_by_match():
    wrong = {
        f"{path}:{line} asks whether {subject} is a {' or '.join(types)}"
        for path, line, test in _branches()
        for question in _questions(test)
        if (asked := _types_asked(question))
        for subject, types in [(asked[0], sorted(asked[1] & _kinds()))]
        if types
    }
    assert not wrong


def test_values_of_several_types_are_told_apart_by_match():
    """An argument that is a text or a list, for example."""
    wrong = {
        f"{path}:{node.lineno} asks for the type of {asked[0]}"
        for path, function, several in _own_unions()
        for node in ast.walk(function)
        if isinstance(node, (ast.If, ast.IfExp, ast.While))
        for question in _questions(node.test)
        if (asked := _types_asked(question)) and asked[0] in several
    }
    assert not wrong


def test_words_are_told_apart_by_match():
    """What can be one of a few words has a type that lists them, a ``Literal``."""
    wrong = {
        f"{path}:{line} compares {asked[0]} with {sorted(asked[1])}"
        for path, line, test in _branches()
        for question in _questions(test)
        if (asked := _words_asked(question))
        and asked[0] not in OPEN_TEXTS.get(path, {})
        and not _is_start_of_a_script(question)
    }
    assert not wrong


def test_members_of_enums_are_told_apart_by_match():
    _, enums = _classes()
    wrong = {
        f"{path}:{line} asks for {ast.unparse(part)}"
        for path, line, test in _branches()
        for question in _questions(test)
        if isinstance(question, ast.Compare)
        for part in ast.walk(question)
        if isinstance(part, ast.Attribute) and _name(part.value) in enums
    }
    assert not wrong


def test_no_match_hides_a_kind():
    """``case _`` takes whatever is added later, so the checker has nothing to say."""
    hiding = {
        path.as_posix()
        for path in FILES
        for node in ast.walk(_tree(path))
        if isinstance(node, ast.match_case)
        and node.guard is None
        and isinstance(node.pattern, ast.MatchAs)
        and node.pattern.pattern is None
    }
    assert hiding == set(OPEN_MATCHES)


def test_the_lists_hold_nothing_that_is_gone():
    compared = {
        (path, asked[0])
        for path, _, test in _branches()
        for question in _questions(test)
        if (asked := _words_asked(question))
    }
    listed = {
        (path, name) for path, texts in OPEN_TEXTS.items() for name in texts
    }
    assert listed <= compared


@pytest.mark.parametrize(
    "code",
    [
        "if isinstance(block, PeriodicBlock): pass",
        "x = 1 if not isinstance(block, blocks.BuildingBlock) else 2",
        "while a and isinstance(b := f(), (BuildingBlock, int)): pass",
    ],
)
def test_such_questions_are_found(code):
    [node] = [
        x
        for x in ast.walk(ast.parse(code))
        if isinstance(x, (ast.If, ast.IfExp, ast.While))
    ]
    asked = [_types_asked(question) for question in _questions(node.test)]
    assert any(each and each[1] & _kinds() for each in asked)
