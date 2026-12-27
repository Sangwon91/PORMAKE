"""No integer in the package is too large for Python in a web browser.

There, integers of NumPy have 32 bits unless a dtype says otherwise. A larger number turns
into another one without a word, and `1 << 60` into 0.
"""

import ast
import operator
from pathlib import Path

import pytest

import pormake

PACKAGE = Path(pormake.__file__).parent
LARGEST = 2**31 - 1
# Modules where larger ones are right, and why.
PLAIN_PYTHON = {
    "web/app.py": "a size in bytes, never in an array",
    "web/batches.py": "a size in bytes, never in an array",
}
HOW = {
    ast.LShift: operator.lshift,
    ast.Pow: operator.pow,
    ast.Mult: operator.mul,
    ast.Add: operator.add,
    ast.Sub: operator.sub,
}


def _value(node):
    """Return the integer that an expression without names stands for, or None."""
    match node:
        case ast.Constant(value=int(value)):
            return value
        case ast.UnaryOp(op=ast.USub(), operand=inner):
            value = _value(inner)
            return None if value is None else -value
        case ast.BinOp(left=left, op=op, right=right) if type(op) in HOW:
            values = _value(left), _value(right)
            if None in values or (
                isinstance(op, ast.Pow | ast.LShift)
                and not 0 <= values[1] <= 1000
            ):
                return None
            return HOW[type(op)](*values)
        case _:
            return None


def _has_64_bits(node):
    """Return whether an expression is `np.int64(...)` or `np.uint64(...)`."""
    return isinstance(node, ast.Call) and ast.unparse(node.func) in {
        "np.int64",
        "np.uint64",
    }


def _too_large(source):
    """Return the lines with an integer that needs more than 32 bits."""
    found, rest = set(), [ast.parse(source)]
    while rest:
        node = rest.pop()
        if _has_64_bits(node):
            continue
        value = _value(node)
        if value is None:
            rest.extend(ast.iter_child_nodes(node))
        elif abs(value) > LARGEST:
            found.add(node.lineno)
    return sorted(found)


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        ("a = 1\nsize = np.where(a, b, 1 << 60)", [2]),
        ("most = 2**31", [1]),
        ("most = 3_000_000_000", [1]),
        ("most = 2**31 - 1", []),
        ("weights = [1 << 20, 1 << 10, 1]", []),
        ("far = 1e12", []),
        ("most = np.iinfo(size.dtype).max", []),
        ("x = x + np.uint64(0x9E3779B97F4A7C15)", []),
    ],
)
def test_large_integers_are_found(source, lines):
    assert _too_large(source) == lines


def test_all_integers_have_32_bits():
    found = {
        path.relative_to(PACKAGE).as_posix(): lines
        for path in PACKAGE.rglob("*.py")
        if "tests" not in path.relative_to(PACKAGE).parts
        and (lines := _too_large(path.read_text("utf-8")))
    }
    assert found.keys() == PLAIN_PYTHON.keys(), (
        f"{found}: use np.iinfo(array.dtype).max or np.int64"
    )
