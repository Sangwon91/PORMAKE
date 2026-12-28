"""Single edits to executable Python, in stable file and syntax tree order."""

import ast
import difflib
import re
from dataclasses import dataclass
from pathlib import Path

SWAP = {
    "==": "!=",
    "!=": "==",
    "<": ">=",
    ">=": "<",
    ">": "<=",
    "<=": ">",
    "is": "is not",
    "is not": "is",
    "in": "not in",
    "not in": "in",
    "and": "or",
    "or": "and",
    "+": "-",
    "-": "+",
    "*": "/",
    "/": "*",
    "//": "/",
    "%": "//",
    "**": "*",
    "@": "*",
    "<<": ">>",
    ">>": "<<",
    "&": "|",
    "|": "&",
    "^": "&",
}


@dataclass(frozen=True)
class Change:
    """Offsets in UTF-8 bytes, as in the syntax tree."""

    file: str
    line: int
    start: int
    end: int
    replacement: str
    kind: str
    shared: bool

    def apply(self, source: bytes) -> bytes:
        """Return a changed copy of source."""
        return (
            source[: self.start]
            + self.replacement.encode()
            + source[self.end :]
        )

    def diff(self, root: Path) -> str:
        """Show the exact change with one line of context."""
        source = (root / self.file).read_bytes()
        return "".join(
            difflib.unified_diff(
                source.decode().splitlines(True),
                self.apply(source).decode().splitlines(True),
                self.file,
                self.file,
                n=1,
            )
        )


def ignored(node):
    """Leave messages, type hints, pattern labels and log calls alone."""
    if isinstance(node, (ast.Raise, ast.TypeAlias, ast.pattern)):
        return True
    if isinstance(node, ast.If):
        return ast.unparse(node.test) in (
            "TYPE_CHECKING",
            "typing.TYPE_CHECKING",
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        owner = ast.unparse(node.func.value).rsplit(".", 1)[-1].lower()
        if owner not in {"logging", "logger", "log"}:
            return False
        return node.func.attr in {
            "log",
            "debug",
            "info",
            "warning",
            "error",
            "exception",
            "critical",
        }
    return False


def children(node):
    """Yield runtime children, omitting annotations and numeric labels."""
    for field, value in ast.iter_fields(node):
        if field in ("returns", "annotation", "type_params", "keys", "msg"):
            continue
        if field == "value" and isinstance(node, ast.Assign | ast.AnnAssign):
            targets = (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            if any(
                isinstance(t, ast.Name) and t.id.endswith(("_ID", "_CODE"))
                for t in targets
            ):
                continue
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ast.AST):
                yield child


def operands(node):
    """Yield adjacent operands, including each link of a comparison."""
    if isinstance(node, ast.Compare):
        return zip(
            [node.left, *node.comparators[:-1]], node.comparators, strict=True
        )
    if isinstance(node, ast.BoolOp):
        return zip(node.values[:-1], node.values[1:], strict=True)
    if isinstance(node, ast.BinOp):
        return [(node.left, node.right)]
    return []


def replacements(node, nullable, integers):
    """Yield the target, new text and family of each possible edit."""
    match node:
        case ast.Constant(value=x) if isinstance(x, bool):
            yield node, str(not x), "boolean"
        case ast.Constant(value=x) if type(x) in (int, float, complex):
            yield node, repr(x + 1 if x + 1 != x else 0), "number"
        case ast.UnaryOp(op=ast.Not(), operand=x):
            yield node, f"({ast.unparse(x)})", "logical"
        case ast.UnaryOp(op=ast.USub() | ast.UAdd(), operand=x):
            yield node, f"({ast.unparse(x)})", "arithmetic"
        case ast.Call(func=ast.Name(id="min" | "max") as name):
            yield name, "max" if name.id == "min" else "min", "min/max"
        case ast.Break() | ast.Continue():
            yield (
                node,
                "continue" if isinstance(node, ast.Break) else "break",
                "loop",
            )
        case ast.Return(value=x) if nullable and x and ast.unparse(x) != "None":
            yield x, "None", "return"
        case ast.AugAssign():
            yield node, "pass", "assignment"
        case ast.Subscript(slice=index):
            # Tuple keys are common in lookup tables. Only literal axis
            # positions or slice bounds are unambiguous in that case.
            yield from indices(
                index, () if isinstance(index, ast.Tuple) else integers
            )


def indices(index, integers):
    """Only offset known integers. A name alone could be a mask or a key."""
    if isinstance(index, ast.Tuple):
        for item in index.elts:
            yield from indices(item, integers)
    elif isinstance(index, ast.Slice):
        for bound in (index.lower, index.upper, index.step):
            if bound:
                yield from indices(bound, integers)
    elif isinstance(index, ast.Name) and index.id in integers:
        yield index, f"(({index.id}) + 1)", "index"
    elif isinstance(index, ast.Constant) and type(index.value) is int:
        yield index, str(index.value + 1), "index"


def accepts_none(annotation):
    """Allow a missing result only when the return type permits one."""
    if annotation is None:
        return True
    if isinstance(annotation, ast.BinOp) and isinstance(
        annotation.op, ast.BitOr
    ):
        return accepts_none(annotation.left) or accepts_none(annotation.right)
    if isinstance(annotation, ast.Subscript):
        name = ast.unparse(annotation.value).split(".")[-1]
        if name == "Union":
            return any(accepts_none(t) for t in annotation.slice.elts)
        return name == "Optional"
    return ast.unparse(annotation) in {"Any", "typing.Any", "None", "object"}


def cached(function):
    """Results of a cached function can affect later tests without a call."""
    for decorator in function.decorator_list:
        if isinstance(decorator, ast.Call):
            decorator = decorator.func
        if ast.unparse(decorator).split(".")[-1] in {
            "cache",
            "lru_cache",
            "cached_property",
        }:
            return True
    return False


class Source:
    """Translate syntax tree positions to small edits of the original file."""

    def __init__(self, root, file):
        """Read the source once, including its line endings."""
        self.file = file
        self.source = (root / file).read_bytes()
        self.offsets = [0, *(m.end() for m in re.finditer(b"\n", self.source))]

    def start(self, node):
        """Return the first byte of a node."""
        return self.offsets[node.lineno - 1] + node.col_offset

    def end(self, node):
        """Return the byte after a node."""
        return self.offsets[node.end_lineno - 1] + node.end_col_offset

    def operator(self, left, right, kind, shared):
        """Change just the operator, leaving parentheses and comments alone."""
        offset = self.end(left)
        gap = self.source[offset : self.start(right)]
        for match in re.finditer(
            rb"#[^\n]*|[a-z]+(?: +(?:in|not))?|[+*/@%<>=!&|^-]+", gap
        ):
            op = match.group().decode()
            if op in SWAP:
                line = left.end_lineno + gap[: match.start()].count(b"\n")
                yield Change(
                    self.file,
                    line,
                    offset + match.start(),
                    offset + match.end(),
                    SWAP[op],
                    kind,
                    shared,
                )

    def edits(self, node, shared=True, nullable=False, integers=()):
        """Distinguish definition-time code from ordinary function bodies."""
        if ignored(node):
            return
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            yield from self.edits(node.args, shared)
            for decorator in node.decorator_list:
                yield from self.edits(decorator, shared)
            args = node.args
            integers = {
                a.arg
                for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)
                if a.annotation and ast.unparse(a.annotation) == "int"
            }
            nullable, shared = accepts_none(node.returns), cached(node)
            for statement in node.body:
                yield from self.edits(statement, shared, nullable, integers)
            return
        kind = {ast.Compare: "comparison", ast.BoolOp: "logical"}.get(
            type(node), "arithmetic"
        )
        for left, right in operands(node):
            yield from self.operator(left, right, kind, shared)
        for target, text, kind in replacements(node, nullable, integers):
            yield Change(
                self.file,
                target.lineno,
                self.start(target),
                self.end(target),
                text,
                kind,
                shared,
            )
        for child in children(node):
            yield from self.edits(child, shared, nullable, integers)

    def changes(self):
        """Count an integer subscript just once, in the index family."""
        edits = {}
        for c in self.edits(ast.parse(self.source)):
            edits.setdefault((c.start, c.end, c.replacement), c)
        return edits.values()
