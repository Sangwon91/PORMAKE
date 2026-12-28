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


def replacements(node):
    """Yield a node and the text to put in its place."""
    match node:
        case ast.Constant(value=x) if type(x) in (int, float, complex):
            yield node, repr(x + 1 if x + 1 != x else 0)
        case ast.arguments(defaults=args, kw_defaults=kw):
            for arg in [*args, *kw]:
                if isinstance(arg, ast.Constant) and type(arg.value) is bool:
                    yield arg, str(not arg.value)
        case ast.UnaryOp(op=ast.Not() | ast.USub() | ast.UAdd(), operand=x):
            yield node, f"({ast.unparse(x)})"
        case ast.Call(func=ast.Name(id="min" | "max") as name):
            yield name, "max" if name.id == "min" else "min"
        case ast.Break():
            yield node, "continue"
        case ast.Continue():
            yield node, "break"
        case ast.Return(value=x) if x and not (
            isinstance(x, ast.Constant) and x.value is None
        ):
            yield x, "None"
        case ast.AugAssign():
            yield node, "pass"
        case ast.Subscript(slice=index):
            yield from indices(index)


def indices(index):
    """Move each nonliteral index or slice bound one place forward."""
    if isinstance(index, ast.Tuple):
        for item in index.elts:
            yield from indices(item)
    elif isinstance(index, ast.Slice):
        for bound in (index.lower, index.upper, index.step):
            if bound:
                yield from indices(bound)
    elif not isinstance(index, ast.Constant | ast.Starred):
        yield index, f"(({ast.unparse(index)}) + 1)"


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

    def operator(self, left, right):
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
                )

    def edits(self, node):
        """Walk only executable expressions and statements."""
        if ignored(node):
            return
        for left, right in operands(node):
            yield from self.operator(left, right)
        for target, text in replacements(node):
            yield Change(
                self.file,
                target.lineno,
                self.start(target),
                self.end(target),
                text,
            )
        for child in children(node):
            yield from self.edits(child)

    def changes(self):
        """Return all distinct candidates in this file."""
        return dict.fromkeys(self.edits(ast.parse(self.source)))
