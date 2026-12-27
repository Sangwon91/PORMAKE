"""What the Handbook says about the code is true.

Its tables are rules: which group of modules may use which, and which value a limit has
and why. A rule that nobody compares with the code is soon a story about older code.
"""

import ast
import importlib
import re
from dataclasses import fields
from functools import cache
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest
from test_folders import PACKAGE, USES, _files, _imports

ROOT = Path(__file__).parents[1]
HANDBOOK = ROOT / "docs/handbook"
RECORDS = ROOT / "docs/adr"
DOCUMENTS = [
    *sorted((ROOT / "docs").glob("*.md")),
    *sorted(HANDBOOK.glob("*.md")),
    *sorted(RECORDS.glob("*.md")),
    *sorted(ROOT.glob("*.md")),
    *sorted((ROOT / "skills").rglob("*.md")),
    *sorted((ROOT / "tests/data").rglob("*.md")),
]
# Records and the changelog tell of the past, so they name files that are gone.
PRESENT = [
    path
    for path in DOCUMENTS
    if path.parent != RECORDS and path.name != "CHANGELOG.md"
]
# The README names files by their address, so that its links work on PyPI as well.
ADDRESS = re.compile(
    r"https://(?:raw\.githubusercontent\.com/Sangwon91/PORMAKE"
    r"|github\.com/Sangwon91/PORMAKE/(?:blob|tree))/main/"
)
NUMBER = re.compile(r"(?<![\w.-])-?\d+(?:[,_]\d{3})*(?:\.\d+)?(?:e-?\d+)?")


def _name(path):
    """Return a short name of a document for the list of tests."""
    return path.relative_to(ROOT).as_posix()


def _tables(text):
    """Yield the tables of a text: what is above, the head, and the rows as lists."""
    above = []
    for is_table, lines in groupby(
        text.splitlines(), lambda line: line.startswith("|")
    ):
        lines = list(lines)
        if not is_table:
            above = lines
            continue
        head, _, *rows = (
            [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]]
            for line in lines
        )
        yield "\n".join(above), head, rows


def _architecture():
    """Return the tables of the topic about the architecture by their heads."""
    text = (HANDBOOK / "architecture.md").read_text("utf-8")
    return {tuple(head): rows for _, head, rows in _tables(text)}


def _python_names(cell):
    """Return the modules that a cell of a table names."""
    return re.findall(r"`(\w+)\.py`", cell)


@cache
def _groups():
    """Return the number of the group that every module of a folder is in."""
    tables, found = _architecture(), {}
    head = ("Folder", "Group", "Modules", "Responsibility")
    for folder, group, modules, _ in tables[head]:
        if folder:
            own = found.setdefault(folder.strip("`/"), {})
        number = int(group.split(".")[0]) if group else 1
        own |= dict.fromkeys(_python_names(modules), number)
    head = ("Group", "Modules in `src/pormake/decomposer/`", "Responsibility")
    found["decomposer"] = {
        name: int(group.split(".")[0])
        for group, modules, _ in tables[head]
        for name in _python_names(modules)
    }
    return found


def test_every_module_is_in_a_group():
    there = {
        folder: {p.stem for p in _files() if p.parts[0] == folder}
        - {"__init__"}
        for folder in USES
    }
    listed = {
        folder: {*own} - {"__init__"} for folder, own in _groups().items()
    }
    assert listed == there


def test_modules_use_only_the_groups_above_them():
    """So a folder can be read from its first group to its last."""
    wrong = {
        f"{path} (group {own[path.stem]}) uses {used} (group {own[used]})"
        for path in _files()
        if path.stem in (own := _groups().get(path.parts[0], {}))
        for module, name in _imports(path)
        if module[0] == path.parts[0]
        and own.get(used := module[1] if len(module) > 1 else name, 0)
        > own[path.stem]
    }
    assert not wrong


def test_the_table_of_folders_is_the_list_of_the_test():
    rows = _architecture()["Folder", "What it does", "May use"]
    folders = [folder.strip("`/") for folder, *_ in rows]
    assert set(folders) == set(USES)
    for i, (folder, _, uses) in enumerate(rows):
        named = set(re.findall(r"`(\w+)`", uses))
        if uses.startswith("All above"):
            named = set(folders[:i]) - named
        assert named == set(USES[folder.strip("`/")]), folder


def test_every_script_of_the_3d_view_has_its_place():
    text = " ".join(files for _, files in _architecture()["Question", "Files"])
    there = {path.name for path in (PACKAGE / "web/static/render").glob("*.js")}
    assert set(re.findall(r"`([\w-]+\.js)`", text)) == there


def _constants():
    """Yield every constant of the topic about numbers: names, value and files."""
    text = (HANDBOOK / "numerics.md").read_text("utf-8")
    for above, head, rows in _tables(text):
        if head[0] != "Constant":
            continue
        folder = "".join(re.findall(r"in `([\w/]+/)`", head[2]))
        for row in rows:
            names = re.findall(r"`([\w.]+)`", row[0])
            names = [
                name for name in names if not name.endswith((".py", ".js"))
            ]
            files = re.findall(r"`([\w/]+\.(?:py|js))`", row[0])
            if len(row) > 3:
                files = [folder + f for f in re.findall(r"`([^`]+)`", row[2])]
            if not files:
                files = re.findall(r"`(src/[\w/]+\.(?:py|js))`", above)[-1:]
            elif "/" not in files[0]:
                beside = re.findall(r"`(src/[\w/]+/)\w+\.js`", above)[-1]
                files = [beside + f for f in files]
            yield pytest.param(names, row[1], files, id=" ".join(names))


def _numbers(value):
    """Return all numbers in a constant, in their order."""
    if isinstance(value, dict):
        return [x for each in value.values() for x in _numbers(each)]
    if isinstance(value, (tuple, list, np.ndarray, range)):
        return [x for each in value for x in _numbers(each)]
    return [float(value)]


def _module(file):
    """Return the module that a file of the package holds."""
    name = file.removeprefix("src/").removesuffix(".py").replace("/", ".")
    return importlib.import_module(name)


def _value(name, file):
    """Return the numbers that a constant, or the default of a parameter, has."""
    text = (ROOT / file).read_text("utf-8")
    if file.endswith(".js"):
        found = re.search(
            rf"^(?:export )?const {name} = ([\d.e-]+);", text, re.M
        )
        return [float(found.group(1))]
    module = _module(file)
    if hasattr(module, name):
        return _numbers(getattr(module, name))
    if "." in name:
        owner, name = name.split(".")
        [field] = [f for f in fields(getattr(module, owner)) if f.name == name]
        return _numbers(field.default)
    [default] = {
        ast.unparse(value)
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.arguments)
        for argument, value in [
            *zip(node.kwonlyargs, node.kw_defaults, strict=True),
            *zip(node.args[::-1], node.defaults[::-1], strict=False),
        ]
        if argument.arg == name and value is not None
    }
    return _numbers(ast.literal_eval(default))


@pytest.mark.parametrize(("names", "value", "files"), _constants())
def test_constants_have_the_values_that_are_explained(names, value, files):
    if len(files) == 1:
        files = files * len(names)
    actual = [
        number
        for name, file in zip(names, files, strict=True)
        for number in _value(name, file)
    ]
    if formula := re.fullmatch(r"`(.+)`", value):
        known = {**vars(_module(files[0])), "radians": np.radians}
        written = _numbers(eval(formula.group(1), known))
    else:
        written = [
            float(number.replace(",", "").replace("_", ""))
            for number in NUMBER.findall(value)
        ]
    assert written == pytest.approx(actual, rel=1e-9)


def _anchors(path):
    """Return the names under which GitHub offers the headings of a document."""
    text = re.sub(r"```.*?```", "", path.read_text("utf-8"), flags=re.S)
    found = []
    for heading in re.findall(r"^#+ +(.+?) *$", text, re.M):
        shown = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", heading).lower()
        name = re.sub(r"[^\w\- ]", "", shown).replace(" ", "-")
        found.append(f"{name}-{n}" if (n := found.count(name)) else name)
    return found


@pytest.mark.parametrize("path", DOCUMENTS, ids=_name)
def test_links_lead_somewhere(path):
    text = re.sub(r"```.*?```", "", path.read_text("utf-8"), flags=re.S)
    wrong = set()
    for link in re.findall(r"\]\(<?([^)>\s]+)>?\)", text):
        own = ADDRESS.match(link)
        if re.match(r"[a-z]+:", link) and not own:
            continue
        file, _, anchor = link[own.end() if own else 0 :].partition("#")
        folder = ROOT if own else path.parent
        target = (folder / file).resolve() if file else path
        if not target.exists() or (
            anchor and target.suffix == ".md" and anchor not in _anchors(target)
        ):
            wrong.add(link)
    assert not wrong


@pytest.mark.parametrize("path", PRESENT, ids=_name)
def test_files_and_tests_that_are_named_exist(path):
    """A rule that names its test is protected only as long as that is there."""
    wrong = set()
    for name in re.findall(
        r"`((?:src|tests|docs|skills|example|\.github)/[^`\s]+)`",
        path.read_text("utf-8"),
    ):
        file, *parts = name.split("::")
        if any(mark in file for mark in "<*{…"):
            continue
        if not (ROOT / file).exists():
            wrong.add(name)
            continue
        if not parts:
            continue
        body = ast.parse((ROOT / file).read_text("utf-8")).body
        for part in parts:
            found = [x for x in body if getattr(x, "name", None) == part]
            if not found:
                wrong.add(name)
                break
            body = found[0].body
    assert not wrong


def test_every_rule_is_protected():
    """The third column of the invariants names a test, or says who looks."""
    rows = _architecture()["Invariant", "Why", "Protected by"]
    assert len(rows) > 20
    unprotected = [
        rule for rule, _, by in rows if "`" not in by and by != "Review"
    ]
    assert not unprotected


def test_the_index_of_decisions_is_complete():
    """Each record has one row, with the title and the state that it gives itself."""
    text = (RECORDS / "index.md").read_text("utf-8")
    [(_, _, rows)] = _tables(text)
    listed = {}
    for link, title, _, status, *_ in rows:
        [file] = re.findall(r"\]\((.+)\)", link)
        listed[file] = title, status
    there = {}
    for path in sorted(RECORDS.glob("[0-9]*.md")):
        record = path.read_text("utf-8")
        title = re.match(r"# (.+)\n", record)
        number, status = (
            re.search(rf"^\| {name} \| (\w+)", record, re.M).group(1)
            for name in ("Number", "Status")
        )
        assert path.name.startswith(f"{number}-")
        there[path.name] = title.group(1), status
    assert listed == there
