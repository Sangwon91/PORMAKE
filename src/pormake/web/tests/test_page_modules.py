"""The scripts of the page have an order, like the modules of the package."""

import re
from graphlib import TopologicalSorter
from importlib.resources import files
from pathlib import Path, PurePosixPath

import pytest

STATIC = Path(str(files("pormake.web").joinpath("static")))
SCRIPTS = {
    path.relative_to(STATIC).as_posix(): path.read_text("utf-8")
    for path in STATIC.rglob("*.js")
}
# Only the first of these is made for others. The rest of the 3D view can change
# without a look at the page.
ENTRANCE = "viewer.js"
# What else of the view the page uses, and why.
BORROWED = {
    "sketch.js": (
        {"render/elements.js", "render/math.js"},
        "flat drawings have the colors and directions of the view",
    ),
}
# The scripts that are not imported, and who starts them.
STARTED = {
    "app.js": "index.html",
    "render/worker.js": "render/background.js",
}


def _imports(name):
    """Return the scripts that a script loads."""
    statements = re.findall(
        r"^(?:import|export)\b[^;]*?\bfrom\s+\"([^\"]+)\"|^import\s+\"([^\"]+)\"",
        SCRIPTS[name],
        re.M,
    )
    return {_resolve(name, first or second) for first, second in statements}


def _resolve(name, target):
    """Return the name of a script from the way another one writes it."""
    parts = []
    for part in (PurePosixPath(name).parent / target).parts:
        if part == "..":
            parts.pop()
        elif part != ".":
            parts.append(part)
    return "/".join(parts)


def test_no_script_depends_on_itself_through_others():
    TopologicalSorter({name: _imports(name) for name in SCRIPTS}).prepare()


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_scripts_load_what_is_there(name):
    assert _imports(name) <= set(SCRIPTS)


def test_the_view_knows_nothing_of_the_page():
    """Other pages use it, too."""
    view = {name for name in SCRIPTS if name.startswith("render/")}
    for name in {ENTRANCE, *view}:
        assert _imports(name) <= view, name


def test_the_page_uses_the_view_through_its_entrance():
    used = {
        name: borrowed
        for name in SCRIPTS
        if name != ENTRANCE and not name.startswith("render/")
        if (borrowed := {x for x in _imports(name) if x.startswith("render/")})
    }
    assert used == {name: scripts for name, (scripts, _) in BORROWED.items()}


def test_no_script_is_left_over():
    """What nothing loads is still sent to nobody, and read by everybody."""
    loaded = {used for name in SCRIPTS for used in _imports(name)}
    assert set(SCRIPTS) - loaded == {*STARTED, ENTRANCE} - loaded
    for name, starter in STARTED.items():
        text = (STATIC / starter).read_text("utf-8")
        assert PurePosixPath(name).name in text, name
