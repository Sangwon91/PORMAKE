"""Every command of the project is a target of the Makefile, and nothing goes around it.

A command that is written in several places changes in one of them only, and then the
checks on GitHub, the documents and the computers of the developers differ.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
MAKEFILE = (ROOT / "Makefile").read_text("utf-8")
WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.y*ml"))
SCRIPTS = sorted((ROOT / ".github/scripts").glob("*.py"))
DOCUMENTS = [
    ROOT / "README.md",
    ROOT / "AGENTS.md",
    ROOT / "ROADMAP.md",
    *sorted((ROOT / "docs").glob("*.md")),
    *sorted((ROOT / "docs/handbook").glob("*.md")),
]

# Programs that only the Makefile starts.
TOOL = re.compile(
    r"\b(?:uvx?|python3?|pytest|ruff|basedpyright|pre-commit|playwright)"
    r"\s+[-\w.]"
)
# What a workflow does by itself, and why.
ONLY_ON_GITHUB = {
    "uv publish --trusted-publishing always": (
        "the job may write to PyPI, so it runs no code of the repository"
    ),
}


def _targets():
    """Return the targets that ``make help`` lists."""
    return set(re.findall(r"^([a-z-]+):.*## ", MAKEFILE, re.M))


def _used_targets(text):
    """Return the targets that a text tells to make, and the lines they are in."""
    code = re.findall(r"```(?:bash|sh)\n(.*?)```|`([^`\n]+)`", text, re.S)
    lines = [
        line for pair in code for part in pair for line in part.split("\n")
    ]
    return {
        target: line
        for line in lines
        for target in re.findall(r"(?:^|\s)make ([a-z][a-z-]*)", line)
    }


def _runs(text):
    """Yield every line that a workflow gives to a shell."""
    for indent, block, line in re.findall(
        r"^( *)(?:- )?run: (?:\|\n((?:\1 +.*\n|\n)+)|(.*)\n)", text, re.M
    ):
        del indent
        yield from (each.strip() for each in (block or line).splitlines())


def test_every_target_is_listed():
    """``make help`` shows what has a description, and no file hides a target."""
    rules = set(re.findall(r"^([a-z][\w-]*):", MAKEFILE, re.M))
    phony = re.search(r"^\.PHONY:((?:.*\\\n)*.*)", MAKEFILE, re.M).group(1)
    assert rules == _targets() == set(phony.replace("\\", " ").split())


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_workflows_only_call_targets(path):
    text = path.read_text("utf-8")
    lines = list(_runs(text))
    assert len(lines) >= text.count("run:"), "a line was not understood"
    around = [line for line in lines if TOOL.search(line)]
    assert set(around) <= set(ONLY_ON_GITHUB)
    made = {
        target
        for line in lines
        for target in re.findall(r"(?:^|\s)make ([a-z-]+)", line)
    }
    assert made <= _targets()


def test_what_only_github_does_is_still_done():
    lines = {line for path in WORKFLOWS for line in _runs(path.read_text())}
    assert set(ONLY_ON_GITHUB) <= lines


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_documents_name_targets_that_exist(path):
    unknown = {
        target: line
        for target, line in _used_targets(path.read_text("utf-8")).items()
        if target not in _targets()
    }
    assert not unknown


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda path: path.name)
def test_documents_tell_developers_to_use_make(path):
    """What users type, such as ``uv add pormake``, has nothing to do with it."""
    text = path.read_text("utf-8")
    wrong = re.findall(
        r"^.*(?:uv run (?:pytest|ruff|basedpyright|python \.github)"
        r"|uv (?:sync|build|lock|version)\b|uvx pre-commit"
        r"|python3? \.github/scripts).*$",
        text,
        re.M,
    )
    assert not wrong


def test_every_script_has_a_target():
    """Or another script uses it."""
    texts = {path.stem: path.read_text("utf-8") for path in SCRIPTS}
    lost = {
        name
        for name in texts
        if f"/{name}.py" not in MAKEFILE
        and not any(
            re.search(rf"^(?:import|from) {name}\b", text, re.M)
            for text in texts.values()
        )
    }
    assert not lost
