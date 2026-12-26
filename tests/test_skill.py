"""What ``skills/pormake`` tells agents is true of this version."""

import functools
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import pormake as pm

SKILL = Path(__file__).parents[1] / "skills" / "pormake"
PAGES = [SKILL / "SKILL.md", *sorted((SKILL / "references").glob("*.md"))]
TABLES = (SKILL / "references" / "blocks.md").read_text(encoding="utf-8")


def read_code():
    """Return the pieces of Python on all pages, named by their first line."""
    return [
        pytest.param(
            textwrap.dedent(found[1]),
            id=f"{page.name}-{text[: found.start()].count(chr(10)) + 2}",
        )
        for page in PAGES
        for text in [page.read_text(encoding="utf-8")]
        for found in re.finditer(
            r"^ *```python\n(.*?)^ *```", text, re.MULTILINE | re.DOTALL
        )
    ]


@pytest.fixture(scope="module")
def mof5(tmp_path_factory):
    """Return MOF-5 and its CIF file."""
    database = pm.Database(download=False)
    framework = pm.Builder().build_by_type(
        database.get_topo("pcu"),
        {0: database.get_bb("N16")},
        {(0, 0): database.get_bb("E14")},
    )
    path = tmp_path_factory.mktemp("crystal") / "known.cif"
    framework.write_cif(path)
    return framework, path


@pytest.mark.usefixtures("layers")
@pytest.mark.parametrize("code", read_code())
def test_every_piece_of_code_runs(code, mof5, tmp_path, monkeypatch):
    """Each by itself, with what the text around it takes for granted."""
    framework, path = mof5
    (tmp_path / "known.cif").write_bytes(path.read_bytes())
    monkeypatch.chdir(tmp_path)
    # All nets take a minute.
    quick = functools.partial(pm.rank_nets, max_slots=20, n_stretched=1)
    monkeypatch.setattr(pm, "rank_nets", quick)
    known = {
        "pm": pm,
        "database": pm.Database(),
        "builder": pm.Builder(),
        "framework": framework,
        "symbols": ["C", "C", "X", "X"],
        "positions": [[0, 0, 0], [1.2, 0, 0], [-0.75, 0, 0], [1.95, 0, 0]],
    }
    exec(code, known)


def rows(title):
    """Return the cells of the table below a title in ``blocks.md``."""
    part = TABLES.split(f"## {title}\n")[1].split("\n## ")[0]
    table = [line for line in part.splitlines() if line.startswith("|")]
    return [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in table[2:]
    ]


def names_in(text):
    """Return what is named like a building block."""
    return re.findall(r"`((?:N|E)_?\w[\w-]*)`", text)


def test_all_named_blocks_exist(database):
    for page in PAGES:
        for name in names_in(page.read_text(encoding="utf-8")):
            assert database.get_bb(name).name


def test_nodes_have_as_many_arms_as_listed(database):
    for name, _, arms in rows("Nodes"):
        (block,) = map(database.get_bb, names_in(name))
        assert block.n_connection_points == int(arms), name


def test_linkers_end_in_what_the_titles_say(database):
    others = TABLES.split("## Linkers that end in nitrogen or oxygen\n")[1]
    listed = {
        "C": [name for name, *_ in rows("Linkers that end in carbon")],
        "NO": [others.split("They belong")[0]],
    }
    for elements, texts in listed.items():
        names = names_in(" ".join(texts))
        assert names
        for block in map(database.get_bb, names):
            symbols = block.atoms.symbols[block.attached_atoms]
            assert block.is_edge
            assert set(symbols) <= set(elements), block.name


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (["--arms", "4", "--has", "Cu"], "N409 "),
        (["--formula", "C10H6"], "E11 "),
        (["--ends", "N", "--arms", "2"], "E_pyrazine "),
        (["--show", "E11"], "E11: C10H6, 2 arms, joined at C"),
    ],
)
def test_blocks_are_found(options, expected):
    script = SKILL / "scripts" / "find_blocks.py"
    result = subprocess.run(
        [sys.executable, script, *options],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert expected in result.stdout
    # A program that reads it on Windows expects another encoding.
    assert result.stdout.isascii()
