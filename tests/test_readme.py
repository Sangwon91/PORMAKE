"""The README is short, and what it shows is what comes out."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text("utf-8")


def test_it_is_a_page_and_no_book():
    """See ``docs/handbook/documents.md``: more examples belong elsewhere."""
    assert len(README.splitlines()) < 200


def test_its_code_prints_what_it_says(tmp_path, monkeypatch, capsys):
    """The pieces run in one session, as somebody would who copies them."""
    monkeypatch.chdir(tmp_path)
    pieces = re.findall(
        r"```python\n(.*?)```\s+```text\n(.*?)```", README, re.S
    )
    assert len(pieces) == README.count("```python")
    known = {}
    for code, printed in pieces:
        capsys.readouterr()
        exec(code, known)
        assert capsys.readouterr().out == printed
    assert (tmp_path / "HKUST-1.cif").exists()


def test_it_says_whether_this_version_can_be_installed():
    """Until a release, what the page tells to install is an older version."""
    project = (ROOT / "pyproject.toml").read_text("utf-8")
    [version] = re.findall(r'^version = "(.+)"', project, re.M)
    assert ("is not released yet" in README) == (".dev" in version)


def test_it_leads_somewhere_on_other_pages_too():
    """PyPI shows the same text, and a relative link leads nowhere there."""
    links = re.findall(r"\]\(<?([^)>\s]+)>?\)", README)
    assert not [link for link in links if not re.match(r"https?://|#", link)]
