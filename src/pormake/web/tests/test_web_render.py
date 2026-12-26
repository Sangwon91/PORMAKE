"""The pictures of the 3D view, checked by numbers in a real browser.

``render_checks.js`` holds the checks of the view alone, with small pictures.
``drawn_checks.js`` holds those of the page and the view together, and
``view_checks.js`` what other pages can rely on.
"""

import pytest

from .browser import DRAWING, CheckedPage, in_one_browser

ALONE = b"""<!DOCTYPE html><title>Checks</title>
<link rel="stylesheet" href="/static/viewer.css">
<script type="module" src="/checks.js"></script>
<main></main>"""
VIEW = CheckedPage("render_checks.js", page=ALONE)
CONTRACT = CheckedPage("view_checks.js", page=ALONE)
PAGE = CheckedPage("drawn_checks.js")
# Two nets in each other, of paddle wheels and benzene rings.
STRUCTURE = "/?net=pcu&node.0=N16&edge.0-0=E14&nets=2"


@pytest.fixture(scope="module")
def results_of_view(tmp_path_factory):
    """Run the checks of the view in one browser."""
    folder = tmp_path_factory.mktemp("browser")
    return VIEW.run(folder, DRAWING)


@pytest.fixture(scope="module")
def results_of_page(tmp_path_factory):
    """Run the checks of the page and its view in one browser."""
    folder = tmp_path_factory.mktemp("browser")
    return PAGE.run(folder, DRAWING, address=STRUCTURE)


@pytest.fixture(scope="module")
def results_of_contract(tmp_path_factory):
    """Run the checks of the interface for other pages in one browser."""
    folder = tmp_path_factory.mktemp("browser")
    return CONTRACT.run(folder, [*DRAWING, "--js-flags=--expose-gc"])


@in_one_browser("contract")
@pytest.mark.parametrize("name", CONTRACT.names)
def test_contract(results_of_contract, name):
    """Other pages can rely on what the check of this name says."""
    assert results_of_contract.get(name, "no result") == "ok"


@in_one_browser("view")
@pytest.mark.parametrize("name", VIEW.names)
def test_view(results_of_view, name):
    """The view draws what the check of this name says."""
    assert results_of_view.get(name, "no result") == "ok"


@in_one_browser("page and view")
@pytest.mark.parametrize("name", PAGE.names)
def test_page_with_view(results_of_page, name):
    """The page and its view work together as this check says."""
    assert results_of_page.get(name, "no result") == "ok"
