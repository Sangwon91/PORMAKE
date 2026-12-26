"""The script of the page, run by a real browser if there is one.

``page_checks.js`` holds the checks. They control when each answer of the
server arrives, which decides whether the page mixes up what the user did.
"""

import pytest

from .browser import NO_DRAWING, CheckedPage, in_one_browser

PAGE = CheckedPage("page_checks.js")


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Run all checks in one browser; return the result of each."""
    return PAGE.run(tmp_path_factory.mktemp("browser"), NO_DRAWING)


@in_one_browser("script of the page")
@pytest.mark.parametrize("name", PAGE.names)
def test_page(results, name):
    """The page behaves as the check of this name says."""
    assert results.get(name, "no result") == "ok"
