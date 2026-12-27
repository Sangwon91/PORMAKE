"""What the tests in a browser say when the browser says nothing."""

import contextlib
import urllib.request
from types import SimpleNamespace

from . import browser


def run_with(monkeypatch, tmp_path, code, visit):
    """Run the checks of the page in something that is no browser."""

    @contextlib.contextmanager
    def pretend(url, *_):
        visit(url)
        yield SimpleNamespace(poll=lambda: code)

    monkeypatch.setattr(browser, "_open", pretend)
    monkeypatch.setattr(browser, "PATIENCE", 0.01)
    page = browser.CheckedPage("page_checks.js")
    return page.names, page.run(tmp_path, [])


def test_browser_that_ends_at_once_is_told_from_a_slow_page(
    monkeypatch, tmp_path
):
    names, results = run_with(monkeypatch, tmp_path, 21, lambda url: None)
    assert set(results) == set(names)
    [reason] = set(results.values())
    assert "has ended with code 21" in reason
    assert "sent 0 requests" in reason


def test_browser_that_opened_the_page_tells_how_far_it_came(
    monkeypatch, tmp_path
):
    def visit(url):
        with urllib.request.urlopen(f"{url}checks.js") as answer:
            answer.read()

    _, results = run_with(monkeypatch, tmp_path, None, visit)
    [reason] = set(results.values())
    assert "is open" in reason
    assert "the last ones for /checks.js" in reason
