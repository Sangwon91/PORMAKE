"""What the tests in a browser say when the browser says nothing."""

import contextlib
import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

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
    with pytest.warns(UserWarning, match="asked for nothing"):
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


def test_check_that_failed_tells_which_files_are_lost(monkeypatch, tmp_path):
    def visit(url):
        events = [
            '{"constants":{"netError":{"ERR_FAILED":-2,"ERR_ABORTED":-3}},',
            '"events": [',
            f'{{"params":{{"url":"{url}app.js"}},"source":{{"id":7}}}},',
            '{"params":{"net_error":-2},"source":{"id":7}},',
            '{"params":{"net_error":-2},"source":{"id":7}},',
            '{"params":{"net_error":-3},"source":{"id":8}},',
        ]
        log = Path(tmp_path, browser.NETWORK_LOG)
        log.write_text("\n".join(events), "utf-8")
        for name, result in [(first, "no app"), (second, "ok")]:
            body = json.dumps([name, result]).encode()
            urllib.request.urlopen(f"{url}results", data=body).close()
        urls.append(url)

    urls = []
    first, second, *_ = browser.CheckedPage("page_checks.js").names
    _, results = run_with(monkeypatch, tmp_path, None, visit)
    assert results[first] == f"no app\n{urls[0]}app.js: ERR_FAILED"
    assert results[second] == "ok"


def test_browser_that_lost_the_page_at_the_start_is_opened_again(
    monkeypatch, tmp_path
):
    """Only a browser that has not asked for anything gets a second chance."""

    def visit(url):
        visits.append(url)
        if len(visits) == 2:
            for name in names:
                body = json.dumps([name, "ok"]).encode()
                urllib.request.urlopen(f"{url}results", data=body).close()

    visits = []
    names = browser.CheckedPage("page_checks.js").names
    with pytest.warns(UserWarning, match="asked for nothing"):
        _, results = run_with(monkeypatch, tmp_path, None, visit)
    assert results == dict.fromkeys(names, "ok")
    assert len(visits) == 2


def test_browser_that_stopped_later_is_not_opened_again(monkeypatch, tmp_path):
    def visit(url):
        visits.append(url)
        urllib.request.urlopen(f"{url}checks.js").close()

    visits = []
    _, results = run_with(monkeypatch, tmp_path, None, visit)
    assert "ok" not in results.values()
    assert len(visits) == 1
