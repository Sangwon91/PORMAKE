"""The script of the page, run by a real browser if there is one.

``page_checks.js`` holds the checks. They control when each answer of the
server arrives, which decides whether the page mixes up what the user did.
"""

import json
import queue
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from pormake.web import server
from pormake.web.app import Application

SCRIPT = Path(__file__).with_name("page_checks.js").read_text("utf-8")
CHECKS = re.findall(r"^  async (\w+)\(\w*\) \{$", SCRIPT, re.MULTILINE)
BROWSER = next(
    filter(
        None,
        map(
            shutil.which,
            [
                "google-chrome",
                "chromium",
                "chromium-browser",
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            ],
        ),
    ),
    None,
)


class CheckedPage:
    """Serve the page with the checks added to it, and collect results."""

    def __init__(self):
        self.app = Application()
        self.results = queue.Queue()

    def __call__(self, environ, start_response):
        """Answer a request."""
        path = environ["PATH_INFO"]
        if path == "/results":
            size = int(environ["CONTENT_LENGTH"])
            self.results.put(json.loads(environ["wsgi.input"].read(size)))
            start_response("204 No Content", [])
            return []
        if path == "/checks.js":
            start_response("200 OK", [("Content-Type", "text/javascript")])
            return [SCRIPT.encode()]
        if path != "/":
            return self.app(environ, start_response)

        def without_length(status, headers):
            start_response(
                status, [h for h in headers if h[0] != "Content-Length"]
            )

        [page] = self.app(environ, without_length)
        return [
            page.replace(
                b"<script", b'<script src="/checks.js"></script><script'
            )
        ]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Run all checks in one browser; return the result of each."""
    page = CheckedPage()
    results = {}
    with server.make_server("127.0.0.1", 0) as httpd:
        httpd.set_app(page)
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        browser = subprocess.Popen(
            [
                BROWSER,
                "--headless=new",
                "--no-first-run",
                "--disable-gpu",
                "--disable-background-networking",
                f"--user-data-dir={tmp_path_factory.mktemp('browser')}",
                f"http://127.0.0.1:{httpd.server_port}/",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            while len(results) < len(CHECKS):
                name, result = page.results.get(timeout=20)
                results[name] = result
        except queue.Empty:
            pass  # the checks without a result fail
        finally:
            browser.kill()
            browser.wait()
            httpd.shutdown()
            thread.join()
    return results


@pytest.mark.skipif(not BROWSER, reason="needs Chrome or Chromium")
@pytest.mark.parametrize("name", CHECKS)
def test_page(results, name):
    """The page behaves as the check of this name says."""
    assert results.get(name, "no result") == "ok"
