"""The pictures of the 3D view, checked by numbers in a real browser.

``render_checks.js`` holds the checks. They use small pictures and the
software renderer of Chrome, so that they give the same on every computer.
"""

import json
import queue
import re
import subprocess
import threading
from pathlib import Path

import pytest
from test_web_page import BROWSER

from pormake.web import server
from pormake.web.app import Application

SCRIPT = Path(__file__).with_name("render_checks.js").read_text("utf-8")
CHECKS = re.findall(r"^  async (\w+)\(\) \{$", SCRIPT, re.MULTILINE)
PAGE = b"""<!DOCTYPE html><title>Checks</title>
<link rel="stylesheet" href="/static/viewer.css">
<script type="module" src="/checks.js"></script>
<main></main>"""


class CheckedView:
    """Serve an empty page that runs the checks, and collect results."""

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
        if path == "/":
            start_response("200 OK", [("Content-Type", "text/html")])
            return [PAGE]
        return self.app(environ, start_response)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Run all checks in one browser; return the result of each."""
    page = CheckedView()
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
                "--disable-background-networking",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                f"--user-data-dir={tmp_path_factory.mktemp('browser')}",
                f"http://127.0.0.1:{httpd.server_port}/",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            while len(results) < len(CHECKS):
                name, result = page.results.get(timeout=60)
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
def test_view(results, name):
    """The view draws what the check of this name says."""
    assert results.get(name, "no result") == "ok"
