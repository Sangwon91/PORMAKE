"""What the tests in a real browser share: a page that runs its checks."""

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
needs_browser = pytest.mark.skipif(
    not BROWSER, reason="needs Chrome or Chromium"
)
# What takes longer than this many seconds hangs. Slow computers that run other
# tests at the same time need more than 20 s for some of the pictures.
PATIENCE = 120
# The 3D view draws nothing, or it draws without a graphics processor, so that
# the pictures are the same on every computer.
NO_DRAWING = ["--disable-gpu"]
DRAWING = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


class CheckedPage:
    """Serve the page with a script of checks added, and collect results.

    Without ``page``, the script is added to the page of PORMAKE. It finds the
    longest time to wait for something, in milliseconds, in ``PATIENCE``.
    """

    def __init__(self, script, *, page=None):
        self.script = Path(__file__).with_name(script).read_text("utf-8")
        self.names = re.findall(
            r"^  async (\w+)\(\w*\) \{$", self.script, re.MULTILINE
        )
        self.page = page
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
            patience = f"const PATIENCE = {1000 * PATIENCE}; "
            return [(patience + self.script).encode()]
        if path != "/":
            return self.app(environ, start_response)
        if self.page:
            start_response("200 OK", [("Content-Type", "text/html")])
            return [self.page]

        def without_length(status, headers):
            start_response(
                status, [h for h in headers if h[0] != "Content-Length"]
            )

        [page] = self.app(environ, without_length)
        script = b'<script type="module" src="/checks.js"></script><script'
        return [page.replace(b"<script", script)]

    def run(self, folder, flags, *, address="/"):
        """Run all checks in one browser; return the result of each.

        A check gives up what it waits for by itself. If no result comes even
        so, the run ends.
        """
        self.app = Application()
        results = {}
        with server.make_server("127.0.0.1", 0) as httpd:
            httpd.set_app(self)
            thread = threading.Thread(target=httpd.serve_forever)
            thread.start()
            browser = subprocess.Popen(
                [
                    BROWSER,
                    "--headless=new",
                    "--no-first-run",
                    "--disable-background-networking",
                    *flags,
                    f"--user-data-dir={folder}",
                    f"http://127.0.0.1:{httpd.server_port}{address}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                while len(results) < len(self.names):
                    name, result = self.results.get(timeout=2 * PATIENCE)
                    results[name] = result
            except queue.Empty:
                pass  # the checks without a result fail
            finally:
                browser.kill()
                browser.wait()
                httpd.shutdown()
                thread.join()
        return results
