"""What the tests in a real browser share: a page that runs its checks.

They run in Chrome or Chromium. The environment variable
``PORMAKE_TEST_BROWSER`` names the program of another browser: Firefox, or the
``pw_run.sh`` of the WebKit that Playwright downloads.
"""

import contextlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import warnings
from pathlib import Path

import pytest

from pormake.web import server
from pormake.web.app import Application

OTHER = os.environ.get("PORMAKE_TEST_BROWSER")
# A wrong name of another browser is a mistake, not a reason to skip the tests.
BROWSER = OTHER or next(
    filter(
        None,
        map(
            shutil.which,
            [
                "google-chrome",
                "chromium",
                "chromium-browser",
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "C:/Program Files/Google/Chrome/Application/chrome.exe",
            ],
        ),
    ),
    None,
)
# What takes longer than this many seconds hangs. Slow computers that run other
# tests at the same time need more than 20 s for some of the pictures.
PATIENCE = 120
# What the browser writes while it runs, in the folder of its settings.
LOG = "browser.log"
# What Chrome writes about each connection, one event per line.
NETWORK_LOG = "network.json"
# The 3D view draws nothing, or it draws without a graphics processor, so that
# the pictures are the same on every computer.
NO_DRAWING = ["--disable-gpu"]
DRAWING = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
# Settings with which Firefox opens nothing but the page.
QUIET = [
    ("app.update.auto", "false"),
    ("browser.aboutwelcome.enabled", "false"),
    ("browser.shell.checkDefaultBrowser", "false"),
    ("datareporting.policy.dataSubmissionEnabled", "false"),
    ("network.captive-portal-service.enabled", "false"),
    ("network.connectivity-service.enabled", "false"),
]


def in_one_browser(name):
    """Mark tests that need the results of one browser.

    They run in one process, and in one part if the tests are split. Every other
    process would open the browser again and wait minutes for the same results.
    """
    needs_browser = pytest.mark.skipif(
        not BROWSER, reason="needs Chrome or Chromium"
    )
    together = pytest.mark.xdist_group(f"browser: {name}")
    return lambda test: needs_browser(together(test))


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
        self.asked = []
        self.reached = threading.Event()

    def __call__(self, environ, start_response):
        """Answer a request."""
        path = environ["PATH_INFO"]
        self.asked.append(path)
        self.reached.set()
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
        so, the run ends, and the checks that are left say what the browser did.
        A check that failed also says which files Chrome did not get, and why.
        """
        self.app = Application()
        self.asked.clear()
        self.reached.clear()
        with server.make_server("127.0.0.1", 0) as httpd:
            httpd.set_app(self)
            thread = threading.Thread(target=httpd.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{httpd.server_port}{address}"
            try:
                with self._open_page(url, folder, flags) as (browser, folder):
                    return self._collect(browser, folder)
            finally:
                httpd.shutdown()
                thread.join()

    @contextlib.contextmanager
    def _open_page(self, url, folder, flags):
        """Yield a browser and its folder; open it again if it asks for nothing.

        The network service of Chrome can crash at the start on Windows, and
        the page never comes. No check has begun then, so none that failed is
        repeated. The warning tells how often this happens.
        """
        with _open(url, folder, flags) as browser:
            if self.reached.wait(PATIENCE):
                yield browser, folder
                return
        warnings.warn(
            "The browser asked for nothing and is opened again."
            + _last_words(folder),
            stacklevel=2,
        )
        again = Path(folder, "again")
        again.mkdir()
        with _open(url, again, flags) as browser:
            yield browser, again

    def _collect(self, browser, folder):
        """Return the result of each check in a browser."""
        results = {}
        try:
            while len(results) < len(self.names):
                name, result = self.results.get(timeout=2 * PATIENCE)
                if result != "ok":
                    result += _lost_files(folder)
                results[name] = result
        except queue.Empty:
            left = [n for n in self.names if n not in results]
            silence = self._describe_silence(browser, left[0])
            results |= dict.fromkeys(left, silence)
            results[left[0]] += _last_words(folder)
        return results

    def _describe_silence(self, browser, check):
        """Say what a browser did that stopped in the check of this name."""
        code = None if browser is None else browser.poll()
        state = "is open" if code is None else f"has ended with code {code}"
        last = ", ".join(self.asked[-5:]) or "nothing"
        return (
            f"no result: the browser {state} and stopped in {check}. It sent "
            f"{len(self.asked)} requests, the last ones for {last}"
        )


def _last_words(folder, n_lines=8):
    """Return what a browser wrote last, or nothing if it wrote nothing.

    What it wrote several times is shown once. Chrome puts processes and times
    in brackets in front of a message.
    """
    log = Path(folder, LOG)
    if not log.exists():
        return ""
    lines = log.read_text("utf-8", errors="replace").splitlines()
    last = {line.split("] ", 1)[-1]: line for line in lines}
    shown = [line for text, line in last.items() if text][-n_lines:]
    return "".join(f"\n{line[:300]}" for line in shown)


def _lost_files(folder):
    """Return the files that Chrome did not get until now, with its reasons.

    The page only learns that a file is missing. The first line of the log says
    which number means which error.
    """
    log = Path(folder, NETWORK_LOG)
    if not log.exists():
        return ""
    names, files, lost = {}, {}, {}
    with log.open(encoding="utf-8", errors="replace") as events:
        for event in events:
            if found := re.search(r'"netError":(\{[^}]*\})', event):
                names = {n: name for name, n in json.loads(found[1]).items()}
            if not (source := re.search(r'"source":\{"id":(\d+)', event)):
                continue
            if url := re.search(r'"url":"(http://127[^"]*)"', event):
                files[source[1]] = url[1]
            error = re.search(r'"net_error":(-\d+)', event)
            if error and source[1] in files:
                number = int(error[1])
                reason = names.get(number, number)
                lost[f"\n{files[source[1]]}: {reason}"] = None
    return "".join(lost)


@contextlib.contextmanager
def _open(url, folder, flags):
    """Show a page in the browser, without a window, as long as it is needed.

    Yields the process, or ``None`` if another one started it.

    ``flags`` are those of Chrome. The other browsers draw with the graphics
    processor if there is one.
    """
    name = Path(BROWSER).name.lower()
    if name == "pw_run.sh":
        with _open_webkit(url, folder):
            yield None
        return
    if "firefox" in name:
        settings = [f'user_pref("{key}", {value});' for key, value in QUIET]
        Path(folder, "user.js").write_text("\n".join(settings), "utf-8")
        options = ["--headless", "--no-remote", "--profile", str(folder)]
    else:
        options = ["--headless=new", "--no-first-run", *flags]
        options += ["--disable-background-networking"]
        # Messages of the page, and of processes that end by themselves.
        options += ["--enable-logging=stderr"]
        options += [f"--log-net-log={Path(folder, NETWORK_LOG)}"]
        options += [f"--user-data-dir={folder}"]
    with Path(folder, LOG).open("wb") as log:
        browser = subprocess.Popen(
            [BROWSER, *options, url], stdout=subprocess.DEVNULL, stderr=log
        )
    try:
        yield browser
    finally:
        browser.kill()
        browser.wait()


@contextlib.contextmanager
def _open_webkit(url, folder):
    """Do the same with the WebKit of Playwright, which takes no address.

    It reads orders from file 3, writes what happens to file 4, and ends when
    nobody can give orders any more.
    """
    (orders, own_orders), (own_news, news) = os.pipe(), os.pipe()
    options = ["--inspector-pipe", "--headless", "--no-startup-window"]
    options += [f"--user-data-dir={folder}"]
    connect = f'exec "$0" "$@" 3<&{orders} 4>&{news}'
    browser = subprocess.Popen(
        ["bash", "-c", connect, BROWSER, *options],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        pass_fds=[orders, news],
    )
    os.close(orders)
    os.close(news)
    to_it, from_it = os.fdopen(own_orders, "wb", 0), os.fdopen(own_news, "rb")
    with to_it, from_it:
        thread = threading.Thread(target=_steer, args=(to_it, from_it, url))
        thread.start()
        try:
            yield
        finally:
            to_it.close()
            browser.wait()
            thread.join()


def _steer(orders, news, url):
    """Open a page by the messages with which Playwright steers its WebKit."""

    def order(method, **more):
        message = {"id": 1, "method": method, "params": {}} | more
        orders.write(json.dumps(message).encode() + b"\0")

    order("Playwright.enable")
    order("Playwright.createContext")
    rest = b""
    while new := news.read1():
        *messages, rest = (rest + new).split(b"\0")
        for message in map(json.loads, messages):
            made = message.get("result", {})
            if "browserContextId" in made:
                order("Playwright.createPage", params=made)
            elif "pageProxyId" in made:
                order("Playwright.navigate", params=made | {"url": url})
            elif message.get("method") == "Target.targetCreated":
                # Every process that shows the page waits until it may start.
                target = message["params"]["targetInfo"]["targetId"]
                page = message["pageProxyId"]
                order(
                    "Target.resume",
                    params={"targetId": target},
                    pageProxyId=page,
                )
