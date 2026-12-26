"""The page as a program of its own: what is left when it ends."""

import contextlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from pormake.web import server

#: Enough combinations to be still at work when the signal comes.
ORDER = {
    "topology": "pcu",
    "nodes": {"0": ["N16"]},
    "edges": {"0-0": [f"E{i}" for i in range(1, 30)]},
}
# Windows ends a program at once instead of telling it, except by Ctrl+C, which would
# end the tests, too, and Ctrl+Break, which can be for one group of programs.
SIGNALS = (
    {"SIGBREAK": "CTRL_BREAK_EVENT"}
    if sys.platform == "win32"
    else {name: name for name in ("SIGINT", "SIGTERM", "SIGHUP")}
)
OWN_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


@pytest.fixture
def heeded_signals():
    """Let programs that a test starts notice the signals.

    What a shell runs in the background ignores Ctrl+C, and so does all that
    is started from there.
    """
    before = {
        name: signal.signal(getattr(signal, name), signal.default_int_handler)
        for name in SIGNALS
    }
    yield
    for name, handler in before.items():
        signal.signal(getattr(signal, name), handler)


@pytest.mark.parametrize("name", SIGNALS)
@pytest.mark.usefixtures("heeded_signals")
def test_nothing_is_left_on_the_disk(tmp_path, name):
    """Whoever stops the page or closes its terminal gets the room back."""
    process = subprocess.Popen(
        [sys.executable, "-m", "pormake", "web", "--no-browser", "--port", "0"],
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ | {"TMPDIR": str(tmp_path), "PORMAKE_OFFLINE": "1"},
        creationflags=OWN_GROUP,
    )
    try:
        # A signal that comes before is that of a program that has no files.
        port = process.stdout.readline().split(":")[-1].strip(" /\n")
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        headers = {"Content-Type": "application/json", "X-Pormake": "1"}
        connection.request("POST", "/api/batches", json.dumps(ORDER), headers)
        assert connection.getresponse().status == 200
        connection.close()
        deadline = time.monotonic() + 60
        while not list(tmp_path.glob("pormake-*/*.json")):
            assert time.monotonic() < deadline, "no structure was built"
            time.sleep(0.05)

        process.send_signal(getattr(signal, SIGNALS[name]))
        assert process.wait(timeout=60) == 0
        assert not list(tmp_path.glob("pormake-*"))
    finally:
        process.kill()
        process.communicate()


def test_a_browser_can_ask_for_many_files_at_once():
    """Connections wait while the computer is busy. None of them is lost."""
    with (
        server.make_server("127.0.0.1", 0) as page,
        contextlib.ExitStack() as opened,
    ):
        # Nobody accepts them yet.
        for _ in range(40):
            opened.enter_context(
                socket.create_connection(page.server_address, timeout=5)
            )


class Echo:
    """Answer every request with its path, or in pieces where that is asked for."""

    def __call__(self, environ, start_response):
        path = environ["PATH_INFO"].encode()
        if path == b"/pieces":
            start_response("200 OK", [])
            return iter([b"/pie", b"ces"])
        start_response("200 OK", [("Content-Length", str(len(path)))])
        return [path]

    def close(self):
        """There is nothing to clean up."""


@pytest.fixture
def echo():
    """Return the address of a server that is simpler than the page."""
    with server._Server("127.0.0.1", 0, Echo()) as running:
        threading.Thread(target=running.serve_forever, daemon=True).start()
        yield running.server_address
        running.shutdown()


HOST = "Host: localhost\r\n"
SECOND = f"GET /second HTTP/1.1\r\n{HOST}\r\n"
#: Requests, and whether another one is answered on the same connection.
KEPT = {
    "a file": (f"GET /first HTTP/1.1\r\n{HOST}\r\n", True),
    "the last one": (
        f"GET /first HTTP/1.1\r\n{HOST}Connection: close\r\n\r\n",
        False,
    ),
    "an old client": (
        f"GET /first HTTP/1.0\r\n{HOST}Connection: keep-alive\r\n\r\n",
        False,
    ),
    "no known end": (f"GET /pieces HTTP/1.1\r\n{HOST}\r\n", False),
    # The second request is the body of the first one here, which nobody reads.
    "a body": (
        f"GET /first HTTP/1.1\r\n{HOST}Content-Length: {len(SECOND)}\r\n\r\n",
        False,
    ),
    "a body in pieces": (
        f"GET /first HTTP/1.1\r\n{HOST}Transfer-Encoding: chunked\r\n\r\n",
        False,
    ),
    "a refused upload": (
        f"POST /first HTTP/1.1\r\n{HOST}Content-Length: {len(SECOND)}\r\n\r\n",
        False,
    ),
}


@pytest.mark.parametrize("name", KEPT)
def test_connections_stay_open_where_that_is_safe(echo, name):
    """A connection answers more requests if it is clear where each one ends."""
    first, is_kept = KEPT[name]
    with socket.create_connection(echo, timeout=10) as connection:
        connection.sendall((first + SECOND).encode())
        connection.shutdown(socket.SHUT_WR)
        with connection.makefile("rb") as answers:
            answer = answers.read()
    assert answer.count(b"HTTP/1.1 200 OK\r\n") == 1 + is_kept
    assert (b"\r\nConnection: close\r\n" in answer) == (not is_kept)
    assert (b"/second" in answer) == is_kept
    assert (b"/first" in answer) == (name != "no known end")


def test_all_files_of_a_page_need_one_connection():
    """Each new one is another chance to be refused."""
    with server.make_server("127.0.0.1", 0) as page:
        threading.Thread(target=page.serve_forever, daemon=True).start()
        connection = http.client.HTTPConnection(
            *page.server_address, timeout=10
        )
        connection.connect()
        used = connection.sock
        for path in (
            "/",
            "/static/app.js",
            "/static/none.js",
            "/static/app.js",
        ):
            connection.request("GET", path)
            answer = connection.getresponse()
            assert answer.read()
            assert connection.sock is used
        connection.close()
        page.shutdown()


def test_connections_kept_open_leave_room_for_others(echo):
    """Those who only read the page do not keep others away from it."""
    with contextlib.ExitStack() as opened:
        for _ in range(server.MAX_CONNECTIONS + 1):
            connection = opened.enter_context(
                socket.create_connection(echo, timeout=10)
            )
            connection.sendall(SECOND.encode())
            assert connection.recv(1) == b"H"


def test_a_connection_is_not_kept_for_long(echo, monkeypatch):
    monkeypatch.setattr(server, "_KEPT_SECONDS", 0.1)
    with socket.create_connection(echo, timeout=10) as connection:
        connection.sendall(SECOND.encode())
        with connection.makefile("rb") as answers:
            assert answers.read().endswith(b"/second")
