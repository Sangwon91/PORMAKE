"""The page as a program of its own: what is left when it ends."""

import contextlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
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
