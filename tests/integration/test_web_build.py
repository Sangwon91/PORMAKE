"""The command line and the web page as separate processes, over HTTP."""

import functools
import http.client
import json
import multiprocessing
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import ase.io
import pytest

from pormake.web import builds, server

HKUST1 = {
    "topology": "tbo",
    "nodes": {"0": "N10", "1": "mine.xyz"},
    "edges": {"0-1": "E41"},
}

HEADERS = {"Content-Type": "application/json", "X-Pormake": "1"}


def ask(address, method, path, body=None):
    """Send a request over the network; return status and body."""
    connection = http.client.HTTPConnection(*address, timeout=60)
    try:
        connection.request(
            method,
            path,
            body=body and json.dumps(body),
            headers=HEADERS,
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@pytest.fixture
def address():
    """Serve the page in this process on a free port."""
    with server.make_server("127.0.0.1", 0) as httpd:
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        yield httpd.server_address
        httpd.shutdown()
        thread.join()


def test_python_code_builds_what_the_page_builds(
    address, database, tmp_path, monkeypatch
):
    """The code on the page is the bridge to the API, so it has to be right."""
    own_block = (database.bb_dir / "N409.xyz").read_text()
    request = HKUST1 | {"uploads": {"mine.xyz": own_block}}
    status, body = ask(address, "POST", "/api/builds", request)
    assert status == 200
    result = json.loads(body.splitlines()[-1])
    assert result["n_atoms"] == 1200

    code = json.loads(ask(address, "POST", "/api/code", HKUST1)[1])["code"]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mine.xyz").write_text(own_block)
    exec(compile(code, "code", "exec"), {})

    [path] = tmp_path.glob("*.cif")
    assert path.stem == result["title"] == "tbo-N10-mine-E41"
    atoms = ase.io.read(path)
    assert atoms.get_chemical_formula() == result["formula"]
    assert atoms.cell.cellpar() == pytest.approx(result["cell"], abs=0.1)


def waiting_build(release, *args):
    """Stand in for a build that lasts until the test allows it to end."""
    for _ in range(600):
        if Path(release).exists():
            break
        time.sleep(0.05)
    raise RuntimeError("done waiting")


def test_server_answers_while_a_build_runs(address, monkeypatch, tmp_path):
    """A long build does not freeze the page."""
    release = tmp_path / "release"
    monkeypatch.setattr(
        builds, "build", functools.partial(waiting_build, str(release))
    )
    selection = {"topology": "srs", "nodes": {"0": "N10"}}
    answers = []
    thread = threading.Thread(
        target=lambda: answers.append(
            ask(address, "POST", "/api/builds", selection)
        )
    )
    thread.start()
    try:
        while not multiprocessing.active_children():
            assert thread.is_alive()
            time.sleep(0.01)
        assert ask(address, "GET", "/api/topologies/srs")[0] == 200
        assert answers == []
    finally:
        release.touch()
        thread.join()
    assert b"done waiting" in answers[0][1]


def test_cancelled_builds_do_not_stand_in_the_way(
    address, monkeypatch, tmp_path
):
    """Whoever cancels a build can start the next one at once."""
    monkeypatch.setattr(
        builds, "build", functools.partial(waiting_build, str(tmp_path / "no"))
    )
    body = json.dumps({"topology": "srs", "nodes": {"0": "N10"}})
    for _ in range(builds.MAX_CONCURRENT_BUILDS * 2):
        connection = http.client.HTTPConnection(*address, timeout=60)
        connection.request("POST", "/api/builds", body, HEADERS)
        response = connection.getresponse()
        assert response.status == 200
        response.close()
        connection.close()

    deadline = time.monotonic() + 5
    while multiprocessing.active_children():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_lost_connections_are_no_errors(address, monkeypatch, capsys):
    """Browsers open connections in advance and drop them as they like."""
    monkeypatch.setattr(server._RequestHandler, "timeout", 0.1)
    # Resets the connection when it is closed.
    abort = struct.pack("ii", 1, 0)
    for data in (b"", b"GET / HT", b"GET / HTTP/1.1\r\nHost: localhost\r\n"):
        dropped = socket.create_connection(address)
        dropped.sendall(data)
        dropped.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, abort)
        dropped.close()
        with socket.create_connection(address, timeout=10) as idle:
            idle.sendall(data)
            assert idle.recv(1) == b""
    # A visitor who asks for much and reads nothing.
    with socket.socket() as deaf:
        deaf.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
        deaf.connect(address)
        deaf.sendall(
            b"GET /static/vendor/3Dmol.es6-min.js HTTP/1.1\r\n"
            b"Host: localhost\r\n\r\n"
        )
        time.sleep(0.5)
    assert capsys.readouterr().err == ""


def test_number_of_connections_is_limited(address, monkeypatch):
    """Silent connections cannot use up the threads of the computer."""
    idle = []
    try:
        for _ in range(server.MAX_CONNECTIONS):
            idle.append(socket.create_connection(address, timeout=10))
        with socket.create_connection(address, timeout=10) as refused:
            assert refused.recv(1) == b""
    finally:
        for connection in idle:
            connection.close()
    deadline = time.monotonic() + 5
    while True:
        try:
            assert ask(address, "GET", "/")[0] == 200
            break
        except OSError:
            assert time.monotonic() < deadline
            time.sleep(0.01)


def test_build_command(tmp_path):
    """``python -m pormake build`` works in a process of its own."""
    command = "build tbo --node 0=N10 --node 1=N409 --output HKUST-1.cif"
    done = subprocess.run(
        [sys.executable, "-m", "pormake", *command.split()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (done.returncode, done.stderr) == (0, "")
    assert "atoms: 624 (C288H96Cu48O192)" in done.stdout
    assert len(ase.io.read(tmp_path / "HKUST-1.cif")) == 624
    assert len(list(tmp_path.iterdir())) == 1


def test_web_command_serves_until_interrupted(tmp_path):
    """``pormake web`` prints its address and ends cleanly on Ctrl+C."""
    process = subprocess.Popen(
        [sys.executable, "-m", "pormake", "web", "--no-browser", "--port=0"],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        # A shell starts background jobs with SIGINT ignored, and so would
        # the server if the tests themselves run as one.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )
    try:
        match = re.search(
            r"http://127\.0\.0\.1:(\d+)/", process.stdout.readline()
        )
        status, body = ask(("127.0.0.1", int(match[1])), "GET", "/")
        assert status == 200
        assert b"<title>PORMAKE</title>" in body
        process.send_signal(signal.SIGINT)
        _, errors = process.communicate(timeout=30)
    finally:
        process.kill()
    assert (process.returncode, errors) == (0, "")
