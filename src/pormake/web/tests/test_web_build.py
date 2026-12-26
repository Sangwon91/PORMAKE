"""The command line and the web page as separate processes, over HTTP."""

import functools
import http.client
import io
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
import spglib
from ase.geometry import cell_to_cellpar

import pormake
from pormake.web import builds, server
from pormake.web.app import MAX_CONCURRENT_BUILDS

from .cif_tools import assert_same_file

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


@pytest.fixture(scope="module")
def address(layer_cache):
    """Serve the page, which finds hcb and sql, on a free port."""
    with (
        pytest.MonkeyPatch.context() as patch,
        server.make_server("127.0.0.1", 0) as httpd,
    ):
        patch.setenv("PORMAKE_CACHE_DIR", str(layer_cache))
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
    names = {}
    exec(compile(code, "code", "exec"), names)

    [path] = tmp_path.glob("*.cif")
    assert path.stem == result["title"] == "tbo-N10-mine-E41"
    assert_same_file(path.read_text(), result["cif"])
    atoms = names["framework"].atoms
    assert atoms.get_chemical_formula() == result["formula"]
    assert atoms.cell.cellpar() == pytest.approx(result["cell"], abs=1e-3)


def build(address, body):
    """Build over HTTP and return the result."""
    status, answer = ask(address, "POST", "/api/builds", body)
    assert status == 200, answer
    return json.loads(answer.splitlines()[-1])


def symmetry(cif):
    """Return the space group and the conventional cell of a CIF text."""
    atoms = ase.io.read(io.StringIO(cif), format="cif")
    data = spglib.get_symmetry_dataset(
        (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
        symprec=0.05,
    )
    return data.international, cell_to_cellpar(data.std_lattice)


RODS_AND_SHEETS = {
    # Zn2(dobdc), COD 1517474: R-3, 25.929 and 6.796.
    "MOF-74": (
        ("hcb", "Zn-MOF-74", "dobdc-ring"),
        "R-3",
        [25.929, 25.929, 6.796, 90, 90, 120],
    ),
    # Al(OH)(bdc), COD 4002106: Imma, 6.629, 16.740 and 12.817.
    "MIL-53": (
        ("sql", "Al-MIL-53", "phenylene"),
        "Imma",
        [6.629, 16.705, 13.291, 90, 90, 90],
    ),
    # Zn2(bdc)2(dabco), COD 7038645: 10.940 and 9.614.
    "pillared layers": (
        ("stack", "Zn2-bdc2", "dabco"),
        None,  # dabco lowers the symmetry
        [10.940, 10.940, 9.615, 90, 90, 90],
    ),
}


@pytest.mark.parametrize("name", RODS_AND_SHEETS)
def test_rods_and_sheets_give_the_published_crystals(layers, address, name):
    """Selecting the parts of a known material gives that material."""
    (net, node, edge), group, cell = RODS_AND_SHEETS[name]
    selection = {
        "topology": net,
        "nodes": {"0": node},
        "edges": {"0-0": edge},
    }
    result = build(address, selection)
    best = result["arrangements"][0]
    found, found_cell = symmetry(best["cif"])
    if group:
        assert found == group
        assert found_cell == pytest.approx(cell, abs=2e-3)
    else:
        assert best["cell"] == pytest.approx(cell, abs=2e-3)
    assert best["max_gap"] < 0.01
    assert 1.4 < best["max_joint_length"] < 2.1
    assert best["max_bend"] < 0.5
    assert not best["overlaps"]


def test_other_rods_and_linkers_can_be_combined(layers, address):
    """An ordinary linker of the database lengthens IRMOF-74."""
    result = build(
        address,
        {
            "topology": "hcb",
            "nodes": {"0": "Zn-IRMOF-74"},
            "edges": {"0-0": "E14"},
        },
    )
    best = result["arrangements"][0]
    assert best["n_atoms"] == 114
    assert best["max_bend"] < 1


def test_every_arrangement_can_be_judged_and_reproduced(
    layers, address, tmp_path, monkeypatch
):
    """The code gives the arrangement on the screen, not always the best."""
    selection = {"topology": "hcb", "nodes": {"0": "Zn-dobpdc"}}
    result = build(address, selection)
    both, one_hand = result["arrangements"]
    assert both["mirrored"] == ["Zn-dobpdc"]
    assert one_hand["mirrored"] == []
    [forbidden] = build(address, selection | {"mirror": "forbid"})[
        "arrangements"
    ]
    assert forbidden["mirrored"] == []
    assert forbidden["cell"] == pytest.approx(one_hand["cell"], abs=1e-3)

    monkeypatch.chdir(tmp_path)
    for number, shown in [(1, both), (2, one_hand), (1, forbidden)]:
        mirror = "forbid" if shown is forbidden else "auto"
        body = selection | {"arrangement": number, "mirror": mirror}
        code = json.loads(ask(address, "POST", "/api/code", body)[1])["code"]
        exec(compile(code, "code", "exec"), {})
        path = tmp_path / f"{shown['title']}.cif"
        assert_same_file(path.read_text(), shown["cif"])
        path.unlink()


def test_own_rod_gives_what_the_bundled_one_gives(layers, address, tmp_path):
    """A rod can leave PORMAKE and come back without a change."""
    path = tmp_path / "mine.xyz"
    pormake.load_periodic_block("Zn-MOF-74").write(path)
    selection = {
        "topology": "hcb",
        "nodes": {"0": "Zn-MOF-74"},
        "edges": {"0-0": "dobdc-ring"},
    }
    bundled = build(address, selection)
    own = build(
        address,
        selection
        | {
            "nodes": {"0": path.name},
            "uploads": {path.name: path.read_text()},
        },
    )
    assert own["title"] == "hcb-mine-dobdc-ring"
    assert symmetry(own["arrangements"][0]["cif"])[0] == "R-3"
    for one, other in zip(
        own["arrangements"], bundled["arrangements"], strict=True
    ):
        assert one["cell"] == pytest.approx(other["cell"], abs=1e-2)
        assert one["formula"] == other["formula"]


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
        builds, "build_or_pack", functools.partial(waiting_build, str(release))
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
        assert (
            ask(address, "POST", "/api/topologies", {"topology": "srs"})[0]
            == 200
        )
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
        builds,
        "build_or_pack",
        functools.partial(waiting_build, str(tmp_path / "no")),
    )
    body = json.dumps({"topology": "srs", "nodes": {"0": "N10"}})
    for _ in range(MAX_CONCURRENT_BUILDS * 2):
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
    # A visitor who asks for more than fits on the way, and reads nothing.
    setup = server._RequestHandler.setup

    def set_up_with_little_room(handler):
        handler.request.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024)
        setup(handler)

    monkeypatch.setattr(
        server._RequestHandler, "setup", set_up_with_little_room
    )
    with socket.socket() as deaf:
        deaf.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
        deaf.connect(address)
        deaf.sendall(b"GET /static/app.js HTTP/1.1\r\nHost: localhost\r\n\r\n")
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
    if sys.platform == "win32":
        # Ctrl+C would end the tests, too. Ctrl+Break can be for one program.
        interrupt = signal.CTRL_BREAK_EVENT
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        interrupt = signal.SIGINT
        # A shell starts background jobs with SIGINT ignored, and so would
        # the server if the tests themselves run as one.
        options = {
            "preexec_fn": lambda: signal.signal(interrupt, signal.SIG_DFL)
        }
    process = subprocess.Popen(
        [sys.executable, "-m", "pormake", "web", "--no-browser", "--port=0"],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **options,
    )
    try:
        match = re.search(
            r"http://127\.0\.0\.1:(\d+)/", process.stdout.readline()
        )
        status, body = ask(("127.0.0.1", int(match[1])), "GET", "/")
        assert status == 200
        assert b"<title>PORMAKE</title>" in body
        process.send_signal(interrupt)
        _, errors = process.communicate(timeout=30)
    finally:
        process.kill()
    assert (process.returncode, errors) == (0, "")
