"""Every address of the web page, called as a WSGI application."""

import contextlib
import functools
import io
import itertools
import json
import multiprocessing
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from wsgiref.util import setup_testing_defaults
from wsgiref.validate import validator

import ase.io
import pytest

import pormake
from pormake.log import logger
from pormake.web import builds, catalog, server
from pormake.web.app import MAX_BODY_BYTES, STATIC_FILES, Application
from pormake.web.selection import SelectionError

BBS = Path(pormake.__file__).parent / "database" / "bbs"
N10 = (BBS / "N10.xyz").read_text()
# One layer in the format of RCSR.
HCB = """start
1
hcb
0
0
0
0
p6mm
P6/mmm 191
1.7 1.7 10 90 90 120
1
V1 3
0.333 0.667 0
1/3,2/3,0
3 6 9 19
6^3
start
-1
"""
HKUST1 = {"topology": "tbo", "nodes": {"0": "N10", "1": "N409"}}


class Answer:
    """A response. Streamed bodies are read on demand, others at once."""

    def __init__(self, status, headers, body):
        self.status = int(status.split()[0])
        self.headers = dict(headers)
        self.body = body
        if "Content-Length" in self.headers:
            assert len(self.data) == int(self.headers["Content-Length"])

    @functools.cached_property
    def data(self):
        """bytes: The whole body."""
        with contextlib.closing(self.body):
            return b"".join(self.body)

    @property
    def json(self):
        """The body as one JSON document."""
        return json.loads(self.data)

    @property
    def lines(self):
        """list: The JSON documents of a streamed answer."""
        return [json.loads(x) for x in self.data.splitlines() if x.strip()]


class Client:
    """Call an application the way a WSGI server does."""

    def __init__(self, app):
        self.app = app
        self.call = validator(app)  # also checks the WSGI protocol

    def request(self, method, path, body=None, **environ):
        """Send a request; ``environ`` overrides what a browser sends."""
        environ = {
            "REQUEST_METHOD": method,
            "SCRIPT_NAME": "",
            "PATH_INFO": urllib.parse.unquote(path, "latin-1"),
            "QUERY_STRING": "",
            "HTTP_HOST": "127.0.0.1:8357",
            "HTTP_X_PORMAKE": "1",
            **environ,
        }
        if body is not None:
            data = (
                body if isinstance(body, bytes) else json.dumps(body).encode()
            )
            environ.setdefault("CONTENT_TYPE", "application/json")
            environ.setdefault("CONTENT_LENGTH", str(len(data)))
            environ["wsgi.input"] = io.BytesIO(data)
        setup_testing_defaults(environ)
        started = []
        chunks = self.call(environ, lambda *args: started.append(args[:2]))
        return Answer(*started[0], chunks)

    def get(self, path, **environ):
        """Send a GET request."""
        return self.request("GET", path, **environ)

    def post(self, path, body, **environ):
        """Send a POST request with a JSON body."""
        return self.request("POST", path, body, **environ)


@pytest.fixture(scope="module")
def client(database):
    """Share one application, as loaded nets are kept in it."""
    return Client(Application(database))


def assert_refused(answer, status, *words):
    """Check for an error status with a sentence that contains ``words``."""
    assert answer.status == status
    message = answer.json["error"]
    for word in words:
        assert word in message


# The page and its files


def test_page_and_every_file_it_names_are_served(client):
    """The page works offline: all it loads is served from here."""
    page = client.get("/")
    assert page.status == 200
    assert page.headers["Content-Type"] == "text/html; charset=utf-8"
    names = re.findall(r'(?:src|href)="([^"]+)"', page.data.decode())
    assert len(names) == 3
    for name in names:
        assert client.get(name).status == 200, name


@pytest.mark.parametrize("name", STATIC_FILES)
def test_files_are_served_with_their_type(client, name):
    """Browsers refuse scripts and styles of a wrong type."""
    answer = client.get(f"/static/{name}")
    assert answer.status == 200
    assert answer.headers["Content-Type"] == STATIC_FILES[name]
    assert answer.data


@pytest.mark.parametrize(
    "name",
    ["nope.js", "../app.py", "%2e%2e/app.py", "/etc/passwd", "index.html"],
)
def test_no_other_file_is_reachable(client, name):
    """Only the listed files can be read."""
    assert_refused(client.get(f"/static/{name}"), 404)


def test_scripts_from_elsewhere_cannot_run(client):
    """The content security policy backs up the escaping in the page."""
    policy = client.get("/").headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy
    assert "script-src 'self';" in policy
    assert "unsafe" not in policy


# Starting the server


class StubServer(contextlib.nullcontext):
    """Stand in for a server, so that no test listens on the network."""

    server_port = 8357

    def __init__(self, host, port):
        super().__init__(self)
        self.server_address = (host, port)

    def serve_forever(self):
        """Stop at once, as if Ctrl+C had been pressed."""
        raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("host", "url", "warns"),
    [
        ("127.0.0.1", "http://127.0.0.1:8357/", False),
        ("::1", "http://[::1]:8357/", False),
        ("0.0.0.0", "http://localhost:8357/", True),
        ("192.168.1.5", "http://192.168.1.5:8357/", True),
    ],
)
def test_start_opens_the_page_and_warns_about_the_network(
    monkeypatch, capsys, host, url, warns
):
    """Being reachable by others is possible, but never by accident."""
    opened = []
    monkeypatch.setattr(server, "make_server", StubServer)
    monkeypatch.setattr(server.webbrowser, "open", opened.append)

    server.serve(host, 8357)
    assert opened == [url]
    server.serve(host, 8357, open_browser=False)
    assert opened == [url]

    out, err = capsys.readouterr()
    assert url in out
    assert ("There is no login" in err) == warns


# Who may ask


def concrete_paths(app):
    """Return method and an example path of everything that is served."""
    return [(m, re.sub(r"\(.*?\)", "tbo", p)) for m, p, _ in app.routes]


def test_foreign_host_is_refused_everywhere(client):
    """A web site cannot reach the page through its own name."""
    for method, path in concrete_paths(client.app):
        for host in ("evil.example", "127.0.0.1.evil.example:8357", ""):
            answer = client.request(method, path, HTTP_HOST=host)
            assert_refused(answer, 421, "not served under that name")


@pytest.mark.parametrize(
    "host",
    ["localhost", "LOCALHOST:8357", "127.0.0.1", "[::1]:8357", "10.0.0.7"],
)
def test_addresses_of_this_computer_are_accepted(client, host):
    """An IP address cannot be rebound, whichever interface it belongs to."""
    assert client.get("/", HTTP_HOST=host).status == 200


def test_host_name_is_accepted_when_it_was_asked_for(database):
    """``--host NAME`` lets the page be opened under that name."""
    named = Client(Application(database, hosts=["Lab.example"]))
    assert named.get("/", HTTP_HOST="lab.example:80").status == 200
    assert named.get("/", HTTP_HOST="other.example").status == 421


@pytest.mark.parametrize(
    "marks",
    [
        {"HTTP_SEC_FETCH_SITE": "cross-site"},
        # Another port of this computer is another site for us.
        {"HTTP_SEC_FETCH_SITE": "same-site"},
        {"HTTP_ORIGIN": "https://evil.example"},
        {"HTTP_ORIGIN": "http://127.0.0.1:3000"},
        {"HTTP_ORIGIN": "null"},
    ],
)
def test_requests_of_other_sites_are_refused_everywhere(client, marks):
    """No other site can use the interface through a visitor's browser."""
    routes = [r for r in concrete_paths(client.app) if "/api/" in r[1]]
    assert len(routes) == 9
    for method, path in routes:
        answer = client.request(method, path, **marks)
        assert_refused(answer, 403, "other web sites")


def test_requests_without_the_mark_of_the_page_are_refused(client):
    """Over plain HTTP a browser does not say which site a request is from.

    A site cannot add a header of its own without asking this server first,
    which refuses. The page itself needs none, so that links to it work.
    """
    for method, path in concrete_paths(client.app):
        if "/api/" in path:
            answer = client.request(method, path, HTTP_X_PORMAKE="")
            assert_refused(answer, 403, "X-Pormake")
    asking = client.request("OPTIONS", "/api/topologies")
    assert asking.status == 405
    assert not any("Access-Control" in name for name in asking.headers)
    assert client.get("/", HTTP_X_PORMAKE="").status == 200


def test_own_requests_pass_the_check(client):
    """The marks that the page itself sends are fine."""
    answer = client.post(
        "/api/code",
        HKUST1,
        HTTP_ORIGIN="http://127.0.0.1:8357",
        HTTP_SEC_FETCH_SITE="same-origin",
    )
    assert answer.status == 200


def test_page_can_be_opened_from_a_link_elsewhere(client):
    """A shared address may be followed from a mail or a wiki."""
    assert client.get("/", HTTP_SEC_FETCH_SITE="cross-site").status == 200


# Malformed requests


def test_form_posts_are_refused(client):
    """Forms can be sent across sites without asking, JSON cannot."""
    answer = client.post("/api/builds", HKUST1, CONTENT_TYPE="text/plain")
    assert_refused(answer, 415)


def test_large_bodies_are_refused_unread(client):
    """The announced size is enough to refuse."""
    size = str(MAX_BODY_BYTES + 1)
    assert_refused(
        client.post("/api/builds", b"{}", CONTENT_LENGTH=size), 413, "KB"
    )
    assert_refused(client.post("/api/builds", b"{}", CONTENT_LENGTH=""), 411)


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"{",
        b"\xff",
        b"[]",
        b"[" * 100_000,
        {},
        {"topology": 1},
        {"topology": "tbo", "nodes": []},
        {"topology": "tbo", "nodes": {"0": 1}},
        {"topology": "tbo", "nodes": {"x": "N10"}},
        {"topology": "tbo", "edges": {"0": "E41"}},
        {"topology": "tbo", "supercell": "0"},
        {"topology": "\ud800"},
        {**HKUST1, "uploads": []},
    ],
)
def test_malformed_selections_are_refused(client, body):
    """Whatever is sent, the answer is an explanation and not a crash."""
    answer = client.post("/api/builds", body)
    assert answer.status == 400
    assert answer.json["error"]


def test_body_that_does_not_arrive_is_no_error_of_ours(client, caplog):
    """A visitor who loses the connection leaves no traceback."""

    class LostConnection(io.BytesIO):
        """Input of a client that went silent."""

        def read(self, size=-1):
            """Give up, as the socket does."""
            raise TimeoutError("timed out")

    environ = {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": "/api/code",
        "HTTP_HOST": "localhost",
        "HTTP_X_PORMAKE": "1",
        "CONTENT_TYPE": "application/json",
        "CONTENT_LENGTH": "10",
        "wsgi.input": LostConnection(),
    }
    started = []
    client.app(environ, lambda *args: started.append(args))
    assert started[0][0].startswith("408")
    assert caplog.text == ""


def test_unknown_addresses_and_methods_are_refused(client):
    """Wrong addresses and wrong methods are told apart."""
    assert_refused(client.get("/nope"), 404)
    assert_refused(client.get("/api/builds"), 405, "POST")
    assert_refused(client.request("DELETE", "/api/topologies/tbo"), 405, "GET")


def test_unexpected_errors_reveal_nothing(client, monkeypatch, caplog):
    """Details go to the terminal, not to the visitor."""

    def crash(name):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(client.app._catalog, "topology", crash)
    answer = client.get("/api/topologies/tbo")
    assert_refused(answer, 500, "terminal")
    assert "secret detail" not in answer.data.decode()
    assert "secret detail" in caplog.text


# Nets


def test_nets_are_listed(client, database):
    """The list is that of the database."""
    names = client.get("/api/topologies").json["names"]
    assert names == database.topology_list


def test_rcsr_nets_are_listed_from_the_cache(monkeypatch, tmp_path):
    """Nets that RCSR adds to the bundled ones are offered, too."""
    for name in ("3dall.txt", "1dall.txt"):
        (tmp_path / name).write_text("start\n-1\n")
    (tmp_path / "2dall.txt").write_text(HCB)
    monkeypatch.setenv("PORMAKE_CACHE_DIR", str(tmp_path))
    client = Client(Application())
    answer = client.get("/api/rcsr-topologies").json
    assert answer == {"names": ["hcb"], "warnings": []}


def test_missing_rcsr_data_is_explained(client, caplog):
    """The visitor learns what matters, the terminal shows the directory."""
    cache = os.environ["PORMAKE_CACHE_DIR"]
    for path in ("rcsr-topologies", "topologies/hcb"):
        caplog.clear()
        answer = client.get(f"/api/{path}")
        assert_refused(answer, 503, "RCSR", "terminal")
        assert cache not in answer.json["error"]
        assert cache in caplog.text


@pytest.mark.parametrize("path", ["rcsr-topologies", "topologies/hcb"])
def test_warnings_about_the_data_reach_the_page(monkeypatch, database, path):
    """The visitor should know that a net came over an insecure line."""

    class WarningDatabase(pormake.Database):
        """Warn as the RCSR client does when it uses the plain mirror."""

        rcsr_topology_list = property(lambda self: self.get_topology("") and [])

        def get_topology(self, name):
            """Return some net."""
            logger.warning("3dall.txt came over insecure HTTP.")
            return database.get_topology("pcu")

    answer = Client(Application(WarningDatabase())).get(f"/api/{path}")
    assert answer.json["warnings"] == ["3dall.txt came over insecure HTTP."]


def test_unknown_net_is_answered_with_names_of_rcsr(monkeypatch, tmp_path):
    """The suggestions are those of the Python API."""
    for name in ("3dall.txt", "1dall.txt"):
        (tmp_path / name).write_text("start\n-1\n")
    (tmp_path / "2dall.txt").write_text(HCB)
    monkeypatch.setenv("PORMAKE_CACHE_DIR", str(tmp_path))
    answer = Client(Application()).get("/api/topologies/hcbb")
    assert_refused(answer, 404, "'hcbb'", "Did you mean: hcb")


def test_damaged_net_is_explained_without_its_directory(tmp_path):
    """The place of the database is none of the visitor's business."""
    (tmp_path / "bad.cgd").write_text("CRYSTAL\nEND\n")
    client = Client(Application(pormake.Database(topo_dir=tmp_path)))
    answer = client.get("/api/topologies/bad")
    assert_refused(answer, 400, "bad.cgd:1")
    assert str(tmp_path) not in answer.json["error"]


def test_net_is_described_by_its_types(client):
    """The page shows what a user needs to choose building blocks."""
    net = client.get("/api/topologies/tbo").json
    assert net["name"] == "tbo"
    assert net["spacegroup"] == "Fm-3m"
    assert net["periodicity"] == 3
    assert (net["n_nodes"], net["n_edges"]) == (56, 96)
    assert net["node_types"] == [
        {"type": 0, "connections": 3, "count": 32},
        {"type": 1, "connections": 4, "count": 24},
    ]
    assert net["edge_types"] == [{"type": "0-1", "count": 96}]
    assert len(net["edges"]) == 96
    for ends in net["edges"]:
        assert sorted(end[0] for end in ends) == [0, 1]


def test_every_edge_type_is_listed(client):
    """Nets may have any number of types."""
    net = client.get("/api/topologies/asc").json
    assert [t["connections"] for t in net["node_types"]] == [3, 6, 4]
    assert [t["type"] for t in net["edge_types"]] == ["0-2", "1-2"]


@pytest.mark.parametrize("name", ["tboo", "%2e%2e", "..%5ctbo", "TB%C3%96"])
def test_unknown_nets_are_explained(client, name):
    """An unknown name is no error of the server and names no directory."""
    answer = client.get(f"/api/topologies/{name}")
    # 503: the tests are offline, so RCSR might have it.
    assert answer.status in (400, 503)
    assert "database" not in answer.json["error"]


def test_blocks_are_compared_with_a_node_type(client, database, locator):
    """Each block of the right size gets the RMSD of the locator."""
    fits = client.get("/api/topologies/tbo/fits/0").lines
    names = {fit["name"] for fit in fits}
    assert len(fits) == len(names) == 78
    assert "N409" not in names
    target = database.get_topo("tbo").unique_local_structures[0]
    expected = locator.calculate_rmsd(target, database.get_bb("N10"))
    [n10] = [fit["rmsd"] for fit in fits if fit["name"] == "N10"]
    assert n10 == pytest.approx(expected, abs=1e-6)


def test_comparison_goes_on_where_it_was_left(database, monkeypatch):
    """Leaving the page halfway neither loses results nor blocks a place."""
    client = Client(Application(database))
    compared = []
    original = catalog.s.iter_fits

    def counting(*args):
        for fit in original(*args):
            compared.append(fit[0])
            yield fit

    monkeypatch.setattr(catalog.s, "iter_fits", counting)
    for _ in range(6):  # more often than comparisons may run at once
        body = client.get("/api/topologies/tbo/fits/0").body
        chunks = iter(body)
        for _ in range(4):
            next(chunks)
        body.close()
    assert len(client.get("/api/topologies/tbo/fits/0").lines) == 78
    assert len(compared) == 78


def test_too_many_comparisons_are_refused(client):
    """The page cannot be made to use every processor."""
    path = "/api/topologies/tbo/fits/0"
    running = [client.get(path).body for _ in range(4)]
    assert_refused(client.get(path), 503, "Try again")
    for body in running:
        body.close()
    assert len(client.get(path).lines) == 78


def test_unknown_node_type_is_refused(client):
    """Node types that do not exist are not compared."""
    assert_refused(client.get("/api/topologies/tbo/fits/2"), 404, "no node")
    assert_refused(client.get("/api/topologies/tbo/fits/x"), 400)


# Building blocks


def test_blocks_are_listed_without_connection_points(client, database):
    """X atoms are no atoms of the block; linkers come with their length."""
    blocks = client.get("/api/building-blocks").json["blocks"]
    by_name = {block["name"]: block for block in blocks}
    assert sorted(by_name) == database.building_block_list
    assert by_name["N10"] == {
        "name": "N10",
        "connection_points": 3,
        "formula": "C6H3",
    }
    assert by_name["E41"]["length"] == pytest.approx(7.9, abs=0.05)


def test_block_structure_is_complete(client):
    """The 3D view gets the atoms and bonds of the file."""
    block = client.get("/api/building-blocks/N10").json
    assert len(block["atoms"]) == 12
    assert block["atoms"][9] == ["X", -0.6088, 0.0, 0.0]
    assert len(block["bonds"]) == 12
    assert [9, 0] in block["bonds"]


@pytest.mark.parametrize("name", ["NOPE", "x%2fN10", "..%2fbbs%2fN10", "n10"])
def test_unknown_blocks_are_refused(client, name):
    """Only exact names count; the database would accept a path."""
    assert client.get(f"/api/building-blocks/{name}").status == 404


# Uploads


def test_upload_is_described_and_compared(client):
    """An own block gets the same facts as a bundled one."""
    body = {"filename": "my <b>.xyz", "text": N10, "topology": "tbo"}
    block = client.post("/api/building-blocks", body).json
    assert block["name"] == "my <b>"
    assert block["formula"] == "C6H3"
    assert block["connection_points"] == 3
    assert len(block["atoms"]) == 12
    assert list(block["fits"]) == ["0"]
    assert block["fits"]["0"] < 0.01


def test_upload_leaves_nothing_behind(client, tmp_path, monkeypatch):
    """The temporary file is removed, also when it cannot be read."""
    monkeypatch.setattr(catalog.tempfile, "tempdir", str(tmp_path))
    for text in (N10, "nonsense"):
        client.post("/api/building-blocks", {"filename": "a.xyz", "text": text})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "filename", ["a.cif", ".xyz", "../a.xyz", "a\\b.xyz", "a\n.xyz", "a" * 200]
)
def test_unsuitable_file_names_are_refused(client, filename):
    """The name is shown and written to files, but is never a path."""
    body = {"filename": filename, "text": N10}
    assert_refused(client.post("/api/building-blocks", body), 400, "name")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "not a readable"),
        ("<html>", "not a readable"),
        ("2\n\nX 0 0 0\n", "announces 2 atoms but lists 1"),
        ("1\n\nC 0 0 0\n", "has 0 connection points"),
        ("3\n\nX 0 0 0\nC nan 0 0\nX 2 0 0\n", "not a finite number"),
        ("3\n\nX 0 0 0\nQq 1 0 0\nX 2 0 0\n", "Qq"),
        ("3\n\nX 0 0 0\nC 1 0 0\nX 9 0 0\n", "connection point 2 has no bond"),
        ("3\n\nX 0 0 0\nC 1 0 0\nX 2 0 0\n0 1 S\n1 7 S\n", "outside 0 to 2"),
        ("2\n\nX 0 0 0\nX 1 0 0\n0 1 S\n", "connection point 0 has no bond"),
        ("3\n\nX 1 0 0\nC 1 1 0\nX 1 0 0\n0 1 S\n1 2 S\n", "at the center"),
        ("1001\n" + N10, "more than 1000 atoms"),
        ("99999999999\n", "more than 1000 atoms"),
        # Python reads these as line ends in a file, so they count as such.
        (N10.replace("12\n", "1001\n", 1).replace("\n", "\r"), "1000 atoms"),
        # The reader would take this for "all atoms but the last".
        (N10.replace("12\n", "-3\n", 1), "must be positive"),
        (
            "30\n\nC 0 0 0\n" + "X 1 0 0\nX -1 0 0\n" * 14 + "X 0 1 0\n",
            "At most",
        ),
        (N10 + "\n" * catalog.MAX_UPLOAD_BYTES, "larger than 256 KB"),
    ],
)
def test_unusable_files_are_explained(client, text, expected):
    """The message says what is wrong and names the file as uploaded."""
    answer = client.post(
        "/api/building-blocks", {"filename": "mine.xyz", "text": text}
    )
    assert_refused(answer, 400, expected, "mine.xyz")


def test_damaged_files_never_crash_the_reader():
    """Any text is either a usable block or refused with an explanation."""
    rng = random.Random(0)
    refused = 0
    for _ in range(300):
        text = list(N10)
        for _ in range(rng.randint(1, 4)):
            at = rng.randrange(len(text))
            text[at : at + rng.randint(0, 3)] = rng.choices("X-19. \nCe", k=2)
        try:
            block = catalog.read_upload("a.xyz", "".join(text))
        except SelectionError:
            refused += 1
        else:
            assert block.n_connection_points >= 2
    assert 0 < refused < 300


# Python code


def test_code_marks_what_is_still_missing(client):
    """The code can be read while blocks are being chosen."""
    body = {"topology": "tbo", "nodes": {"0": "N10"}, "supercell": "2x1x1"}
    code = client.post("/api/code", body).json["code"]
    compile(code, "code", "exec")
    assert 'database.get_topology("tbo") * (2, 1, 1)' in code
    assert '0: database.get_building_block("N10"),' in code
    assert "1: None,  # choose" in code


@pytest.mark.parametrize("name", ['a"b', "a'b", "a\\", "日本", "{x}"])
def test_code_quotes_names(client, name):
    """A name can never become code."""
    body = {"topology": "tbo", "nodes": {"0": f"{name}.xyz"}}
    code = client.post("/api/code", body).json["code"]
    calls = []

    class FakeBlock(Exception):
        """Stops the script once the block was asked for."""

    def building_block(path):
        calls.append(path)
        raise FakeBlock

    lines = code.replace("import pormake as pm", "")
    fake = type("pm", (), {"BuildingBlock": building_block})
    fake.Database = lambda: type("db", (), {"get_topology": lambda s, n: n})()
    with pytest.raises(FakeBlock):
        exec(lines, {"pm": fake})
    assert calls == [f"{name}.xyz"]


# Builds that are refused or go wrong


@pytest.mark.parametrize(
    ("change", "status", "expected"),
    [
        ({"topology": "tboo"}, 503, "'tboo'"),
        ({"nodes": {"0": "N10"}}, 400, "Node type 1 of tbo needs"),
        ({"nodes": {"0": "N10", "1": "NOPE"}}, 404, "'NOPE'"),
        ({"nodes": {"0": "N10", "1": "N10"}}, 400, "node type 1 needs 4"),
        ({"nodes": {"0": "N10", "1": "a.xyz"}}, 404, "Upload it again"),
        ({"edges": {"0-1": "N10"}}, 400, "edge type 0-1 needs 2"),
        ({"edges": {"0-0": "E41"}}, 400, "no edge type 0-0"),
        ({"supercell": "9x9x9"}, 400, "nodes and edges per cell"),
        ({"supercell": "3", "edges": {"0-1": "E1"}}, 400, "atoms"),
    ],
)
def test_impossible_builds_are_explained(client, change, status, expected):
    """Everything that can be checked is checked before the build starts."""
    answer = client.post("/api/builds", HKUST1 | change)
    assert_refused(answer, status, expected)


def test_uploads_are_checked_again_when_building(client):
    """A build does not trust that the file was checked before."""
    body = HKUST1 | {
        "nodes": {"0": "a.xyz", "1": "N409"},
        "uploads": {"a.xyz": "nonsense"},
    }
    assert_refused(client.post("/api/builds", body), 400, "not a readable")


# These run in another process, which finds them by name. All of them end on
# their own, should what the tests check be broken.


def endless_build(*args):
    """Stand in for a build that hangs."""
    time.sleep(20)


def failing_build(*args):
    """Stand in for a build that the builder refuses."""
    raise RuntimeError("no such luck")


def growing_build(*args):
    """Stand in for a build that takes more and more memory."""
    kept = []
    for _ in range(40):
        kept.append(b"x" * (25 * 2**20))
        time.sleep(0.05)
    raise RuntimeError("was not stopped")


# These two spend about half a minute in one call into C code, during which no
# other thread of their process can run.
HALF_A_MINUTE = "a" * 30 + "b"


def stuck_build(*args):
    """Stand in for a build that hangs in a library."""
    re.match(r"(a+)+$", HALF_A_MINUTE)


def swollen_build(*args):
    """Stand in for a library that takes 300 MB and goes on working."""
    numbers = map(
        random.Random(0).getrandbits, itertools.repeat(8 * 2**20, 300)
    )
    waiting = map(re.compile(r"(a+)+$").match, [HALF_A_MINUTE])
    list(itertools.chain(numbers, waiting))


def crashing_build(*args):
    """Stand in for a build that the operating system ends."""
    os.kill(os.getpid(), signal.SIGKILL)


def test_failed_build_is_reported_in_the_stream(client, monkeypatch):
    """The status is long sent when a build fails, so the body says it."""
    monkeypatch.setattr(builds, "build", failing_build)
    answer = client.post("/api/builds", HKUST1)
    assert answer.status == 200
    assert answer.lines == [{"error": "The build failed: no such luck"}]


@pytest.mark.parametrize(
    ("task", "limit", "expected"),
    [
        (growing_build, {"MAX_BUILD_BYTES": 200 * 2**20}, "GB of memory"),
        (
            endless_build,
            {"MAX_BUILD_SECONDS": 0.2},
            "stopped after 0.2 seconds",
        ),
        (crashing_build, {}, "exit code -9"),
    ],
)
def test_build_that_goes_wrong_is_stopped_and_explained(
    client, monkeypatch, task, limit, expected
):
    """A build can take down neither the computer nor the page."""
    monkeypatch.setattr(builds, "build", task)
    for name, value in limit.items():
        monkeypatch.setattr(builds, name, value)
    for _ in range(3):  # more often than builds may run at once
        [outcome] = client.post("/api/builds", HKUST1).lines
        assert expected in outcome["error"]


@pytest.mark.parametrize(
    ("task", "limit", "value", "expected"),
    [
        (stuck_build, "MAX_BUILD_SECONDS", 1, "stopped after 1 seconds"),
        (swollen_build, "MAX_BUILD_BYTES", 200 * 2**20, "GB of memory"),
    ],
)
def test_limits_hold_while_a_library_keeps_the_interpreter(
    client, monkeypatch, task, limit, value, expected
):
    """The build cannot stop itself then, so the page has to."""
    monkeypatch.setattr(builds, "build", task)
    monkeypatch.setattr(builds, limit, value)
    deadline = time.monotonic() + 12
    with contextlib.closing(client.post("/api/builds", HKUST1).body) as body:
        for line in body:
            assert time.monotonic() < deadline, "the build was not stopped"
            if line.strip():
                break
    assert expected in json.loads(line)["error"]


def test_memory_of_another_process_is_known():
    """The limit depends on it, and the systems tell it in different ways."""
    code = "x = b'x' * 200_000_000; print(1, flush=True); input()"
    with subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        process.stdout.readline()
        used = builds._memory_of(process.pid)
        process.communicate(b"\n")
    assert 200_000_000 < used < 300_000_000
    assert builds._memory_of(process.pid) == 0


def test_running_build_shows_signs_of_life(client, monkeypatch):
    """Browsers give up on a connection that stays silent for minutes."""
    monkeypatch.setattr(builds, "build", endless_build)
    monkeypatch.setattr(builds, "_HEARTBEAT_SECONDS", 0.02)
    body = client.post("/api/builds", HKUST1).body
    chunks = iter(body)
    assert [next(chunks) for _ in range(5)] == [b"\n"] * 5
    body.close()


def test_builds_are_limited_and_can_be_cancelled(client, monkeypatch):
    """Closing the connection ends the build and frees its place at once."""
    monkeypatch.setattr(builds, "build", endless_build)
    monkeypatch.setattr(builds, "_PATIENCE_SECONDS", 0.01)
    for _ in range(2):
        running = [client.post("/api/builds", HKUST1).body for _ in range(2)]
        assert_refused(client.post("/api/builds", HKUST1), 503, "Other builds")
        for body in running:
            body.close()
    assert multiprocessing.active_children() == []


# Builds


def test_build_returns_the_structure(client, tmp_path):
    """The result carries the CIF file and the facts to judge it by."""
    [result] = client.post("/api/builds", HKUST1).lines
    path = tmp_path / "result.cif"
    path.write_text(result["cif"])
    assert len(ase.io.read(path)) == result["n_atoms"] == 624
    assert result["title"] == "tbo-N10-N409"
    assert result["cif"].count("data_tbo-N10-N409\n") == 1
    assert result["formula"] == "C288H96Cu48O192"
    assert result["cell"][0] == pytest.approx(26.34, rel=1e-2)
    assert 0 <= result["mean_rmsd"] <= result["max_rmsd"] < 0.1
    assert result["warnings"] == []


@pytest.mark.parametrize(
    ("net", "block", "expected"),
    [
        ("pcu", "N16", "too small for the best arrangement"),
        # The cell collapses. That once took tens of gigabytes.
        ("roa", "N638", "The structure is not usable"),
    ],
)
def test_warnings_of_the_builder_are_passed_on(client, net, block, expected):
    """The visitor sees what a user of the Python API sees on the screen."""
    body = {"topology": net, "nodes": {"0": block}}
    [result] = client.post("/api/builds", body).lines
    assert any(expected in warning for warning in result["warnings"])


def test_poor_fit_is_put_into_words(client):
    """A number alone does not tell that the structure is distorted."""
    # A triangular prism on an octahedral node, the example of the README.
    body = {"topology": "pcu", "nodes": {"0": "N198"}}
    [result] = client.post("/api/builds", body).lines
    assert result["max_rmsd"] > 0.3
    assert any(
        "fits its building block poorly" in w for w in result["warnings"]
    )
