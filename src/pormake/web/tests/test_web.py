"""Every address of the web page, called as a WSGI application."""

import contextlib
import functools
import io
import itertools
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import signal
import sys
import time
import types
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from wsgiref.util import setup_testing_defaults
from wsgiref.validate import validator

import ase.io
import pytest

import pormake
from pormake.nets.net import AmbiguousNetError
from pormake.nets.rcsr import RcsrDownloadError, RcsrOfflineError
from pormake.platform.log import logger
from pormake.web import (
    builds,
    catalog,
    decompositions,
    nets,
    processes,
    selection,
    server,
)
from pormake.web.app import Application, Limits
from pormake.web.assets import STATIC_FILES
from pormake.web.catalog import describe_block
from pormake.web.changes import Changes
from pormake.web.messages import SelectionError
from pormake.web.nets import Net
from pormake.web.request_body import MAX_BODY_BYTES
from pormake.web.selection import Blocks, Selection, resolve_blocks

BBS = Path(pormake.__file__).parent / "database" / "bbs"
RODS = BBS.with_name("periodic_bbs")
N10 = (BBS / "N10.xyz").read_text()
MOF_74_ROD = (RODS / "Zn-MOF-74.xyz").read_text()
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
FITS = ("/api/topologies/fits", {"topology": "tbo", "node_type": "0"})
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


def ask(client, path):
    """Send the request that a test names in one word."""
    if path == "rcsr-topologies":
        return client.get("/api/rcsr-topologies")
    return client.post("/api/topologies", {"topology": path})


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
    assert len(names) == 4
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

    def __init__(self, host, port, **options):
        super().__init__(self)
        self.options = options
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


class EndedServer(StubServer):
    """A server that gets a signal while it runs."""

    ending = None

    def serve_forever(self):
        """Take the signal, as the system would deliver it."""
        if self.ending:
            signal.raise_signal(self.ending)


@pytest.fixture
def ended_server(monkeypatch):
    """Let the page run on a server that ends at once."""
    monkeypatch.setattr(server, "make_server", EndedServer)
    return EndedServer


def test_a_signal_ends_the_page_like_ctrl_c(monkeypatch, ended_server):
    """Everything is cleaned up, and later signals work as before."""
    monkeypatch.setattr(ended_server, "ending", signal.SIGTERM)
    server.serve("127.0.0.1", 0, open_browser=False)
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="not on Windows")
def test_a_signal_that_is_ignored_stays_ignored(monkeypatch, ended_server):
    """The program ``nohup`` starts others like that."""
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        monkeypatch.setattr(ended_server, "ending", signal.SIGHUP)
        server.serve("127.0.0.1", 0, open_browser=False)
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, old)


def test_the_page_starts_where_there_are_no_such_signals(
    monkeypatch, ended_server
):
    """Windows does not have all of them, and only the main thread any."""
    with monkeypatch.context() as patch:
        patch.delattr(signal, "SIGHUP", raising=False)
        server.serve("127.0.0.1", 0, open_browser=False)
    with ThreadPoolExecutor(1) as pool:
        start = pool.submit(server.serve, "127.0.0.1", 0, open_browser=False)
        assert start.result(timeout=60) is None


def test_server_uses_the_given_database_and_limits(tmp_path):
    """What the command line is told reaches the page."""
    database = pormake.Database(bb_dir=tmp_path)
    limits = Limits(atoms=5)
    with server.make_server(
        "127.0.0.1", 0, database=database, limits=limits
    ) as httpd:
        client = Client(httpd.get_app())
    assert client.get("/api/building-blocks").json["blocks"] != []  # rods
    blocks = client.get("/api/building-blocks").json["blocks"]
    assert "N10" not in {block["name"] for block in blocks}


# Directories of the user


@pytest.fixture
def own(tmp_path):
    """Return a page with nets and blocks of its own."""
    (tmp_path / "nets").mkdir()
    (tmp_path / "blocks").mkdir()
    for name in ("N10", "N409"):
        text = (BBS / f"{name}.xyz").read_text()
        (tmp_path / "blocks" / f"my-{name}.xyz").write_text(text)
    source = Path(pormake.__file__).parent / "database" / "topologies"
    text = (source / "tbo.cgd").read_text()
    (tmp_path / "nets" / "mine.cgd").write_text(text)
    database = pormake.Database(tmp_path / "nets", tmp_path / "blocks")
    client = Client(Application(database))
    client.directory = tmp_path
    return client


def test_page_offers_the_directories_of_the_user(own):
    """Nets and blocks are those of the given directories."""
    assert own.get("/api/topologies").json["names"] == ["mine", "stack"]
    blocks = own.get("/api/building-blocks").json
    ordinary = [b["name"] for b in blocks["blocks"] if "kind" not in b]
    assert ordinary == ["my-N10", "my-N409"]
    assert blocks["warnings"] == []


def test_files_of_no_use_are_named_and_left_out(own):
    """One bad file must not take the others away."""
    blocks = own.directory / "blocks"
    (blocks / "broken.xyz").write_text("no block")
    (blocks / "rod.xyz").write_text(MOF_74_ROD)
    (blocks / "Zn-MOF-74.xyz").write_text(N10)

    answer = own.get("/api/building-blocks")

    listed = {b["name"] for b in answer.json["blocks"]}
    assert {"my-N10", "my-N409"} <= listed
    assert listed.isdisjoint({"broken", "rod"})
    broken, rod, taken = sorted(answer.json["warnings"], key=str.lower)
    assert broken.startswith("broken.xyz is not a readable building block")
    assert rod.startswith("rod.xyz is a rod or sheet")
    assert taken.startswith("Zn-MOF-74.xyz has the name of a block")
    assert str(own.directory) not in answer.data.decode()


def test_files_come_before_single_atoms(own):
    """A name means the same as in Python, also if the file is of no use."""
    blocks = own.directory / "blocks"
    (blocks / "N_trigonal_Fe.xyz").write_text(N10)
    (blocks / "N_trigonal_Co.xyz").write_text("no block")
    path = "/api/building-blocks/N_trigonal"
    assert len(own.get(f"{path}_Fe").json["atoms"]) == 12
    assert own.get(f"{path}_Co").status == 404
    assert len(own.get(f"{path}_Ni").json["atoms"]) == 4


@pytest.mark.parametrize("path", ["/api/code", "/api/batches/code"])
def test_code_uses_the_directories_of_the_user(own, path, monkeypatch):
    """The script finds the same nets and blocks as the page."""
    many = "batches" in path
    nodes = {"0": "my-N10", "1": "my-N409"}
    if many:
        nodes = {t: [name] for t, name in nodes.items()}
    code = own.post(path, {"topology": "mine", "nodes": nodes}).json["code"]
    nets, blocks = (
        json.dumps(str(own.directory / d)) for d in ("nets", "blocks")
    )
    assert f"pm.Database(topo_dir={nets}, bb_dir={blocks})" in code

    monkeypatch.chdir(own.directory)
    exec(compile(code, "script", "exec"), {})
    [written] = own.directory.glob("*.cif")
    assert len(ase.io.read(written)) == 624


# RCSR


def test_nets_of_rcsr_can_be_updated(monkeypatch):
    """The page forgets what it knew and lists the new nets."""
    app = Application()
    client = Client(app)
    database = app._catalog.database
    names = ["old"]
    monkeypatch.setattr(
        type(database), "rcsr_topology_list", property(lambda _: names)
    )
    monkeypatch.setattr(
        database, "update_topologies", lambda: names.append("new")
    )
    before = client.post("/api/topologies", {"topology": "pcu"}).json
    opened = app._catalog.open_net(Net("pcu"))

    answer = client.post("/api/rcsr-topologies", {})

    assert answer.json == {"names": ["old", "new"], "warnings": []}
    assert app._catalog.open_net(Net("pcu")) is not opened
    after = client.post("/api/topologies", {"topology": "pcu"}).json
    assert after == before


@pytest.mark.parametrize(
    ("error", "status", "words"),
    [
        (RcsrOfflineError("in /private/place"), 400, "--offline"),
        (RcsrDownloadError("in /private/place"), 503, "nets were kept"),
    ],
)
def test_failed_update_is_explained(monkeypatch, error, status, words):
    """The visitor learns what to do, but no directory."""
    app = Application()

    def fail():
        raise error

    monkeypatch.setattr(app._catalog.database, "update_topologies", fail)
    client = Client(app)
    for _ in range(2):  # the next one may try again
        answer = client.post("/api/rcsr-topologies", {})
        assert answer.status == status
        assert words in answer.json["error"]
        assert "/private" not in answer.json["error"]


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
    assert len(routes) == 32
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


@pytest.mark.parametrize("word", ["xyz", "CIF", "", None, ["cif"]])
def test_a_net_is_written_in_known_formats_only(client, word):
    body = {"topology": "tbo", "format": word}
    answer = client.post("/api/topologies/file", body)
    assert_refused(answer, 400, "format must be cif or cgd.")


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
    assert_refused(
        client.request("DELETE", "/api/topologies"), 405, "GET and POST"
    )


def test_unexpected_errors_reveal_nothing(client, monkeypatch, caplog):
    """Details go to the terminal, not to the visitor."""

    def crash(*args):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(client.app._catalog, "open_net", crash)
    answer = client.post("/api/topologies", {"topology": "tbo"})
    assert_refused(answer, 500, "terminal")
    assert "secret detail" not in answer.data.decode()
    assert "secret detail" in caplog.text


# Nets


def test_nets_are_listed(client, database):
    """The list is that of the database, and the net for sheets."""
    names = client.get("/api/topologies").json["names"]
    assert names == [*database.topology_list, "stack"]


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
    for path in ("rcsr-topologies", "hcb"):
        caplog.clear()
        answer = ask(client, path)
        assert_refused(answer, 503, "RCSR", "terminal")
        assert cache not in answer.json["error"]
        assert cache in caplog.text


@pytest.mark.parametrize("path", ["rcsr-topologies", "hcb"])
def test_warnings_about_the_data_reach_the_page(monkeypatch, database, path):
    """The visitor should know that a net came over an insecure line."""

    class WarningDatabase(pormake.Database):
        """Warn as the RCSR client does when it uses the plain mirror."""

        rcsr_topology_list = property(lambda self: self.get_topology("") and [])

        def get_topology(self, name):
            """Return some net."""
            logger.warning("3dall.txt came over insecure HTTP.")
            return database.get_topology("pcu")

    answer = ask(Client(Application(WarningDatabase())), path)
    assert answer.json["warnings"] == ["3dall.txt came over insecure HTTP."]


def test_unknown_net_is_answered_with_names_of_rcsr(monkeypatch, tmp_path):
    """The suggestions are those of the Python API."""
    for name in ("3dall.txt", "1dall.txt"):
        (tmp_path / name).write_text("start\n-1\n")
    (tmp_path / "2dall.txt").write_text(HCB)
    monkeypatch.setenv("PORMAKE_CACHE_DIR", str(tmp_path))
    answer = ask(Client(Application()), "hcbb")
    assert_refused(answer, 404, "'hcbb'", "Did you mean: hcb")


def test_damaged_net_is_explained_without_its_directory(tmp_path):
    """The place of the database is none of the visitor's business."""
    (tmp_path / "bad.cgd").write_text("CRYSTAL\nEND\n")
    client = Client(Application(pormake.Database(topo_dir=tmp_path)))
    answer = client.post("/api/topologies", {"topology": "bad"})
    assert_refused(answer, 400, "bad.cgd:1")
    assert str(tmp_path) not in answer.json["error"]


def test_net_is_described_by_its_types(client):
    """The page shows what a user needs to choose building blocks."""
    net = client.post("/api/topologies", {"topology": "tbo"}).json
    assert net["name"] == "tbo"
    assert net["spacegroup"] == "Fm-3m"
    assert net["periodicity"] == 3
    assert (net["n_nodes"], net["n_edges"]) == (56, 96)
    assert net["node_types"] == [
        {"type": 0, "connections": 3, "count": 32},
        {"type": 1, "connections": 4, "count": 24},
    ]
    assert net["edge_types"] == [
        {"type": "0-1", "count": 96, "classes": [{"type": "-1", "count": 96}]}
    ]


def test_every_slot_of_a_net_has_its_number_and_place(client, database):
    """A click in the 3D view has to name the slot that Python means."""
    net = client.post("/api/topologies", {"topology": "tbo"}).json
    topology = database.get_topology("tbo")
    slots = [each["slot"] for each in [*net["nodes"], *net["edges"]]]
    assert sorted(slots) == list(range(topology.n_slots))
    for node in net["nodes"]:
        i = node["slot"]
        assert node["type"] == topology.node_types[i]
        assert node["position"] == pytest.approx(
            topology.atoms.positions[i], abs=1e-3
        )
    for edge in net["edges"]:
        i = edge["slot"]
        assert (edge["type"], edge["symmetry_type"]) == ("0-1", -1)
        neighbors = topology.neighbor_list[i]
        assert [end["slot"] for end in edge["ends"]] == [
            n.index for n in neighbors
        ]
        middle = [
            (a + b) / 2
            for a, b in zip(*(e["position"] for e in edge["ends"]), strict=True)
        ]
        assert middle == pytest.approx(topology.atoms.positions[i], abs=2e-3)


def test_every_edge_type_is_listed(client):
    """Nets may have any number of types."""
    net = client.post("/api/topologies", {"topology": "asc"}).json
    assert [t["connections"] for t in net["node_types"]] == [3, 6, 4]
    assert [t["type"] for t in net["edge_types"]] == ["0-2", "1-2"]


@pytest.mark.parametrize("name", ["tboo", "..", "..\\tbo", "../tbo", "TBÖ"])
def test_unknown_nets_are_explained(client, name):
    """An unknown name is no error of the server and names no directory."""
    answer = ask(client, name)
    # 503: the tests are offline, so RCSR might have it.
    assert answer.status in (400, 503)
    assert "database" not in answer.json["error"]


def test_blocks_are_compared_with_a_node_type(client, database, locator):
    """Each block of the right size gets the RMSD of the locator."""
    fits = client.post(*FITS).lines
    names = {fit["name"] for fit in fits}
    assert len(fits) == len(names) == 84
    assert "N409" not in names
    target = database.get_topo("tbo").unique_local_structures[0]
    expected = locator.calculate_rmsd(target, database.get_bb("N10"))
    [n10] = [fit["rmsd"] for fit in fits if fit["name"] == "N10"]
    assert n10 == pytest.approx(expected, abs=1e-6)
    # Single atoms of all elements fit alike.
    assert [name for name in names if name.endswith("*")] == ["N_trigonal_*"]
    iron = locator.calculate_rmsd(target, database.get_bb("N_trigonal_Fe"))
    assert fits[0]["name"] == "N_trigonal_*"
    assert fits[0]["rmsd"] == pytest.approx(iron, abs=1e-6)


def test_comparison_goes_on_where_it_was_left(database, monkeypatch):
    """Leaving the page halfway neither loses results nor blocks a place."""
    client = Client(Application(database))
    compared = []
    original = catalog.iter_fits

    def counting(*args):
        for fit in original(*args):
            compared.append(fit[0])
            yield fit

    monkeypatch.setattr(catalog, "iter_fits", counting)
    for _ in range(6):  # more often than comparisons may run at once
        body = client.post(*FITS).body
        chunks = iter(body)
        for _ in range(4):
            next(chunks)
        body.close()
    assert len(client.post(*FITS).lines) == 84
    assert len(compared) == 84


def test_too_many_comparisons_are_refused(client):
    """The page cannot be made to use every processor."""
    running = [client.post(*FITS).body for _ in range(4)]
    assert_refused(client.post(*FITS), 503, "Try again")
    for body in running:
        body.close()
    assert len(client.post(*FITS).lines) == 84


def test_unknown_node_type_is_refused(client):
    """Node types that do not exist are not compared."""
    path, body = FITS
    for node_type, status in (("2", 404), ("x", 400), (0, 400)):
        answer = client.post(path, body | {"node_type": node_type})
        assert_refused(answer, status, "node")


CUBES = """CRYSTAL
  NAME cubes
  GROUP Pm-3m
  CELL 1 1 1 90 90 90
  NODE 1 6 0 0 0
  EDGE 0 0 0 1 0 0
END
"""


def open_file(client, text, **options):
    """Open a net from the text of a file."""
    body = {"topology": "mine.cgd", "uploads": {"mine.cgd": text}}
    return client.post("/api/topologies", body | options)


def test_net_from_a_file_is_described_like_any_other(client):
    """A file with several nets says what there is to choose from."""
    net = open_file(client, CUBES).json
    assert (net["name"], net["n_nodes"], net["n_edges"]) == ("cubes", 1, 3)
    assert net["entries"] == ["cubes"]
    two = CUBES + CUBES.replace("cubes", "others")
    net = open_file(client, two, entry=1).json
    assert net["name"] == "others"
    assert net["entries"] == ["cubes", "others"]


def test_numbers_of_copies_come_with_the_error(monkeypatch):
    """The wording of a message in Python is not what the page relies on."""

    def refuse(net, copies=None):
        raise AmbiguousNetError("This net is unclear.", (2, 3, 7))

    monkeypatch.setattr(nets.Topology, "from_net", refuse)
    error = nets.read_net(nets.Net("mine.cgd"), CUBES, 100)
    assert error.choices == {"copies": [2, 3, 7]}
    assert "2 or 3 or 7 interpenetrating nets" in str(error)


def test_choices_are_offered_when_a_net_leaves_something_open(client):
    """The page can ask instead of failing."""
    unclear = """CRYSTAL
      NAME diamonds
      GROUP I41/amd:2
      CELL 1.633 1.633 0.4619 90 90 90
      NODE V1 4 0 0.75 0.125
      EDGE_CENTER 0.5 0 0
    END
    """
    answer = open_file(client, unclear)
    assert_refused(answer, 400, "3 or 5 interpenetrating nets", "Choose")
    assert answer.json["choices"] == {"copies": [3, 5]}
    assert open_file(client, unclear, copies=5).json["n_nodes"] == 4
    # A net that cannot be used does not hide the others in its file.
    answer = open_file(client, unclear + CUBES)
    assert answer.json["choices"] == {
        "copies": [3, 5],
        "entries": ["diamonds", "cubes"],
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "no CRYSTAL record"),
        ("<html>", "expected CRYSTAL"),
        (CUBES.replace("6 0 0 0", "5 0 0 0"), "mine.cgd"),
        (CUBES.replace("Pm-3m", "Pm-4m"), "Pm-4m"),
        (CUBES.replace("1 1 1 90", "1 1 1 0"), "mine.cgd"),
    ],
)
def test_unusable_net_files_are_explained(client, text, expected):
    """The message names the file, and the line if there is one."""
    assert_refused(open_file(client, text), 400, expected)


def test_large_nets_cannot_use_up_the_computer(database):
    """How much a net takes is not to be seen in its text."""
    nodes = "".join(
        f"  NODE {i} 1 0.{i:03d} 0.1{i:03d} 0.2{i:03d}\n" for i in range(400)
    )
    text = CUBES.replace("Pm-3m", "Fm-3m").replace(
        "  NODE 1 6 0 0 0\n  EDGE 0 0 0 1 0 0\n", nodes
    )
    limits = Limits(bytes=400 * 2**20, seconds=5)
    client = Client(Application(database, limits=limits))
    answer = open_file(client, text)
    assert answer.status == 400
    assert multiprocessing.active_children() == []


def test_symmetry_is_lowered_step_by_step(client):
    """Every step offers the next ones, and the last one is P1."""
    body = {"topology": "pcu", "supercell": "2"}
    path = "/api/topologies/subgroups"
    subgroups = client.post(path, body).json["subgroups"]
    assert [each["step"] for each in subgroups[-2:]][1] == "P1"
    first = subgroups[0]
    assert first["label"] == ("Fm-3m (k, index 2): 2 node types, 1 edge type")
    lowered = client.post("/api/topologies", body | {"symmetry": "0"}).json
    assert lowered["spacegroup"] == "Fm-3m"
    assert lowered["steps"] == [first["label"]]
    assert [t["count"] for t in lowered["node_types"]] == [4, 4]
    none = client.post("/api/topologies", body | {"symmetry": "0.P1"}).json
    assert len(none["node_types"]) == 8
    body["symmetry"] = "0.P1"
    assert client.post(path, body).json["subgroups"] == []


# Building blocks


def test_blocks_are_listed_without_connection_points(client, database):
    """X atoms are no atoms of the block; linkers come with their length."""
    blocks = client.get("/api/building-blocks").json["blocks"]
    by_name = {block["name"]: block for block in blocks}
    ordinary = [name for name, facts in by_name.items() if "kind" not in facts]
    assert sorted(ordinary) == database.building_block_list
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


@pytest.mark.parametrize(
    "name", ["NOPE", "x%2fN10", "..%2fbbs%2fN10", "n10", "N_cubic_Xx"]
)
def test_unknown_blocks_are_refused(client, name):
    """Only exact names count; the database would accept a path."""
    assert client.get(f"/api/building-blocks/{name}").status == 404


def test_single_atoms_need_no_place_in_the_list(client):
    """The page makes their names from what the server says about them."""
    answer = client.get("/api/building-blocks").json
    listed = {block["name"] for block in answer["blocks"]}
    assert "N_octahedral_Fe" not in listed
    assert answer["geometries"]["octahedral"] == 6
    assert {"Fe", "Pa"} < set(answer["elements"])
    for geometry, n in answer["geometries"].items():
        block = client.get(f"/api/building-blocks/N_{geometry}_Pa").json
        symbols = [symbol for symbol, *_ in block["atoms"]]
        assert symbols == ["Pa"] + ["X"] * n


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


@pytest.mark.parametrize(("charge", "expected"), [(0.25, 0.75), (0.0, None)])
def test_upload_with_charges_names_their_sum(client, charge, expected):
    """A file without charges says nothing instead of zero."""
    text = f"4\n\nX 0 0 0\nC 1 0 0 {charge}\nC 2 0 0 {2 * charge}\nX 3 0 0\n"
    body = {"filename": "charged.xyz", "text": text}
    block = client.post("/api/building-blocks", body).json
    assert block.get("charge") == expected


@pytest.mark.parametrize(
    ("text", "facts"),
    [
        # Bonds in the file make clear that nothing is bonded there.
        (
            "3\n\nC 0 0 0\nX 0.7 0 0\nX -9 0 0\n0 1 S\n",
            {"formula": "C", "open_ends": 1, "length": 9.7},
        ),
        # A distance, for nodes that touch without a bond.
        (
            "2\n\nX 0 0 0\nX 3.4 0 0\n",
            {"formula": "", "open_ends": 2, "length": 3.4},
        ),
        # A cap for the places of missing linkers.
        ("2\n\nF 0.6 0 0\nX 0 0 0\n", {"formula": "F"}),
    ],
    ids=["one open end", "only connection points", "cap"],
)
def test_upload_may_have_open_ends(client, text, facts):
    """Whoever adds one learns what the file means."""
    body = {"filename": "open.xyz", "text": text}
    block = client.post("/api/building-blocks", body).json
    names = {"formula", "open_ends", "length"}
    assert {k: v for k, v in block.items() if k in names} == facts
    assert block["connection_points"] == text.count("X")


def test_an_upload_that_can_be_used_but_looks_wrong_gives_warnings(client):
    """The file is taken, and whoever adds it learns what to look at."""
    text = (
        "4\n\nX 0 0 0\nC 0.7 0 0\nC 3.2 0 0\nX 3.9 0 0\n0 1 S\n1 2 S\n2 3 S\n"
    )
    body = {"filename": "odd.xyz", "text": text}
    (said,) = client.post("/api/building-blocks", body).json["warnings"]
    assert said.startswith("This block: 1 bonds are much longer than usual.")
    body["text"] = text.replace("3.2", "2.2").replace("3.9", "2.9")
    assert client.post("/api/building-blocks", body).json["warnings"] == []


def test_hydrogen_bonded_linkers_can_be_told(client):
    """Their formulas do not show that they are pairs of molecules."""
    blocks = client.get("/api/building-blocks").json["blocks"]
    pairs = {b["name"] for b in blocks if "hydrogen" in b.get("note", "")}
    assert pairs == {
        "E_carboxylic_acid_pair",
        "E_diaminotriazine_pair",
        "E_primary_amide_pair",
    }


@pytest.mark.parametrize(
    ("words", "nodes", "n_linkers"),
    [
        ("ZIF", {"Zn", "Co", "Cd"}, 4),
        ("imidazole", set(), 4),
        ("zeolite", {"Si", "Al", "P", "Ge", "B"}, 1),
        ("silica", {"Si"}, 1),
        ("chelating linker", set(), 6),
        ("SiO2", {"Si"}, 1),
    ],
)
def test_blocks_are_found_by_what_they_are_for(client, words, nodes, n_linkers):
    """People look for a material, and not for one tetrahedral atom."""
    blocks = client.get("/api/building-blocks").json["blocks"]
    found = {b["name"] for b in blocks if words in b.get("note", "")}
    atoms = {f"N_tetrahedral_{symbol}" for symbol in nodes}
    assert atoms <= found
    linkers = found - atoms
    assert len(linkers) == n_linkers
    assert all(name.startswith("E_") for name in linkers)


def test_all_blocks_with_a_use_are_there(database):
    """A block that gets another name keeps its label only if it moves, too."""
    assert set(catalog.USES) <= set(database.building_block_list)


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
        ("2\n\nX 0 0 0\n", "2 atoms, but only 1 lines"),
        ("1\n\nC 0 0 0\n", "has no connection points"),
        ("3\n\nX 0 0 0\nC nan 0 0\nX 2 0 0\n", "not a finite number"),
        ("3\n\nX 0 0 0\nQq 1 0 0\nX 2 0 0\n", "Qq"),
        (
            "3\n\nX 0 0 0\nC 1 0 0\nX 9 0 0\n",
            "connection point 2 is too far from all atoms for a bond. Move",
        ),
        (
            "3\n\nX 0 0 0\nC 1 0 0\nX 2 0 0\n0 1 S\n1 7 S\n",
            "numbered from 0 to 2",
        ),
        ("3\n\nX 1 0 0\nC 1 1 0\nX 1 0 0\n0 1 S\n1 2 S\n", "at the center"),
        ("1001\n" + N10, "more than 1000 atoms"),
        ("99999999999\n", "more than 1000 atoms"),
        # Python reads these as line ends in a file, so they count as such.
        (N10.replace("12\n", "1001\n", 1).replace("\n", "\r"), "1000 atoms"),
        (N10.replace("12\n", "-3\n", 1), "must be the number of atoms"),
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
            assert block.n_connection_points >= 1
    assert 0 < refused < 300


# Python code


def test_code_says_that_no_linker_is_meant(client):
    """Python would warn otherwise. A net of two kinds of nodes needs none."""
    code = client.post(
        "/api/code", {"topology": "pcu", "nodes": {"0": "N16"}, "edges": {}}
    ).json["code"]
    assert "    (0, 0): None,\n" in code
    code = client.post(
        "/api/code",
        {"topology": "tbo", "nodes": {"0": "N10", "1": "N409"}, "edges": {}},
    ).json["code"]
    assert "edge_bbs" not in code


def test_wrong_name_of_a_single_atom_lists_the_coordinations(client):
    answer = client.post(
        "/api/builds",
        {"topology": "pcu", "nodes": {"0": "N_octahedron_Fe"}, "edges": {}},
    )
    assert answer.status == 404
    assert "octahedral" in answer.json["error"]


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
        ({"edges": {"-2": "E41"}}, 400, "no edge type -2"),
        ({"slots": {"152": "E41"}}, 400, "Its slots are 0 to 151"),
        ({"slots": {"0": "E41"}}, 400, "but slot 0 needs 3"),
        ({"slots": {"0": ""}}, 400, "is a node and needs a block"),
        ({"slots": {"60": "N10"}}, 400, "but slot 60 needs 2"),
        ({"turns": {"0": [0, 1, 1]}}, 400, "connection points 0 to 2 once"),
        ({"turns": {"152": [0, 1]}}, 400, "no slot 152"),
        ({"turns": {"0": "0.1"}}, 400, "lists of numbers"),
        ({"turns": {"0": [0, True, 2]}}, 400, "lists of numbers"),
        ({"turns": {"0": [0, 1.0, 2]}}, 400, "lists of numbers"),
        ({"turns": {"0": ["0", 1, 2]}}, 400, "lists of numbers"),
        ({"accuracy": 0}, 400, "accuracy must be a whole number, 1 to 12"),
        ({"gap": -1}, 400, "gap must be a number"),
        ({"gap": True}, 400, "gap must be a number"),
        ({"optimize_orientation": "no"}, 400, "true or false"),
        ({"settle": "no"}, 400, "true or false"),
        ({"symmetrize": 0.1}, 400, "true or false"),
        ({"symmetry": "99"}, 400, "so there is no number 99"),
        (
            {"symmetry": "0,1"},
            400,
            "not a valid list of steps down in symmetry",
        ),
        ({"copies": 2}, 400, "1 separate net(s), not 2"),
        ({"topology": "a.cgd"}, 404, "Add it again"),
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


def echo_options(selection, *args):
    """Return what the builder would be told instead of building."""
    return selection.builder_options()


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


# On Windows, a signal of another program is an exit code like any other.
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)
KILLED = 15 if sys.platform == "win32" else -9


def crashing_build(*args):
    """Stand in for a build that the operating system ends."""
    os.kill(os.getpid(), KILL)


def test_failed_build_is_reported_in_the_stream(client, monkeypatch):
    """The status is long sent when a build fails, so the body says it."""
    monkeypatch.setattr(builds, "build_or_pack", failing_build)
    answer = client.post("/api/builds", HKUST1)
    assert answer.status == 200
    assert answer.lines == [{"error": "The build failed: no such luck"}]


@pytest.mark.parametrize(
    ("task", "limit", "expected"),
    [
        (growing_build, {"bytes": 200 * 2**20}, "GB of memory"),
        (
            endless_build,
            {"seconds": 0.2},
            "stopped after 0.2 seconds",
        ),
        (crashing_build, {}, f"exit code {KILLED}"),
    ],
)
def test_build_that_goes_wrong_is_stopped_and_explained(
    database, monkeypatch, task, limit, expected
):
    """A build can take down neither the computer nor the page."""
    monkeypatch.setattr(builds, "build_or_pack", task)
    client = Client(Application(database, limits=Limits(**limit)))
    for _ in range(3):  # more often than builds may run at once
        [outcome] = client.post("/api/builds", HKUST1).lines
        assert expected in outcome["error"]


def test_an_end_between_two_looks_is_explained(database, monkeypatch):
    """Windows then fails when it is asked whether there is a message."""
    pipe = type(multiprocessing.Pipe(duplex=False)[0])
    look = pipe.poll

    def look_too_late(self, seconds):
        assert look(self, 30)
        raise BrokenPipeError

    monkeypatch.setattr(builds, "build_or_pack", crashing_build)
    monkeypatch.setattr(pipe, "poll", look_too_late)
    client = Client(Application(database, limits=Limits()))
    [outcome] = client.post("/api/builds", HKUST1).lines
    assert f"exit code {KILLED}" in outcome["error"]


@pytest.mark.parametrize(
    ("task", "limit", "expected"),
    [
        (stuck_build, {"seconds": 1}, "stopped after 1 seconds"),
        (swollen_build, {"bytes": 200 * 2**20}, "GB of memory"),
    ],
)
def test_limits_hold_while_a_library_keeps_the_interpreter(
    database, monkeypatch, task, limit, expected
):
    """The build cannot stop itself then, so the page has to."""
    monkeypatch.setattr(builds, "build_or_pack", task)
    client = Client(Application(database, limits=Limits(**limit)))
    deadline = time.monotonic() + 12
    with contextlib.closing(client.post("/api/builds", HKUST1).body) as body:
        for line in body:
            assert time.monotonic() < deadline, "the build was not stopped"
            if line.strip():
                break
    assert expected in json.loads(line)["error"]


def test_running_build_shows_signs_of_life(client, monkeypatch):
    """Browsers give up on a connection that stays silent for minutes."""
    monkeypatch.setattr(builds, "build_or_pack", endless_build)
    monkeypatch.setattr(processes, "_HEARTBEAT_SECONDS", 0.02)
    body = client.post("/api/builds", HKUST1).body
    chunks = iter(body)
    assert [next(chunks) for _ in range(5)] == [b"\n"] * 5
    body.close()


def test_builds_are_limited_and_can_be_cancelled(client, monkeypatch):
    """Closing the connection ends the build and frees its place at once."""
    monkeypatch.setattr(builds, "build_or_pack", endless_build)
    monkeypatch.setattr(client.app._builds, "_patience", 0.01)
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


def test_warnings_of_the_builder_are_passed_on(client):
    """The visitor sees what a user of the Python API sees on the screen."""
    # The cell of this net once collapsed, which took tens of gigabytes.
    body = {"topology": "roa", "nodes": {"0": "N638"}}
    [result] = client.post("/api/builds", body).lines
    assert any("can fold up" in warning for warning in result["warnings"])


@pytest.mark.parametrize(
    ("cells", "larger"), [("1", "2x2x2"), ("3x1x1", "6x2x2"), ("2", None)]
)
def test_larger_cell_is_chosen_or_recommended(client, cells, larger):
    """Both count the cells of the net, as the page does."""
    body = {"topology": "pcu", "nodes": {"0": "N16"}, "supercell": cells}
    [result] = client.post("/api/builds", body).lines
    assert result["is_enlarged"] == (larger is not None)
    assert result["cells"] == (larger or "2x2x2")
    assert result["larger_cell"] is None
    assert result["max_joint_length"] == pytest.approx(1.5, abs=0.2)
    assert set(result["owners"]) <= {slot["slot"] for slot in result["slots"]}

    [kept] = client.post("/api/builds", body | {"max_enlarged_atoms": 0}).lines
    assert not kept["is_enlarged"]
    assert kept["larger_cell"] == larger


def test_poor_fit_is_put_into_words(client):
    """A number alone does not tell that the structure is distorted."""
    # A triangular prism on an octahedral node, the example of the README.
    body = {"topology": "pcu", "nodes": {"0": "N198"}}
    [result] = client.post("/api/builds", body).lines
    assert result["max_rmsd"] > 0.3
    assert any(
        "fits the nodes of type 0 of pcu poorly" in w
        for w in result["warnings"]
    )


def test_nets_are_found_by_the_connection_points_of_blocks(client):
    """The layers of RCSR are missing here, which the page has to say."""
    address = "/api/topologies/search"
    cubic = client.post(address, {"coordination_numbers": [6]}).json
    assert "pcu" in {row["name"] for row in cubic["nets"]}
    found = client.post(address, {"coordination_numbers": [3, 4]}).json
    assert {
        "name": "tbo",
        "coordination_numbers": [3, 4],
        "n_edge_types": 1,
        "periodicity": 3,
    } in found["nets"]
    assert found["is_complete"] is False
    body = {"coordination_numbers": [3, 4], "periodicity": 1}
    assert client.post(address, body).json["nets"] == []
    for numbers in ([], [0], ["3"], [2.5], [True], [3] * 99, 3, None):
        answer = client.post(address, {"coordination_numbers": numbers})
        assert answer.status == 400, numbers


@pytest.fixture
def few_nets(tmp_path):
    """Serve a page that knows three nets only."""
    known = pormake.Database()
    folder = tmp_path / "nets"
    folder.mkdir()
    for name in ("pcu", "acs", "tbo"):
        shutil.copy(known.topo_dir / f"{name}.cgd", folder)
    return Client(Application(pormake.Database(topo_dir=folder)))


def test_nets_are_ranked_for_blocks(few_nets):
    """A file counts as a block, and the answer says where each one goes."""
    address = "/api/topologies/ranking"
    wheel = (pormake.Database().bb_dir / "N409.xyz").read_text("utf-8")
    body = {"blocks": ["my.xyz", "N10"], "uploads": {"my.xyz": wheel}}
    (answer,) = few_nets.post(address, body).lines
    (net,) = answer["nets"]
    assert net["name"] == "tbo"
    assert net["nodes"] == {"0": "N10", "1": "my.xyz"}
    assert net["edges"] == ["0-1"]
    assert 0 <= net["strain"] < 1 < 0.1 + net["contact"] + 0.2
    # The nets of RCSR are missing here, which the page has to say.
    assert answer["is_complete"] is False

    body = {"blocks": ["N16"], "linker": "E14", "periodicity": 3}
    (answer,) = few_nets.post(address, body).lines
    assert [net["name"] for net in answer["nets"]] == ["pcu", "acs"]
    (answer,) = few_nets.post(address, body | {"periodicity": 2}).lines
    assert answer["nets"] == []


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({}, "names of your blocks"),
        ({"blocks": []}, "names of your blocks"),
        ({"blocks": [3]}, "names of your blocks"),
        ({"blocks": ["N9999"]}, "no building block called 'N9999'"),
        ({"blocks": ["my.xyz"]}, "was not sent"),
        ({"blocks": ["E14"]}, "E14 is a linker"),
        ({"blocks": ["Zn-MOF-74", "N16"]}, "one rod or sheet"),
        ({"blocks": ["N16"], "linker": "N10"}, "N10 is not a linker"),
        ({"blocks": ["N16"], "linker": "Zn-MOF-74"}, "does not go on an edge"),
    ],
)
def test_nets_cannot_be_ranked_for_everything(client, body, message):
    answer = client.post("/api/topologies/ranking", body)
    assert answer.status in (400, 404)
    assert message in answer.json["error"]


# Rods and sheets


@pytest.fixture(scope="module")
def layer_client(layer_cache):
    """Share an application that finds hcb, sql and a net of two types."""
    database = pormake.Database(rcsr_files=layer_cache / "2dall.txt")
    return Client(Application(database))


def test_only_a_rod_needs_rcsr_to_rank_nets(few_nets):
    address = "/api/topologies/ranking"
    answer = few_nets.post(address, {"blocks": ["Zn-MOF-74"]})
    assert_refused(answer, 503, "RCSR", "2dall.txt")
    body = {"blocks": ["Zn2-bdc2"], "linker": "dabco"}
    (result,) = few_nets.post(address, body).lines
    assert result["is_complete"]
    (fit,) = result["nets"]
    assert fit["name"] == "stack"
    assert fit["nodes"] == {"0": "Zn2-bdc2"}


def test_rank_nets_for_a_rod_with_a_linker_of_four_arms(layer_cache):
    # A ranking needs no other RCSR file, even in the worker process.
    database = pormake.Database(rcsr_files=layer_cache / "2dall.txt")
    layer_client = Client(Application(database))
    body = {"blocks": ["Zn-MOF-74"], "linker": "dobdc-ring"}
    (answer,) = layer_client.post("/api/topologies/ranking", body).lines
    assert answer["is_complete"]
    best = answer["nets"][0]
    assert best["name"] == "hcb"
    assert best["nodes"] == {"0": "Zn-MOF-74"}
    assert best["edges"] == ["0-0"]
    assert not best["overlaps"]


def test_rods_and_sheets_are_listed_with_their_periods(client):
    """Nobody can judge the fit of a rod by an RMSD."""
    blocks = client.get("/api/building-blocks").json["blocks"]
    by_kind = {}
    for block in blocks:
        by_kind.setdefault(block.get("kind"), {})[block["name"]] = block
    rod = by_kind["rod"]["Zn-MOF-74"]
    assert (
        rod.items()
        >= {
            "kind": "rod",
            "connection_points": 6,
            "formula": "C3O9Zn3",
            "periods": [6.7962],
            "nets": ["hcb"],
            "builds_on": ["hcb"],
            "source": "COD 1517474, doi:10.1039/C4SC02064B",
        }.items()
    )
    # The filter of the list finds words of the note.
    assert rod["note"].startswith(f"in {rod['crystals']} crystals on hcb")
    assert "; builds on hcb with dobdc-ring" in rod["note"]
    assert by_kind["sheet"]["S1"]["builds_on"] == []
    assert "builds" not in by_kind["sheet"]["S1"]["note"]
    # The whole list says the same as the blocks do.
    for name in ("Zn-MOF-74", "Zn2-bdc2", "R1", "S1"):
        block = pormake.load_periodic_block(name)
        listed = by_kind["rod"].get(name) or by_kind["sheet"][name]
        assert listed.items() >= describe_block(block).items()
    assert by_kind["sheet"]["Zn2-bdc2"]["periods"] == [10.9399, 10.9399]
    assert sorted(by_kind["linker"]) == ["dabco", "dobdc-ring", "phenylene"]
    assert by_kind["linker"]["dabco"]["source"].startswith("COD 7038645")
    # Without its hydrogen, a rod comes after the complete one, and says so.
    complete, incomplete = by_kind["rod"]["R52"], by_kind["rod"]["R11"]
    assert complete["order"] < incomplete["order"]
    assert incomplete["hydrogen"] == "lacks the H atoms of R52, R1009"
    assert incomplete["hydrogen"] in incomplete["note"]
    assert "hydrogen" not in complete


def test_a_block_that_was_taken_out_says_why(client):
    """Somebody may have its name in an older script."""
    answer = client.get("/api/building-blocks/R55")
    assert answer.status == 404
    assert "Use 'R13' instead" in answer.json["error"]


@pytest.mark.parametrize(
    ("name", "copies", "along"),
    [("Zn-MOF-74", 3, [2]), ("Zn2-bdc2", 9, [0, 1])],
)
def test_view_of_a_rod_or_sheet_shows_that_it_goes_on(
    client, name, copies, along
):
    """It is repeated, and bonds stick out where it was cut off."""
    block = pormake.load_periodic_block(name)
    shown = client.get(f"/api/building-blocks/{name}").json
    assert shown["repeats"] == 3
    assert len(shown["atoms"]) == copies * block.n_atoms
    bonds = 2 * len(shown["bonds"]) + len(shown["open_bonds"])
    assert bonds == 2 * copies * len(block.bonds)
    # Bonds inside are short, and those that stick out leave along a period.
    positions = [position for _, *position in shown["atoms"]]
    for i, j in shown["bonds"]:
        assert math.dist(positions[i], positions[j]) < 3
    ends = [end for _, end in shown["open_bonds"]]
    outside = [
        any(
            end[k] < min(p[k] for p in positions)
            or end[k] > max(p[k] for p in positions)
            for k in along
        )
        for end in ends
    ]
    assert sum(outside) > len(outside) / 2


def test_uploaded_rod_is_described_like_the_bundled_one(layer_client, tmp_path):
    """``PeriodicBlock.write`` makes a file that the page takes."""
    path = tmp_path / "mine.xyz"
    pormake.load_periodic_block("Zn-MOF-74").write(path)
    upload = {"filename": path.name, "text": path.read_text()}
    for net in ("hcb", "sql"):
        answer = layer_client.post(
            "/api/building-blocks", upload | {"topology": net}
        ).json
        assert answer["kind"] == "rod"
        assert answer["connection_points"] == 6
        assert answer["periods"] == [6.7962]
        assert answer["open_bonds"]
        assert answer["fits"] == {}


def many_atoms(n, lattice, pbc):
    """Return a file with ``n`` atoms in one place and no bonds."""
    header = f'{n}\nLattice="{lattice}" pbc="{pbc}"\n'
    return header + "X 0 0 0\nX 1 0 0\n" + "C 0 0 0\n" * (n - 2)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (MOF_74_ROD.replace("F F T", "T T T"), "neither 'F F T' nor"),
        (MOF_74_ROD.replace("F F T", "F T T"), "neither 'F F T' nor"),
        (MOF_74_ROD.replace("0 6.7962", "6.7962"), "9 numbers"),
        (MOF_74_ROD.replace("6.7962", "nan"), "not finite"),
        (MOF_74_ROD.replace("6.7962", "abc"), "9 numbers"),
        (MOF_74_ROD.replace("6.7962", "0"), "at least 1 angstrom"),
        (MOF_74_ROD.replace("6.7962", "0.01"), "at least 1 angstrom"),
        (MOF_74_ROD[: MOF_74_ROD.index("X ")], "21 atoms, but only 15 lines"),
        (MOF_74_ROD.replace("14   20 S", "14   99 S"), "numbered from 0 to 20"),
        (MOF_74_ROD.replace("  14   20 S\n", ""), "point 20 has 0 bonds"),
        (MOF_74_ROD.replace("14   20 S", "19   20 S"), "point 19 has 2 bonds"),
        # Vectors that nearly coincide leave as little room as short ones.
        (many_atoms(3, "9 9 0 0 .01 0 0 0 0", "T T F"), "at least 1 angstrom"),
        # Every atom would be bonded to all others and their images.
        (many_atoms(1000, "0 0 0 0 0 0 0 0 1", "F F T"), "List the bonds"),
        (many_atoms(1001, "0 0 0 0 0 0 0 0 9", "F F T"), "1000 atoms"),
    ],
)
def test_unusable_rods_and_sheets_are_explained(client, text, expected):
    """The limits for uploads hold for them, too."""
    body = {"filename": "mine.xyz", "text": text}
    answer = client.post("/api/building-blocks", body)
    assert_refused(answer, 400, expected, "mine.xyz")
    assert "block:" not in answer.json["error"]


def test_finite_block_in_a_box_stays_an_ordinary_block(client):
    """Programs write a lattice for molecules as well."""
    lines = N10.split("\n")
    lines[1] = 'Lattice="9 0 0 0 9 0 0 0 9" pbc="F F F"'
    body = {"filename": "mine.xyz", "text": "\n".join(lines)}
    answer = client.post("/api/building-blocks", body).json
    assert "kind" not in answer
    assert answer["connection_points"] == 3


def test_damaged_rods_never_crash_the_reader():
    """Any text is either a usable rod or refused with an explanation."""
    rng = random.Random(1)
    refused = 0
    for _ in range(200):
        text = list(MOF_74_ROD)
        # Mostly in the header, whose format is richer than that of the atoms.
        end = rng.choice([90, len(text)])
        for _ in range(rng.randint(1, 4)):
            at = rng.randrange(end)
            text[at : at + rng.randint(0, 3)] = rng.choices('X-19. \nTF"=', k=2)
        try:
            catalog.read_upload("a.xyz", "".join(text))
        except SelectionError:
            refused += 1
    assert 0 < refused < 200


MOF_74 = {
    "topology": "hcb",
    "nodes": {"0": "Zn-MOF-74"},
    "edges": {"0-0": "dobdc-ring"},
}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            {"topology": "pcu", "edges": {}},
            "Zn-MOF-74 is a rod, but no edges of pcu repeat in one "
            "direction only, where it could lie. Lower the symmetry",
        ),
        (
            {"topology": "stack", "edges": {}},
            "Zn-MOF-74 is a rod and needs a layer net, such as hcb or sql, "
            "but stack is a chain.",
        ),
        (
            {"nodes": {"0": "Zn2-bdc2"}},
            "Zn2-bdc2 is a sheet and needs a chain of sheets, which is the "
            "net stack, but hcb is a layer.",
        ),
        (
            {
                "topology": "two",
                "nodes": {"0": "Zn-MOF-74", "1": "Zn2-bdc2"},
                "edges": {},
            },
            "Zn2-bdc2 is a sheet and needs a chain of sheets",
        ),
        (
            {"topology": "etb", "edges": {"-1": "N10", "-2": "Zn-MOF-74"}},
            "N10 has 3 connection points, but a linker on a net with rods "
            "needs an even number",
        ),
        (
            {
                "topology": "pcu",
                "nodes": {"0": "N16"},
                "edges": {"0-0": "Al-MIL-53"},
            },
            "Al-MIL-53 is a rod, which goes on edges only together with the "
            "nodes at their ends.",
        ),
        (
            {"edges": {"0-0": "Al-MIL-53"}},
            "Al-MIL-53 is a rod, which goes on the nodes of a net and cannot "
            "be a linker.",
        ),
        (
            {"topology": "sql", "nodes": {"0": "Zn-dobpdc"}, "edges": {}},
            "Zn-dobpdc has 3 connection points per period, but node type 0 "
            "has 4 neighbors",
        ),
        ({"mirror": "maybe"}, "one of auto, allow, forbid"),
    ],
)
def test_impossible_rods_and_sheets_are_explained(
    layer_client, change, expected
):
    """A sentence says what does not go together before the build starts."""
    answer = layer_client.post("/api/builds", MOF_74 | change)
    assert_refused(answer, 400, expected)


def test_a_net_tells_where_rods_and_sheets_can_lie(client):
    """The page offers a rod or sheet together with the edges that it takes."""
    ask = functools.partial(client.post, "/api/topologies")
    [choice] = ask({"topology": "etb"}).json["strands"]
    strands = choice.pop("strands")
    assert choice == {"kind": "rod", "classes": ["-2"], "node_types": [0]}
    assert sorted(i for slots in strands for i in slots) == [*range(18)]
    assert {len(slots) for slots in strands} == {3}
    assert ask({"topology": "pcu"}).json["strands"] == []
    lower = ask({"topology": "pcu", "symmetry": "0"}).json["strands"]
    assert [each["kind"] for each in lower] == ["rod", "sheet"]


@pytest.mark.parametrize("offered", [False, True])
def test_mirror_images_need_a_builder_that_offers_them(
    client, monkeypatch, offered
):
    """The choice for ordinary blocks appears as soon as Builder has it."""
    monkeypatch.setattr(selection, "BUILDER_MIRRORS", offered)
    monkeypatch.setattr(builds, "build_or_pack", echo_options)
    answer = client.post("/api/builds", HKUST1 | {"mirror": "forbid"})
    if offered:
        assert answer.lines == [{"mirror": False}]
        code = client.post("/api/code", HKUST1 | {"mirror": "forbid"}).json
        assert "    mirror=False,\n" in code["code"]
    else:
        assert_refused(answer, 400, "Only rods and sheets")


def test_contacts_are_told_when_the_builder_measures_them(
    database,
):
    """Ordinary blocks may overlap or be mirrored as rods and sheets may."""
    blocks = {
        t: database.get_building_block(name)
        for t, name in enumerate(["N10", "N409"])
    }
    framework = pormake.Builder().build_by_type(
        database.get_topology("tbo"), blocks, max_enlarged_atoms=0
    )
    framework.info |= {"min_contact": 0.5, "mirrored": [0]}
    result = builds.describe_framework(framework, "title")
    assert (result["min_contact"], result["overlaps"]) == (0.5, True)
    assert result["mirrored"] == ["N10"]


def test_rods_that_do_not_fit_are_explained(layer_client):
    """What only the build can tell is no crash of the build either."""
    body = MOF_74 | {"nodes": {"0": "Al-MIL-53"}, "edges": {}}
    [result] = layer_client.post("/api/builds", body).lines
    assert "found no structure" in result["error"]
    assert "on hcb" in result["error"]


def make_selection(layer_client):
    """Return the arguments of a build of rods."""
    selection = Selection(Net("hcb"), {0: "Zn-dobpdc"})
    net = layer_client.app._catalog.open_net(selection.net).topology
    load = pormake.load_periodic_block
    return selection, net, resolve_blocks(selection, net, load)


def test_answer_with_many_arrangements_is_limited(layer_client):
    """The best are sent, and the visitor learns how many there are."""
    arguments = make_selection(layer_client)
    result = builds.build(*arguments, max_atoms=30000)
    assert result["n_arrangements"] == len(result["arrangements"]) == 2
    limited = builds.build(*arguments, max_atoms=100)  # one has 84
    assert limited["n_arrangements"] == 2
    assert limited["arrangements"] == result["arrangements"][:1]


def test_rods_get_a_larger_cell_if_they_need_it(layer_client):
    """Neighbors are turned in different ways in the crystal of this rod."""
    body = {"topology": "sql", "nodes": {"0": "R101"}, "edges": {"0-0": "E14"}}
    [result] = layer_client.post("/api/builds", body).lines
    best = result["arrangements"][0]
    assert best["is_enlarged"]
    assert best["cells"] in {"1x2x1", "2x1x1"}
    assert best["n_atoms"] == len(best["owners"]) == 68
    # The slots of both cells: a rod, and an edge in two directions.
    assert [slot["slot"] for slot in best["slots"]] == [0, 1, 2, 3, 4, 5]
    assert set(best["owners"]) == set(range(6))

    kept = body | {"max_enlarged_atoms": 0}
    [result] = layer_client.post("/api/builds", kept).lines
    assert "do not fit together on sql" in result["error"]
    code = layer_client.post("/api/code", kept).json["code"]
    assert "node_bbs, edge_bbs, max_enlarged_atoms=0\n" in code


def test_arrangements_with_cells_of_other_sizes_are_counted(layer_client):
    """All that are shown together have no more atoms than one may have."""

    def shown(max_atoms):
        frameworks = [
            types.SimpleNamespace(atoms=range(n)) for n in (100, 50, 50, 50)
        ]
        return builds._count_shown(frameworks, max_atoms)

    assert [shown(n) for n in (10, 149, 150, 200, 250, 999)] == [
        1, 1, 2, 3, 4, 4,
    ]  # fmt: skip


@pytest.mark.parametrize("empty", [0, 1, 2])
def test_direct_bonds_add_no_atoms_to_the_size(layer_client, database, empty):
    """Of three honeycomb edges only two have linkers, in any order."""
    net = layer_client.app._catalog.open_net(Net("hcb")).topology
    node, linker = database.get_bb("N19"), database.get_bb("E14")
    n_atoms = 2 * node.n_atoms + 2 * linker.n_atoms
    slots = {net.edge_indices[empty]: None}
    blocks = Blocks({0: node}, {(0, 0): linker}, slots)
    builds.check_size(net, blocks, max_atoms=n_atoms)
    with pytest.raises(SelectionError, match=f"about {2 * n_atoms} atoms"):
        builds.check_size(net, blocks, max_atoms=2 * n_atoms - 1, copies=2)


def test_atoms_of_all_linkers_on_an_edge_are_counted(layer_client):
    """An edge between rods stands for several linkers."""
    net = layer_client.app._catalog.open_net(Net("hcb")).topology
    rod = pormake.load_periodic_block("Zn-MOF-74")
    linker = pormake.load_periodic_block("phenylene")
    # Two rods, and two linkers on each of three edges.
    n_atoms = 2 * rod.n_atoms + 6 * linker.n_atoms
    blocks = Blocks({0: rod}, {(0, 0): linker}, {})
    with pytest.raises(SelectionError, match=f"about {n_atoms} atoms"):
        builds.check_size(net, blocks, max_atoms=10)


def test_doubts_stand_with_the_arrangement_they_are_about(layer_client):
    """A warning about one arrangement says nothing about the others."""
    # A bent linker that may fold back onto its rod.
    body = MOF_74 | {
        "nodes": {"0": "Zn-IRMOF-74"},
        "edges": {"0-0": "E19"},
    }
    [result] = layer_client.post("/api/builds", body).lines
    for arrangement in result["arrangements"]:
        assert arrangement["overlaps"] == (arrangement["min_contact"] < 0.75)
        assert arrangement["overlaps"] == any(
            "Atoms overlap" in w for w in arrangement["warnings"]
        )
    assert result["arrangements"][-1]["overlaps"]
    assert not any("overlap" in w for w in result["warnings"])


def test_code_for_rods_names_only_what_is_needed(layer_client):
    """The script loads each block from where it is."""
    body = MOF_74 | {"supercell": "2x1x1", "mirror": "forbid"}
    code = layer_client.post("/api/code", body).json["code"]
    assert 'load_periodic_block("Zn-MOF-74")' in code
    assert "    topology, node_bbs, edge_bbs, mirror=False\n" in code
    body = {"topology": "stack", "nodes": {"0": "a.xyz"}}
    body["endless"] = ["a.xyz"]
    code = layer_client.post("/api/code", body).json["code"]
    assert "topology = pm.stack()" in code
    assert 'pm.PeriodicBlock("a.xyz")' in code
    assert "Database" not in code


@pytest.mark.parametrize("arrangement", [0, -1, "2", 1.5, True, None, 10**9])
def test_malformed_arrangements_are_refused(layer_client, arrangement):
    """The number ends up in the code, so it has to be one."""
    body = MOF_74 | {"arrangement": arrangement}
    assert layer_client.post("/api/code", body).status == 400


# Crystals that are taken apart

MOF_5 = {"topology": "pcu", "nodes": {"0": "N16"}, "edges": {"0-0": "E14"}}


@pytest.mark.parametrize(
    "change",
    [
        {"filename": "../a.cif"},
        {"filename": "a.xyz"},
        {"text": None},
        {"convention": "other"},
        {"convention": ["blocks"]},
        {"solvent": True},
        {"hydrogen": None},
        {"hydrogen_bonds": "yes"},
        {"ambiguous": "maybe"},
        {"net": "regular"},
        {"framework": -1},
        {"blocks": ["E14"]},
        {"blocks": {"linker1": 3}},
        {"blocks": {f"linker{k}": "E14" for k in range(100)}},
    ],
    ids=str,
)
def test_malformed_wishes_about_a_crystal_are_refused(client, change):
    """No process is started for them, and no code is written."""
    body = {"filename": "a.cif", "text": "", "blocks": {"linker1": "E14"}}
    path = "/api/decompositions/builds"
    assert client.post(path, body | change).status == 400


@pytest.mark.parametrize("seconds", [-1, 10**6, "5", True, None])
def test_time_for_a_proof_is_limited(client, seconds):
    """Nobody can keep a process busy for longer than the page allows."""
    body = {"filename": "a.cif", "text": "", "seconds": seconds}
    assert client.post("/api/decompositions", body).status == 400


def test_large_crystals_are_not_taken_apart(client):
    """The page says how large they may be and who can change that."""
    [mof_5] = client.post("/api/builds", MOF_5).lines
    for task, arguments in (
        (decompositions.take_apart, (1, 1)),
        (decompositions.rebuild, ({}, "ideal", 0, Changes(), ("H", None))),
    ):
        answer = task(
            "a.cif", mof_5["cif"], decompositions.Options(), 423, *arguments
        )
        answer = answer if isinstance(answer, dict) else next(answer)
        assert "a.cif has 424 atoms" in answer["error"]
        assert "--max-atoms" in answer["error"]


@pytest.mark.parametrize(
    ("cells", "expected"), [((1, 1, 1), 664), ((2, 1, 3), 6 * 664)]
)
def test_exchange_for_large_blocks_is_limited(client, cells, expected):
    """The size is known before anything is built."""
    [mof_5] = client.post("/api/builds", MOF_5).lines
    linker = pormake.Database().get_building_block("E34")
    answer = decompositions.rebuild(
        "a.cif",
        mof_5["cif"],
        decompositions.Options(),
        424,
        {"linker1": linker},
        "ideal",
        0,
        Changes(cells=cells),
        ("H", None),
    )
    assert f"about {expected} atoms" in answer["error"]


def test_a_square_metal_can_go_between_two_pairs_of_donors(layer_client):
    body = {
        "topology": "hcb",
        "nodes": {"0": "N_hexaiminotriphenylene"},
        "edges": {"0-0": "N_bischelate_Ni"},
    }
    [result] = layer_client.post("/api/builds", body).lines
    assert result["n_atoms"] == 75
