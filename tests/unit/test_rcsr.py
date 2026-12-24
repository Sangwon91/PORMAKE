"""Pin how RCSR data is downloaded, cached, and looked up.

Every test except the ``network`` one talks to a local HTTP server that
stands in for both RCSR mirrors.
"""

import contextlib
import importlib.metadata
import logging
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import pormake
from pormake import rcsr
from pormake.log import logger
from pormake.net import NetDescription


def net_record(name):
    """Return a minimal 3-periodic record in the RCSR layout."""
    lines = ["start", "1", name, "1a", "0", "0", "0", "0", "0"]
    lines += ["Pm-3m 221", "1 1 1 90 90 90"]
    lines += ["1", "V1 6", "0 0 0", "0,0,0", "1 a", "m-3m", "48"]
    lines += ["1", "E1 2", "0.5 0 0", "1/2,0,0", "3 d", "4/mm.m"]
    lines += ["1", "1", "8", "[4^12]", name]
    lines += ["6 18 38 66 102 146 198 258 326 402 1561"]
    return "\n".join(lines)


def layer_record(name):
    """Return a minimal 2-periodic record in the RCSR layout."""
    lines = ["start", "1", name, "0", "0", "0", "0"]
    lines += ["p6mm", "P6/mmm 191", "1.7 1.7 10 90 90 120"]
    lines += ["1", "V1 3", "0.333 0.667 0", "1/3,2/3,0", "3 6 9 19", "6^3"]
    return "\n".join(lines)


def rod_record(name):
    """Return a minimal 1-periodic record in the RCSR layout."""
    lines = ["start", "1", name, "0", "0", "p1", "P1 1", "1 1 1 90 90 90"]
    lines += ["1", "V1 2 0 0 0", "1", "E1 0 0 0.5"]
    return "\n".join(lines)


def data_file(make_record, names, minimum):
    """Return a whole data file holding at least ``minimum`` records."""
    filler = [f"x{i:04d}" for i in range(minimum - len(names))]
    records = [make_record(name) for name in [*names, *filler]]
    return ("\n".join(records) + "\nstart\n-1\n\n").encode()


def default_files():
    """Return the content that a healthy mirror serves."""
    return {
        "3dall.txt": data_file(net_record, ["pcu", "dia", "srs-c*"], 1000),
        "2dall.txt": data_file(layer_record, ["hcb", "sql"], 100),
        "1dall.txt": data_file(rod_record, ["qaa"], 10),
    }


class FakeRcsr:
    """Serve two mirrors, ``/primary/`` and ``/fallback/``, from memory."""

    def __init__(self):
        files = default_files()
        self.files = {"primary": dict(files), "fallback": dict(files)}
        self.versions = {"primary": "v1", "fallback": "v1"}
        self.status = {}  # mirror -> forced status code
        self.dropped_bytes = 0  # cut off the end of every body
        self.requests = []  # (mirror, filename, headers)

    def requested(self):
        """Return the mirror and file name of every request so far."""
        return [(mirror, name) for mirror, name, _ in self.requests]

    def respond(self, handler):
        """Answer one GET request and record it."""
        mirror, filename = handler.path.strip("/").split("/")
        self.requests.append((mirror, filename, dict(handler.headers)))
        etag = f'"{self.versions[mirror]}-{filename}"'
        status = self.status.get(mirror, 200)
        if status == 200 and handler.headers.get("If-None-Match") == etag:
            status = 304
        body = self.files[mirror][filename] if status == 200 else b""
        handler.send_response(status)
        handler.send_header("ETag", etag)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body[: len(body) - self.dropped_bytes])


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    """Keep tests away from the user's cache, proxies, and settings."""
    monkeypatch.setenv("PORMAKE_CACHE_DIR", str(tmp_path / "cache"))
    # If the client ever ignored that, fake nets would land in the real cache.
    for name in ("HOME", "USERPROFILE", "LOCALAPPDATA", "XDG_CACHE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.delenv("PORMAKE_OFFLINE", raising=False)
    monkeypatch.setenv("no_proxy", "*")


@pytest.fixture
def server(monkeypatch, request):
    """Point the client at a fake server; the real one if network-marked."""
    if request.node.get_closest_marker("network"):
        yield None
        return
    fake = FakeRcsr()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            fake.respond(self)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.01}
    )
    thread.start()
    root = f"http://127.0.0.1:{httpd.server_port}"
    monkeypatch.setattr(
        rcsr, "BASE_URLS", (f"{root}/primary/", f"{root}/fallback/")
    )
    yield fake
    httpd.shutdown()
    httpd.server_close()
    thread.join()


@pytest.fixture
def cache(tmp_path):
    """Return the cache directory in use, which does not exist yet."""
    return tmp_path / "cache"


@pytest.fixture
def log_records():
    """Collect records of PORMAKE's logger, which does not propagate."""
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    yield records
    logger.removeHandler(handler)


def cached_files(cache):
    """Return the names of all files in the cache, temporary ones included."""
    return sorted(p.name for p in cache.iterdir()) if cache.exists() else []


def test_get_downloads_only_the_nets_file_on_first_use(server, cache):
    net = rcsr.RcsrClient().get("pcu")

    assert isinstance(net, NetDescription)
    assert (net.name, net.periodicity) == ("pcu", 3)
    assert server.requested() == [("primary", "3dall.txt")]
    assert (cache / "3dall.txt").read_bytes() == default_files()["3dall.txt"]


def test_request_identifies_only_the_library_and_its_version(server):
    rcsr.RcsrClient().get("pcu")

    headers = server.requests[0][2]
    version = importlib.metadata.version("pormake")
    assert headers["User-Agent"] == f"pormake/{version}"
    assert set(headers) <= {
        "User-Agent",
        "Host",
        "Accept-Encoding",
        "Connection",
    }


@pytest.mark.parametrize(
    ("name", "periodicity", "files"),
    [
        ("hcb", 2, ["3dall.txt", "2dall.txt"]),
        ("qaa", 1, ["3dall.txt", "2dall.txt", "1dall.txt"]),
    ],
)
def test_get_searches_nets_then_layers_then_rods(
    server, name, periodicity, files
):
    net = rcsr.RcsrClient().get(name)

    assert (net.name, net.periodicity) == (name, periodicity)
    assert server.requested() == [("primary", f) for f in files]


def test_cached_files_are_used_without_network(server):
    rcsr.RcsrClient().get("pcu")
    server.requests.clear()

    assert rcsr.RcsrClient().get("dia").name == "dia"
    assert rcsr.RcsrClient().get("srs-c*").name == "srs-c*"
    assert server.requests == []


def test_cached_layer_is_found_without_downloading_the_nets(server, cache):
    cache.mkdir()
    (cache / "2dall.txt").write_bytes(default_files()["2dall.txt"])

    assert rcsr.RcsrClient(offline=True).get("hcb").periodicity == 2
    assert server.requests == []


def test_explicit_cache_dir_wins_over_environment(server, tmp_path):
    rcsr.RcsrClient(cache_dir=tmp_path / "mine").get("pcu")

    assert (tmp_path / "mine" / "3dall.txt").is_file()
    assert not (tmp_path / "cache").exists()


def test_names_are_sorted_and_filtered_by_periodicity(server):
    client = rcsr.RcsrClient()

    layers = client.names(periodicity=2)
    assert server.requested() == [("primary", "2dall.txt")]
    assert layers == sorted(layers)
    assert {"hcb", "sql"} <= set(layers)
    assert "pcu" not in layers

    everything = client.names()
    assert everything == sorted(everything)
    assert {"pcu", "hcb", "qaa"} <= set(everything)


def test_names_rejects_unknown_periodicity(server):
    with pytest.raises(ValueError, match="periodicity"):
        rcsr.RcsrClient().names(periodicity=0)


@pytest.mark.parametrize("name", ["pcuu", "PCU"])
def test_unknown_name_suggests_close_matches(server, name):
    with pytest.raises(KeyError) as caught:
        rcsr.RcsrClient().get(name)

    assert isinstance(caught.value, rcsr.TopologyNotFoundError)
    # Not the quoted literal that a plain KeyError prints.
    assert str(caught.value).startswith(f"RCSR has no readable net '{name}'.")
    assert "Did you mean: pcu" in str(caught.value)


def test_damaged_cached_file_never_causes_an_unexpected_error(server, cache):
    """Whatever lines are damaged, there is a net or a documented error."""
    intact = data_file(net_record, ["pcu", "dia"], 2).split(b"\n")
    rng = random.Random(0)
    cache.mkdir()
    for _ in range(300):
        damaged = list(intact)
        for _ in range(rng.randrange(1, 4)):
            line = rng.randrange(len(damaged))
            damaged[line] = rng.choice([b"", rng.randbytes(3)])
        (cache / "3dall.txt").write_bytes(b"\n".join(damaged))

        with contextlib.suppress(rcsr.RcsrCacheError, rcsr.RcsrOfflineError):
            rcsr.RcsrClient(offline=True).get("pcu")


@pytest.mark.parametrize("content", [b"<html>oops</html>", b""])
def test_unusable_cached_file_names_itself(server, cache, content):
    cache.mkdir()
    (cache / "3dall.txt").write_bytes(content)

    with pytest.raises(rcsr.RcsrCacheError, match=r"3dall\.txt"):
        rcsr.RcsrClient().get("pcu")
    assert server.requests == []


def test_fallback_url_is_used_and_logged_when_primary_fails(
    server, log_records
):
    server.status["primary"] = 500

    assert rcsr.RcsrClient().get("pcu").name == "pcu"

    assert server.requested() == [
        ("primary", "3dall.txt"),
        ("fallback", "3dall.txt"),
    ]
    assert any(
        r.levelno == logging.INFO
        and "insecure HTTP" in r.getMessage()
        and "/fallback/" in r.getMessage()
        for r in log_records
    )


@pytest.mark.parametrize(
    "body",
    [
        b"<!DOCTYPE html><html><body>Rate limited</body></html>",
        data_file(net_record, ["pcu"], 3),
        b"start\n",
        b"",
    ],
    ids=["html", "too-few-records", "bare-start", "empty"],
)
def test_unusable_download_is_rejected_and_not_cached(server, cache, body):
    server.files["primary"]["3dall.txt"] = body
    server.files["fallback"]["3dall.txt"] = body

    with pytest.raises(rcsr.RcsrDownloadError) as caught:
        rcsr.RcsrClient().get("pcu")

    message = str(caught.value)
    assert all(url in message for url in rcsr.BASE_URLS)
    assert str(cache / "3dall.txt") in message
    assert cached_files(cache) == []


def test_garbage_from_primary_falls_back_to_second_url(server, cache):
    server.files["primary"]["3dall.txt"] = b"<html></html>"

    assert rcsr.RcsrClient().get("pcu").name == "pcu"
    assert (cache / "3dall.txt").read_bytes() == default_files()["3dall.txt"]


def test_download_cut_off_after_many_good_records_is_rejected(server, cache):
    # Exactly the end marker is lost: all the records are readable.
    server.dropped_bytes = len(b"start\n-1\n\n")

    with pytest.raises(rcsr.RcsrDownloadError, match="complete"):
        rcsr.RcsrClient().get("pcu")
    assert cached_files(cache) == []


def test_oversized_response_is_rejected(server, cache, monkeypatch):
    monkeypatch.setattr(rcsr, "MAX_BYTES", 1000)

    with pytest.raises(rcsr.RcsrDownloadError, match="larger than"):
        rcsr.RcsrClient().get("pcu")
    assert cached_files(cache) == []


def test_offline_client_never_opens_a_connection(server):
    client = rcsr.RcsrClient(offline=True)

    with pytest.raises(rcsr.RcsrOfflineError, match=r"3dall\.txt"):
        client.get("pcu")
    with pytest.raises(rcsr.RcsrOfflineError):
        client.names()
    with pytest.raises(rcsr.RcsrOfflineError):
        client.update()
    assert server.requests == []


@pytest.mark.parametrize(("value", "offline"), [("1", True), ("0", False)])
def test_offline_environment_variable(server, monkeypatch, value, offline):
    monkeypatch.setenv("PORMAKE_OFFLINE", value)

    assert rcsr.RcsrClient().offline is offline
    assert rcsr.RcsrClient(offline=not offline).offline is not offline


@pytest.mark.parametrize(
    ("platform", "environment", "expected"),
    [
        ("linux", {"PORMAKE_CACHE_DIR": "/c/own"}, "/c/own"),
        ("linux", {"XDG_CACHE_HOME": "/c/xdg"}, "/c/xdg/pormake"),
        ("darwin", {"XDG_CACHE_HOME": "/c/xdg"}, "/c/xdg/pormake"),
        ("darwin", {}, "/home/u/Library/Caches/pormake"),
        ("linux", {}, "/home/u/.cache/pormake"),
        ("win32", {"LOCALAPPDATA": "/c/local"}, "/c/local/pormake"),
    ],
)
def test_default_cache_dir(monkeypatch, platform, environment, expected):
    for name in ("PORMAKE_CACHE_DIR", "XDG_CACHE_HOME", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HOME", "/home/u")
    monkeypatch.setattr(sys, "platform", platform)

    assert rcsr.RcsrClient().cache_dir == Path(expected)


def test_update_keeps_files_the_server_reports_unchanged(server, cache):
    client = rcsr.RcsrClient()
    client.update()
    before = {p: p.stat().st_mtime_ns for p in cache.iterdir()}
    server.requests.clear()

    client.update()

    assert [h.get("If-None-Match") for _, _, h in server.requests] == [
        '"v1-3dall.txt"',
        '"v1-2dall.txt"',
        '"v1-1dall.txt"',
    ]
    assert {p: p.stat().st_mtime_ns for p in cache.iterdir()} == before


def test_update_replaces_changed_files_for_a_live_client(server):
    client = rcsr.RcsrClient()
    with pytest.raises(rcsr.TopologyNotFoundError):
        client.get("new-net")

    server.files["primary"]["3dall.txt"] = data_file(
        net_record, ["pcu", "new-net"], 1000
    )
    server.versions["primary"] = "v2"
    client.update()

    assert client.get("new-net").name == "new-net"


def test_update_sees_what_a_parallel_process_downloaded(server):
    client = rcsr.RcsrClient()
    client.get("pcu")
    server.files["primary"]["3dall.txt"] = data_file(
        net_record, ["pcu", "new-net"], 1000
    )
    server.versions["primary"] = "v2"
    rcsr.RcsrClient().update()

    client.update()

    assert client.get("new-net").name == "new-net"


def test_update_does_not_trust_the_etag_of_an_edited_file(server, cache):
    client = rcsr.RcsrClient()
    client.get("pcu")
    (cache / "3dall.txt").write_bytes(b"edited by hand")
    server.requests.clear()

    client.update()

    assert "If-None-Match" not in server.requests[0][2]
    assert client.get("pcu").name == "pcu"


def test_update_tolerates_a_damaged_etag_file(server, cache):
    client = rcsr.RcsrClient()
    client.get("pcu")
    (cache / "3dall.txt.etag").write_bytes(b"\xff")
    server.requests.clear()

    client.update()

    assert "If-None-Match" not in server.requests[0][2]
    assert client.get("pcu").name == "pcu"


def test_failed_update_keeps_the_cached_file(server, cache):
    client = rcsr.RcsrClient()
    client.get("pcu")
    server.status.update(primary=503, fallback=503)

    with pytest.raises(rcsr.RcsrDownloadError):
        client.update()

    assert (cache / "3dall.txt").read_bytes() == default_files()["3dall.txt"]
    assert client.get("pcu").name == "pcu"


def test_reader_of_the_old_file_is_not_disturbed_by_update(server, cache):
    client = rcsr.RcsrClient()
    client.get("pcu")
    server.files["primary"]["3dall.txt"] = data_file(
        net_record, ["pcu", "new-net"], 1000
    )
    server.versions["primary"] = "v2"

    with (cache / "3dall.txt").open("rb") as reader:
        client.update()
        assert reader.read() == default_files()["3dall.txt"]


def test_failed_write_is_explained_and_leaves_nothing(server, cache):
    # A directory in place of the file makes the final rename fail.
    (cache / "3dall.txt").mkdir(parents=True)

    with pytest.raises(rcsr.RcsrCacheError, match="PORMAKE_CACHE_DIR"):
        rcsr.RcsrClient().get("pcu")
    assert cached_files(cache) == ["3dall.txt"]


def test_concurrent_writers_all_succeed(server, cache):
    with ThreadPoolExecutor(8) as pool:
        names = list(
            pool.map(lambda _: rcsr.RcsrClient().get("pcu").name, range(16))
        )

    assert names == ["pcu"] * 16
    assert (cache / "3dall.txt").read_bytes() == default_files()["3dall.txt"]
    assert cached_files(cache) == ["3dall.txt", "3dall.txt.etag"]


def test_database_downloads_an_unbundled_topology(server, monkeypatch):
    monkeypatch.setattr(
        pormake.Topology,
        "from_net",
        staticmethod(lambda net, local_structure_func=None: net),
        raising=False,
    )
    database = pormake.Database()

    assert database.get_topology("srs-c*").name == "srs-c*"
    assert "hcb" in database.rcsr_topology_list
    database.update_topologies()
    assert server.requests[-1][2]["If-None-Match"] == '"v1-1dall.txt"'


@pytest.mark.network
@pytest.mark.parametrize("base_url", rcsr.BASE_URLS, ids=["https", "http"])
def test_published_files_can_be_fetched(monkeypatch, cache, base_url):
    monkeypatch.delenv("no_proxy")
    monkeypatch.setattr(rcsr, "BASE_URLS", (base_url,))
    client = rcsr.RcsrClient()

    client.update()
    before = {p: p.stat().st_mtime_ns for p in cache.glob("*.txt")}
    client.update()

    assert {p: p.stat().st_mtime_ns for p in cache.glob("*.txt")} == before
    assert len(client.names(periodicity=3)) > 3000
    assert client.get("pcu").periodicity == 3
    assert client.get("hcb").periodicity == 2
    assert client.get(client.names(periodicity=1)[0]).periodicity == 1
