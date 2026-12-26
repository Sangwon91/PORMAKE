"""Pin how RCSR data is downloaded, cached, and looked up.

Every test except the ``network`` one talks to a local HTTP server that
stands in for both RCSR mirrors.
"""

import contextlib
import importlib.metadata
import logging
import random
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import pormake
from pormake.nets import rcsr
from pormake.nets.net import NetDescription
from pormake.platform.log import logger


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
        self.delay = 0  # seconds before every answer
        self.trickle = 0  # seconds between the bytes of a body
        self.requests = []  # (mirror, filename, headers)

    def requested(self):
        """Return the mirror and file name of every request so far."""
        return [(mirror, name) for mirror, name, _ in self.requests]

    def respond(self, handler):
        """Answer one GET request and record it."""
        time.sleep(self.delay)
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
        # Ends on its own, should a client ever wait for all of it.
        for byte in body[:100] if self.trickle else b"":
            with contextlib.suppress(OSError):
                handler.wfile.write(bytes([byte]))
            time.sleep(self.trickle)
        with contextlib.suppress(OSError):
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


def test_descriptions_tell_what_is_missing(server, cache):
    """One file at hand is better than none."""
    rcsr.RcsrClient().names(2)
    nets, errors = rcsr.RcsrClient(offline=True).descriptions()
    assert "hcb" in nets
    assert [type(error) for error in errors] == [rcsr.RcsrOfflineError] * 2
    nets, errors = rcsr.RcsrClient(offline=True).descriptions(2)
    assert "hcb" in nets
    assert not errors


def test_descriptions_wait_only_once_for_a_dead_server(server):
    server.status = {"primary": 500, "fallback": 500}
    nets, errors = rcsr.RcsrClient().descriptions()
    assert not nets
    assert [type(error) for error in errors] == [rcsr.RcsrDownloadError]
    assert len(server.requests) == 2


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


def warnings_in(records):
    """Return the messages that a user sees at the usual log level."""
    return [r.getMessage() for r in records if r.levelno >= logging.WARNING]


def test_fallback_url_is_used_and_logged_when_primary_fails(
    server, log_records
):
    server.status["primary"] = 500

    assert rcsr.RcsrClient().get("pcu").name == "pcu"

    assert server.requested() == [
        ("primary", "3dall.txt"),
        ("fallback", "3dall.txt"),
    ]
    [warning] = warnings_in(log_records)
    assert "insecure HTTP" in warning
    assert "/fallback/" in warning


def test_update_replaces_what_the_fallback_served(server):
    """A mirror cannot make the main server confirm its own version."""
    server.files["fallback"]["3dall.txt"] = data_file(
        net_record, ["pcu", "forged"], 1000
    )
    server.status["primary"] = 503
    client = rcsr.RcsrClient()
    assert client.get("forged").name == "forged"

    # The ETag that the mirror sent is the one of the file at the main server.
    del server.status["primary"]
    client.update()

    assert "dia" in client.names(3)
    assert "forged" not in client.names(3)


@pytest.mark.parametrize("origin", ["main server", "by hand", "read-only"])
def test_update_keeps_a_good_copy_while_the_main_server_is_down(
    server, cache, origin
):
    """The mirror may lag behind; its file must not replace a newer one."""
    server.files["primary"]["3dall.txt"] = data_file(
        net_record, ["pcu", "new-net"], 1000
    )
    if origin == "read-only":
        cache.write_text("a file where the directory should be")
    client = rcsr.RcsrClient()
    client.get("new-net")
    if origin == "by hand":
        (cache / "3dall.txt.etag").unlink()
        client = rcsr.RcsrClient()
    server.status["primary"] = 503
    server.requests.clear()

    with pytest.raises(
        rcsr.RcsrDownloadError, match="older than the copy at hand"
    ):
        client.update()

    assert client.get("new-net").name == "new-net"
    assert server.requested() == [("primary", "3dall.txt")]
    if origin != "read-only":
        assert rcsr.RcsrClient().get("new-net").name == "new-net"


def test_update_from_the_fallback_repairs_a_damaged_copy(server, cache):
    rcsr.RcsrClient().get("pcu")
    (cache / "3dall.txt").write_bytes(b"cut off")
    server.status["primary"] = 503

    client = rcsr.RcsrClient()
    client.update()

    assert client.get("pcu").name == "pcu"


def test_update_from_the_fallback_replaces_its_own_older_copy(server):
    server.status["primary"] = 503
    client = rcsr.RcsrClient()
    client.get("pcu")
    server.files["fallback"]["3dall.txt"] = data_file(
        net_record, ["pcu", "new-net"], 1000
    )
    server.versions["fallback"] = "v2"

    client.update()

    assert client.get("new-net").name == "new-net"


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
    monkeypatch.setenv("USERPROFILE", "/home/u")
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


def test_unwritable_cache_keeps_the_download_for_the_session(
    server, cache, log_records
):
    """Containers and clusters often have a home that is read-only."""
    # A directory in place of the file makes the final rename fail.
    (cache / "3dall.txt").mkdir(parents=True)
    (cache / "2dall.txt").mkdir()
    client = rcsr.RcsrClient()

    assert client.get("pcu").name == "pcu"
    assert client.get("hcb").name == "hcb"
    assert client.get("dia").name == "dia"

    assert len(server.requests) == 2
    [warning] = warnings_in(log_records)
    assert "PORMAKE_CACHE_DIR" in warning
    assert cached_files(cache) == ["2dall.txt", "3dall.txt"]


def test_update_works_with_an_unwritable_cache(server, cache):
    """The new data counts, although the old file stays on the disk."""
    rcsr.RcsrClient().update()
    server.files["primary"]["3dall.txt"] = data_file(
        net_record, ["pcu", "new-net"], 1000
    )
    server.versions["primary"] = "v2"
    client = rcsr.RcsrClient()

    cache.chmod(0o500)
    try:
        client.update()
        assert client.get("new-net").name == "new-net"
    finally:
        cache.chmod(0o700)


def test_missing_home_directory_is_explained(server, monkeypatch):
    """A user id without an account has none, as in some containers."""

    def no_home():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("PORMAKE_CACHE_DIR")
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setattr(rcsr.sys, "platform", "linux")
    monkeypatch.setattr(rcsr.Path, "home", no_home)

    with pytest.raises(rcsr.RcsrCacheError, match="PORMAKE_CACHE_DIR"):
        rcsr.RcsrClient()


def test_failed_download_is_not_repeated_for_every_name(server):
    """Behind some firewalls each attempt takes a minute.

    Scripts tend to make a new database for every name.
    """
    server.status.update(primary=503, fallback=503)

    for name in ("a", "b", "c"):
        with pytest.raises(rcsr.RcsrDownloadError, match="cannot download"):
            rcsr.RcsrClient().get(name)
    assert len(server.requests) == 2

    server.status.clear()
    rcsr.RcsrClient().update()
    assert rcsr.RcsrClient().get("pcu").name == "pcu"


def test_failed_download_is_repeated_after_a_while(server, monkeypatch):
    """A page that is served for days recovers without a restart."""
    server.status.update(primary=503, fallback=503)
    client = rcsr.RcsrClient()
    with pytest.raises(rcsr.RcsrDownloadError):
        client.get("pcu")

    server.status.clear()
    now = time.monotonic()
    monkeypatch.setattr(
        rcsr.time, "monotonic", lambda: now + rcsr.RETRY_SECONDS + 1
    )
    assert client.get("pcu").name == "pcu"


def test_failed_download_does_not_block_another_cache_or_server(
    server, tmp_path, monkeypatch
):
    server.status.update(primary=503, fallback=503)
    with pytest.raises(rcsr.RcsrDownloadError):
        rcsr.RcsrClient().get("pcu")
    server.status.clear()

    # The message tells where to put the file, which differs.
    other_cache = rcsr.RcsrClient(cache_dir=tmp_path / "other")
    assert other_cache.get("pcu").name == "pcu"

    monkeypatch.setattr(rcsr, "BASE_URLS", rcsr.BASE_URLS[:1])
    assert rcsr.RcsrClient().get("pcu").name == "pcu"


def test_error_of_a_remembered_failure_collects_no_notes(server):
    """Callers add notes to the error; the next one must start without."""
    server.status.update(primary=503, fallback=503)
    client = rcsr.RcsrClient()
    for _ in range(2):
        with pytest.raises(rcsr.RcsrDownloadError) as caught:
            client.get("pcu")
        assert not hasattr(caught.value, "__notes__")
        caught.value.add_note("Did you mean something else?")


def test_connecting_gives_up_sooner_than_reading(server, monkeypatch):
    """A firewall that drops packets is noticed soon, a slow answer waited for.

    The host may have many addresses, and each is tried for this long.
    """
    connected = []
    original = socket.create_connection

    def create_connection(address, timeout, *args, **kwargs):
        connected.append(timeout)
        return original(address, timeout, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", create_connection)
    monkeypatch.setattr(rcsr, "CONNECT_SECONDS", 0.2)
    server.delay = 0.6

    assert rcsr.RcsrClient().get("pcu").name == "pcu"
    assert connected == [0.2]


def test_trickling_download_is_given_up(server, cache, monkeypatch):
    """Each byte arrives in time, but the whole would take for ever."""
    monkeypatch.setattr(rcsr, "DOWNLOAD_SECONDS", 0.3)
    server.trickle = 0.05

    with pytest.raises(rcsr.RcsrDownloadError, match="longer than"):
        rcsr.RcsrClient().get("pcu")
    assert cached_files(cache) == []


def test_threads_that_need_the_same_file_download_it_once(server):
    """The web page asks for a net and for the list of nets at once."""
    client = rcsr.RcsrClient()
    server.delay = 0.1

    with ThreadPoolExecutor(4) as pool:
        lists = list(pool.map(lambda _: client.names(2), range(4)))

    assert server.requested() == [("primary", "2dall.txt")]
    assert lists[0] == lists[3]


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
        staticmethod(lambda net, **options: net),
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
