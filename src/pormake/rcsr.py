"""Download, cache, and look up the nets published by RCSR.

RCSR has no endpoint for a single net, so whole data files are fetched the
first time they are needed and then served from a per-user cache. A cached
file is only fetched again when :meth:`RcsrClient.update` is called.
"""

import difflib
import hashlib
import http.client
import importlib.metadata
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .log import logger
from .net import NetDescription
from .rcsr_format import parse_layers, parse_nets, parse_rods

# Tried in order. rcsr.net refuses HTTPS, so its mirror on GitHub comes first.
BASE_URLS = (
    "https://raw.githubusercontent.com/rcsr-net/RCSR-content/master/public/data/",
    "http://rcsr.net/data/",
)
# The largest published file is under 5 MiB.
MAX_BYTES = 64 * 2**20
# Shorter than the time to wait for data: a host has up to eight addresses, all
# of which are tried when a firewall drops the packets without an answer.
CONNECT_SECONDS = 5
READ_SECONDS = 30
# For a whole file. Enough for the largest one at 10 kB/s.
DOWNLOAD_SECONDS = 600
# Time after a failed download during which it is not tried again.
RETRY_SECONDS = 300

# Held while a file is loaded, so that threads that need the same one download
# it once. It belongs to no client, because a lock could not be pickled.
_LOADING = threading.RLock()

# Time and message of the last download of a file, if it failed. The key holds
# the servers and the path of the cached file, which are what the message is
# about. It belongs to no client either: scripts make a new database for every
# topology they load, and each would wait for the same dead connection.
_FAILED: dict[tuple[tuple[str, ...], Path], tuple[float, str]] = {}


@dataclass(frozen=True, slots=True)
class _DataFile:
    """One published file and how to tell that a download is complete."""

    name: str
    periodicity: int
    parse: Callable[[str, str], list[NetDescription]]
    min_nets: int


# In the order they are searched.
_DATA_FILES = (
    _DataFile("3dall.txt", 3, parse_nets, 1000),
    _DataFile("2dall.txt", 2, parse_layers, 100),
    _DataFile("1dall.txt", 1, parse_rods, 10),
)


class TopologyNotFoundError(KeyError):
    """No topology has the requested name.

    Attributes
    ----------
    suggestion : str
        The part of the message that names similar topologies, as
        :func:`did_you_mean` returns it.
    """

    def __init__(self, message: str, suggestion: str = ""):
        """Append the suggestion to the message."""
        super().__init__(message + suggestion)
        self.suggestion = suggestion

    def __str__(self) -> str:
        """Return the message; ``KeyError`` would return its ``repr``."""
        return str(self.args[0])


class RcsrError(Exception):
    """RCSR data could not be provided."""


class RcsrOfflineError(RcsrError):
    """Network use is disabled and the needed data is not cached."""


class RcsrDownloadError(RcsrError):
    """No URL delivered a usable data file."""


class RcsrCacheError(RcsrError):
    """The cache holds an unusable file, or there is no place for it."""


class RcsrClient:
    """Provide RCSR nets from a local cache, downloading what is missing.

    Parameters
    ----------
    cache_dir : pathlib.Path, optional
        Where the data files are kept. Defaults to ``PORMAKE_CACHE_DIR``,
        else ``$XDG_CACHE_HOME/pormake``, else the usual per-user cache
        directory of the platform.
    offline : bool, optional
        Forbid network use; cached files keep working. Defaults to whether
        ``PORMAKE_OFFLINE`` is set to something other than ``0``.

    Attributes
    ----------
    cache_dir : pathlib.Path
        Directory of the cached data files. Files downloaded by hand can be
        put there under their RCSR names.
    offline : bool
        Whether network use is forbidden.

    Raises
    ------
    RcsrCacheError
        If no directory is given and the user has no home directory.
    """

    def __init__(
        self, cache_dir: Path | None = None, offline: bool | None = None
    ):
        """Choose the cache directory; nothing is read or fetched yet."""
        if offline is None:
            offline = os.environ.get("PORMAKE_OFFLINE", "") not in ("", "0")
        self.cache_dir = Path(cache_dir or _default_cache_dir())
        self.offline = offline
        # File name -> net name -> net, for the files read so far.
        self._loaded: dict[str, dict[str, NetDescription]] = {}
        self._warned_about_cache = False

    def names(self, periodicity: int | None = None) -> list[str]:
        """Return the sorted names of the nets published by RCSR.

        Parameters
        ----------
        periodicity : int, optional
            3 for nets, 2 for layers, 1 for rods. All of them by default.

        Raises
        ------
        ValueError
            If ``periodicity`` is none of the above.
        RcsrError
            If a needed data file cannot be provided.
        """
        files = [f for f in _DATA_FILES if periodicity in (None, f.periodicity)]
        if not files:
            raise ValueError(f"periodicity must be 1, 2, or 3: {periodicity!r}")
        return sorted(name for f in files for name in self._nets(f))

    def get(self, name: str) -> NetDescription:
        """Return the description of the RCSR net called ``name``.

        Parameters
        ----------
        name : str
            RCSR symbol, e.g. ``"pcu"`` or ``"hcb"``. Case sensitive.

        Raises
        ------
        TopologyNotFoundError
            If RCSR has no readable net of that name. This is a
            ``KeyError``.
        RcsrError
            If a needed data file cannot be provided.
        """
        # What is at hand comes first: it may make a download unnecessary.
        for data_file in sorted(_DATA_FILES, key=self._is_missing):
            if net := self._nets(data_file).get(name):
                return net
        raise TopologyNotFoundError(
            f"RCSR has no readable net {name!r}.",
            did_you_mean(name, self.names()),
        )

    def update(self) -> None:
        """Download every data file that changed or is not cached yet.

        Only the main server is sure to have the latest files. The other one
        is asked for files that are missing or damaged, or that came from it.

        Raises
        ------
        RcsrOfflineError
            If network use is forbidden.
        RcsrDownloadError
            If a file cannot be downloaded. Its cached copy is kept.
        """
        if self.offline:
            raise RcsrOfflineError("cannot update RCSR data while offline")
        with _LOADING:
            for data_file in _DATA_FILES:
                self._download(data_file)

    def _is_missing(self, data_file: _DataFile) -> bool:
        """Tell whether reading the file would need the network."""
        return (
            data_file.name not in self._loaded
            and not (self.cache_dir / data_file.name).is_file()
        )

    def _nets(self, data_file: _DataFile) -> dict[str, NetDescription]:
        """Return the nets of one file, fetching it if it is not cached."""
        with _LOADING:
            return self._load(data_file)

    def _load(self, data_file: _DataFile) -> dict[str, NetDescription]:
        """Do the work of ``_nets`` for one thread at a time."""
        path = self.cache_dir / data_file.name
        if self._is_missing(data_file):
            if self.offline:
                raise RcsrOfflineError(
                    f"{data_file.name} is not cached and network use is "
                    "disabled. Run once with network access, or download "
                    f"{BASE_URLS[0]}{data_file.name} and save it as {path}."
                )
            failed_at, message = _FAILED.get(_attempt(path), (0, ""))
            if message and time.monotonic() - failed_at < RETRY_SECONDS:
                raise RcsrDownloadError(message)
            self._download(data_file)
        # Even after a download: if a parallel process cached the file in the
        # meantime, the server only confirmed that it is up to date.
        if data_file.name not in self._loaded:
            try:
                nets = _read_nets(path.read_bytes(), data_file)
            except (OSError, ValueError) as error:
                raise RcsrCacheError(
                    f"cannot use the cached file {path}: {error}. Delete it "
                    "to download it again."
                ) from error
            self._loaded[data_file.name] = nets
        return self._loaded[data_file.name]

    def _download(self, data_file: _DataFile) -> None:
        """Bring one file up to date, in the cache and in memory."""
        path = self.cache_dir / data_file.name
        source, etag = _cached_etag(path)
        _FAILED.pop(_attempt(path), None)
        failures = []
        for base_url in BASE_URLS:
            url = base_url + data_file.name
            if (
                base_url != BASE_URLS[0]
                and url != source
                and self._has_good_copy(data_file)
            ):
                failures.append(
                    f"  {url}: not used, as it may be older than the copy at "
                    "hand, which is kept"
                )
                continue
            try:
                # An ETag says nothing about the file of another server.
                response = _fetch(url, etag if url == source else None)
                if response is None:
                    logger.debug("RCSR data is up to date: %s", url)
                    # A parallel process may have changed it since it was read.
                    self._loaded.pop(data_file.name, None)
                    return
                body, new_etag = response
                nets = _read_nets(body, data_file)
                if len(nets) < data_file.min_nets:
                    raise ValueError(f"only {len(nets)} readable nets")
            except (OSError, http.client.HTTPException, ValueError) as error:
                logger.info("Cannot download %s: %s", url, error)
                failures.append(f"  {url}: {error}")
                continue
            if base_url != BASE_URLS[0]:
                logger.warning(
                    "%s came over plain, insecure HTTP from %s, because the "
                    "main server did not deliver it. "
                    "Database.update_topologies() replaces it once that works.",
                    data_file.name,
                    url,
                )
            self._store(path, body, f"{url} {new_etag}")
            self._loaded[data_file.name] = nets
            return
        message = "\n".join(
            [
                f"cannot download {data_file.name} from RCSR.",
                *failures,
                "Check the network connection, or download the file by hand "
                f"and save it as {path}. The download is not tried again for "
                f"{RETRY_SECONDS // 60} minutes, unless you call "
                "Database.update_topologies().",
            ]
        )
        _FAILED[_attempt(path)] = time.monotonic(), message
        raise RcsrDownloadError(message)

    def _has_good_copy(self, data_file: _DataFile) -> bool:
        """Tell whether the file can be read without a download."""
        if data_file.name in self._loaded:
            return True
        try:
            _read_nets(
                (self.cache_dir / data_file.name).read_bytes(), data_file
            )
        except (OSError, ValueError):
            return False
        return True

    def _store(self, path: Path, body: bytes, origin: str) -> None:
        """Cache a checked download together with its URL and ETag.

        Where that is impossible, the data still serves this session.
        """
        digest = hashlib.sha256(body).hexdigest()
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            _write_atomically(path, body)
            _write_atomically(_etag_path(path), f"{digest} {origin}".encode())
        except OSError as error:
            if self._warned_about_cache:
                return
            self._warned_about_cache = True
            # Without the directory: the web page shows warnings to visitors.
            logger.warning(
                "Cannot write the RCSR cache (%s). The data will be downloaded "
                "again next time. Set PORMAKE_CACHE_DIR to a writable "
                "directory to avoid that.",
                error.strerror,
            )
            logger.info("The RCSR cache is %s.", self.cache_dir)


def did_you_mean(name: str, known: Iterable[str]) -> str:
    """Return a sentence with the names close to ``name``, or ``""``.

    It starts with a space, to be appended to an error message.
    """
    by_lower_case = {k.lower(): k for k in known}
    close = difflib.get_close_matches(name.lower(), by_lower_case, n=5)
    if not close:
        return ""
    return f" Did you mean: {', '.join(by_lower_case[c] for c in close)}?"


def _attempt(path: Path) -> tuple[tuple[str, ...], Path]:
    """Return what identifies the download of a cached file."""
    return BASE_URLS, path.absolute()


def _default_cache_dir() -> Path:
    """Return the cache directory chosen by the environment or platform."""
    if own := os.environ.get("PORMAKE_CACHE_DIR"):
        return Path(own).expanduser()
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg) / "pormake"
    if sys.platform == "win32" and (local := os.environ.get("LOCALAPPDATA")):
        return Path(local) / "pormake"
    try:
        home = Path.home()
    except RuntimeError as error:
        raise RcsrCacheError(
            "there is no home directory for the RCSR cache. Set "
            "PORMAKE_CACHE_DIR to a writable directory."
        ) from error
    if sys.platform == "darwin":
        return home / "Library" / "Caches" / "pormake"
    return home / ".cache" / "pormake"


def _read_nets(
    content: bytes, data_file: _DataFile
) -> dict[str, NetDescription]:
    """Return the nets of a data file by name.

    Raises
    ------
    ValueError
        If ``content`` is not a complete data file, e.g. an HTML error page
        or a download that was cut off.
    """
    text = content.decode("utf-8", errors="replace")
    # A file that was cut off can still hold thousands of good records.
    if text.rstrip()[-20:].split()[-2:] != ["start", "-1"]:
        raise ValueError("not a complete RCSR data file (no end marker)")
    try:
        nets = data_file.parse(text, data_file.name)
    except Exception as error:
        raise ValueError(f"cannot parse it: {error!r}") from error
    return {net.name: net for net in nets}


class _QuickConnection:
    """Mixin for a connection that waits longer for data than for a peer."""

    def connect(self):
        """Connect within ``CONNECT_SECONDS`` per address of the host."""
        read_timeout, self.timeout = self.timeout, CONNECT_SECONDS
        super().connect()
        self.sock.settimeout(read_timeout)


class _HTTPConnection(_QuickConnection, http.client.HTTPConnection):
    """Plain connection with two timeouts."""


class _HTTPSConnection(_QuickConnection, http.client.HTTPSConnection):
    """Encrypted connection with two timeouts."""


class _HTTPHandler(urllib.request.HTTPHandler):
    """Make :mod:`urllib` use the connection above."""

    def http_open(self, request):
        """Open a plain connection."""
        return self.do_open(_HTTPConnection, request)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    """Make :mod:`urllib` use the connection above."""

    def https_open(self, request):
        """Open an encrypted connection."""
        return self.do_open(_HTTPSConnection, request)


def _fetch(url: str, etag: str | None) -> tuple[bytes, str] | None:
    """Return the body and ETag of ``url``, or ``None`` if it has ``etag``.

    Raises
    ------
    OSError, http.client.HTTPException, ValueError
        If the server cannot be reached, is too slow, or sends an error or
        too much.
    """
    deadline = time.monotonic() + DOWNLOAD_SECONDS
    note = "" if url.startswith("https:") else " over plain, insecure HTTP"
    logger.info("Fetching RCSR data%s: %s", note, url)
    request = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    if etag:
        request.add_header("If-None-Match", etag)
    opener = urllib.request.build_opener(_HTTPHandler, _HTTPSHandler)
    body = bytearray()
    try:
        with opener.open(request, timeout=READ_SECONDS) as response:
            new_etag = response.headers.get("ETag", "")
            # In pieces, as the timeout above only limits the wait for each.
            while piece := response.read1(2**16):
                body += piece
                if len(body) > MAX_BYTES:
                    raise ValueError(
                        f"response is larger than {MAX_BYTES} bytes"
                    )
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"it took longer than {DOWNLOAD_SECONDS} s"
                    )
    except urllib.error.HTTPError as error:
        if error.code == 304 and etag:
            return None
        raise
    return bytes(body), new_etag


def _user_agent() -> str:
    """Identify the library and its version, and nothing about the user."""
    try:
        return f"pormake/{importlib.metadata.version('pormake')}"
    except importlib.metadata.PackageNotFoundError:  # not installed
        return "pormake"


def _etag_path(path: Path) -> Path:
    """Return where digest, URL and ETag of a cached file are kept."""
    return path.with_name(path.name + ".etag")


def _cached_etag(path: Path) -> tuple[str | None, str | None]:
    """Return URL and ETag of a cached file, or ``None`` to fetch it anew.

    The ETag only counts while the file is the one it was sent with. It may
    have been replaced by hand, or by a parallel process.
    """
    try:
        digest, url, etag = _etag_path(path).read_text().split(maxsplit=2)
        content = path.read_bytes()
    except (OSError, ValueError):
        return None, None
    if hashlib.sha256(content).hexdigest() != digest:
        return None, None
    return url, etag


def _write_atomically(path: Path, content: bytes) -> None:
    """Replace ``path`` so that no reader ever sees a partial file."""
    # A unique name: parallel processes may write the same file.
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
