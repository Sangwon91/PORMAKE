"""Download, cache, and look up the nets published by RCSR.

RCSR has no endpoint for a single net, so whole data files are fetched the
first time they are needed and then served from a per-user cache. A cached
file is only fetched again when :meth:`RcsrClient.update` is called.

Programs without network or cache can hand over the files themselves.
"""

import contextlib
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
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import override

from ..platform.log import logger
from .net import NetDescription, NetFormatError
from .rcsr_format import find_periodicity, parse_layers, parse_nets, parse_rods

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

    def __init__(self, message: str, suggestion: str = "") -> None:
        """Append the suggestion to the message."""
        super().__init__(message + suggestion)
        self.suggestion = suggestion

    @override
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
    files : str, os.PathLike or iterable of them, optional
        Data files of RCSR, each as its path or its whole text. Only these
        are used then: the cache is neither read nor written, and no
        connection is opened.

    Attributes
    ----------
    cache_dir : pathlib.Path or None
        Directory of the cached data files, or ``None`` if ``files`` are given.
        Files downloaded by hand can be put there under their RCSR names.
    offline : bool
        Whether network use is forbidden.
    given : tuple of str or None
        RCSR's names of the ``files``, such as ``"3dall.txt"``, or ``None`` if
        the cache is used.

    Raises
    ------
    RcsrCacheError
        If no directory is given and the user has no home directory.
    NetFormatError
        If one of ``files`` is no data file of RCSR. This is a ``ValueError``.
    OSError
        If one of ``files`` cannot be read.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        offline: bool | None = None,
        files: str
        | os.PathLike[str]
        | Iterable[str | os.PathLike[str]]
        | None = None,
    ) -> None:
        """Read the given files, or choose the cache without reading it."""
        self._warned_about_cache = False
        self.cache_dir: Path | None = None
        self.given: tuple[str, ...] | None = None
        # File name -> net name -> net, for the files read so far.
        self._loaded: dict[str, dict[str, NetDescription]] = {}
        if files is not None:
            self.offline = True
            self._loaded = _read_given(files)
            self.given = tuple(self._loaded)
            return
        if offline is None:
            offline = os.environ.get("PORMAKE_OFFLINE", "") not in ("", "0")
        self.cache_dir = Path(cache_dir or _default_cache_dir())
        self.offline = offline

    @property
    def _files(self) -> list[_DataFile]:
        """The data files to search, in this order."""
        return [
            f for f in _DATA_FILES if self.given is None or f.name in self.given
        ]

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
        nets, errors = self.descriptions(periodicity)
        if errors:
            raise errors[0]
        return sorted(nets)

    def descriptions(
        self, periodicity: int | None = None
    ) -> tuple[dict[str, NetDescription], list[RcsrError]]:
        """Return what is at hand or can be downloaded, and what went wrong.

        Parameters
        ----------
        periodicity : int, optional
            3 for nets, 2 for layers, 1 for rods. All of them by default.

        Returns
        -------
        nets : dict of str to NetDescription
            The nets by their names.
        errors : list of RcsrError
            Why data files are missing. If it is empty, the nets are all.

        Raises
        ------
        ValueError
            If ``periodicity`` is none of the above.
        """
        names = {f.periodicity: f.name for f in _DATA_FILES}
        if periodicity not in (None, *names):
            raise ValueError(f"periodicity must be 1, 2, or 3: {periodicity!r}")
        files = [f for f in self._files if periodicity in (None, f.periodicity)]
        nets: dict[str, NetDescription] = {}
        errors: list[RcsrError] = []
        # An empty result would claim that there are no such nets.
        if periodicity is not None and not files:
            errors.append(
                RcsrOfflineError(
                    f"{names[periodicity]} is not among the given files of "
                    "RCSR."
                )
            )
        is_reachable = True
        for data_file in files:
            # Waiting for the same servers once more would not help.
            if not is_reachable and self._is_missing(data_file):
                continue
            try:
                found = self._nets(data_file)
            except RcsrError as error:
                errors.append(error)
                is_reachable &= not isinstance(error, RcsrDownloadError)
                continue
            for name, net in found.items():
                nets.setdefault(name, net)
        return nets, errors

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
        for data_file in sorted(self._files, key=self._is_missing):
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
            If network use is forbidden, or the files were given.
        RcsrDownloadError
            If a file cannot be downloaded. Its cached copy is kept.
        """
        if self.given is not None:
            raise RcsrOfflineError(
                "cannot update RCSR data that was given as files"
            )
        if self.offline:
            raise RcsrOfflineError("cannot update RCSR data while offline")
        with _LOADING:
            for data_file in _DATA_FILES:
                self._download(data_file)

    def _is_missing(self, data_file: _DataFile) -> bool:
        """Tell whether reading the file would need the network."""
        return (
            data_file.name not in self._loaded
            and not self._path(data_file).is_file()
        )

    def _path(self, data_file: _DataFile) -> Path:
        """Return where a file is cached.

        Nobody asks when the files were given, because all of them are loaded.
        """
        assert self.cache_dir is not None
        return self.cache_dir / data_file.name

    def _nets(self, data_file: _DataFile) -> dict[str, NetDescription]:
        """Return the nets of one file, fetching it if it is not cached."""
        with _LOADING:
            return self._load(data_file)

    def _load(self, data_file: _DataFile) -> dict[str, NetDescription]:
        """Do the work of ``_nets`` for one thread at a time."""
        if data_file.name in self._loaded:
            return self._loaded[data_file.name]
        path = self._path(data_file)
        if self._is_missing(data_file):
            if self.offline:
                raise RcsrOfflineError(
                    f"{data_file.name} is not cached and network use is "
                    "disabled. Run once with network access, or download "
                    f"{BASE_URLS[0]}{data_file.name} and save it as {path} or "
                    "pass it to Database(rcsr_files=...)."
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
        path = self._path(data_file)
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
                    f"  {url}: not used, as it may be older than the local "
                    "copy, which is kept"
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
                    "Database.update_topologies() will replace it once the "
                    "main server works again.",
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
                f"and save it as {path} or pass it to "
                "Database(rcsr_files=...). The download is not tried again for "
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
            _read_nets(self._path(data_file).read_bytes(), data_file)
        except (OSError, ValueError):
            return False
        return True

    def _store(self, path: Path, body: bytes, origin: str) -> None:
        """Cache a checked download together with its URL and ETag.

        Where that is impossible, the data still serves this session.
        """
        digest = hashlib.sha256(body).hexdigest()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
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
    text = _decode(content)
    try:
        nets = data_file.parse(text, data_file.name)
    except Exception as error:
        raise ValueError(f"cannot parse it: {error!r}") from error
    return {net.name: net for net in nets}


def _decode(content: bytes) -> str:
    """Return the text of a data file, or raise ``ValueError`` if it is none."""
    # Some editors put a mark at the start, which would hide the first record.
    text = content.decode("utf-8-sig", errors="replace")
    # A file that was cut off can still hold thousands of good records.
    last_words = text.rstrip()[-20:].split()[-2:]
    if last_words != ["start", "-1"]:
        raise ValueError("not a complete RCSR data file (no end marker)")
    return text


def _read_given(
    files: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> dict[str, dict[str, NetDescription]]:
    """Return the nets of data files that the user has, by RCSR's file name.

    Raises
    ------
    NetFormatError
        If one of them is no data file of RCSR.
    ValueError
        If two of them are the same one of RCSR's files.
    """
    match files:
        case str() | os.PathLike():
            files = [files]
        case Iterable():
            pass
    given = {}
    for file in files:
        # No path has several lines, and a download may have been empty.
        if isinstance(file, str) and ("\n" in file or not file.strip()):
            name, content = "the given text", file.encode(errors="replace")
        else:
            name, content = str(file), Path(file).read_bytes()
        try:
            periodicity = find_periodicity(_decode(content))
            if periodicity is None:
                raise ValueError("it holds no readable net")
            (data_file,) = (
                f for f in _DATA_FILES if f.periodicity == periodicity
            )
            nets = _read_nets(content, data_file)
        except ValueError as error:
            raise NetFormatError(
                f"cannot use {name} as RCSR data: {error}. It must be "
                "3dall.txt, 2dall.txt or 1dall.txt as provided at "
                f"{BASE_URLS[0]}."
            ) from error
        if data_file.name in given:
            raise ValueError(f"{data_file.name} of RCSR was given twice")
        given[data_file.name] = nets
    return {f.name: given[f.name] for f in _DATA_FILES if f.name in given}


@contextlib.contextmanager
def _connecting(connection: http.client.HTTPConnection) -> Generator[None]:
    """Let a connection wait longer for data than for a peer.

    It has ``CONNECT_SECONDS`` per address of the host to connect.
    """
    read_timeout, connection.timeout = connection.timeout, CONNECT_SECONDS
    yield
    connection.sock.settimeout(read_timeout)


class _HTTPConnection(http.client.HTTPConnection):
    """Plain connection with two timeouts."""

    @override
    def connect(self) -> None:
        """Connect within ``CONNECT_SECONDS`` per address of the host."""
        with _connecting(self):
            super().connect()


class _HTTPSConnection(http.client.HTTPSConnection):
    """Encrypted connection with two timeouts."""

    @override
    def connect(self) -> None:
        """Connect within ``CONNECT_SECONDS`` per address of the host."""
        with _connecting(self):
            super().connect()


class _HTTPHandler(urllib.request.HTTPHandler):
    """Make :mod:`urllib` use the connection above."""

    @override
    def http_open(
        self, req: urllib.request.Request
    ) -> http.client.HTTPResponse:
        """Open a plain connection."""
        return self.do_open(_HTTPConnection, req)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    """Make :mod:`urllib` use the connection above."""

    @override
    def https_open(
        self, req: urllib.request.Request
    ) -> http.client.HTTPResponse:
        """Open an encrypted connection."""
        return self.do_open(_HTTPSConnection, req)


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
        digest, url, etag = (
            _etag_path(path).read_text("utf-8").split(maxsplit=2)
        )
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
