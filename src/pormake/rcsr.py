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
TIMEOUT_SECONDS = 30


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
    """No topology has the requested name."""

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
    """The cache directory holds an unusable file or cannot be written."""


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
            f"RCSR has no readable net {name!r}."
            + did_you_mean(name, self.names())
        )

    def update(self) -> None:
        """Download every data file that changed or is not cached yet.

        Raises
        ------
        RcsrOfflineError
            If network use is forbidden.
        RcsrDownloadError
            If a file cannot be downloaded. Its cached copy is kept.
        RcsrCacheError
            If the cache directory cannot be written.
        """
        if self.offline:
            raise RcsrOfflineError("cannot update RCSR data while offline")
        for data_file in _DATA_FILES:
            # Another process may have changed the file since it was read.
            self._loaded.pop(data_file.name, None)
            self._download(data_file)

    def _is_missing(self, data_file: _DataFile) -> bool:
        """Tell whether reading the file would need the network."""
        return (
            data_file.name not in self._loaded
            and not (self.cache_dir / data_file.name).is_file()
        )

    def _nets(self, data_file: _DataFile) -> dict[str, NetDescription]:
        """Return the nets of one file, fetching it if it is not cached."""
        path = self.cache_dir / data_file.name
        if self._is_missing(data_file):
            if self.offline:
                raise RcsrOfflineError(
                    f"{data_file.name} is not cached and network use is "
                    "disabled. Run once with network access, or download "
                    f"{BASE_URLS[0]}{data_file.name} and save it as {path}."
                )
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
        """Bring the cached copy of one file up to date."""
        path = self.cache_dir / data_file.name
        etag = _cached_etag(path)
        failures = []
        for base_url in BASE_URLS:
            url = base_url + data_file.name
            try:
                response = _fetch(url, etag)
                if response is None:
                    logger.debug("RCSR data is up to date: %s", url)
                    return
                body, new_etag = response
                nets = _read_nets(body, data_file)
                if len(nets) < data_file.min_nets:
                    raise ValueError(f"only {len(nets)} readable nets")
            except (OSError, http.client.HTTPException, ValueError) as error:
                logger.info("Cannot download %s: %s", url, error)
                failures.append(f"  {url}: {error}")
                continue
            self._store(path, body, new_etag)
            self._loaded[data_file.name] = nets
            return
        raise RcsrDownloadError(
            "\n".join(
                [
                    f"cannot download {data_file.name} from RCSR.",
                    *failures,
                    "Check the network connection, or download the file by "
                    f"hand and save it as {path}.",
                ]
            )
        )

    def _store(self, path: Path, body: bytes, etag: str) -> None:
        """Cache a checked download together with its ETag."""
        digest = hashlib.sha256(body).hexdigest()
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            _write_atomically(path, body)
            _write_atomically(_etag_path(path), f"{digest} {etag}".encode())
        except OSError as error:
            raise RcsrCacheError(
                f"cannot write the RCSR cache {self.cache_dir}: {error}. Set "
                "PORMAKE_CACHE_DIR to a writable directory."
            ) from error


def did_you_mean(name: str, known: Iterable[str]) -> str:
    """Return a sentence with the names close to ``name``, or ``""``.

    It starts with a space, to be appended to an error message.
    """
    by_lower_case = {k.lower(): k for k in known}
    close = difflib.get_close_matches(name.lower(), by_lower_case, n=5)
    if not close:
        return ""
    return f" Did you mean: {', '.join(by_lower_case[c] for c in close)}?"


def _default_cache_dir() -> Path:
    """Return the cache directory chosen by the environment or platform."""
    if own := os.environ.get("PORMAKE_CACHE_DIR"):
        return Path(own).expanduser()
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg) / "pormake"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "pormake"
    if sys.platform == "win32" and (local := os.environ.get("LOCALAPPDATA")):
        return Path(local) / "pormake"
    return Path.home() / ".cache" / "pormake"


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


def _fetch(url: str, etag: str | None) -> tuple[bytes, str] | None:
    """Return the body and ETag of ``url``, or ``None`` if it has ``etag``.

    Raises
    ------
    OSError, http.client.HTTPException, ValueError
        If the server cannot be reached, or sends an error or too much.
    """
    note = "" if url.startswith("https:") else " over plain, insecure HTTP"
    logger.info("Fetching RCSR data%s: %s", note, url)
    request = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    if etag:
        request.add_header("If-None-Match", etag)
    try:
        with urllib.request.urlopen(
            request, timeout=TIMEOUT_SECONDS
        ) as response:
            body = response.read(MAX_BYTES + 1)
            new_etag = response.headers.get("ETag", "")
    except urllib.error.HTTPError as error:
        if error.code == 304 and etag:
            return None
        raise
    if len(body) > MAX_BYTES:
        raise ValueError(f"response is larger than {MAX_BYTES} bytes")
    return body, new_etag


def _user_agent() -> str:
    """Identify the library and its version, and nothing about the user."""
    try:
        return f"pormake/{importlib.metadata.version('pormake')}"
    except importlib.metadata.PackageNotFoundError:  # not installed
        return "pormake"


def _etag_path(path: Path) -> Path:
    """Return where the digest and ETag of a cached file are kept."""
    return path.with_name(path.name + ".etag")


def _cached_etag(path: Path) -> str | None:
    """Return the ETag of a cached file, or ``None`` to fetch it anew.

    The ETag only counts while the file is the one it was sent with. It may
    have been replaced by hand, or by a parallel process.
    """
    try:
        digest, etag = _etag_path(path).read_text().split(maxsplit=1)
        content = path.read_bytes()
    except (OSError, ValueError):
        return None
    return etag if hashlib.sha256(content).hexdigest() == digest else None


def _write_atomically(path: Path, content: bytes) -> None:
    """Replace ``path`` so that no reader ever sees a partial file."""
    # A unique name: parallel processes may write the same file.
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
