"""Download, cache, and look up the nets published by RCSR.

RCSR has no endpoint for a single net, so whole data files are fetched the
first time they are needed and then served from a per-user cache. A cached
file is only fetched again when :meth:`RcsrClient.update` is called. Parsing
the file of 3-periodic nets takes seconds, so a lookup cuts the one record it
needs out of the file and parses only that.
"""

import difflib
import hashlib
import http.client
import importlib.metadata
import json
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .log import logger
from .net import NetDescription, NetFormatError
from .rcsr_format import parse_layers, parse_nets, parse_rods

# Tried in order. rcsr.net refuses HTTPS, so its mirror on GitHub comes first.
BASE_URLS = (
    "https://raw.githubusercontent.com/rcsr-net/RCSR-content/master/public/data/",
    "http://rcsr.net/data/",
)
# The largest published file is under 5 MiB.
MAX_BYTES = 64 * 2**20
TIMEOUT_SECONDS = 30

_RECORD_START = re.compile(r"^[ \t]*start[ \t\r]*(?:![^\n]*)?$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class _DataFile:
    """One published file and how to tell that it is intact."""

    name: str
    periodicity: int
    parse: Callable[[str, str], list[NetDescription]]
    min_records: int  # fewer means the download is not the database


# In the order they are searched.
_DATA_FILES = (
    _DataFile("3dall.txt", 3, parse_nets, 1000),
    _DataFile("2dall.txt", 2, parse_layers, 100),
    _DataFile("1dall.txt", 1, parse_rods, 10),
)


class RcsrError(Exception):
    """RCSR data could not be provided."""


class TopologyNotFoundError(RcsrError, KeyError):
    """No topology has the requested name.

    Parameters
    ----------
    name : str
        The name that was looked up.
    known : iterable of str, optional
        Existing names, from which close matches are suggested.
    reason : str, optional
        Where the name was looked for.
    """

    def __init__(
        self,
        name: str,
        known: Iterable[str] = (),
        reason: str = "RCSR has no net of that name",
    ):
        super().__init__(name)
        self.name = name
        self.reason = reason
        self.suggestions = difflib.get_close_matches(
            name, sorted(set(known)), n=5
        )

    def __str__(self) -> str:
        """Return a readable message that names close matches."""
        # KeyError would print only the quoted name.
        message = f"unknown topology {self.name!r}: {self.reason}."
        if self.suggestions:
            message += f" Did you mean: {', '.join(self.suggestions)}?"
        return message


class RcsrOfflineError(RcsrError):
    """Network use is disabled and the needed data is not cached."""


class RcsrDownloadError(RcsrError):
    """No URL delivered a usable data file."""


class RcsrCacheError(RcsrError):
    """The cache directory holds an unusable file or cannot be written."""


def library_version() -> str:
    """Return the installed version of PORMAKE, or ``"unknown"``."""
    try:
        return importlib.metadata.version("pormake")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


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
        if offline is None:
            offline = os.environ.get("PORMAKE_OFFLINE", "") not in ("", "0")
        self.cache_dir = Path(cache_dir or _default_cache_dir())
        self.offline = offline
        # File name -> net name -> text of its record.
        self._loaded: dict[str, dict[str, str]] = {}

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
        return sorted(set().union(*(self._records(f) for f in files)))

    def get(self, name: str) -> NetDescription:
        """Return the description of the RCSR net called ``name``.

        Cached files are searched before anything is downloaded.

        Parameters
        ----------
        name : str
            RCSR symbol, e.g. ``"pcu"`` or ``"hcb"``. Case sensitive.

        Raises
        ------
        TopologyNotFoundError
            If RCSR has no such net. This is a ``KeyError``.
        NetFormatError
            If the record of the net is malformed.
        RcsrError
            If a needed data file cannot be provided.
        """
        files = sorted(_DATA_FILES, key=lambda f: not self._is_available(f))
        for data_file in files:
            record = self._records(data_file).get(name)
            if record is not None:
                return self._parse(data_file, name, record)
        raise TopologyNotFoundError(name, self.names())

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
            self._download(data_file)
            self._loaded.pop(data_file.name, None)

    def _is_available(self, data_file: _DataFile) -> bool:
        """Tell whether the file can be read without the network."""
        return (
            data_file.name in self._loaded
            or (self.cache_dir / data_file.name).is_file()
        )

    def _records(self, data_file: _DataFile) -> dict[str, str]:
        """Return the records of one file, fetching it if it is not cached."""
        if data_file.name not in self._loaded:
            path = self.cache_dir / data_file.name
            if not path.is_file():
                if self.offline:
                    raise RcsrOfflineError(
                        f"{data_file.name} is not cached and network use is "
                        "disabled (offline). Run once with network access, or "
                        f"download {BASE_URLS[0]}{data_file.name} and save it "
                        f"as {path}."
                    )
                self._download(data_file)
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                self._loaded[data_file.name] = _split_records(text)
            except (OSError, ValueError) as error:
                raise RcsrCacheError(
                    f"cannot use the cached file {path}: {error}. Delete it "
                    "to download it again."
                ) from error
        return self._loaded[data_file.name]

    def _parse(
        self, data_file: _DataFile, name: str, record: str
    ) -> NetDescription:
        """Parse one record; raise ``NetFormatError`` if it is malformed."""
        nets = data_file.parse(record, data_file.name)
        if not nets:
            raise NetFormatError(
                f"the record of {name!r} in "
                f"{self.cache_dir / data_file.name} is malformed"
            )
        return nets[0]

    def _download(self, data_file: _DataFile) -> None:
        """Bring the cached copy of one file up to date."""
        path = self.cache_dir / data_file.name
        failures = []
        for base_url in BASE_URLS:
            url = base_url + data_file.name
            try:
                response = _fetch(url, _conditional_headers(path, url))
                if response is None:
                    logger.debug("RCSR data is up to date: %s", url)
                    return
                body, headers = response
                _validate(body, data_file)
            except (OSError, http.client.HTTPException, ValueError) as error:
                logger.info("Cannot download %s: %s", url, error)
                failures.append(f"  {url}: {error}")
                continue
            self._store(path, url, body, headers)
            return
        raise RcsrDownloadError(
            "\n".join(
                [f"cannot download {data_file.name} from RCSR.", *failures]
            )
            + "\nCheck the network connection, or download the file by hand "
            f"and save it as {path}."
        )

    def _store(
        self,
        path: Path,
        url: str,
        body: bytes,
        headers: http.client.HTTPMessage,
    ) -> None:
        """Cache a validated download together with its HTTP validators."""
        metadata = {
            "url": url,
            "etag": headers.get("ETag"),
            "last_modified": headers.get("Last-Modified"),
            # Guards against pairing the validators with another content.
            "sha256": hashlib.sha256(body).hexdigest(),
        }
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            _write_atomically(path, body)
            _write_atomically(
                _metadata_path(path), json.dumps(metadata).encode()
            )
        except OSError as error:
            raise RcsrCacheError(
                f"cannot write the RCSR cache {self.cache_dir}: {error}. Set "
                "PORMAKE_CACHE_DIR to a writable directory."
            ) from error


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


def _split_records(text: str) -> dict[str, str]:
    """Map each net name to the text of its record.

    Raises
    ------
    ValueError
        If the end marker is missing, as in a truncated file or a web page.
    """
    chunks = _RECORD_START.split(text.replace("\0", ""))[1:]
    if not chunks or _field(chunks[-1], 1) != "-1":
        raise ValueError("not a complete RCSR data file (no end marker)")
    # Line 1 of a record holds its serial number, line 2 its name.
    return {_field(chunk, 2): "start" + chunk for chunk in chunks[:-1]}


def _field(chunk: str, line: int) -> str:
    """Return one line of a record without its comment, or ``""``."""
    lines = chunk.split("\n", line + 1)
    return lines[line].split("!")[0].strip() if line < len(lines) else ""


def _validate(body: bytes, data_file: _DataFile) -> None:
    """Refuse a download that would poison the cache.

    Raises
    ------
    ValueError
        If ``body`` is not a complete data file with enough readable nets.
    """
    text = body.decode("utf-8", errors="replace")
    _split_records(text)
    try:
        count = len(data_file.parse(text, data_file.name))
    except Exception as error:
        raise ValueError(f"cannot parse the response: {error}") from error
    if count < data_file.min_records:
        raise ValueError(
            f"only {count} readable nets, expected at least "
            f"{data_file.min_records}"
        )


def _fetch(
    url: str, conditions: dict[str, str]
) -> tuple[bytes, http.client.HTTPMessage] | None:
    """Request ``url``; return ``None`` if the server says nothing changed.

    Raises
    ------
    OSError, http.client.HTTPException, ValueError
        If the server cannot be reached or sends an error, a truncated body,
        or too much.
    """
    if url.startswith("http://"):
        logger.info(
            "Fetching RCSR data over plain HTTP, without authentication: %s",
            url,
        )
    else:
        logger.info("Fetching RCSR data: %s", url)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": f"pormake/{library_version()}", **conditions},
    )
    try:
        with urllib.request.urlopen(
            request, timeout=TIMEOUT_SECONDS
        ) as response:
            body = response.read(MAX_BYTES + 1)
            headers = response.headers
    except urllib.error.HTTPError as error:
        if error.code == 304 and conditions:
            return None
        raise
    if len(body) > MAX_BYTES:
        raise ValueError(f"response is larger than {MAX_BYTES} bytes")
    # A bounded read() returns a short body without complaint.
    announced = headers.get("Content-Length")
    if announced is not None and len(body) != int(announced):
        raise ValueError(
            f"truncated response: {len(body)} of {announced} bytes"
        )
    return body, headers


def _metadata_path(path: Path) -> Path:
    """Return where the HTTP validators of a cached file are kept."""
    return path.with_name(path.name + ".json")


def _conditional_headers(path: Path, url: str) -> dict[str, str]:
    """Return the headers that ask ``url`` whether ``path`` is outdated.

    Empty unless the cached content is exactly what that URL delivered.
    """
    try:
        metadata = json.loads(_metadata_path(path).read_bytes())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except (OSError, ValueError):
        return {}
    if not isinstance(metadata, dict):
        return {}
    if metadata.get("url") != url or metadata.get("sha256") != digest:
        return {}
    validators = {
        "If-None-Match": metadata.get("etag"),
        "If-Modified-Since": metadata.get("last_modified"),
    }
    return {name: value for name, value in validators.items() if value}


def _write_atomically(path: Path, content: bytes) -> None:
    """Replace ``path`` so that no reader ever sees a partial file."""
    # A unique name: parallel processes may write the same file.
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
