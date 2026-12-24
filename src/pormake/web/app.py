"""The web page as a WSGI application.

The application keeps no state of its users: a request to build carries the
whole selection, uploaded blocks included.

There is no login, so the application trusts everyone who can reach it with
its computing time, and with nothing else. What it defends against is another
web site that uses the visitor's browser to reach it. Every request passes the
same checks before it is routed, see :meth:`Application._check_origin`.
"""

import ipaddress
import json
import re
import threading
from collections.abc import Callable, Iterable, Iterator
from http import HTTPStatus
from importlib.resources import files

from ..database import Database
from ..log import logger
from ..rcsr import RcsrError
from . import selection as s
from .builds import (
    BuildRunner,
    TooManyBuildsError,
    check_size,
    collect_warnings,
)
from .catalog import (
    MAX_UPLOAD_BYTES,
    Catalog,
    block_structure,
    describe_block,
    describe_topology,
    read_upload,
)

#: Room for a few uploaded blocks in one selection.
MAX_BODY_BYTES = 8 * MAX_UPLOAD_BYTES
MAX_CONCURRENT_COMPARISONS = 4

#: The only files served, with their content types.
STATIC_FILES = {
    "app.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "viewer.css": "text/css; charset=utf-8",
    "viewer.js": "text/javascript; charset=utf-8",
    "icon.svg": "image/svg+xml",
    **{
        f"render/{file.name}": "text/javascript; charset=utf-8"
        for file in files(__package__).joinpath("static", "render").iterdir()
        if file.name.endswith(".js")
    },
    "vendor/3Dmol.es6-min.js": "text/javascript; charset=utf-8",
    "vendor/3Dmol.LICENSE.txt": "text/plain; charset=utf-8",
}

_SECURITY_HEADERS = [
    (
        "Content-Security-Policy",
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "worker-src 'self'; img-src 'self' data: blob:; "
        "connect-src 'self'; base-uri 'none'; "
        "form-action 'none'; frame-ancestors 'none'",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    # The page changes with the installed version, at the same address.
    ("Cache-Control", "no-cache"),
]


class _RequestError(Exception):
    """A request that is answered with an error status and a sentence."""

    def __init__(self, status: HTTPStatus, message: str):
        super().__init__(message)
        self.status = status


class _Response:
    """Status, content type and body of an answer."""

    def __init__(
        self,
        body: bytes | Iterator[bytes],
        content_type: str = "application/json; charset=utf-8",
        status: HTTPStatus = HTTPStatus.OK,
    ):
        self.body = body
        self.content_type = content_type
        self.status = status


def _json_response(
    value: object, status: HTTPStatus = HTTPStatus.OK
) -> _Response:
    """Answer with a JSON document."""
    return _Response(_to_json(value), status=status)


def _to_json(value: object) -> bytes:
    """Encode a value; NaN is a bug, as browsers cannot read it."""
    return json.dumps(value, allow_nan=False, ensure_ascii=False).encode()


class Application:
    """WSGI callable that serves the page and its JSON interface.

    Parameters
    ----------
    database : pormake.Database, optional
        Source of nets and building blocks; the bundled one by default.
    hosts : iterable of str, optional
        Names under which the page may be opened, in addition to
        ``localhost`` and plain IP addresses. A site that is hosted under a
        name of its own must give it here.
    """

    def __init__(
        self, database: Database | None = None, hosts: Iterable[str] = ()
    ):
        """Prepare the routes; nets are loaded on demand."""
        self._catalog = Catalog(database or Database())
        self._hosts = {"localhost", *(host.lower() for host in hosts)}
        self._builds = BuildRunner()
        self._comparisons = threading.BoundedSemaphore(
            MAX_CONCURRENT_COMPARISONS
        )
        #: Method, path pattern and handler of everything that is served.
        self.routes: list[tuple[str, str, Callable[..., _Response]]] = [
            ("GET", r"/", self._index),
            ("GET", r"/static/(.+)", self._static),
            ("GET", r"/api/topologies", self._topologies),
            ("GET", r"/api/rcsr-topologies", self._rcsr_topologies),
            ("GET", r"/api/topologies/([^/]+)", self._topology),
            ("GET", r"/api/topologies/([^/]+)/fits/([^/]+)", self._fits),
            ("GET", r"/api/building-blocks", self._blocks),
            ("GET", r"/api/building-blocks/([^/]+)", self._block),
            ("POST", r"/api/building-blocks", self._check_upload),
            ("POST", r"/api/code", self._code),
            ("POST", r"/api/builds", self._build),
        ]

    def __call__(self, environ: dict, start_response: Callable):
        """Answer one request, as :pep:`3333` describes."""
        try:
            response = self._respond(environ)
        except _RequestError as error:
            response = _json_response({"error": str(error)}, error.status)
        except s.UnknownNameError as error:
            response = _json_response(
                {"error": str(error)}, HTTPStatus.NOT_FOUND
            )
        except (s.NetUnavailableError, RcsrError) as error:
            # The reason names directories of this computer.
            logger.warning("%s", error.__cause__ or error)
            if isinstance(error, RcsrError):
                error = "The data of RCSR is not available."
            response = _json_response(
                {
                    "error": f"{error} The terminal PORMAKE runs in shows the "
                    "reason."
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        except s.SelectionError as error:
            response = _json_response(
                {"error": str(error)}, HTTPStatus.BAD_REQUEST
            )
        except Exception:
            logger.exception("Cannot answer a request of the web page")
            response = _json_response(
                {
                    "error": "Something went wrong in PORMAKE. The terminal "
                    "it runs in shows the details."
                },
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

        headers = [("Content-Type", response.content_type), *_SECURITY_HEADERS]
        if isinstance(response.body, bytes):
            headers.append(("Content-Length", str(len(response.body))))
        status = response.status
        start_response(f"{status.value} {status.phrase}", headers)
        if isinstance(response.body, bytes):
            return [response.body]
        return response.body

    def _respond(self, environ: dict) -> _Response:
        """Check a request, find its handler and call it."""
        # WSGI passes the bytes of the path as Latin-1 characters.
        path = (
            environ.get("PATH_INFO", "")
            .encode("latin-1")
            .decode("utf-8", errors="replace")
            or "/"
        )
        self._check_origin(environ, path)

        method = environ["REQUEST_METHOD"]
        allowed = set()
        for route_method, pattern, handler in self.routes:
            if match := re.fullmatch(pattern, path):
                if route_method != method:
                    allowed.add(route_method)
                elif method == "POST":
                    return handler(_read_json(environ), *match.groups())
                else:
                    return handler(*match.groups())
        if allowed:
            raise _RequestError(
                HTTPStatus.METHOD_NOT_ALLOWED,
                f"This address only answers {' and '.join(sorted(allowed))}.",
            )
        raise _RequestError(HTTPStatus.NOT_FOUND, "There is nothing here.")

    def _check_origin(self, environ: dict, path: str) -> None:
        """Refuse requests that another web site may have caused.

        A site can point its own name at this address (DNS rebinding), which
        the ``Host`` header reveals, or make the browser send requests here,
        which the browser marks. It does so only over HTTPS and on this
        computer, so the page marks its own requests as well: no site can
        add a header to requests for another without asking that one first.
        """
        if not self._is_own_host(environ.get("HTTP_HOST", "")):
            raise _RequestError(
                HTTPStatus.MISDIRECTED_REQUEST,
                "This page is not served under that name. Open it by its IP "
                "address or as localhost, or start it with "
                "'pormake web --host NAME'.",
            )
        if not path.startswith("/api/"):
            return
        site = environ.get("HTTP_SEC_FETCH_SITE", "same-origin")
        origin = environ.get("HTTP_ORIGIN")
        # Only the host is compared: behind a proxy the scheme may differ.
        if site not in ("same-origin", "none") or (
            origin is not None
            and origin.partition("://")[2].lower()
            != environ["HTTP_HOST"].lower()
        ):
            raise _RequestError(
                HTTPStatus.FORBIDDEN,
                "Requests from other web sites are refused.",
            )
        if not environ.get("HTTP_X_PORMAKE"):
            raise _RequestError(
                HTTPStatus.FORBIDDEN,
                "Only the page may ask here. A program has to send the header "
                "'X-Pormake: 1'.",
            )

    def _is_own_host(self, host: str) -> bool:
        """Tell whether a ``Host`` header names this server."""
        match = re.fullmatch(r"(\[[^\]]+\]|[^:]+)(?::\d+)?", host)
        if not match:
            return False
        name = match[1].lower()
        if name in self._hosts:
            return True
        # Rebinding needs a DNS name, so an address is always what it says.
        try:
            ipaddress.ip_address(name.strip("[]"))
        except ValueError:
            return False
        return True

    def _index(self) -> _Response:
        """Serve the page."""
        return _Response(_read_asset("index.html"), "text/html; charset=utf-8")

    def _static(self, name: str) -> _Response:
        """Serve a file that belongs to the page."""
        if name not in STATIC_FILES:
            raise _RequestError(HTTPStatus.NOT_FOUND, "There is no such file.")
        return _Response(_read_asset(name), STATIC_FILES[name])

    def _topologies(self) -> _Response:
        """List the nets that come with PORMAKE."""
        return _json_response({"names": self._catalog.net_names})

    def _rcsr_topologies(self) -> _Response:
        """List the nets of RCSR, downloading the list on first use."""
        with collect_warnings() as warnings:
            names = self._catalog.database.rcsr_topology_list
        return _json_response({"names": names, "warnings": warnings})

    def _topology(self, name: str) -> _Response:
        """Describe a net."""
        with collect_warnings() as warnings:
            topology = self._catalog.topology(name)
        return _json_response(
            describe_topology(topology) | {"warnings": warnings}
        )

    def _fits(self, name: str, node_type: str) -> _Response:
        """Stream one line of JSON per building block, as they are compared."""
        fits = self._catalog.iter_fits(name, s.parse_node_type(node_type))
        if not self._comparisons.acquire(blocking=False):
            raise _RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Too many comparisons are running. Try again in a moment.",
            )

        def lines():
            try:
                yield b"\n"
                for fit in fits:
                    yield _to_json(fit) + b"\n"
            finally:
                self._comparisons.release()

        return _Response(_started(lines()), "application/x-ndjson")

    def _blocks(self) -> _Response:
        """List the bundled building blocks."""
        return _json_response({"blocks": self._catalog.describe_blocks()})

    def _block(self, name: str) -> _Response:
        """Return the atoms and bonds of a building block."""
        return _json_response(block_structure(self._catalog.block(name)))

    def _check_upload(self, body: dict) -> _Response:
        """Describe an uploaded block and how it fits a net.

        The file is not kept. The page sends it again with each build.
        """
        block = read_upload(_text(body, "filename"), _text(body, "text"))
        fits = {}
        if "topology" in body:
            topology = self._catalog.topology(_text(body, "topology"))
            for t in s.node_coordination(topology):
                for _, rmsd in s.iter_fits(topology, t, [block]):
                    fits[t] = round(rmsd, 6)
        return _json_response(
            describe_block(block) | block_structure(block) | {"fits": fits}
        )

    def _code(self, body: dict) -> _Response:
        """Write the Python code for a selection, finished or not."""
        selection = _read_selection(body)
        topology = self._catalog.topology(selection.topology)
        arrangement = body.get("arrangement", 1)
        if type(arrangement) is not int or not 1 <= arrangement <= 1000:
            raise _bad_request("arrangement must be a number from 1.")
        code = s.python_code(
            selection,
            s.node_coordination(topology),
            # The files are not sent, so only the page knows what is in them.
            periodic=body.get("periodic") is True,
            arrangement=arrangement,
        )
        return _json_response({"code": code})

    def _build(self, body: dict) -> _Response:
        """Build a structure and stream the result.

        Blank lines show that the build is running. The last line is the
        result, or an object with an ``error``.
        """
        selection = _read_selection(body)
        uploads = body.get("uploads", {})
        if not isinstance(uploads, dict):
            raise _bad_request("uploads must be an object.")

        def load(reference):
            if not s.is_file(reference):
                return self._catalog.block(reference)
            if reference not in uploads:
                raise s.UnknownNameError(
                    f"The file {reference} was not sent. Upload it again."
                )
            return read_upload(reference, _text(uploads, reference))

        topology = self._catalog.topology(selection.topology)
        node_bbs, edge_bbs = s.resolve_blocks(selection, topology, load)
        check_size(topology, selection.supercell, node_bbs, edge_bbs)
        try:
            events = self._builds.start(selection, topology, node_bbs, edge_bbs)
        except TooManyBuildsError:
            raise _RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Other builds are running. Try again when they are done.",
            ) from None

        def lines():
            try:
                yield b"\n"
                for event in events:
                    yield b"\n" if event is None else _to_json(event) + b"\n"
            finally:
                events.close()

        return _Response(_started(lines()), "application/x-ndjson")


def _started(lines: Iterator[bytes]) -> Iterator[bytes]:
    """Run a generator to its first ``yield``.

    Only then does closing it, as servers do when a visitor leaves, run its
    ``finally`` block and give back what it holds.
    """
    next(lines)
    return lines


def _read_asset(name: str) -> bytes:
    """Read a file of the page from the installed package."""
    return files(__package__).joinpath("static", *name.split("/")).read_bytes()


def _bad_request(message: str) -> _RequestError:
    """Make the error for a body that the page would never send."""
    return _RequestError(HTTPStatus.BAD_REQUEST, message)


def _read_json(environ: dict) -> dict:
    """Read the JSON object in the body of a request."""
    # Other sites cannot send this type without asking first, which fails.
    content_type = environ.get("CONTENT_TYPE", "").split(";")[0].strip()
    if content_type.lower() != "application/json":
        raise _RequestError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "The body must be JSON."
        )
    length = environ.get("CONTENT_LENGTH", "")
    if not re.fullmatch(r"[0-9]+", length):
        raise _RequestError(
            HTTPStatus.LENGTH_REQUIRED, "The size of the body is missing."
        )
    if len(length) > 12 or int(length) > MAX_BODY_BYTES:
        raise _RequestError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            f"The request is larger than {MAX_BODY_BYTES // 1024} KB.",
        )
    try:
        data = environ["wsgi.input"].read(int(length))
    except OSError:
        raise _RequestError(
            HTTPStatus.REQUEST_TIMEOUT, "The request did not arrive."
        ) from None
    try:
        body = json.loads(data)
    except (ValueError, RecursionError):
        raise _bad_request("The body is not valid JSON.") from None
    if not isinstance(body, dict):
        raise _bad_request("The body must be a JSON object.")
    return body


def _text(body: dict, key: str) -> str:
    """Return a string of the body."""
    value = body.get(key)
    if not isinstance(value, str):
        raise _bad_request(f"{key} must be a text.")
    try:
        value.encode()
    except UnicodeEncodeError:
        raise _bad_request(f"{key} is not valid Unicode.") from None
    return value


def _read_selection(body: dict) -> s.Selection:
    """Read a selection the way the page writes it."""

    def blocks(key, parse_type):
        group = body.get(key, {})
        if not isinstance(group, dict):
            raise _bad_request(f"{key} must be an object.")
        return {parse_type(t): _text(group, t) for t in group}

    return s.Selection(
        topology=_text(body, "topology"),
        nodes=blocks("nodes", s.parse_node_type),
        edges=blocks("edges", s.parse_edge_type),
        supercell=s.parse_supercell(str(body.get("supercell", "1"))),
        mirror=s.parse_mirror(str(body.get("mirror", "auto"))),
    )
