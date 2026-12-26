"""The web page as a WSGI application.

The application keeps no state of its users: a request to build carries the
whole selection, uploaded blocks included. The last builds stay in memory for a
while, see :mod:`.kept`, but no answer depends on that.

There is no login, so the application trusts everyone who can reach it with
its computing time, and with nothing else. What it defends against is another
web site that uses the visitor's browser to reach it. Every request passes the
same checks before it is routed, see :meth:`Application._check_origin`.
"""

import ipaddress
import json
import re
import threading
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from http import HTTPStatus
from importlib.resources import files
from wsgiref.types import StartResponse, WSGIEnvironment

from ..assembly.builder import MAX_ENLARGED_ATOMS
from ..blocks.building_block import BuildingBlock
from ..blocks.single_atoms import ELEMENTS, GEOMETRIES
from ..database import Database
from ..nets.rcsr import RcsrDownloadError, RcsrError, RcsrOfflineError
from ..nets.topology import Topology
from ..platform.log import logger
from . import builds, crystals, decompositions
from .batches import MAX_COMBINATIONS, Batch, Batches
from .blocks import (
    Block,
    find_turns,
    is_file,
    iter_fits,
    resolve_reference,
    split_reference,
)
from .catalog import (
    MAX_UPLOAD_BYTES,
    Catalog,
    block_files,
    block_structure,
    describe_block,
    net_cgd,
    net_file,
    read_upload,
)
from .combinations import Combinations, Place
from .defects import (
    MAX_SEED,
    Defects,
    Missing,
    check_missing,
    find_missing,
    parse_amount,
)
from .identity import describe_identity, known_nets
from .kept import Kept, key_of
from .messages import (
    BusyError,
    Facts,
    Failure,
    NetUnavailableError,
    SelectionError,
    UnknownNameError,
    collect_warnings,
)
from .nets import (
    MAX_SHEETS,
    EdgeType,
    Net,
    OpenNet,
    describe_topology,
    format_edge_type,
    node_coordination,
    parse_supercell,
    parse_symmetry,
)
from .packings import MAX_NETS, SLIP, Packing
from .processes import Events, Runner
from .python_code import (
    python_code,
    python_code_of_all,
    write_database,
)
from .selection import (
    BUILDER_MIRRORS,
    Blocks,
    Options,
    Selection,
    check_places,
    parse_edge_type,
    parse_mirror,
    parse_node_type,
    parse_slot,
    resolve_blocks,
)

#: Room for a few uploaded blocks in one selection.
MAX_BODY_BYTES = 8 * MAX_UPLOAD_BYTES
MAX_CONCURRENT_COMPARISONS = 4
MAX_CONCURRENT_BUILDS = 2
MAX_CONCURRENT_DECOMPOSITIONS = 2
#: Nets that are read or lowered in symmetry at the same time, and how many
#: seconds the next one waits for its turn.
MAX_CONCURRENT_NETS = 3
# More kinds of nodes than any net of RCSR has.
_MAX_SEARCHED_NUMBERS = 50
_NET_PATIENCE = 20

#: The only files served, with their content types.
STATIC_FILES = {
    "app.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "viewer.css": "text/css; charset=utf-8",
    "crystal.js": "text/javascript; charset=utf-8",
    "apart.js": "text/javascript; charset=utf-8",
    "sketch.js": "text/javascript; charset=utf-8",
    "many.js": "text/javascript; charset=utf-8",
    "choices.js": "text/javascript; charset=utf-8",
    "work.js": "text/javascript; charset=utf-8",
    "defects.js": "text/javascript; charset=utf-8",
    "packing.js": "text/javascript; charset=utf-8",
    "common.js": "text/javascript; charset=utf-8",
    "viewer.js": "text/javascript; charset=utf-8",
    "icon.svg": "image/svg+xml",
    **{
        f"render/{file.name}": "text/javascript; charset=utf-8"
        for file in files(__package__).joinpath("static", "render").iterdir()
        if file.name.endswith(".js")
    },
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


@dataclass(frozen=True)
class Limits:
    """What one visitor may ask of this computer.

    Attributes
    ----------
    slots, atoms : int
        Size of the largest net and structure.
    bytes, seconds : float
        For a build that goes wrong. The largest structures that the other
        limits allow take about 0.5 GB and 10 seconds.
    """

    slots: int = 5000
    atoms: int = 30000
    bytes: float = 2 * 2**30
    seconds: float = 300


#: The JSON object that came with a request. Anything can be in it, so its values
#: are objects until somebody has looked at them.
type Body = Mapping[str, object]


class _RequestError(Exception):
    """A request that is answered with an error status and a sentence."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


class _Response:
    """Status, content type and body of an answer."""

    def __init__(
        self,
        body: bytes | Iterator[bytes],
        content_type: str = "application/json; charset=utf-8",
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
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
    limits : Limits, optional
        What a visitor may ask for.
    """

    def __init__(
        self,
        database: Database | None = None,
        hosts: Iterable[str] = (),
        limits: Limits | None = None,
    ) -> None:
        """Prepare the routes; nets are loaded on demand."""
        self._limits = limits = limits or Limits()
        database = database or Database()
        self._database_code = write_database(database)
        self._updating = threading.Lock()
        self._catalog = Catalog(
            database,
            Runner(
                MAX_CONCURRENT_NETS,
                limits.bytes,
                limits.seconds,
                patience=_NET_PATIENCE,
            ),
            limits.slots,
        )
        self._hosts = {"localhost", *(host.lower() for host in hosts)}
        self._crystals = Runner(
            MAX_CONCURRENT_NETS, limits.bytes, limits.seconds
        )
        self._decompositions = Runner(
            MAX_CONCURRENT_DECOMPOSITIONS, limits.bytes, limits.seconds
        )
        # Apart from the nets that are opened, which never wait for these.
        self._identities = Runner(
            MAX_CONCURRENT_NETS,
            limits.bytes,
            limits.seconds,
            patience=_NET_PATIENCE,
        )
        self._builds = Runner(
            MAX_CONCURRENT_BUILDS, limits.bytes, limits.seconds
        )
        self._kept = Kept()
        self._batches = Batches(limits.bytes, limits.seconds, limits.atoms)
        self._comparisons = threading.BoundedSemaphore(
            MAX_CONCURRENT_COMPARISONS
        )
        #: Method, path pattern and handler of everything that is served.
        self.routes: list[tuple[str, str, Callable[..., _Response]]] = [
            ("GET", r"/", self._index),
            ("GET", r"/static/(.+)", self._static),
            ("GET", r"/api/topologies", self._topologies),
            ("GET", r"/api/rcsr-topologies", self._rcsr_topologies),
            ("POST", r"/api/rcsr-topologies", self._update_topologies),
            ("POST", r"/api/topologies", self._topology),
            ("POST", r"/api/topologies/search", self._find_nets),
            ("POST", r"/api/topologies/fits", self._fits),
            ("POST", r"/api/topologies/subgroups", self._subgroups),
            ("POST", r"/api/topologies/file", self._net_file),
            ("POST", r"/api/topologies/identity", self._identity),
            ("GET", r"/api/building-blocks", self._blocks),
            ("GET", r"/api/building-blocks/([^/]+)", self._block),
            ("POST", r"/api/building-blocks", self._check_upload),
            ("POST", r"/api/building-blocks/files", self._block_files),
            ("POST", r"/api/turns", self._turns),
            ("POST", r"/api/crystals", self._crystal),
            ("POST", r"/api/crystals/blocks", self._cut_crystal),
            ("POST", r"/api/crystals/code", self._crystal_code),
            ("POST", r"/api/decompositions", self._take_apart),
            ("POST", r"/api/decompositions/builds", self._rebuild),
            ("POST", r"/api/decompositions/code", self._decomposition_code),
            ("POST", r"/api/code", self._code),
            ("POST", r"/api/builds", self._build),
            ("POST", r"/api/builds/room", self._count_room),
            ("POST", r"/api/batches", self._start_batch),
            ("POST", r"/api/batches/code", self._batch_code),
            ("GET", r"/api/batches/([\w-]+)", self._watch_batch),
            ("POST", r"/api/batches/([\w-]+)/stop", self._stop_batch),
            ("GET", r"/api/batches/([\w-]+)/([0-9]{1,6})", self._batch_result),
            ("POST", r"/api/batches/([\w-]+)/table", self._batch_table),
            ("POST", r"/api/batches/([\w-]+)/files", self._batch_files),
        ]

    def close(self) -> None:
        """Stop the batches and remove their files. The rest needs no end."""
        self._batches.close()

    def __call__(
        self, environ: WSGIEnvironment, start_response: StartResponse
    ) -> Iterable[bytes]:
        """Answer one request, as :pep:`3333` describes."""
        try:
            response = self._respond(environ)
        except _RequestError as error:
            response = _json_response({"error": str(error)}, error.status)
        except UnknownNameError as error:
            response = _json_response(
                {"error": str(error)}, HTTPStatus.NOT_FOUND
            )
        except (NetUnavailableError, RcsrError) as error:
            # The reason names directories of this computer.
            logger.warning("%s", error.__cause__ or error)
            problem = str(error)
            if isinstance(error, RcsrError):
                problem = "The data of RCSR is not available."
            response = _json_response(
                {
                    "error": f"{problem} The terminal PORMAKE runs in shows "
                    "the reason."
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        except SelectionError as error:
            response = _json_response(
                {"error": str(error), "choices": error.choices},
                HTTPStatus.BAD_REQUEST,
            )
        except BusyError:
            response = _json_response(
                {
                    "error": "PORMAKE is busy with other requests. Try again "
                    "in a moment."
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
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

    def _respond(self, environ: WSGIEnvironment) -> _Response:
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

    def _check_origin(self, environ: WSGIEnvironment, path: str) -> None:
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

    def _find_nets(self, body: Body) -> _Response:
        """List the nets for blocks with these numbers of connection points."""
        numbers = _read_coordination(body)
        periodicity = _integer(body, "periodicity", None, 1, 3)
        return _json_response(self._catalog.find_nets(numbers, periodicity))

    def _update_topologies(self, body: Body) -> _Response:
        """Download what changed at RCSR and list its nets."""
        if not self._updating.acquire(blocking=False):
            raise _RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "The nets of RCSR are already being updated.",
            )
        try:
            with collect_warnings() as warnings:
                names = self._catalog.update()
            self._kept.clear()
        except RcsrOfflineError:
            raise SelectionError(
                "PORMAKE was told to stay offline, so it cannot update the "
                "nets of RCSR. Start it without --offline and without "
                "PORMAKE_OFFLINE for that."
            ) from None
        except RcsrDownloadError as error:
            # The reason names directories of this computer.
            logger.warning("%s", error)
            raise _RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "The nets of RCSR could not be downloaded, so those that were "
                "there stay. Check the network connection. The terminal "
                "PORMAKE runs in shows the reason.",
            ) from None
        finally:
            self._updating.release()
        return _json_response({"names": names, "warnings": warnings})

    def _open_net(self, body: Body) -> tuple[Net, OpenNet, str | None]:
        """Open the net that a request is about."""
        net = _read_net(body)
        text = _uploads(body).get(net.name) if net.is_file else None
        return net, self._catalog.open_net(net, text), text

    def _topology(self, body: Body) -> _Response:
        """Describe a net."""
        _, opened, _ = self._open_net(body)
        return _json_response(describe_topology(opened))

    def _subgroups(self, body: Body) -> _Response:
        """List the ways to lower the symmetry of a net by one step."""
        net, _, text = self._open_net(body)
        return _json_response(
            {"subgroups": self._catalog.describe_subgroups(net, text)}
        )

    def _identity(self, body: Body) -> _Response:
        """Say which known net a net is, as the last line of a stream.

        The stream ends the comparison when the visitor leaves.
        """
        _, opened, _ = self._open_net(body)
        events = self._identities.start(
            describe_identity,
            opened.topology,
            known_nets(self._catalog.database),
        )
        return _stream(
            events,
            lambda failure: {
                "error": f"The comparison {failure.what}.{failure.advice}"
            },
        )

    def _net_file(self, body: Body) -> _Response:
        """Write a net as CIF, or as CGD, which has no options."""
        file_format = body.get("format", "cif")
        if file_format not in ("cif", "cgd"):
            raise _bad_request("format must be cif or cgd.")
        if file_format == "cgd":
            _, opened, _ = self._open_net(body)
            return _json_response({"cgd": net_cgd(opened.topology)})
        scale = _number(body, "scale", 1.0, 0.001, 1000)
        with_edges = _flag(body, "edge_atoms", False)
        _, opened, _ = self._open_net(body)
        return _json_response(
            {"cif": net_file(opened.topology, with_edges, scale)}
        )

    def _fits(self, body: Body) -> _Response:
        """Stream one line of JSON per building block, as they are compared."""
        node_type = parse_node_type(_text(body, "node_type"))
        net, _, text = self._open_net(body)
        fits = self._catalog.iter_fits(net, text, node_type)
        if not self._comparisons.acquire(blocking=False):
            raise _RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Too many comparisons are running. Try again in a moment.",
            )

        def lines() -> Iterator[bytes]:
            try:
                yield b"\n"
                for fit in fits:
                    yield _to_json(fit) + b"\n"
            finally:
                self._comparisons.release()

        return _Response(_started(lines()), "application/x-ndjson")

    def _blocks(self) -> _Response:
        """List the building blocks, and whether they may be mirrored.

        Single atoms are too many for the list. The page names them by a
        geometry, here with its number of connection points, and an element.
        """
        return _json_response(
            {
                "blocks": self._catalog.describe_blocks(),
                "mirrors": BUILDER_MIRRORS,
                "elements": ELEMENTS,
                "geometries": {g: len(GEOMETRIES[g]) for g in GEOMETRIES},
                "warnings": self._catalog.problems,
            }
        )

    def _block(self, name: str) -> _Response:
        """Return the atoms and bonds of a building block."""
        return _json_response(block_structure(self._catalog.block(name)))

    def _check_upload(self, body: Body) -> _Response:
        """Describe an uploaded block and how it fits a net.

        The file is not kept. The page sends it again with each build.
        """
        block = read_upload(_text(body, "filename"), _text(body, "text"))
        fits: dict[int, float] = {}
        if "topology" in body:
            _, opened, _ = self._open_net(body)
            fits = _compare(opened.topology, block)
        return _json_response(
            describe_block(block) | block_structure(block) | {"fits": fits}
        )

    def _load_block(self, uploads: dict[str, str]) -> Callable[[str], Block]:
        """Return the function that loads a block by its name."""

        def load(name: str) -> Block:
            if not is_file(name):
                return self._catalog.block(name)
            if name not in uploads:
                raise UnknownNameError(
                    f"The file {name} was not sent. Upload it again."
                )
            return read_upload(name, uploads[name])

        return load

    def _block_files(self, body: Body) -> _Response:
        """Write a block, or its mirror image, in the formats there are."""
        load = self._load_block(_uploads(body))
        block = resolve_reference(_text(body, "block"), load)
        return _json_response(block_files(block))

    def _turns(self, body: Body) -> _Response:
        """List the ways to put a block on a slot, and compare the fit."""
        slot = parse_slot(_text(body, "slot"))
        load = self._load_block(_uploads(body))
        block = resolve_reference(_text(body, "block"), load)
        _, opened, _ = self._open_net(body)
        topology = opened.topology
        if not (
            slot < topology.n_slots
            and isinstance(block, BuildingBlock)
            and block.n_connection_points == len(topology.neighbor_list[slot])
        ):
            raise SelectionError(f"The block does not go on slot {slot}.")
        return _json_response({"turns": find_turns(topology, slot, block)})

    def _run_crystal[*Arguments](
        self,
        task: Callable[[str, str, *Arguments], Facts | SelectionError],
        body: Body,
        *arguments: *Arguments,
    ) -> Facts:
        """Run a task about an uploaded crystal in a process of its own."""
        name, text = _read_crystal_name(body), _text(body, "text")
        outcome = self._crystals.run(task, name, text, *arguments)
        if isinstance(outcome, Failure):
            raise SelectionError(
                f"Reading {name} {outcome.what}. Use a smaller crystal."
                + outcome.advice
            )
        if isinstance(outcome, SelectionError):
            raise outcome
        return outcome

    def _crystal(self, body: Body) -> _Response:
        """Describe a crystal and its bonds."""
        return _json_response(self._run_crystal(crystals.read_crystal, body))

    def _cut_crystal(self, body: Body) -> _Response:
        """Cut bonds of a crystal and return the blocks."""
        cuts = _read_cuts(body)
        return _json_response(
            self._run_crystal(crystals.cut_crystal, body, cuts)
        )

    def _crystal_code(self, body: Body) -> _Response:
        """Write the Python code that cuts a crystal and saves blocks."""
        names = body.get("names", {})
        if not isinstance(names, dict):
            raise _bad_request("names must be an object.")
        code = crystals.crystal_code(
            _read_crystal_name(body),
            _read_cuts(body),
            {parse_slot(number): _text(names, number) for number in names},
        )
        return _json_response({"code": code})

    def _take_apart(self, body: Body) -> _Response:
        """Find blocks and net of a crystal, and stream what is known.

        One line has the parts, the next one the proof, and the last one what
        takes longer. An object with an ``error`` ends the stream.
        """
        # A part of the task may take somewhat longer than it was told.
        most = min(decompositions.MAX_SECONDS, self._limits.seconds * 2 / 3)
        asked = _number(
            body,
            "seconds",
            decompositions.SECONDS,
            0,
            decompositions.MAX_SECONDS,
        )
        return self._answer_about(
            body,
            lambda name, text, options, max_atoms: self._decompositions.start(
                decompositions.take_apart,
                name,
                text,
                options,
                max_atoms,
                min(asked, most),
                most,
                in_parts=True,
            ),
        )

    def _rebuild(self, body: Body) -> _Response:
        """Build a crystal from its parts, some of them exchanged."""
        load = self._load_block(_uploads(body))
        blocks = {
            name: resolve_reference(reference, load)
            for name, reference in _read_exchange(body).items()
        }
        net, framework = _read_target(body)
        return self._answer_about(
            body,
            lambda name, text, options, max_atoms: self._decompositions.start(
                decompositions.rebuild,
                name,
                text,
                options,
                max_atoms,
                blocks,
                net,
                framework,
            ),
        )

    def _answer_about(
        self,
        body: Body,
        start: Callable[[str, str, decompositions.Options, int], Events[Facts]],
    ) -> _Response:
        """Stream what a task finds out about an uploaded crystal.

        ``start`` starts it with the name and the text of the file, the options, and
        the largest number of atoms.
        """
        name, text = _read_crystal_name(body), _text(body, "text")
        options = _read_ways(body)
        try:
            events = start(name, text, options, self._limits.atoms)
        except BusyError:
            raise _RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Other crystals are being taken apart. Try again when they "
                "are done.",
            ) from None
        return _stream(events, _explain_stop)

    def _decomposition_code(self, body: Body) -> _Response:
        """Write the Python code that takes a crystal apart."""
        code = decompositions.decomposition_code(
            _read_crystal_name(body),
            _read_ways(body),
            _read_exchange(body),
            *_read_target(body),
            database=self._database_code,
        )
        return _json_response({"code": code})

    def _code(self, body: Body) -> _Response:
        """Write the Python code for a selection, finished or not."""
        selection = _read_selection(body)
        _, opened, _ = self._open_net(body)
        missing, facts = _find_missing(selection, opened.topology, body)
        selection = selection.without_idle(missing).numbered(_read_taken(body))
        code = python_code(
            selection,
            opened.topology,
            missing=missing,
            endless_files=_read_endless(body),
            arrangement=_integer(body, "arrangement", 1, 1, 1000),
            steps=opened.steps,
            database=self._database_code,
        )
        return _json_response({"code": code} | facts)

    def _build(self, body: Body) -> _Response:
        """Build a structure and stream the result.

        Blank lines show that the build is running. The last line is the
        result, or an object with an ``error``.
        """
        return self._run_build(builds.build_or_pack, body)

    def _count_room(self, body: Body) -> _Response:
        """Tell how many nets like the chosen structure have room.

        The answer is a stream like that of a build.
        """
        arrangement = _integer(body, "arrangement", 1, 1, 1000)
        only_one = {**body, "nets": 1, "inverted": False}
        return self._run_build(builds.count_room, only_one, arrangement)

    def _run_build[*Arguments](
        self,
        task: Callable[
            [Selection, Topology, Blocks, int, bytes | None, *Arguments], Facts
        ],
        body: Body,
        *arguments: *Arguments,
    ) -> _Response:
        """Stream what a task finds out about the structure of a request."""
        selection = _read_selection(body)
        load = self._load_block(_uploads(body))
        _, opened, _ = self._open_net(body)
        topology = opened.topology
        blocks = resolve_blocks(selection, topology, load)
        selection = selection.without_idle(blocks.missing)
        selection = selection.numbered(_read_taken(body))
        limit = self._limits.atoms
        builds.check_size(
            topology, blocks, limit, selection.packing.most_copies
        )
        key = key_of(body)
        try:
            events = self._builds.start(
                task,
                selection,
                topology,
                blocks,
                limit,
                self._kept.get(key),
                *arguments,
            )
        except BusyError:
            raise _RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Other builds are running. Try again when they are done.",
            ) from None
        return _stream(
            events, _explain_failure, lambda built: self._kept.put(key, built)
        )

    def _start_batch(self, body: Body) -> _Response:
        """Build every combination of some blocks, whoever is looking."""
        combinations = _read_combinations(body)
        load = self._load_block(_uploads(body))
        _, opened, _ = self._open_net(body)
        # The first one shows whether the net has all places; what does not
        # fit in the others is said in the table.
        first = combinations.first
        check_places(first, opened.topology)
        missing, _ = _find_missing(
            combinations.with_most_linkers, opened.topology, body
        )
        combinations = combinations.without_idle(missing)
        names = {
            split_reference(reference)[0]
            for references in (
                *combinations.references,
                [first.defects.cap_block],
            )
            for reference in references
            if reference
        }
        blocks = {name: load(name) for name in sorted(names)}
        try:
            batch = self._batches.start(
                combinations, body, opened.topology, blocks
            )
        except BusyError:
            raise _RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Other structures are being built. Stop that, or wait until "
                "it is done.",
            ) from None
        return _json_response({"id": batch.id})

    def _batch_code(self, body: Body) -> _Response:
        """Write the Python code for many combinations."""
        combinations = _read_combinations(body)
        _, opened, _ = self._open_net(body)
        check_places(combinations.first, opened.topology)
        missing, facts = _find_missing(
            combinations.with_most_linkers, opened.topology, body
        )
        code = python_code_of_all(
            combinations.without_idle(missing),
            opened.topology,
            missing=missing,
            endless_files=_read_endless(body),
            steps=opened.steps,
            database=self._database_code,
        )
        return _json_response({"code": code} | facts)

    def _batch(self, batch_id: str) -> Batch:
        """Return a batch that is still there."""
        batch = self._batches.get(batch_id)
        if batch is None:
            raise _RequestError(
                HTTPStatus.NOT_FOUND,
                "These structures are gone. PORMAKE keeps the last ones until "
                "it is stopped. Build them again.",
            )
        return batch

    def _watch_batch(self, batch_id: str) -> _Response:
        """Stream what comes out of a batch, from its start."""
        batch = self._batch(batch_id)

        def lines() -> Iterator[bytes]:
            yield b"\n"
            for event in batch.watch():
                yield b"\n" if event is None else _to_json(event) + b"\n"

        return _Response(_started(lines()), "application/x-ndjson")

    def _stop_batch(self, body: Body, batch_id: str) -> _Response:
        """End a batch; what is finished stays."""
        self._batch(batch_id).is_stopping = True
        return _json_response({})

    def _batch_result(self, batch_id: str, number: str) -> _Response:
        """Return one structure of a batch."""
        result = self._batch(batch_id).result(int(number))
        if result is None:
            raise _RequestError(
                HTTPStatus.NOT_FOUND, "There is no such structure."
            )
        return _json_response(result)

    def _batch_table(self, body: Body, batch_id: str) -> _Response:
        """Write the numbers of structures as comma-separated values."""
        table = self._batch(batch_id).table(_numbers(body))
        return _json_response({"csv": table})

    def _batch_files(self, body: Body, batch_id: str) -> _Response:
        """Stream a ZIP file with structures and their numbers."""
        parts = self._batch(batch_id).archive(_numbers(body))
        return _Response(parts, "application/zip")


def _find_missing(
    selection: Selection, topology: Topology, body: Body
) -> tuple[Missing | None, Facts]:
    """Find the slots that lose their block, and describe them for the page.

    What is wrong with them is said right away, not only by a build.
    """
    if not selection.defects:
        return None, {}
    problem: Facts = {}
    empty = selection.empty_edges(topology)
    endless = selection.find_endless(topology, _read_endless(body))
    missing = find_missing(selection.defects, topology, empty, endless)
    try:
        check_missing(
            missing, topology, empty, selection.net.supercell, endless
        )
    except SelectionError as error:
        problem = {"problem": str(error), "choices": error.choices}
    drawn = {
        format_edge_type(t): [len(slots), missing.pools[t]]
        for t, slots in missing.drawn.items()
    }
    facts: Facts = {
        "slots": sorted(missing.slots),
        "drawn": drawn,
        "notes": missing.notes,
    }
    return missing, {"missing": facts | problem}


def _explain_failure(failure: Failure) -> Facts:
    """Make the last line of a build that brought no result."""
    if failure.what.startswith("failed"):
        return {"error": f"The build {failure.what}"}
    return {
        "error": f"The build {failure.what}. Check the fit of the blocks, or "
        f"use the Python code instead.{failure.advice}"
    }


def _explain_stop(failure: Failure) -> Facts:
    """Make the last line of a crystal that was not taken apart."""
    if failure.what.startswith("failed"):
        return {"error": "This crystal cannot be read. The file is damaged."}
    return {
        "error": f"The search {failure.what}. Use a smaller crystal, or the "
        f"Python code instead.{failure.advice}"
    }


def _compare(topology: Topology, block: Block) -> dict[int, float]:
    """Return the RMSD of a block by the node types that it can go on."""
    return {
        t: round(rmsd, 6)
        for t in node_coordination(topology)
        for _, rmsd in iter_fits(topology, t, [block])
    }


def _stream(
    events: Events[Facts],
    explain: Callable[[Failure], Facts],
    keep: Callable[[bytes], None] | None = None,
) -> _Response:
    """Answer with the events of a task as JSON lines.

    Blank lines show that it is running. The task ends when the visitor
    leaves. ``keep`` takes the entry ``kept`` of a result, which is not for
    the visitor.
    """

    def lines() -> Iterator[bytes]:
        try:
            yield b"\n"
            for event in events:
                if isinstance(event, Failure):
                    event = explain(event)
                if event is None:
                    yield b"\n"
                    continue
                kept = event.pop("kept", None) if keep else None
                if keep and isinstance(kept, bytes):
                    keep(kept)
                yield _to_json(event) + b"\n"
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


def _read_json(environ: WSGIEnvironment) -> Body:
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


def _text(body: Body, key: str) -> str:
    """Return a string of the body."""
    value = body.get(key)
    if not isinstance(value, str):
        raise _bad_request(f"{key} must be a text.")
    try:
        value.encode()
    except UnicodeEncodeError:
        raise _bad_request(f"{key} is not valid Unicode.") from None
    return value


def _uploads(body: Body) -> dict[str, str]:
    """Return the files that came with a request by their names."""
    uploads = body.get("uploads", {})
    if not isinstance(uploads, dict):
        raise _bad_request("uploads must be an object.")
    return {name: _text(uploads, name) for name in uploads}


def _integer[Default: int | None](
    body: Body, key: str, default: Default, low: int, high: int
) -> int | Default:
    """Return a whole number within bounds, or the default without one."""
    value = body.get(key, default)
    if value is default:
        return default
    if type(value) is not int or not low <= value <= high:
        raise _bad_request(f"{key} must be a whole number, {low} to {high}.")
    return value


def _number[Default: float | None](
    body: Body, key: str, default: Default, low: float, high: float
) -> float | Default:
    """Return a number within bounds, or the default without one."""
    value = body.get(key, default)
    if value is default:
        return default
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not low <= value <= high
    ):
        raise _bad_request(f"{key} must be a number from {low} to {high}.")
    return float(value)


def _flag(body: Body, key: str, default: bool) -> bool:
    """Return a yes or no of the body."""
    value = body.get(key, default)
    if not isinstance(value, bool):
        raise _bad_request(f"{key} must be true or false.")
    return value


def _read_net(body: Body) -> Net:
    """Read which net a request is about."""
    net = Net(
        name=_text(body, "topology"),
        supercell=parse_supercell(str(body.get("supercell", "1"))),
        symmetry=parse_symmetry(str(body.get("symmetry", ""))),
        copies=_integer(body, "copies", None, 1, 1000),
        sheets=_integer(body, "sheets", 1, 1, MAX_SHEETS),
        entry=_integer(body, "entry", None, 0, 100_000),
    )
    if net.is_file and not _is_file_name(net.name):
        raise SelectionError(
            "The file name must have at most 100 characters and contain no "
            "slashes."
        )
    return net


def _read_coordination(body: Body) -> list[int]:
    """Read numbers of connection points to find nets for."""
    numbers = body.get("coordination_numbers")
    if (
        not isinstance(numbers, list)
        or not 0 < len(numbers) <= _MAX_SEARCHED_NUMBERS
        or not all(type(n) is int and n > 0 for n in numbers)
    ):
        raise SelectionError(
            "Give the numbers of connection points of your blocks, such as 6 "
            "or 3 4."
        )
    return numbers


def _is_file_name(name: str) -> bool:
    """Tell whether a name is one that a file on any system can have."""
    return (
        4 < len(name) <= 100
        and name.isprintable()
        and set(name).isdisjoint("/\\")
    )


def _read_crystal_name(body: Body) -> str:
    """Return the name of the file that a crystal comes from."""
    name = _text(body, "filename")
    if not (_is_file_name(name) and name.lower().endswith(".cif")):
        raise SelectionError(
            "The file name must end in .cif, have at most 100 characters and "
            "contain no slashes."
        )
    return name


def _read_ways(body: Body) -> decompositions.Options:
    """Return how a crystal is to be taken apart."""

    def choose(name: str) -> str:
        choices = decompositions.CHOICES[name]
        value = body.get(name, choices[0])
        for choice in choices:
            if choice == value:
                return choice
        raise _bad_request(f"{name} must be one of {', '.join(choices)}.")

    return decompositions.Options(
        convention=choose("convention"),
        solvent=choose("solvent"),
        hydrogen=choose("hydrogen"),
        ambiguous=choose("ambiguous"),
        hydrogen_bonds=_flag(body, "hydrogen_bonds", False),
    )


def _read_exchange(body: Body) -> dict[str, str]:
    """Return the new blocks by the names of the units they replace."""
    blocks = body.get("blocks", {})
    if not isinstance(blocks, dict) or len(blocks) > decompositions.MAX_UNITS:
        raise _bad_request("blocks must be an object with a few entries.")
    return {unit: _text(blocks, unit) for unit in blocks}


def _read_target(body: Body) -> tuple[str, int]:
    """Return the shape of the net and the framework to build."""
    net = body.get("net", "crystal")
    if not isinstance(net, str) or net not in ("ideal", "crystal"):
        raise _bad_request("net must be ideal or crystal.")
    return net, _integer(body, "framework", 0, 0, 1000)


def _read_cuts(body: Body) -> list[tuple[int, int]]:
    """Return the pairs of atoms to separate, each once and in order."""
    cuts = body.get("cuts", [])
    if not isinstance(cuts, list) or not all(
        isinstance(pair, list)
        and len(pair) == 2
        and all(type(i) is int and i >= 0 for i in pair)
        for pair in cuts
    ):
        raise _bad_request("cuts must be a list of pairs of atoms.")
    return sorted({(min(pair), max(pair)) for pair in cuts})


def _numbers(body: Body) -> list[int] | None:
    """Return the structures that a request is about, ``None`` for all."""
    numbers = body.get("numbers")
    if numbers is None:
        return None
    if not isinstance(numbers, list) or not all(
        type(number) is int for number in numbers
    ):
        raise _bad_request("numbers must be a list of whole numbers.")
    return list(dict.fromkeys(numbers))


def _read_combinations(body: Body) -> Combinations:
    """Read a selection that has a list of blocks for every place."""

    def read[Key](
        name: str, parse: Callable[[str], Key]
    ) -> dict[Key, tuple[str, ...]]:
        group = body.get(name, {})
        if not isinstance(group, dict) or not all(
            isinstance(blocks, list)
            and blocks
            and all(isinstance(block, str) for block in blocks)
            for blocks in group.values()
        ):
            raise _bad_request(f"{name} must be an object of lists of names.")
        return {
            parse(key): tuple(dict.fromkeys(blocks))
            for key, blocks in group.items()
        }

    nodes = read("nodes", parse_node_type)
    edges = read("edges", parse_edge_type)
    slots = read("slots", parse_slot)
    groups = ("nodes", "edges", "slots")
    combinations = Combinations(
        _read_selection({k: v for k, v in body.items() if k not in groups}),
        nodes=nodes,
        edges=edges,
        slots=slots,
        follows=_read_follows(body, nodes),
    )
    n = len(combinations)
    if n > MAX_COMBINATIONS:
        raise SelectionError(
            f"These are {n} combinations. At most {MAX_COMBINATIONS} are "
            "built at once, so choose fewer blocks, or use the Python code."
        )
    return combinations


def _read_follows(body: Body, nodes: Collection[int]) -> dict[Place, int]:
    """Read which places share the rod or sheet of a node type."""
    follows = body.get("follows", {})
    if not isinstance(follows, dict):
        raise _bad_request("follows must be an object.")
    found: dict[Place, int] = {}
    readers: list[tuple[str, Callable[[str], EdgeType | int]]] = [
        ("nodes", parse_node_type),
        ("edges", parse_edge_type),
    ]
    for name, parse in readers:
        group = follows.get(name, {})
        if not isinstance(group, dict) or not all(
            type(t) is int and t in nodes for t in group.values()
        ):
            raise _bad_request(f"{name} can only follow a type of nodes.")
        found |= {(name, parse(key)): t for key, t in group.items()}
    return found


def _read_endless(body: Body) -> list[str]:
    """Read which files hold rods or sheets.

    Files are not always sent, so only the page knows what is in them.
    """
    names = body.get("endless", [])
    if not isinstance(names, list) or not all(
        isinstance(name, str) for name in names
    ):
        raise _bad_request("endless must be a list of names of files.")
    return names


def _read_defects(body: Body) -> Defects:
    """Read what is to be left out of a structure."""
    slots = body.get("removed", [])
    if not isinstance(slots, list) or not all(
        type(i) is int and 0 <= i < 1_000_000 for i in slots
    ):
        raise _bad_request("removed must be a list of slots.")
    drawn = body.get("drawn", {})
    if not isinstance(drawn, dict):
        raise _bad_request("drawn must be an object.")
    return Defects(
        slots=tuple(sorted(set(slots))),
        drawn={
            parse_edge_type(t): parse_amount(_text(drawn, t)) for t in drawn
        },
        seed=_integer(body, "seed", 1, 0, MAX_SEED),
        cap=_text(body, "cap") if "cap" in body else "H",
    )


def _read_packing(body: Body) -> Packing:
    """Read how the pieces of a structure are to be packed."""
    return Packing(
        stacking=_text(body, "stacking") if "stacking" in body else "",
        slip=_number(body, "slip", SLIP, 0, 100),
        direction=_number(body, "direction", None, -360, 360),
        spacing=_number(body, "spacing", None, 0.1, 1000),
        nets=_integer(body, "nets", 1, 1, MAX_NETS),
        inverted=_flag(body, "inverted", False),
    )


def _read_taken(body: Body) -> set[str]:
    """Read the titles that belong to other structures."""
    taken = body.get("taken", [])
    if not isinstance(taken, list) or not all(
        isinstance(title, str) for title in taken
    ):
        raise _bad_request("taken must be a list of names.")
    return set(taken)


def _read_selection(body: Body) -> Selection:
    """Read a selection the way the page writes it."""

    def blocks[Key](
        key: str, parse_type: Callable[[str], Key]
    ) -> dict[Key, str]:
        group = body.get(key, {})
        if not isinstance(group, dict):
            raise _bad_request(f"{key} must be an object.")
        return {parse_type(t): _text(group, t) for t in group}

    turns = body.get("turns", {})
    if not isinstance(turns, dict) or not all(
        isinstance(turn, list) and all(type(n) is int for n in turn)
        for turn in turns.values()
    ):
        raise _bad_request("turns must be an object of lists of numbers.")
    return Selection(
        net=_read_net(body),
        nodes=blocks("nodes", parse_node_type),
        edges=blocks("edges", parse_edge_type),
        slots=blocks("slots", parse_slot),
        turns={parse_slot(i): tuple(turn) for i, turn in turns.items()},
        options=Options(
            accuracy=_integer(body, "accuracy", 6, 1, 12),
            optimize_orientation=_flag(body, "optimize_orientation", True),
            gap=_number(body, "gap", 3.4, 0.1, 100),
            settle=_flag(body, "settle", True),
            max_enlarged_atoms=_integer(
                body, "max_enlarged_atoms", MAX_ENLARGED_ATOMS, 0, 100_000
            ),
            symmetrize=_flag(body, "symmetrize", False),
        ),
        mirror=parse_mirror(str(body.get("mirror", "auto"))),
        defects=_read_defects(body),
        packing=_read_packing(body),
    )
