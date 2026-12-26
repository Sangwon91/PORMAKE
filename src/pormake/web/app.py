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
import re
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from http import HTTPStatus
from wsgiref.types import StartResponse, WSGIEnvironment

from ..blocks.building_block import BuildingBlock
from ..blocks.single_atoms import ELEMENTS, GEOMETRIES
from ..database import Database
from ..nets.rcsr import RcsrDownloadError, RcsrError, RcsrOfflineError
from ..nets.topology import Topology
from ..platform.log import logger
from . import builds, crystals, decompositions
from .answers import (
    RequestError,
    Response,
    bad_request,
    json_response,
    started,
    stream,
    to_json,
)
from .assets import PAGE, STATIC_FILES, read_asset
from .batches import Batch, Batches
from .blocks import (
    Block,
    find_turns,
    is_file,
    iter_fits,
    resolve_reference,
    split_reference,
)
from .catalog import (
    Catalog,
    block_files,
    block_structure,
    describe_block,
    net_cgd,
    net_file,
    read_upload,
)
from .defects import Missing, check_missing, find_missing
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
    Net,
    OpenNet,
    describe_topology,
    format_edge_type,
    node_coordination,
)
from .processes import Events, Runner
from .python_code import python_code, python_code_of_all, write_database
from .rankings import check_wanted, rank
from .request_body import (
    Body,
    read_combinations,
    read_coordination,
    read_crystal_name,
    read_cuts,
    read_endless,
    read_exchange,
    read_flag,
    read_integer,
    read_json,
    read_net,
    read_number,
    read_numbers,
    read_selection,
    read_taken,
    read_target,
    read_text,
    read_uploads,
    read_wanted_blocks,
    read_ways,
)
from .selection import (
    BUILDER_MIRRORS,
    Blocks,
    Selection,
    check_places,
    parse_node_type,
    parse_slot,
    resolve_blocks,
)

MAX_CONCURRENT_COMPARISONS = 4

MAX_CONCURRENT_RANKINGS = 2

#: How many times longer than a build the search for nets may take, as it builds
#: many structures.
RANKING_BUILDS = 4

MAX_CONCURRENT_BUILDS = 2

MAX_CONCURRENT_DECOMPOSITIONS = 2

#: Nets that are read or lowered in symmetry at the same time, and how many
#: seconds the next one waits for its turn.
MAX_CONCURRENT_NETS = 3

_NET_PATIENCE = 20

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
        self._rankings = Runner(
            MAX_CONCURRENT_RANKINGS,
            limits.bytes,
            RANKING_BUILDS * limits.seconds,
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
        self.routes: list[tuple[str, str, Callable[..., Response]]] = [
            ("GET", r"/", self._index),
            ("GET", r"/static/(.+)", self._static),
            ("GET", r"/api/topologies", self._topologies),
            ("GET", r"/api/rcsr-topologies", self._rcsr_topologies),
            ("POST", r"/api/rcsr-topologies", self._update_topologies),
            ("POST", r"/api/topologies", self._topology),
            ("POST", r"/api/topologies/search", self._find_nets),
            ("POST", r"/api/topologies/ranking", self._rank_nets),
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
        except RequestError as error:
            response = json_response({"error": str(error)}, error.status)
        except UnknownNameError as error:
            response = json_response(
                {"error": str(error)}, HTTPStatus.NOT_FOUND
            )
        except (NetUnavailableError, RcsrError) as error:
            # The reason names directories of this computer.
            logger.warning("%s", error.__cause__ or error)
            problem = str(error)
            if isinstance(error, RcsrError):
                problem = "The data of RCSR is not available."
            response = json_response(
                {
                    "error": f"{problem} The terminal PORMAKE runs in shows "
                    "the reason."
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        except SelectionError as error:
            response = json_response(
                {"error": str(error), "choices": error.choices},
                HTTPStatus.BAD_REQUEST,
            )
        except BusyError:
            response = json_response(
                {
                    "error": "PORMAKE is busy with other requests. Try again "
                    "in a moment."
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        except Exception:
            logger.exception("Cannot answer a request of the web page")
            response = json_response(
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

    def _respond(self, environ: WSGIEnvironment) -> Response:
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
                    return handler(read_json(environ), *match.groups())
                else:
                    return handler(*match.groups())
        if allowed:
            raise RequestError(
                HTTPStatus.METHOD_NOT_ALLOWED,
                f"This address only answers {' and '.join(sorted(allowed))}.",
            )
        raise RequestError(HTTPStatus.NOT_FOUND, "There is nothing here.")

    def _check_origin(self, environ: WSGIEnvironment, path: str) -> None:
        """Refuse requests that another web site may have caused.

        A site can point its own name at this address (DNS rebinding), which
        the ``Host`` header reveals, or make the browser send requests here,
        which the browser marks. It does so only over HTTPS and on this
        computer, so the page marks its own requests as well: no site can
        add a header to requests for another without asking that one first.
        """
        if not self._is_own_host(environ.get("HTTP_HOST", "")):
            raise RequestError(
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
            raise RequestError(
                HTTPStatus.FORBIDDEN,
                "Requests from other web sites are refused.",
            )
        if not environ.get("HTTP_X_PORMAKE"):
            raise RequestError(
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

    def _index(self) -> Response:
        """Serve the page."""
        return Response(read_asset(PAGE), "text/html; charset=utf-8")

    def _static(self, name: str) -> Response:
        """Serve a file that belongs to the page."""
        if name not in STATIC_FILES:
            raise RequestError(HTTPStatus.NOT_FOUND, "There is no such file.")
        return Response(read_asset(name), STATIC_FILES[name])

    def _topologies(self) -> Response:
        """List the nets that come with PORMAKE."""
        return json_response({"names": self._catalog.net_names})

    def _rcsr_topologies(self) -> Response:
        """List the nets of RCSR, downloading the list on first use."""
        with collect_warnings() as warnings:
            names = self._catalog.database.rcsr_topology_list
        return json_response({"names": names, "warnings": warnings})

    def _find_nets(self, body: Body) -> Response:
        """List the nets for blocks with these numbers of connection points."""
        numbers = read_coordination(body)
        periodicity = read_integer(body, "periodicity", None, 1, 3)
        return json_response(self._catalog.find_nets(numbers, periodicity))

    def _rank_nets(self, body: Body) -> Response:
        """List the best nets for some blocks, as the last line of a stream.

        The stream ends the search when the visitor leaves.
        """
        names, linker_name = read_wanted_blocks(body)
        periodicity = read_integer(body, "periodicity", None, 1, 3)
        load = self._load_block(read_uploads(body))
        blocks, linker = check_wanted(
            {name: resolve_reference(name, load) for name in names},
            resolve_reference(linker_name, load) if linker_name else None,
        )
        try:
            events = self._rankings.start(
                rank,
                blocks,
                linker,
                known_nets(self._catalog.database),
                periodicity,
            )
        except BusyError:
            raise RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Nets are being tried for others. Try again when that is done.",
            ) from None
        return stream(
            events,
            lambda failure: {
                "error": f"The search {failure.what}.{failure.advice}"
            },
        )

    def _update_topologies(self, body: Body) -> Response:
        """Download what changed at RCSR and list its nets."""
        if not self._updating.acquire(blocking=False):
            raise RequestError(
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
            raise RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "The nets of RCSR could not be downloaded, so those that were "
                "there stay. Check the network connection. The terminal "
                "PORMAKE runs in shows the reason.",
            ) from None
        finally:
            self._updating.release()
        return json_response({"names": names, "warnings": warnings})

    def _open_net(self, body: Body) -> tuple[Net, OpenNet, str | None]:
        """Open the net that a request is about."""
        net = read_net(body)
        text = read_uploads(body).get(net.name) if net.is_file else None
        return net, self._catalog.open_net(net, text), text

    def _topology(self, body: Body) -> Response:
        """Describe a net."""
        _, opened, _ = self._open_net(body)
        return json_response(describe_topology(opened))

    def _subgroups(self, body: Body) -> Response:
        """List the ways to lower the symmetry of a net by one step."""
        net, _, text = self._open_net(body)
        return json_response(
            {"subgroups": self._catalog.describe_subgroups(net, text)}
        )

    def _identity(self, body: Body) -> Response:
        """Say which known net a net is, as the last line of a stream.

        The stream ends the comparison when the visitor leaves.
        """
        _, opened, _ = self._open_net(body)
        events = self._identities.start(
            describe_identity,
            opened.topology,
            known_nets(self._catalog.database),
        )
        return stream(
            events,
            lambda failure: {
                "error": f"The comparison {failure.what}.{failure.advice}"
            },
        )

    def _net_file(self, body: Body) -> Response:
        """Write a net as CIF, or as CGD, which has no options."""
        file_format = body.get("format", "cif")
        if file_format not in ("cif", "cgd"):
            raise bad_request("format must be cif or cgd.")
        if file_format == "cgd":
            _, opened, _ = self._open_net(body)
            return json_response({"cgd": net_cgd(opened.topology)})
        scale = read_number(body, "scale", 1.0, 0.001, 1000)
        with_edges = read_flag(body, "edge_atoms", False)
        _, opened, _ = self._open_net(body)
        return json_response(
            {"cif": net_file(opened.topology, with_edges, scale)}
        )

    def _fits(self, body: Body) -> Response:
        """Stream one line of JSON per building block, as they are compared."""
        node_type = parse_node_type(read_text(body, "node_type"))
        net, _, text = self._open_net(body)
        fits = self._catalog.iter_fits(net, text, node_type)
        if not self._comparisons.acquire(blocking=False):
            raise RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Too many comparisons are running. Try again in a moment.",
            )

        def lines() -> Iterator[bytes]:
            try:
                yield b"\n"
                for fit in fits:
                    yield to_json(fit) + b"\n"
            finally:
                self._comparisons.release()

        return Response(started(lines()), "application/x-ndjson")

    def _blocks(self) -> Response:
        """List the building blocks, and whether they may be mirrored.

        Single atoms are too many for the list. The page names them by a
        geometry, here with its number of connection points, and an element.
        """
        return json_response(
            {
                "blocks": self._catalog.describe_blocks(),
                "mirrors": BUILDER_MIRRORS,
                "elements": ELEMENTS,
                "geometries": {g: len(GEOMETRIES[g]) for g in GEOMETRIES},
                "warnings": self._catalog.problems,
            }
        )

    def _block(self, name: str) -> Response:
        """Return the atoms and bonds of a building block."""
        return json_response(block_structure(self._catalog.block(name)))

    def _check_upload(self, body: Body) -> Response:
        """Describe an uploaded block and how it fits a net.

        The file is not kept. The page sends it again with each build.
        """
        block = read_upload(
            read_text(body, "filename"), read_text(body, "text")
        )
        fits: dict[int, float] = {}
        if "topology" in body:
            _, opened, _ = self._open_net(body)
            fits = _compare(opened.topology, block)
        return json_response(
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

    def _block_files(self, body: Body) -> Response:
        """Write a block, or its mirror image, in the formats there are."""
        load = self._load_block(read_uploads(body))
        block = resolve_reference(read_text(body, "block"), load)
        return json_response(block_files(block))

    def _turns(self, body: Body) -> Response:
        """List the ways to put a block on a slot, and compare the fit."""
        slot = parse_slot(read_text(body, "slot"))
        load = self._load_block(read_uploads(body))
        block = resolve_reference(read_text(body, "block"), load)
        _, opened, _ = self._open_net(body)
        topology = opened.topology
        if not (
            slot < topology.n_slots
            and isinstance(block, BuildingBlock)
            and block.n_connection_points == len(topology.neighbor_list[slot])
        ):
            raise SelectionError(f"The block does not go on slot {slot}.")
        return json_response({"turns": find_turns(topology, slot, block)})

    def _run_crystal[*Arguments](
        self,
        task: Callable[[str, str, *Arguments], Facts | SelectionError],
        body: Body,
        *arguments: *Arguments,
    ) -> Facts:
        """Run a task about an uploaded crystal in a process of its own."""
        name, text = read_crystal_name(body), read_text(body, "text")
        outcome = self._crystals.run(task, name, text, *arguments)
        if isinstance(outcome, Failure):
            raise SelectionError(
                f"Reading {name} {outcome.what}. Use a smaller crystal."
                + outcome.advice
            )
        if isinstance(outcome, SelectionError):
            raise outcome
        return outcome

    def _crystal(self, body: Body) -> Response:
        """Describe a crystal and its bonds."""
        return json_response(self._run_crystal(crystals.read_crystal, body))

    def _cut_crystal(self, body: Body) -> Response:
        """Cut bonds of a crystal and return the blocks."""
        cuts = read_cuts(body)
        return json_response(
            self._run_crystal(crystals.cut_crystal, body, cuts)
        )

    def _crystal_code(self, body: Body) -> Response:
        """Write the Python code that cuts a crystal and saves blocks."""
        names = body.get("names", {})
        if not isinstance(names, dict):
            raise bad_request("names must be an object.")
        code = crystals.crystal_code(
            read_crystal_name(body),
            read_cuts(body),
            {parse_slot(number): read_text(names, number) for number in names},
        )
        return json_response({"code": code})

    def _take_apart(self, body: Body) -> Response:
        """Find blocks and net of a crystal, and stream what is known.

        One line has the parts, the next one the proof, and the last one what
        takes longer. An object with an ``error`` ends the stream.
        """
        # A part of the task may take somewhat longer than it was told.
        most = min(decompositions.MAX_SECONDS, self._limits.seconds * 2 / 3)
        asked = read_number(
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

    def _rebuild(self, body: Body) -> Response:
        """Build a crystal from its parts, some of them exchanged."""
        load = self._load_block(read_uploads(body))
        blocks = {
            name: resolve_reference(reference, load)
            for name, reference in read_exchange(body).items()
        }
        net, framework = read_target(body)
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
    ) -> Response:
        """Stream what a task finds out about an uploaded crystal.

        ``start`` starts it with the name and the text of the file, the options, and
        the largest number of atoms.
        """
        name, text = read_crystal_name(body), read_text(body, "text")
        options = read_ways(body)
        try:
            events = start(name, text, options, self._limits.atoms)
        except BusyError:
            raise RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Other crystals are being taken apart. Try again when they "
                "are done.",
            ) from None
        return stream(events, _explain_stop)

    def _decomposition_code(self, body: Body) -> Response:
        """Write the Python code that takes a crystal apart."""
        code = decompositions.decomposition_code(
            read_crystal_name(body),
            read_ways(body),
            read_exchange(body),
            *read_target(body),
            database=self._database_code,
        )
        return json_response({"code": code})

    def _code(self, body: Body) -> Response:
        """Write the Python code for a selection, finished or not."""
        selection = read_selection(body)
        _, opened, _ = self._open_net(body)
        missing, facts = _find_missing(selection, opened.topology, body)
        selection = selection.without_idle(missing).numbered(read_taken(body))
        code = python_code(
            selection,
            opened.topology,
            missing=missing,
            endless_files=read_endless(body),
            arrangement=read_integer(body, "arrangement", 1, 1, 1000),
            steps=opened.steps,
            database=self._database_code,
        )
        return json_response({"code": code} | facts)

    def _build(self, body: Body) -> Response:
        """Build a structure and stream the result.

        Blank lines show that the build is running. The last line is the
        result, or an object with an ``error``.
        """
        return self._run_build(builds.build_or_pack, body)

    def _count_room(self, body: Body) -> Response:
        """Tell how many nets like the chosen structure have room.

        The answer is a stream like that of a build.
        """
        arrangement = read_integer(body, "arrangement", 1, 1, 1000)
        only_one = {**body, "nets": 1, "inverted": False}
        return self._run_build(builds.count_room, only_one, arrangement)

    def _run_build[*Arguments](
        self,
        task: Callable[
            [Selection, Topology, Blocks, int, bytes | None, *Arguments], Facts
        ],
        body: Body,
        *arguments: *Arguments,
    ) -> Response:
        """Stream what a task finds out about the structure of a request."""
        selection = read_selection(body)
        load = self._load_block(read_uploads(body))
        _, opened, _ = self._open_net(body)
        topology = opened.topology
        blocks = resolve_blocks(selection, topology, load)
        selection = selection.without_idle(blocks.missing)
        selection = selection.numbered(read_taken(body))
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
            raise RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Other builds are running. Try again when they are done.",
            ) from None
        return stream(
            events, _explain_failure, lambda built: self._kept.put(key, built)
        )

    def _start_batch(self, body: Body) -> Response:
        """Build every combination of some blocks, whoever is looking."""
        combinations = read_combinations(body)
        load = self._load_block(read_uploads(body))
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
                [first.defects.cap_block, first.defects.metal_cap_block],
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
            raise RequestError(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Other structures are being built. Stop that, or wait until "
                "it is done.",
            ) from None
        return json_response({"id": batch.id})

    def _batch_code(self, body: Body) -> Response:
        """Write the Python code for many combinations."""
        combinations = read_combinations(body)
        _, opened, _ = self._open_net(body)
        check_places(combinations.first, opened.topology)
        missing, facts = _find_missing(
            combinations.with_most_linkers, opened.topology, body
        )
        code = python_code_of_all(
            combinations.without_idle(missing),
            opened.topology,
            missing=missing,
            endless_files=read_endless(body),
            steps=opened.steps,
            database=self._database_code,
        )
        return json_response({"code": code} | facts)

    def _batch(self, batch_id: str) -> Batch:
        """Return a batch that is still there."""
        batch = self._batches.get(batch_id)
        if batch is None:
            raise RequestError(
                HTTPStatus.NOT_FOUND,
                "These structures are gone. PORMAKE keeps the last ones until "
                "it is stopped. Build them again.",
            )
        return batch

    def _watch_batch(self, batch_id: str) -> Response:
        """Stream what comes out of a batch, from its start."""
        batch = self._batch(batch_id)

        def lines() -> Iterator[bytes]:
            yield b"\n"
            for event in batch.watch():
                yield b"\n" if event is None else to_json(event) + b"\n"

        return Response(started(lines()), "application/x-ndjson")

    def _stop_batch(self, body: Body, batch_id: str) -> Response:
        """End a batch; what is finished stays."""
        self._batch(batch_id).is_stopping = True
        return json_response({})

    def _batch_result(self, batch_id: str, number: str) -> Response:
        """Return one structure of a batch."""
        result = self._batch(batch_id).result(int(number))
        if result is None:
            raise RequestError(
                HTTPStatus.NOT_FOUND, "There is no such structure."
            )
        return json_response(result)

    def _batch_table(self, body: Body, batch_id: str) -> Response:
        """Write the numbers of structures as comma-separated values."""
        table = self._batch(batch_id).table(read_numbers(body))
        return json_response({"csv": table})

    def _batch_files(self, body: Body, batch_id: str) -> Response:
        """Stream a ZIP file with structures and their numbers."""
        parts = self._batch(batch_id).archive(read_numbers(body))
        return Response(parts, "application/zip")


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
    endless = selection.find_endless(topology, read_endless(body))
    missing = find_missing(selection.defects, topology, empty, endless)
    try:
        check_missing(
            missing, topology, empty, selection.net.supercell, endless
        )
    except SelectionError as error:
        problem = {"problem": str(error), "choices": error.choices}
    drawn = {
        format_edge_type(t): [missing.counts[t], n]
        for t, n in missing.pools.items()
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
