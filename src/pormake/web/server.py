"""Run the web page on this computer with the standard library."""

import contextlib
import ipaddress
import signal
import socket
import socketserver
import sys
import threading
import webbrowser
from collections.abc import Generator
from types import FrameType, TracebackType
from typing import TypedDict, Unpack, override
from wsgiref.headers import Headers
from wsgiref.simple_server import (
    ServerHandler,
    WSGIRequestHandler,
    WSGIServer,
)

from ..database import Database
from .app import Application, Limits

#: Seconds after which a silent connection is dropped.
_IDLE_SECONDS = 60
#: Seconds for which a connection stays open for the next request.
_KEPT_SECONDS = 15
#: Connections served at a time, each by a thread. Browsers open about six.
MAX_CONNECTIONS = 64
#: Connections that may wait for another request. The rest is for new visitors.
MAX_KEPT = MAX_CONNECTIONS // 2
#: What happens when a visitor leaves or the network fails.
_LOST_CONNECTION = (ConnectionError, TimeoutError)
#: Signals that ask a program to end: from the system or its user, from a
#: terminal that is closed, and from Ctrl+Break on Windows. No system has all.
_ENDING = ("SIGTERM", "SIGHUP", "SIGBREAK")


type _Request = socket.socket | tuple[bytes, socket.socket]
type _ExceptionInfo = (
    tuple[type[BaseException], BaseException, TracebackType]
    | tuple[None, None, None]
)


class _PageOptions(TypedDict, total=False):
    """Arguments of :class:`~pormake.web.app.Application` besides the host."""

    database: Database | None
    limits: Limits | None


class _Server(socketserver.ThreadingMixIn, WSGIServer):
    """Answer every request in its own thread, so that builds block nobody."""

    daemon_threads = True
    # Connections that wait until this program has time to accept them. A browser asks
    # for many files at once. If more than the usual five have to wait, Windows refuses
    # them, and a page without one of its scripts does nothing at all.
    request_queue_size = MAX_CONNECTIONS
    # Elsewhere this lets a page start again right after it was stopped. On
    # Windows it lets two pages have the same port, and one of them no visitor.
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, host: str, port: int, app: Application) -> None:
        self.page = app
        self._places = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self.kept = threading.BoundedSemaphore(MAX_KEPT)
        self.address_family, _, _, _, address = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM
        )[0]
        # The standard library also types the addresses of Python without IPv6.
        super().__init__(address, _RequestHandler)  # pyright: ignore[reportArgumentType]
        self.set_app(app)

    @override
    def server_bind(self) -> None:
        """Bind without looking up the name of this computer.

        The standard implementation asks the DNS, which can take seconds and
        sends a request that nobody expects from a local page.
        """
        socketserver.TCPServer.server_bind(self)
        name, self.server_port = self.server_address[:2]
        self.server_name = str(name)
        self.setup_environ()

    @override
    def server_close(self) -> None:
        """Stop listening and remove what the page keeps on the disk."""
        super().server_close()
        self.page.close()

    @override
    def process_request(
        self, request: _Request, client_address: object
    ) -> None:
        """Serve a connection in a thread, or drop it if there are too many."""
        if self._places.acquire(blocking=False):
            super().process_request(request, client_address)
        else:
            self.shutdown_request(request)

    @override
    def process_request_thread(
        self, request: _Request, client_address: object
    ) -> None:
        """Serve a connection and make room for another one."""
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._places.release()

    @override
    def handle_error(self, request: _Request, client_address: object) -> None:
        """Print a traceback, except for lost connections."""
        if not isinstance(sys.exception(), _LOST_CONNECTION):
            super().handle_error(request, client_address)


class _QuietHandler(ServerHandler):
    """Run the application for one request."""

    http_version = "1.1"
    # The base class sets them when the answer begins.
    headers: Headers  # pyright: ignore[reportUninitializedInstanceVariable]
    # Whether the whole answer was sent, and in a way that shows where it ends.
    is_complete = False

    def __init__(self, request: WSGIRequestHandler) -> None:
        # The types of the standard library do not fit each other here, but its own
        # handler makes the same call.
        super().__init__(
            request.rfile,
            request.wfile,  # pyright: ignore[reportArgumentType]
            request.get_stderr(),
            request.get_environ(),
        )
        self.request_handler = request

    @override
    def cleanup_headers(self) -> None:
        """Say whether the connection stays open.

        If the length of the answer is not known, only the end of the connection shows
        where it ends.
        """
        super().cleanup_headers()
        if "Content-Length" not in self.headers:
            self.request_handler.close_connection = True
        if self.request_handler.close_connection:
            self.headers["Connection"] = "close"

    @override
    def finish_response(self) -> None:
        """Send the answer."""
        super().finish_response()
        self.is_complete = True

    @override
    def log_exception(self, exc_info: _ExceptionInfo) -> None:
        """Print a traceback, except for lost connections."""
        if not isinstance(exc_info[1], _LOST_CONNECTION):
            super().log_exception(exc_info)


class _RequestHandler(WSGIRequestHandler):
    """Serve one connection without logging it.

    The page consists of many files. A connection stays open after each, so that a
    browser needs about six of them and not one per file. Windows refuses a new one now
    and then, about one in 25,000, and a page without one of its scripts does nothing
    at all.
    """

    protocol_version = "HTTP/1.1"
    timeout = _IDLE_SECONDS
    # Nothing has been read yet.
    raw_requestline = b""

    @property
    def _page_server(self) -> _Server:
        """_Server: The server. Nothing else makes objects of this class."""
        assert isinstance(self.server, _Server)
        return self.server

    @override
    def setup(self) -> None:
        """Prepare the connection for answers that are sent in several pieces."""
        super().setup()
        # Do not hold back the last piece until the browser has confirmed the others. This
        # fails if the visitor has already left.
        with contextlib.suppress(OSError):
            self.connection.setsockopt(
                socket.IPPROTO_TCP, socket.TCP_NODELAY, True
            )

    @override
    def log_message(self, format: str, *args: object) -> None:
        """Stay quiet: the terminal is for errors and the address."""

    @override
    def handle(self) -> None:
        """Answer requests until one of the two sides has enough."""
        self.raw_requestline = self.rfile.readline(65537)
        kept = self._page_server.kept
        while self._answer() and kept.acquire(blocking=False):
            try:
                self.connection.settimeout(_KEPT_SECONDS)
                self.raw_requestline = self.rfile.readline(65537)
            finally:
                kept.release()
            self.connection.settimeout(self.timeout)

    def _answer(self) -> bool:
        """Answer a request like the base class, but with our own handler.

        Returns
        -------
        bool
            Whether the connection can be used for another request.
        """
        if len(self.raw_requestline) > 65536:
            self.requestline = self.request_version = self.command = ""
            self.send_error(414)
            return False
        if not self.parse_request():
            return False
        # What is left of a body that nobody read would be taken for a request.
        self.close_connection |= (
            self.request_version != "HTTP/1.1"
            or self.command != "GET"
            or "Content-Length" in self.headers
            or "Transfer-Encoding" in self.headers
        )
        handler = _QuietHandler(self)
        if page := self._page_server.get_app():
            handler.run(page)
        return handler.is_complete and not self.close_connection


def make_server(
    host: str, port: int, **options: Unpack[_PageOptions]
) -> _Server:
    """Create a server for the page that listens but does not answer yet.

    Parameters
    ----------
    host : str
        Name or address to listen on. If it is a name, the page can be
        opened under that name.
    port : int
        Port to listen on; 0 picks a free one.
    **options
        ``database`` and ``limits`` of the :class:`~pormake.web.app.Application`.

    Raises
    ------
    OSError
        If the address is not available.
    """
    return _Server(host, port, Application(hosts=[host], **options))


def serve(
    host: str,
    port: int,
    *,
    open_browser: bool = True,
    **options: Unpack[_PageOptions],
) -> None:
    """Serve the page until the process is interrupted or asked to end.

    Structures that the page keeps in files are removed then. Takes the
    arguments of :func:`make_server`, and whether to open the page in the
    browser.

    Raises
    ------
    OSError
        If the address is not available.
    """
    with _ends_on_signals(), make_server(host, port, **options) as server:
        url = f"http://{_url_host(host)}:{server.server_port}/"
        if not _is_loopback(str(server.server_address[0])):
            print(
                "Warning: everyone who can reach this computer over the "
                "network can use the page. There is no login.",
                file=sys.stderr,
            )
        print(f"PORMAKE is running at {url}")
        print("Press Ctrl+C to stop.", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


class _AskedToEnd(BaseException):
    """A signal asked the program to end.

    Like ``KeyboardInterrupt`` it is no ``Exception``, or the server would
    take it for the failure of a request.
    """


@contextlib.contextmanager
def _ends_on_signals() -> Generator[None]:
    """End the block, with all that it cleans up, when a signal asks for it.

    By default these signals end a program on the spot. Only the main thread
    can change that, so in others everything stays as it is. The same holds
    for signals that somebody else handles or ignores, as ``nohup`` does.
    """
    signals = []
    if threading.current_thread() is threading.main_thread():
        found = [getattr(signal, name, None) for name in _ENDING]
        signals = [
            s for s in found if s and signal.getsignal(s) is signal.SIG_DFL
        ]

    def end(_number: int, _frame: FrameType | None) -> None:
        # A closed terminal is often followed by the other signal, which must
        # not stop the cleaning.
        for each in signals:
            signal.signal(each, signal.SIG_IGN)
        raise _AskedToEnd

    try:
        for each in signals:
            signal.signal(each, end)
        yield
    except _AskedToEnd:
        pass
    finally:
        for each in signals:
            signal.signal(each, signal.SIG_DFL)


def _is_loopback(address: str) -> bool:
    """Tell whether only this computer can reach an address."""
    return ipaddress.ip_address(address.split("%")[0]).is_loopback


def _url_host(host: str) -> str:
    """Return the host for a link that works in a browser here."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if address.is_unspecified:
        return "localhost"
    return f"[{host}]" if address.version == 6 else host
