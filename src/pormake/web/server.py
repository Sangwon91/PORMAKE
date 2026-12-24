"""Run the web page on this computer with the standard library."""

import ipaddress
import socket
import socketserver
import sys
import threading
import webbrowser
from wsgiref.simple_server import (
    ServerHandler,
    WSGIRequestHandler,
    WSGIServer,
)

from .app import Application

#: Seconds after which a silent connection is dropped.
_IDLE_SECONDS = 60
#: Connections served at a time, each by a thread. Browsers open about six.
MAX_CONNECTIONS = 64
#: What happens when a visitor leaves or the network fails.
_LOST_CONNECTION = (ConnectionError, TimeoutError)


class _Server(socketserver.ThreadingMixIn, WSGIServer):
    """Answer every request in its own thread, so that builds block nobody."""

    daemon_threads = True

    def __init__(self, host: str, port: int, app: Application):
        self._places = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self.address_family, _, _, _, address = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM
        )[0]
        super().__init__(address, _RequestHandler)
        self.set_app(app)

    def server_bind(self):
        """Bind without looking up the name of this computer.

        The standard implementation asks the DNS, which can take seconds and
        sends a request that nobody expects from a local page.
        """
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
        self.setup_environ()

    def process_request(self, request, client_address):
        """Serve a connection in a thread, or drop it if there are too many."""
        if self._places.acquire(blocking=False):
            super().process_request(request, client_address)
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        """Serve a connection and make room for another one."""
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._places.release()

    def handle_error(self, request, client_address):
        """Print a traceback, except for lost connections."""
        if not isinstance(sys.exception(), _LOST_CONNECTION):
            super().handle_error(request, client_address)


class _QuietHandler(ServerHandler):
    """Run the application for one request."""

    def log_exception(self, exc_info):
        """Print a traceback, except for lost connections."""
        if not isinstance(exc_info[1], _LOST_CONNECTION):
            super().log_exception(exc_info)


class _RequestHandler(WSGIRequestHandler):
    """Serve one connection without logging it."""

    timeout = _IDLE_SECONDS

    def log_message(self, format, *args):
        """Stay quiet: the terminal is for errors and the address."""

    def handle(self):
        """Handle a request like the base class, but with our own handler."""
        self.raw_requestline = self.rfile.readline(65537)
        if len(self.raw_requestline) > 65536:
            self.requestline = self.request_version = self.command = ""
            self.send_error(414)
            return
        if not self.parse_request():
            return
        handler = _QuietHandler(
            self.rfile, self.wfile, self.get_stderr(), self.get_environ()
        )
        handler.request_handler = self
        handler.run(self.server.get_app())


def make_server(host: str, port: int, **options) -> _Server:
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
    host: str, port: int, *, open_browser: bool = True, **options
) -> None:
    """Serve the page until the process is interrupted.

    Takes the arguments of :func:`make_server`, and whether to open the page
    in the browser.

    Raises
    ------
    OSError
        If the address is not available.
    """
    with make_server(host, port, **options) as server:
        url = f"http://{_url_host(host)}:{server.server_port}/"
        if not _is_loopback(server.server_address[0]):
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
