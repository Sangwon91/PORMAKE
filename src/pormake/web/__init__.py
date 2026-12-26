"""Local web page for trying a net with some building blocks.

:class:`~pormake.web.app.Application` is a WSGI callable that any WSGI
server can host. :func:`~pormake.web.server.serve` runs it on this computer,
which is what the ``pormake web`` command does.
"""

# The modules that other folders may use.
__all__ = [
    "app",
    "blocks",
    "defects",
    "messages",
    "nets",
    "packings",
    "selection",
    "server",
]
