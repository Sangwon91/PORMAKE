"""``pormake web``: serve the web page and open it."""

import argparse
import os

from . import arguments
from .messages import UsageError, show_only_warnings

DEFAULT_PORT = 8357


def add_to(commands: arguments.Commands) -> None:
    """Describe ``pormake web`` and its options to the parser of the commands."""
    web = commands.add_parser(
        "web",
        help="open the web page",
        description="Serve the web page on this computer and open it in the "
        "browser. Press Ctrl+C to stop.",
    )
    web.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on. Anyone who can reach it can use the "
        "page, as there is no login (default: %(default)s, this computer "
        "only)",
    )
    web.add_argument(
        "--port",
        type=arguments.port,
        default=DEFAULT_PORT,
        help="port to listen on (default: %(default)s)",
    )
    web.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open the browser",
    )
    contents = web.add_argument_group("nets and building blocks")
    contents.add_argument(
        "--nets",
        metavar="DIR",
        type=arguments.directory,
        help="use the .cgd files in this directory instead of the bundled "
        "ones; the nets of RCSR stay available",
    )
    contents.add_argument(
        "--building-blocks",
        metavar="DIR",
        type=arguments.directory,
        help="use the .xyz files in this directory instead of the bundled "
        "building blocks",
    )
    contents.add_argument(
        "--offline",
        action="store_true",
        help="never download nets from RCSR; those that are cached stay "
        "available",
    )
    limits = web.add_argument_group(
        "limits", "For every structure, so that none can stall the computer."
    )
    limits.add_argument(
        "--max-atoms",
        metavar="N",
        type=arguments.position,
        help="size of the largest structure to build (default: 30000)",
    )
    limits.add_argument(
        "--max-memory",
        metavar="GB",
        type=arguments.amount,
        help="memory that building one may take (default: 2)",
    )
    limits.add_argument(
        "--max-seconds",
        metavar="S",
        type=arguments.amount,
        help="time that building one may take (default: 300)",
    )
    web.set_defaults(run=run)


def run(args: argparse.Namespace) -> None:
    """Run ``pormake web``."""
    from ..database import Database
    from ..web.app import Limits
    from ..web.server import serve

    show_only_warnings()
    if args.offline:
        # Also for the processes that the page starts.
        os.environ["PORMAKE_OFFLINE"] = "1"
    given = {
        "atoms": args.max_atoms,
        "bytes": args.max_memory and args.max_memory * 2**30,
        "seconds": args.max_seconds,
    }
    try:
        serve(
            args.host,
            args.port,
            open_browser=not args.no_browser,
            database=Database(args.nets, args.building_blocks),
            limits=Limits(**{k: v for k, v in given.items() if v is not None}),
        )
    except OSError as error:
        raise UsageError(
            f"cannot listen on {args.host}, port {args.port}: "
            f"{error.strerror or error}. Choose another port with --port."
        ) from error
