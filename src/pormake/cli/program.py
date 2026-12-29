"""The command ``pormake``: find out which command to run, and run it."""

import argparse
import errno
import os
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import override

from ..platform.version import package_version
from .build import add_to as add_build
from .messages import UsageError
from .nets import add_to as add_nets
from .topology import add_to as add_topology
from .web import add_to as add_web

_EPILOG = """\
examples:
  pormake nets N10 N409
  pormake nets N16 --linker E14
  pormake topology tbo
  pormake build tbo --node 0=N10 --node 1=N409 -o HKUST-1.cif
  pormake build tbo --node 0=N10 --node 1=N409 --edge 0-1=E41 -o MOF.cif
  pormake build pcu --node 0=N16 --edge 0-0=E14 -s 3 \\
      --remove-linkers 0-0=10% -o MOF-5-defects.cif
  pormake build hcb --node 0=Zn-MOF-74 --edge 0-0=dobdc-ring -o MOF-74.cif
  pormake web
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command and return the exit code.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name, from ``sys.argv`` by default.

    Returns
    -------
    int
        0 on success, 1 if the command failed. Arguments that cannot be
        parsed end the program with 2, as usual for :mod:`argparse`.
    """
    if argv is not None:
        return _run(argv)
    try:
        try:
            return _run(sys.argv[1:])
        finally:
            # Help and version exit through argparse with output still buffered.
            sys.stdout.flush()
    except OSError as error:
        if not _closed_pipe(error):
            raise
        # Python flushes stdout again at shutdown, even after a failed write.
        with Path(os.devnull).open("wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        return 1


def _closed_pipe(error: OSError) -> bool:
    """Recognize a closed reader, including the Windows error for a pipe."""
    if isinstance(error, BrokenPipeError):
        return True
    # Windows also uses EINVAL for invalid file names.
    return (
        sys.platform == "win32"
        and error.errno == errno.EINVAL
        and error.filename is None
        and stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode)
    )


def _run(argv: Sequence[str]) -> int:
    """Parse the arguments and run the command in the caller's process."""
    args = _make_parser().parse_args(argv)
    try:
        args.run(args)
    except UsageError as error:
        print(f"pormake: error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("pormake: interrupted", file=sys.stderr)
        return 130
    return 0


def _make_parser() -> argparse.ArgumentParser:
    """Describe the commands and their options."""
    parser = argparse.ArgumentParser(
        prog="pormake",
        description="Build porous materials by placing building blocks on "
        "the nodes and edges of a net.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action=_VersionAction)
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    for add_to in (add_build, add_topology, add_nets, add_web):
        add_to(commands)
    return parser


class _VersionAction(argparse.Action):
    """Print the installed version; looked up only when asked for."""

    def __init__(self, option_strings: Sequence[str], dest: str) -> None:
        super().__init__(
            option_strings, dest, nargs=0, help="show the version and exit"
        )

    @override
    def __call__(self, parser: argparse.ArgumentParser, *args: object) -> None:
        print(f"pormake {package_version()}")
        parser.exit()
