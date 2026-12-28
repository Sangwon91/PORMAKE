"""Read the values that are typed after an option."""

import argparse
import math
from collections.abc import Callable
from pathlib import Path
from typing import Protocol


class Commands(Protocol):
    """What each command adds its parser to. The class of argparse is private."""

    def add_parser(
        self, name: str, *, help: str, description: str
    ) -> argparse.ArgumentParser:
        """Return the parser of a new command."""
        ...


def count(text: str) -> int:
    """Parse a number of building blocks."""
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of blocks")
    return int(text)


def position(text: str) -> int:
    """Parse the place of an arrangement in the list."""
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a whole number of at least 1"
        )
    return int(text)


def seed(text: str) -> int:
    """Parse a number that chance starts from."""
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number")
    return int(text)


def amount(text: str) -> float:
    """Parse a limit, which has to leave room for something."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number above 0")
    return value


def length(text: str) -> float:
    """Parse a length, which may be 0."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 <= value < math.inf:
        raise argparse.ArgumentTypeError(f"{text!r} is not a length")
    return value


def directory(text: str) -> Path:
    """Parse a directory that has to be there."""
    if not Path(text).is_dir():
        raise argparse.ArgumentTypeError(f"there is no directory {text!r}")
    return Path(text)


def port(text: str) -> int:
    """Parse a TCP port."""
    if not text.isdecimal() or int(text) > 65535:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a port from 0 to 65535"
        )
    return int(text)


def split_pairs[Type](
    items: list[str], parse_type: Callable[[str], Type], what: str = "BLOCK"
) -> dict[Type, str]:
    """Read options such as ``TYPE=BLOCK`` into a dictionary."""
    from ..web.messages import SelectionError

    pairs: dict[Type, str] = {}
    for item in items:
        key, equals, block = item.partition("=")
        if not (equals and block):
            raise SelectionError(f"{item!r} does not have the form TYPE={what}")
        node_or_edge_type = parse_type(key)
        if node_or_edge_type in pairs:
            raise SelectionError(f"type {key} is given more than once")
        pairs[node_or_edge_type] = block
    return pairs


def add_copies(command: argparse.ArgumentParser) -> None:
    """Add the option for nets of which RCSR does not say how many are meant."""
    command.add_argument(
        "--copies",
        metavar="N",
        type=position,
        help="how many interpenetrating nets NET stands for; a few woven "
        "layers and rods of RCSR need this, and the error names the choices",
    )
