"""Read the JSON bodies of requests, in which anything can be.

Every function returns what it says or raises an error that is sent to the page.
"""

import json
import re
from collections.abc import Callable, Collection, Mapping
from http import HTTPStatus
from typing import get_args
from wsgiref.types import WSGIEnvironment

from ..assembly.builder import MAX_ENLARGED_ATOMS
from ..decomposer import StartingNet
from . import decompositions
from .answers import RequestError, bad_request
from .batches import MAX_COMBINATIONS
from .catalog import MAX_UPLOAD_BYTES, NET_FORMATS, NetFormat
from .changes import Changes
from .combinations import GROUPS, Combinations, Group, Place
from .defects import MAX_SEED, USUAL_CAP, Defects, parse_amount
from .messages import SelectionError
from .nets import MAX_SHEETS, EdgeType, Net, parse_supercell, parse_symmetry
from .packings import MAX_NETS, SLIP, Packing, parse_stacking
from .selection import (
    Options,
    Selection,
    parse_edge_type,
    parse_mirror,
    parse_node_type,
    parse_place_type,
    parse_slot,
)

#: Room for a few uploaded blocks in one selection.
MAX_BODY_BYTES = 8 * MAX_UPLOAD_BYTES

# More kinds of nodes than any net of RCSR has.
_MAX_SEARCHED_NUMBERS = 50
# Blocks that are compared with a unit of a crystal. The most bundled ones that are
# connected alike are some hundred rods.
_MAX_CANDIDATES = 3000


#: The JSON object that came with a request. Anything can be in it, so its values
#: are objects until somebody has looked at them.
type Body = Mapping[str, object]


def read_json(environ: WSGIEnvironment) -> Body:
    """Read the JSON object in the body of a request."""
    # Other sites cannot send this type without asking first, which fails.
    content_type = environ.get("CONTENT_TYPE", "").split(";")[0].strip()
    if content_type.lower() != "application/json":
        raise RequestError(
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "The body must be JSON."
        )
    length = environ.get("CONTENT_LENGTH", "")
    if not re.fullmatch(r"[0-9]+", length):
        raise RequestError(
            HTTPStatus.LENGTH_REQUIRED, "The size of the body is missing."
        )
    if len(length) > 12 or int(length) > MAX_BODY_BYTES:
        raise RequestError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            f"The request is larger than {MAX_BODY_BYTES // 1024} KB.",
        )
    try:
        data = environ["wsgi.input"].read(int(length))
    except OSError:
        raise RequestError(
            HTTPStatus.REQUEST_TIMEOUT, "The request did not arrive completely."
        ) from None
    try:
        body = json.loads(data)
    except (ValueError, RecursionError):
        raise bad_request("The body is not valid JSON.") from None
    if not isinstance(body, dict):
        raise bad_request("The body must be a JSON object.")
    return body


def read_text(body: Body, key: str) -> str:
    """Return a string of the body."""
    value = body.get(key)
    if not isinstance(value, str):
        raise bad_request(f"{key} must be a string.")
    try:
        value.encode()
    except UnicodeEncodeError:
        raise bad_request(f"{key} is not valid Unicode.") from None
    return value


def read_uploads(body: Body) -> dict[str, str]:
    """Return the files that came with a request by their names."""
    uploads = body.get("uploads", {})
    if not isinstance(uploads, dict):
        raise bad_request("uploads must be an object.")
    return {name: read_text(uploads, name) for name in uploads}


def read_integer[Default: int | None](
    body: Body, key: str, default: Default, low: int, high: int
) -> int | Default:
    """Return a whole number within bounds, or the default without one."""
    value = body.get(key, default)
    if value is default:
        return default
    if type(value) is not int or not low <= value <= high:
        raise bad_request(f"{key} must be a whole number, {low} to {high}.")
    return value


def read_number[Default: float | None](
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
        raise bad_request(f"{key} must be a number from {low} to {high}.")
    return float(value)


def read_flag(body: Body, key: str, default: bool) -> bool:
    """Return a yes or no of the body."""
    value = body.get(key, default)
    if not isinstance(value, bool):
        raise bad_request(f"{key} must be true or false.")
    return value


def _find_word[Word: str](
    value: object, words: tuple[Word, ...]
) -> Word | None:
    """Return the one of some words that a value is, ``None`` for any other."""
    return next((word for word in words if word == value), None)


def read_net_format(body: Body) -> NetFormat:
    """Return the format in which a net is to be written."""
    found: NetFormat | None
    found = _find_word(body.get("format", "cif"), NET_FORMATS)
    if found is None:
        raise bad_request("format must be cif or cgd.")
    return found


def read_net(body: Body) -> Net:
    """Read which net a request is about."""
    net = Net(
        name=read_text(body, "topology"),
        supercell=parse_supercell(str(body.get("supercell", "1"))),
        symmetry=parse_symmetry(str(body.get("symmetry", ""))),
        copies=read_integer(body, "copies", None, 1, 1000),
        sheets=read_integer(body, "sheets", 1, 1, MAX_SHEETS),
        entry=read_integer(body, "entry", None, 0, 100_000),
    )
    if net.is_file and not _is_file_name(net.name):
        raise SelectionError(
            "The file name must have at most 100 characters and contain no "
            "slashes."
        )
    return net


def read_coordination(body: Body) -> list[int]:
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


def read_wanted_blocks(body: Body) -> tuple[list[str], str]:
    """Read the blocks to find nets for, and the linker, or ``""``."""
    names = body.get("blocks")
    if (
        not isinstance(names, list)
        or not 0 < len(names) <= _MAX_SEARCHED_NUMBERS
        or not all(isinstance(name, str) and name for name in names)
    ):
        raise SelectionError(
            "Give the names of your blocks, such as N16 or N10 N409."
        )
    linker = read_text(body, "linker") if body.get("linker") else ""
    return list(dict.fromkeys(names)), linker


def _is_file_name(name: str) -> bool:
    """Tell whether a name is one that a file on any system can have."""
    return (
        4 < len(name) <= 100
        and name.isprintable()
        and set(name).isdisjoint("/\\")
    )


def read_crystal_name(body: Body) -> str:
    """Return the name of the file that a crystal comes from."""
    name = read_text(body, "filename")
    if not (_is_file_name(name) and name.lower().endswith(".cif")):
        raise SelectionError(
            "The file name must end in .cif, have at most 100 characters and "
            "contain no slashes."
        )
    return name


def read_ways(body: Body) -> decompositions.Options:
    """Return how a crystal is to be taken apart."""

    def choose[Word: str](name: str, words: tuple[Word, ...]) -> Word:
        found = _find_word(body.get(name, words[0]), words)
        if found is None:
            raise bad_request(f"{name} must be one of {', '.join(words)}.")
        return found

    return decompositions.Options(
        convention=choose("convention", decompositions.CONVENTIONS),
        solvent=choose("solvent", decompositions.SOLVENTS),
        hydrogen=choose("hydrogen", decompositions.HYDROGENS),
        ambiguous=choose("ambiguous", decompositions.AMBIGUOUS),
        hydrogen_bonds=read_flag(body, "hydrogen_bonds", False),
    )


def read_exchange(body: Body) -> dict[str, str]:
    """Return the new blocks by the names of the units they replace."""
    blocks = body.get("blocks", {})
    if not isinstance(blocks, dict) or len(blocks) > decompositions.MAX_UNITS:
        raise bad_request(
            f"blocks must be an object with at most "
            f"{decompositions.MAX_UNITS} entries."
        )
    return {unit: read_text(blocks, unit) for unit in blocks}


def read_candidates(body: Body) -> tuple[str, list[str]]:
    """Return the name of a unit, and those of blocks that may take its place."""
    names = body.get("candidates")
    if (
        not isinstance(names, list)
        or not 0 < len(names) <= _MAX_CANDIDATES
        or not all(isinstance(name, str) and name for name in names)
    ):
        raise bad_request("candidates must be a list of names of blocks.")
    return read_text(body, "unit"), list(dict.fromkeys(names))


def read_target(body: Body) -> tuple[StartingNet, int | None]:
    """Return the shape of the net and the framework to build, ``None`` for all."""
    nets: tuple[StartingNet, ...] = get_args(StartingNet.__value__)
    net: StartingNet | None
    net = _find_word(body.get("net", "crystal"), nets)
    if net is None:
        raise bad_request("net must be ideal or crystal.")
    return net, read_integer(body, "framework", None, 0, 1000)


def read_changes(body: Body) -> Changes:
    """Read what happens to a crystal after it was built."""
    drawn = _read_amounts(body)
    if len(drawn) > decompositions.MAX_UNITS:
        raise bad_request(
            f"drawn must be an object with at most "
            f"{decompositions.MAX_UNITS} entries."
        )
    return Changes(
        cells=parse_supercell(str(body.get("supercell", "1"))),
        slots=_read_removed(body),
        drawn={name: parse_amount(amount) for name, amount in drawn.items()},
        seed=read_integer(body, "seed", 1, 0, MAX_SEED),
        cap=read_text(body, "cap") if "cap" in body else USUAL_CAP,
        metal_cap=read_text(body, "metal_cap") if "metal_cap" in body else "",
    )


def read_cuts(body: Body) -> list[tuple[int, int]]:
    """Return the pairs of atoms to separate, each once and in order."""
    cuts = body.get("cuts", [])
    if not isinstance(cuts, list) or not all(
        isinstance(pair, list)
        and len(pair) == 2
        and all(type(i) is int and i >= 0 for i in pair)
        for pair in cuts
    ):
        raise bad_request("cuts must be a list of pairs of atoms.")
    return sorted({(min(pair), max(pair)) for pair in cuts})


def read_numbers(body: Body) -> list[int] | None:
    """Return the structures that a request is about, ``None`` for all."""
    numbers = body.get("numbers")
    if numbers is None:
        return None
    if not isinstance(numbers, list) or not all(
        type(number) is int for number in numbers
    ):
        raise bad_request("numbers must be a list of whole numbers.")
    return list(dict.fromkeys(numbers))


def read_combinations(body: Body) -> Combinations:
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
            raise bad_request(f"{name} must be an object of lists of names.")
        return {
            parse(key): tuple(dict.fromkeys(blocks))
            for key, blocks in group.items()
        }

    nodes = read("nodes", parse_node_type)
    edges = read("edges", parse_edge_type)
    slots = read("slots", parse_slot)
    combinations = Combinations(
        read_selection({k: v for k, v in body.items() if k not in GROUPS}),
        nodes=nodes,
        edges=edges,
        slots=slots,
        follows=read_follows(body, nodes),
    )
    n = len(combinations)
    if n > MAX_COMBINATIONS:
        raise SelectionError(
            f"These are {n} combinations. At most {MAX_COMBINATIONS} are "
            "built at once, so choose fewer blocks, or use the Python code."
        )
    return combinations


def read_follows(body: Body, nodes: Collection[int]) -> dict[Place, int]:
    """Read which places share the rod or sheet of a node type."""
    follows = body.get("follows", {})
    if not isinstance(follows, dict):
        raise bad_request("follows must be an object.")
    found: dict[Place, int] = {}
    readers: list[tuple[Group, Callable[[str], EdgeType | int]]] = [
        ("nodes", parse_node_type),
        ("edges", parse_edge_type),
    ]
    for name, parse in readers:
        group = follows.get(name, {})
        if not isinstance(group, dict) or not all(
            type(t) is int and t in nodes for t in group.values()
        ):
            raise bad_request(f"{name} can only follow a node type.")
        found |= {(name, parse(key)): t for key, t in group.items()}
    return found


def read_endless(body: Body) -> list[str]:
    """Read which files hold rods or sheets.

    Files are not always sent, so only the page knows what is in them.
    """
    names = body.get("endless", [])
    if not isinstance(names, list) or not all(
        isinstance(name, str) for name in names
    ):
        raise bad_request("endless must be a list of names of files.")
    return names


def _read_removed(body: Body) -> tuple[int, ...]:
    """Read the slots that lose their block, each once and in order."""
    slots = body.get("removed", [])
    if not isinstance(slots, list) or not all(
        type(i) is int and 0 <= i < 1_000_000 for i in slots
    ):
        raise bad_request("removed must be a list of slots.")
    return tuple(sorted(set(slots)))


def _read_amounts(body: Body) -> dict[str, str]:
    """Read how many blocks chance takes out, by what they are."""
    drawn = body.get("drawn", {})
    if not isinstance(drawn, dict):
        raise bad_request("drawn must be an object.")
    return {name: read_text(drawn, name) for name in drawn}


def _read_defects(body: Body) -> Defects:
    """Read what is to be left out of a structure."""
    return Defects(
        slots=_read_removed(body),
        drawn={
            parse_place_type(t): parse_amount(amount)
            for t, amount in _read_amounts(body).items()
        },
        seed=read_integer(body, "seed", 1, 0, MAX_SEED),
        cap=read_text(body, "cap") if "cap" in body else USUAL_CAP,
        metal_cap=read_text(body, "metal_cap") if "metal_cap" in body else "",
    )


def _read_packing(body: Body) -> Packing:
    """Read how the pieces of a structure are to be packed."""
    stacking = read_text(body, "stacking") if "stacking" in body else ""
    return Packing(
        slip=read_number(body, "slip", SLIP, 0, 100),
        direction=read_number(body, "direction", None, -360, 360),
        spacing=read_number(body, "spacing", None, 0.1, 1000),
        nets=read_integer(body, "nets", 1, 1, MAX_NETS),
        inverted=read_flag(body, "inverted", False),
        stacking=parse_stacking(stacking),
    )


def read_taken(body: Body) -> set[str]:
    """Read the titles that belong to other structures."""
    taken = body.get("taken", [])
    if not isinstance(taken, list) or not all(
        isinstance(title, str) for title in taken
    ):
        raise bad_request("taken must be a list of names.")
    return set(taken)


def read_selection(body: Body) -> Selection:
    """Read a selection the way the page writes it."""

    def blocks[Key](
        key: str, parse_type: Callable[[str], Key]
    ) -> dict[Key, str]:
        group = body.get(key, {})
        if not isinstance(group, dict):
            raise bad_request(f"{key} must be an object.")
        return {parse_type(t): read_text(group, t) for t in group}

    turns = body.get("turns", {})
    if not isinstance(turns, dict) or not all(
        isinstance(turn, list) and all(type(n) is int for n in turn)
        for turn in turns.values()
    ):
        raise bad_request("turns must be an object of lists of numbers.")
    return Selection(
        net=read_net(body),
        nodes=blocks("nodes", parse_node_type),
        edges=blocks("edges", parse_edge_type),
        slots=blocks("slots", parse_slot),
        turns={parse_slot(i): tuple(turn) for i, turn in turns.items()},
        options=Options(
            accuracy=read_integer(body, "accuracy", 6, 1, 12),
            optimize_orientation=read_flag(body, "optimize_orientation", True),
            gap=read_number(body, "gap", 3.4, 0.1, 100),
            settle=read_flag(body, "settle", True),
            max_enlarged_atoms=read_integer(
                body, "max_enlarged_atoms", MAX_ENLARGED_ATOMS, 0, 100_000
            ),
            symmetrize=read_flag(body, "symmetrize", False),
        ),
        mirror=parse_mirror(str(body.get("mirror", "auto"))),
        defects=_read_defects(body),
        packing=_read_packing(body),
    )
