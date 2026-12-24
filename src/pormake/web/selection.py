"""Turn what a user chose into the objects that the Python API works with.

The command line and the web page share this module. It holds no chemistry:
it loads nets and building blocks, checks that they belong together, and says
in plain words what is wrong when they do not.
"""

import json
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..building_block import BuildingBlock
from ..database import Database
from ..locator import Locator
from ..rcsr import RcsrError, TopologyNotFoundError, did_you_mean
from ..topology import Topology

#: Above this RMSD a block rarely gives a reasonable structure (see README).
GOOD_FIT = 0.3

EdgeType = tuple[int, int]
#: Loads the block that a reference stands for.
BlockLoader = Callable[[str], BuildingBlock]

_XYZ_FORMAT = (
    "Expected the number of atoms, a comment line, one 'symbol x y z' line "
    "per atom with X for the connection points, and optionally one "
    "'index index type' line per bond."
)


class SelectionError(ValueError):
    """The chosen net and building blocks cannot be used as asked."""


class UnknownNameError(SelectionError):
    """No net or building block has the given name."""


class NetUnavailableError(SelectionError):
    """The net is not in the package and RCSR's data cannot be reached.

    ``__cause__`` says why. It names directories of this computer.
    """


@dataclass(frozen=True)
class Selection:
    """A net and the building blocks to put on it.

    Blocks are given by reference: the name of a building block in the
    database, or the name of a file, which ends in ``.xyz``.

    Attributes
    ----------
    topology : str
        Name of the net.
    nodes : dict of int to str
        Block reference by node type.
    edges : dict of tuple to str
        Block reference by edge type, which is a sorted pair of node types.
        Edges without a block join their nodes directly.
    supercell : tuple of int
        Repetition of the unit cell along its three axes.
    """

    topology: str
    nodes: Mapping[int, str] = field(default_factory=dict)
    edges: Mapping[EdgeType, str] = field(default_factory=dict)
    supercell: tuple[int, int, int] = (1, 1, 1)

    @property
    def title(self) -> str:
        """str: Short name for the structure, usable as a file name."""
        blocks = [
            Path(reference).stem if is_file(reference) else reference
            for group in (self.nodes, self.edges)
            for _, reference in sorted(group.items())
        ]
        parts = [self.topology, *dict.fromkeys(blocks)]
        if self.supercell != (1, 1, 1):
            parts.append("x".join(map(str, self.supercell)))
        return re.sub(r"[^A-Za-z0-9_.+-]+", "_", "-".join(parts))[:100]


def is_file(reference: str) -> bool:
    """Tell whether a block reference names a file, not a database entry."""
    return reference.endswith(".xyz")


def parse_node_type(text: str) -> int:
    """Read a node type such as ``"0"``."""
    # int() would also take "+1", "1_0" and digits of other scripts.
    if not re.fullmatch(r"[0-9]{1,4}", text):
        raise SelectionError(f"{text!r} is not a node type, such as 0")
    return int(text)


def parse_edge_type(text: str) -> EdgeType:
    """Read an edge type such as ``"0-1"``; the order does not matter."""
    if not re.fullmatch(r"[0-9]{1,4}-[0-9]{1,4}", text):
        raise SelectionError(
            f"{text!r} is not an edge type. Join its two node types with a "
            "hyphen, such as 0-1"
        )
    first, second = sorted(map(int, text.split("-")))
    return first, second


def parse_supercell(text: str) -> tuple[int, int, int]:
    """Read a supercell such as ``"2"`` or ``"2x2x1"``."""
    numbers = re.fullmatch(r"([1-9]\d?)(?:x([1-9]\d?)x([1-9]\d?))?", text)
    if not numbers:
        raise SelectionError(f"{text!r} is not a supercell, such as 2 or 2x2x1")
    a, b, c = numbers.groups()
    return int(a), int(b or a), int(c or a)


def load_topology(database: Database, name: str) -> Topology:
    """Load a net, or explain in one sentence why that is impossible.

    Raises
    ------
    UnknownNameError
        If no net has that name.
    NetUnavailableError
        If the net may be in RCSR, whose data cannot be provided.
    SelectionError
        If the net exists but cannot be used.
    """
    try:
        return database.get_topology(name)
    # The messages of the database name directories of this computer, which
    # visitors of the web page should not see.
    except TopologyNotFoundError as error:
        raise UnknownNameError(
            f"There is no net called {name!r}." + error.suggestion
        ) from None
    except RcsrError as error:
        # The database notes what the name may have been meant to be.
        notes = getattr(error, "__notes__", ())
        raise NetUnavailableError(
            " ".join(
                [
                    f"The net {name!r} does not come with PORMAKE, and the "
                    "data of RCSR, which may have it, is not available.",
                    *notes,
                ]
            )
        ) from error
    except ValueError as error:
        reason = str(error).replace(f"{database.topo_dir}{os.sep}", "")
        raise SelectionError(
            f"The net {name!r} cannot be loaded: {reason}"
        ) from error


def load_block(database: Database, reference: str) -> BuildingBlock:
    """Load a building block from the database, or from an ``.xyz`` file.

    Raises
    ------
    UnknownNameError
        If the database has no such block or the file does not exist.
    SelectionError
        If the file is not a usable building block.
    """
    if is_file(reference):
        return read_block_file(Path(reference))
    # The database looks up the last part of a path, whatever comes before.
    if reference not in database.building_block_list:
        raise UnknownNameError(
            f"There is no building block called {reference!r}."
            + did_you_mean(reference, database.building_block_list)
        )
    return database.get_building_block(reference)


def read_block_file(path: Path) -> BuildingBlock:
    """Read a building block and check what the builder relies on.

    Raises
    ------
    UnknownNameError
        If the file does not exist.
    SelectionError
        If the file cannot be read or describes no usable building block.
    """
    if not path.is_file():
        raise UnknownNameError(f"There is no file {str(path)!r}.")
    try:
        n_declared = int(path.read_text(encoding="utf-8").split("\n", 1)[0])
        if n_declared < 1:
            raise ValueError("the number of atoms must be positive")
        block = BuildingBlock(path)
    except Exception as error:
        detail = str(error) if isinstance(error, ValueError) else repr(error)
        raise SelectionError(
            f"{path.name} is not a readable building block ({detail}). "
            + _XYZ_FORMAT
        ) from error

    if problem := _find_problem(block, n_declared):
        raise SelectionError(f"{path.name} cannot be used: {problem}")
    return block


def _find_problem(block: BuildingBlock, n_declared: int) -> str:
    """Return what makes a block unusable, or an empty string."""
    n_atoms = block.n_atoms
    if n_atoms != n_declared:
        return f"it announces {n_declared} atoms but lists {n_atoms}."
    if not np.isfinite(block.atoms.positions).all():
        return "a coordinate is not a finite number."
    if block.n_connection_points < 2:
        return (
            f"it has {block.n_connection_points} connection points (atoms "
            "called X) and needs at least 2."
        )
    if (block.lengths < 1e-3).any():
        return "a connection point lies at the center of all of them."

    bonds = np.asarray(block.bonds, dtype=int).reshape(-1, 2)
    if ((bonds < 0) | (bonds >= n_atoms)).any():
        return f"a bond names an atom outside 0 to {n_atoms - 1}."
    # The builder replaces every X by a bond to the atom behind it.
    is_x = np.array(block.atoms.get_chemical_symbols()) == "X"
    for index in block.connection_point_indices:
        partners = set(bonds[(bonds == index).any(axis=1)].flat) - {index}
        if all(is_x[partner] for partner in partners):
            return (
                f"connection point {index} has no bond to an atom that is "
                "not a connection point."
            )
    return ""


def resolve_blocks(
    selection: Selection, topology: Topology, load: BlockLoader
) -> tuple[dict[int, BuildingBlock], dict[EdgeType, BuildingBlock]]:
    """Load the chosen blocks and check them against the net.

    Parameters
    ----------
    selection : Selection
        The choice to check.
    topology : Topology
        The net called ``selection.topology``.
    load : callable
        Returns the building block that a reference stands for.

    Returns
    -------
    node_bbs, edge_bbs : dict
        Arguments for :meth:`pormake.Builder.build_by_type`.

    Raises
    ------
    SelectionError
        If a type does not exist in the net, a node type has no block, or a
        block has the wrong number of connection points.
    """
    coordination = node_coordination(topology)
    edge_types = list_edge_types(topology)

    for t in selection.nodes:
        if t not in coordination:
            raise SelectionError(
                f"{topology.name} has no node type {t}. Its node types are "
                f"{', '.join(map(str, coordination))}."
            )
    for pair in selection.edges:
        if pair not in edge_types:
            raise SelectionError(
                f"{topology.name} has no edge type {format_edge_type(pair)}. "
                "Its edge types are "
                f"{', '.join(map(format_edge_type, edge_types))}."
            )
    for t, cn in coordination.items():
        if t not in selection.nodes:
            raise SelectionError(
                f"Node type {t} of {topology.name} needs a building block "
                f"with {cn} connection points."
            )

    node_bbs = {
        t: _load_matching(load, selection.nodes[t], cn, f"node type {t}")
        for t, cn in coordination.items()
    }
    edge_bbs = {
        pair: _load_matching(
            load, reference, 2, f"edge type {format_edge_type(pair)}"
        )
        for pair, reference in selection.edges.items()
    }
    return node_bbs, edge_bbs


def _load_matching(
    load: BlockLoader, reference: str, needed: int, place: str
) -> BuildingBlock:
    """Load a block and check its number of connection points."""
    block = load(reference)
    if block.n_connection_points != needed:
        raise SelectionError(
            f"{reference} has {block.n_connection_points} connection points, "
            f"but {place} needs {needed}."
        )
    return block


def node_coordination(topology: Topology) -> dict[int, int]:
    """Return the coordination number of every node type."""
    return {
        int(t): int(cn)
        for t, cn in zip(
            topology.unique_node_types, topology.unique_cn, strict=True
        )
    }


def list_edge_types(topology: Topology) -> list[EdgeType]:
    """Return every edge type as a sorted pair of node types."""
    return [(int(a), int(b)) for a, b in topology.unique_edge_types]


def format_edge_type(pair: EdgeType) -> str:
    """Write an edge type the way :func:`parse_edge_type` reads it."""
    return f"{pair[0]}-{pair[1]}"


def iter_fits(
    topology: Topology, node_type: int, blocks: Iterable[BuildingBlock]
) -> Iterator[tuple[str, float]]:
    """Yield the name and RMSD of every block that has the right size.

    Blocks with another number of connection points are left out.
    """
    index = list(node_coordination(topology)).index(node_type)
    target = topology.unique_local_structures[index]
    needed = topology.unique_cn[index]
    locator = Locator()
    for block in blocks:
        if block.n_connection_points == needed:
            yield block.name, float(locator.calculate_rmsd(target, block))


def python_code(selection: Selection, node_types: Iterable[int]) -> str:
    """Write a script that builds the selection with the Python API.

    Node types that have no block yet are marked for the reader to fill in.
    """

    def load_call(reference):
        if is_file(reference):
            return f"pm.BuildingBlock({_quote(reference)})"
        return f"database.get_building_block({_quote(reference)})"

    topology = f"database.get_topology({_quote(selection.topology)})"
    if selection.supercell != (1, 1, 1):
        topology += f" * {selection.supercell}"

    lines = [
        "import pormake as pm",
        "",
        "database = pm.Database()",
        f"topology = {topology}",
        "",
        "node_bbs = {",
    ]
    for t in node_types:
        if t in selection.nodes:
            lines.append(f"    {t}: {load_call(selection.nodes[t])},")
        else:
            lines.append(f"    {t}: None,  # choose a building block")
    lines.append("}")
    call = "topology, node_bbs"
    if selection.edges:
        lines.append("edge_bbs = {")
        lines += [
            f"    {pair}: {load_call(reference)},"
            for pair, reference in sorted(selection.edges.items())
        ]
        lines.append("}")
        call += ", edge_bbs"
    lines += [
        "",
        f"framework = pm.Builder().build_by_type({call})",
        f"framework.write_cif({_quote(selection.title + '.cif')})",
    ]
    return "\n".join(lines) + "\n"


def _quote(text: str) -> str:
    """Write a string literal that Python reads back unchanged."""
    # Printable text reads the same as JSON and as Python, with the double
    # quotes that the documentation uses.
    if text.isprintable():
        return json.dumps(text, ensure_ascii=False)
    return repr(text)
