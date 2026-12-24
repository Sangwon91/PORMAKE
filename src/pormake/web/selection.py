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

import ase
import numpy as np
from ase.io.extxyz import key_val_str_to_dict

from ..building_block import BuildingBlock
from ..database import Database
from ..locator import Locator
from ..periodic_block import (
    PeriodicBlock,
    load_periodic_block,
    periodic_block_names,
)
from ..periodic_builder import stack
from ..rcsr import RcsrError, TopologyNotFoundError, did_you_mean
from ..topology import Topology
from ..utils import read_building_block_xyz

#: Above this RMSD a block rarely gives a reasonable structure (see README).
GOOD_FIT = 0.3

#: Name of the net that :func:`pormake.stack` makes. No database has it.
STACK = "stack"

#: Whether rods and sheets may be mirrored, as the builder takes it.
MIRROR = {"auto": None, "allow": True, "forbid": False}

EdgeType = tuple[int, int]
Block = BuildingBlock | PeriodicBlock
#: Loads the block that a reference stands for.
BlockLoader = Callable[[str], Block]

_XYZ_FORMAT = (
    "Expected the number of atoms, a comment line, one 'symbol x y z' line "
    "per atom with X for the connection points, and optionally one "
    "'index index type' line per bond."
)
_LATTICE_FORMAT = (
    "The second line has to give the lattice and the directions in which the "
    "block repeats, such as "
    '\'Lattice="0 0 0 0 0 0 0 0 6.8" pbc="F F T"\' for a rod along z. '
    'A sheet has pbc="T T F".'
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
    mirror : str
        One of :data:`MIRROR`; only rods and sheets know a choice.
    """

    topology: str
    nodes: Mapping[int, str] = field(default_factory=dict)
    edges: Mapping[EdgeType, str] = field(default_factory=dict)
    supercell: tuple[int, int, int] = (1, 1, 1)
    mirror: str = "auto"

    def title(self, arrangement: int = 1) -> str:
        """Return a short name for the structure, usable as a file name.

        Rods and sheets may fit together in several arrangements, which are
        counted from 1.
        """
        blocks = [
            Path(reference).stem if is_file(reference) else reference
            for group in (self.nodes, self.edges)
            for _, reference in sorted(group.items())
        ]
        parts = [self.topology, *dict.fromkeys(blocks)]
        if self.supercell != (1, 1, 1):
            parts.append("x".join(map(str, self.supercell)))
        if self.mirror != "auto":
            parts.append(f"{self.mirror}-mirror")
        name = re.sub(r"[^A-Za-z0-9_.+-]+", "_", "-".join(parts))[:100]
        return name if arrangement == 1 else f"{name}-arrangement-{arrangement}"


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


def parse_mirror(text: str) -> str:
    """Read the choice for mirror images."""
    if text not in MIRROR:
        raise SelectionError(
            f"{text!r} is not a choice for mirror images. It must be one of "
            f"{', '.join(MIRROR)}."
        )
    return text


def larger_cell(
    selection: Selection, repeats: tuple[int, int, int] | None
) -> str | None:
    """Write the supercell that a builder recommends for a selection.

    Parameters
    ----------
    selection : Selection
        What was built.
    repeats : tuple of int or None
        ``info["better_supercell"]`` of the framework, which counts the cells
        that were built.
    """
    if repeats is None:
        return None
    return "x".join(
        str(n * m) for n, m in zip(selection.supercell, repeats, strict=True)
    )


def is_periodic(node_bbs: Mapping[int, Block]) -> bool:
    """Tell whether the nodes are rods or sheets; they are never mixed."""
    return any(isinstance(b, PeriodicBlock) for b in node_bbs.values())


def kind_of(block: PeriodicBlock) -> str:
    """Return whether a periodic block is a ``"rod"`` or a ``"sheet"``."""
    return {1: "rod", 2: "sheet"}[block.periodicity]


def load_topology(database: Database, name: str) -> Topology:
    """Load a net, or explain in one sentence why that is impossible.

    :data:`STACK` is the net for sheets, which is not in any database.

    Raises
    ------
    UnknownNameError
        If no net has that name.
    NetUnavailableError
        If the net may be in RCSR, whose data cannot be provided.
    SelectionError
        If the net exists but cannot be used.
    """
    if name == STACK:
        return stack()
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


def load_block(database: Database, reference: str) -> Block:
    """Load a bundled building block, or one from an ``.xyz`` file.

    The rods and sheets that come with PORMAKE, and their linkers, are not in
    the database but are found by their names all the same.

    Raises
    ------
    UnknownNameError
        If there is no such block or the file does not exist.
    SelectionError
        If the file is not a usable building block.
    """
    if is_file(reference):
        return read_block_file(Path(reference))
    # The database looks up the last part of a path, whatever comes before.
    if reference in database.building_block_list:
        return database.get_building_block(reference)
    if reference in periodic_block_names():
        return load_periodic_block(reference)
    raise UnknownNameError(
        f"There is no building block called {reference!r}."
        + did_you_mean(
            reference,
            [*database.building_block_list, *periodic_block_names()],
        )
    )


def read_block_file(path: Path) -> Block:
    """Read a building block and check what the builder relies on.

    A file whose second line gives a lattice describes a rod or a sheet.

    Raises
    ------
    UnknownNameError
        If the file does not exist.
    SelectionError
        If the file cannot be read or describes no usable building block.
    """
    if not path.is_file():
        raise UnknownNameError(f"There is no file {str(path)!r}.")
    has_lattice = False
    try:
        text = path.read_text(encoding="utf-8")
        has_lattice = "Lattice=" in _header(text)
        repeats = read_lattice(text) is not None
        n_declared = int(text.split("\n", 1)[0])
        if n_declared < 1:
            raise ValueError("the number of atoms must be positive")
        atoms = read_building_block_xyz(path)
        problem = _find_problem_in_file(atoms, n_declared)
        if not problem:
            block = PeriodicBlock(path) if repeats else BuildingBlock(path)
            problem = _find_problem(block)
    except Exception as error:
        detail = str(error) if isinstance(error, ValueError) else repr(error)
        detail = detail.removeprefix(f"{path.stem}: ")
        kind = "rod or sheet" if has_lattice else "building block"
        raise SelectionError(
            f"{path.name} is not a readable {kind} ({detail}). "
            + (_LATTICE_FORMAT if has_lattice else _XYZ_FORMAT)
        ) from error
    if problem:
        raise SelectionError(f"{path.name} cannot be used: {problem}")
    return block


def _header(text: str) -> str:
    """Return the second line of a file."""
    return [*text.split("\n", 2), ""][1]


def read_lattice(text: str) -> np.ndarray | None:
    """Return the vectors along which the block in a file repeats.

    Returns
    -------
    numpy.ndarray of shape (n, 3) or None
        One vector for a rod and two for a sheet, or ``None`` if the file
        describes a finite block.

    Raises
    ------
    ValueError
        If the lattice or its directions cannot be used.
    """
    header = _header(text)
    if "Lattice=" not in header:
        return None
    try:
        entries = key_val_str_to_dict(header)
        lattice = np.asarray(entries["Lattice"], dtype=float).reshape(3, 3)
    except Exception:
        raise ValueError("the lattice does not consist of 9 numbers") from None
    if not np.isfinite(lattice).all():
        raise ValueError("a number of the lattice is not finite")
    pbc = np.broadcast_to(entries.get("pbc", True), 3).tolist()
    if pbc == [False, False, False]:
        return None
    if pbc not in ([False, False, True], [True, True, False]):
        raise ValueError("pbc is neither 'F F T' nor 'T T F'")
    # The extended XYZ format stores the lattice vectors as columns.
    return lattice.T[pbc]


def _find_problem_in_file(atoms: ase.Atoms, n_declared: int) -> str:
    """Return what is wrong with the atoms of a file, or an empty string."""
    n_atoms = len(atoms)
    if n_atoms != n_declared:
        return f"it announces {n_declared} atoms but lists {n_atoms}."
    if not np.isfinite(atoms.positions).all():
        return "a coordinate is not a finite number."
    if (n := len(atoms.info["cpi"])) < 2:
        return (
            f"it has {n} connection points (atoms called X) and needs at "
            "least 2."
        )
    bonds = atoms.info["bonds"]
    if bonds is not None and ((bonds < 0) | (bonds >= n_atoms)).any():
        return f"a bond names an atom outside 0 to {n_atoms - 1}."
    return ""


def _find_problem(block: Block) -> str:
    """Return what makes a block unusable, or an empty string."""
    if isinstance(block, BuildingBlock) and (block.lengths < 1e-3).any():
        return "a connection point lies at the center of all of them."

    # The builder replaces every X by a bond to the atom behind it.
    bonds = np.asarray(block.bonds, dtype=int).reshape(-1, 2)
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
) -> tuple[dict[int, Block], dict[EdgeType, BuildingBlock]]:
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
        Arguments for :meth:`pormake.Builder.build_by_type`, or for the same
        method of :class:`pormake.PeriodicBuilder` if :func:`is_periodic`.

    Raises
    ------
    SelectionError
        If a type does not exist in the net, a node type has no block, a
        block has the wrong number of connection points, or rods and sheets
        are used where they cannot be.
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

    node_bbs = {t: load(selection.nodes[t]) for t in coordination}
    edge_bbs = {pair: load(name) for pair, name in selection.edges.items()}
    for pair, block in edge_bbs.items():
        if isinstance(block, PeriodicBlock):
            raise SelectionError(
                f"{selection.edges[pair]} is a {kind_of(block)}, which goes "
                "on the nodes of a net and cannot be a linker."
            )
    if is_periodic(node_bbs):
        _check_periodic(selection, topology, node_bbs, edge_bbs)
        return node_bbs, edge_bbs

    if selection.mirror != "auto":
        raise SelectionError(
            "Only rods and sheets come with a choice for mirror images."
        )
    for t, block in node_bbs.items():
        _check_points(selection.nodes[t], block, coordination[t], "node", t)
    for pair, block in edge_bbs.items():
        name = format_edge_type(pair)
        _check_points(selection.edges[pair], block, 2, "edge", name)
    return node_bbs, edge_bbs


def _check_points(
    reference: str, block: BuildingBlock, needed: int, kind: str, name: object
) -> None:
    """Check the number of connection points of an ordinary block."""
    if block.n_connection_points != needed:
        raise SelectionError(
            f"{reference} has {block.n_connection_points} connection points, "
            f"but {kind} type {name} needs {needed}."
        )


def _check_periodic(
    selection: Selection,
    topology: Topology,
    node_bbs: Mapping[int, Block],
    edge_bbs: Mapping[EdgeType, BuildingBlock],
) -> None:
    """Check a selection with rods or sheets on some nodes."""
    coordination = node_coordination(topology)
    first, block = next(
        (t, b) for t, b in node_bbs.items() if isinstance(b, PeriodicBlock)
    )
    kind = kind_of(block)
    if topology.periodicity != 3 - block.periodicity:
        needed = {
            "rod": "a layer net, such as hcb or sql",
            "sheet": f"a chain of sheets, which is the net {STACK}",
        }[kind]
        found = {
            1: "a chain",
            2: "a layer",
            3: "a net in three dimensions",
        }[topology.periodicity]
        raise SelectionError(
            f"{selection.nodes[first]} is a {kind} and needs {needed}, but "
            f"{topology.name} is {found}."
        )
    for t, other in node_bbs.items():
        if getattr(other, "periodicity", 0) != block.periodicity:
            raise SelectionError(
                f"{selection.nodes[first]} on node type {first} is a {kind} "
                f"and {selection.nodes[t]} on node type {t} is not. The "
                f"nodes of a structure are all {kind}s or none of them is."
            )
        if other.n_connection_points < coordination[t]:
            raise SelectionError(
                f"{selection.nodes[t]} has {other.n_connection_points} "
                f"connection points per period, but node type {t} has "
                f"{coordination[t]} neighbors to reach."
            )
    for pair, linker in edge_bbs.items():
        if linker.n_connection_points % 2:
            raise SelectionError(
                f"{selection.edges[pair]} has {linker.n_connection_points} "
                f"connection points, but a linker between {kind}s needs an "
                "even number, half of them for each side."
            )
    along = [n > 1 for n in selection.supercell]
    if kind == "rod" and along[2]:
        raise SelectionError(
            "Rods already repeat along c, so only a and b can have more than "
            "one cell, such as 2x2x1."
        )
    if kind == "sheet" and (along[0] or along[1]):
        raise SelectionError(
            "Sheets already repeat along a and b, so only c can have more "
            "than one cell, such as 1x1x2."
        )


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
    topology: Topology, node_type: int, blocks: Iterable[Block]
) -> Iterator[tuple[str, float]]:
    """Yield the name and RMSD of every block that has the right size.

    Blocks with another number of connection points are left out, and so are
    rods and sheets, whose points do not surround a center.
    """
    index = list(node_coordination(topology)).index(node_type)
    target = topology.unique_local_structures[index]
    needed = topology.unique_cn[index]
    locator = Locator()
    for block in blocks:
        if (
            isinstance(block, BuildingBlock)
            and block.n_connection_points == needed
        ):
            yield block.name, float(locator.calculate_rmsd(target, block))


def iter_periodic_fits(
    topology: Topology, node_type: int, blocks: Iterable[Block]
) -> Iterator[PeriodicBlock]:
    """Yield the rods or sheets that can reach all neighbors of a node.

    Those that share their connection points equally among the neighbors come
    first. Others need a net whose edges differ.
    """
    neighbors = node_coordination(topology)[node_type]
    fitting = [
        block
        for block in blocks
        if isinstance(block, PeriodicBlock)
        and block.periodicity == 3 - topology.periodicity
        and block.n_connection_points >= neighbors
    ]
    yield from sorted(
        fitting, key=lambda b: b.n_connection_points % neighbors > 0
    )


def python_code(
    selection: Selection,
    node_types: Iterable[int],
    *,
    periodic: bool = False,
    arrangement: int = 1,
) -> str:
    """Write a script that builds the selection with the Python API.

    Node types that have no block yet are marked for the reader to fill in.

    Parameters
    ----------
    selection : Selection
        What to build, finished or not.
    node_types : iterable of int
        Node types of the net.
    periodic : bool, optional
        Whether node blocks from files are rods or sheets. For bundled ones
        this is known.
    arrangement : int, optional
        Which arrangement of rods or sheets to write, counted from 1.
    """
    bundled = set(periodic_block_names())
    periodic = periodic or not bundled.isdisjoint(selection.nodes.values())

    def load_call(reference, file_class="BuildingBlock"):
        if is_file(reference):
            return f"pm.{file_class}({_quote(reference)})"
        if reference in bundled:
            return f"pm.load_periodic_block({_quote(reference)})"
        return f"database.get_building_block({_quote(reference)})"

    topology = f"database.get_topology({_quote(selection.topology)})"
    if selection.topology == STACK:
        topology = "pm.stack()"
    if selection.supercell != (1, 1, 1):
        topology += f" * {selection.supercell}"

    lines = [f"topology = {topology}", "", "node_bbs = {"]
    node_class = "PeriodicBlock" if periodic else "BuildingBlock"
    for t in node_types:
        if t in selection.nodes:
            call = load_call(selection.nodes[t], node_class)
            lines.append(f"    {t}: {call},")
        else:
            lines.append(f"    {t}: None,  # choose a building block")
    lines.append("}")
    blocks = "topology, node_bbs"
    if selection.edges:
        lines.append("edge_bbs = {")
        lines += [
            f"    {pair}: {load_call(reference)},"
            for pair, reference in sorted(selection.edges.items())
        ]
        lines.append("}")
        blocks += ", edge_bbs"
    if any("database." in line for line in lines):
        lines.insert(0, "database = pm.Database()")

    mirror = MIRROR[selection.mirror]
    option = "" if mirror is None else f", mirror={mirror}"
    lines.append("")
    if not periodic:
        lines.append(f"framework = pm.Builder().build_by_type({blocks})")
    elif arrangement == 1:
        lines += [
            "framework = pm.PeriodicBuilder().build_by_type(",
            f"    {blocks}{option}",
            ")",
        ]
    else:
        lines += [
            f"bbs = pm.Builder().make_bbs_by_type({blocks})",
            f"frameworks = pm.PeriodicBuilder().build_all(topology, bbs{option})",
            f"framework = frameworks[{arrangement - 1}]  "
            f"# arrangement {arrangement} of those that fit",
        ]
    file_name = selection.title(arrangement) + ".cif"
    lines.append(f"framework.write_cif({_quote(file_name)})")
    return "\n".join(["import pormake as pm", "", *lines]) + "\n"


def _quote(text: str) -> str:
    """Write a string literal that Python reads back unchanged."""
    # Printable text reads the same as JSON and as Python, with the double
    # quotes that the documentation uses.
    if text.isprintable():
        return json.dumps(text, ensure_ascii=False)
    return repr(text)
