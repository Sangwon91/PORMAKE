"""Everything about nets that the web page and the command line share.

A net is chosen in steps, which :class:`Net` holds: where it comes from, how
many cells, and which symmetry is given up so that more slots can differ.
"""

import os
import re
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

from ..database import Database
from ..nets.cgd import parse_cgd
from ..nets.net import NetConnectivityError, NetDescription
from ..nets.rcsr import RcsrError, TopologyNotFoundError
from ..nets.subgroups import lower_symmetry, maximal_subgroups, to_p1
from ..nets.topology import Topology
from ..rods_sheets.mixed_nets import list_strands
from ..rods_sheets.periodic_builder import STACK as STACK
from ..rods_sheets.periodic_builder import stack
from .messages import (
    Facts,
    NetUnavailableError,
    SelectionError,
    UnknownNameError,
    collect_warnings,
)

#: The step that gives up all symmetry at once.
P1 = "P1"
MAX_SHEETS = 9
_MAX_STEPS = 20

EdgeType = tuple[int, int]


@dataclass(frozen=True)
class Net:
    """How to get a net.

    Attributes
    ----------
    name : str
        A name in the database, :data:`STACK`, or the name of a file, which
        ends in ``.cgd``.
    supercell : tuple of int
        Repetition of the unit cell along its three axes.
    symmetry : tuple
        Steps down in symmetry, taken after the cell was repeated. Each is a
        position in the list that :func:`pormake.nets.subgroups.maximal_subgroups`
        gives for the net so far, or :data:`P1`.
    copies : int or None
        How many interpenetrating nets are meant if the source leaves it open.
    sheets : int
        Number of sheets in a period of :data:`STACK`.
    entry : int or None
        Position of the net in a file that holds several.
    """

    name: str
    supercell: tuple[int, int, int] = (1, 1, 1)
    symmetry: tuple[int | str, ...] = ()
    copies: int | None = None
    sheets: int = 1
    entry: int | None = None

    @property
    def is_file(self) -> bool:
        """bool: Whether the name is that of a file."""
        return is_net_file(self.name)

    @property
    def base(self) -> "Net":
        """Net: The same net with one cell and its full symmetry."""
        return replace(self, supercell=(1, 1, 1), symmetry=())


@dataclass(frozen=True)
class OpenNet:
    """A net that is ready for blocks.

    Attributes
    ----------
    topology : Topology
        The net after all steps.
    entries : tuple of str
        Names of all nets in the file it comes from.
    steps : tuple of str
        What each step down in symmetry led to.
    warnings : tuple of str
        What PORMAKE had to say about it.
    """

    topology: Topology
    entries: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default=(), compare=False)


def is_net_file(name: str) -> bool:
    """Tell whether the name of a net is that of a file."""
    return name.endswith(".cgd")


def parse_supercell(text: str) -> tuple[int, int, int]:
    """Read a supercell such as ``"2"`` or ``"2x2x1"``."""
    numbers = re.fullmatch(r"([1-9]\d?)(?:x([1-9]\d?)x([1-9]\d?))?", text)
    if not numbers:
        raise SelectionError(f"{text!r} is not a supercell, such as 2 or 2x2x1")
    a, b, c = numbers.groups()
    return int(a), int(b or a), int(c or a)


def parse_symmetry(text: str) -> tuple[int | str, ...]:
    """Read steps down in symmetry such as ``"0.3"`` or ``"0.P1"``."""
    steps = text.split(".") if text else []
    if len(steps) > _MAX_STEPS or not all(
        re.fullmatch(r"[0-9]{1,3}|P1", step) for step in steps
    ):
        raise SelectionError(
            f"{text!r} is not a valid list of steps down in symmetry."
        )
    return tuple(step if step == P1 else int(step) for step in steps)


def load_topology(
    database: Database, name: str, copies: int | None = None
) -> Topology:
    """Load a net, or explain in one sentence why that is impossible.

    Raises
    ------
    UnknownNameError
        If no net has that name.
    NetUnavailableError
        If the net may be in RCSR, whose data cannot be provided.
    SelectionError
        If the net exists but cannot be used. It has ``choices`` if a number
        of ``copies`` is needed.
    """
    try:
        if copies is None:
            return database.get_topology(name)
        return database.get_topology(name, copies=copies)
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
        raise _unusable(name, error, f"{database.topo_dir}{os.sep}") from error


def load_base(database: Database, net: Net) -> Topology:
    """Load one cell of a net that does not come from a file."""
    if net.name == STACK:
        return stack(net.sheets)
    return load_topology(database, net.name, net.copies)


def _unusable(
    name: str, error: ValueError, directory: str = ""
) -> SelectionError:
    """Explain why a net cannot be used, and offer the choices there are."""
    reason = str(error)
    if directory:
        reason = reason.replace(directory, "")
    if isinstance(error, NetConnectivityError) and error.copies:
        numbers = " or ".join(map(str, error.copies))
        return SelectionError(
            f"The data of {name} describes {numbers} interpenetrating nets "
            "equally well. Choose how many are meant.",
            {"copies": list(error.copies)},
        )
    return SelectionError(f"The net {name!r} cannot be loaded: {reason}")


def read_net(net: Net, text: str, max_slots: int) -> OpenNet | SelectionError:
    """Read a net from the text of a ``.cgd`` file and take all steps.

    Expanding a net takes time and memory that its text does not tell, so
    call this in a process with limits. For the same reason it returns an
    error for the user instead of raising it.
    """
    with collect_warnings() as warnings:
        # Those of a file that could not be read are not known.
        entries: tuple[str, ...] = ()
        try:
            nets = parse_cgd(text, source=net.name)
            entries = tuple(entry.name for entry in nets)
            description = _pick(nets, net)
            try:
                topology = Topology.from_net(description, copies=net.copies)
            except ValueError as error:
                raise _unusable(description.name, error) from error
            opened = take_steps(topology, net, max_slots)
        except SelectionError as error:
            if len(entries) > 1:
                error.choices.setdefault("entries", entries)
            return error
        except ValueError as error:
            return SelectionError(f"{net.name} cannot be read: {error}")
    return replace(opened, entries=entries, warnings=tuple(warnings))


def _pick(nets: list[NetDescription], net: Net) -> NetDescription:
    """Return the chosen net of a file, the first one without a choice."""
    entry = net.entry or 0
    if entry >= len(nets):
        raise SelectionError(
            f"{net.name} holds {len(nets)} nets, so there is no number "
            f"{entry + 1}."
        )
    return nets[entry]


def take_steps(
    topology: Topology, net: Net, max_slots: int | None = None
) -> OpenNet:
    """Repeat the cell of a net and lower its symmetry.

    Raises
    ------
    SelectionError
        If the result has too many slots or a step does not exist.
    """
    n_slots = topology.n_slots * int(np.prod(net.supercell))
    if max_slots is not None and n_slots > max_slots:
        raise SelectionError(
            f"This net has {n_slots} nodes and edges per cell. The web page "
            f"takes at most {max_slots}. Use fewer cells, or the Python code "
            "instead."
        )
    if net.supercell != (1, 1, 1):
        topology = topology * net.supercell
    steps = []
    for step in net.symmetry:
        if isinstance(step, str):
            topology = to_p1(topology)
            steps.append(f"{P1}: every node and edge has a type of its own")
            continue
        subgroups = maximal_subgroups(topology)
        if step >= len(subgroups):
            raise SelectionError(
                f"{topology.name} in {topology.spacegroup} has "
                f"{len(subgroups)} maximal subgroups, so there is no number "
                f"{step}."
            )
        steps.append(str(subgroups[step]))
        topology = lower_symmetry(topology, subgroups[step])
    return OpenNet(topology, steps=tuple(steps))


def take_steps_apart(
    topology: Topology, net: Net, max_slots: int
) -> OpenNet | SelectionError:
    """Do the same in a process with limits, which cannot raise the error."""
    try:
        return take_steps(topology, net, max_slots)
    except SelectionError as error:
        return error


def describe_subgroups(topology: Topology) -> list[Facts]:
    """List the next steps down in symmetry.

    ``step`` is what :attr:`Net.symmetry` takes. The search takes time that
    grows steeply with the size of the cell, so call this in a process with
    limits.
    """
    steps: list[Facts] = [
        {
            "step": str(number),
            "space_group": subgroup.space_group,
            "label": str(subgroup),
            "splits": subgroup.splits,
        }
        for number, subgroup in enumerate(maximal_subgroups(topology))
    ]
    n_types = len(np.unique(topology.node_types))
    if n_types < topology.n_slots:
        steps.append(
            {
                "step": P1,
                "space_group": P1,
                "label": f"{P1}: every node and edge has a type of its own",
                "splits": True,
            }
        )
    return steps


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


def format_edge_type(edge_type: EdgeType | int) -> str:
    """Write an edge type the way :func:`parse_edge_type` reads it."""
    match edge_type:
        case int():
            return str(edge_type)
        case (first, second):
            return f"{first}-{second}"


def describe_topology(opened: OpenNet) -> Facts:
    """Return the types of a net and its geometry for the 3D view.

    Slots are numbered as in Python. An end of an edge may lie outside the
    cell.
    """
    topology = opened.topology
    types = topology.node_types
    positions = topology.atoms.positions
    pairs = topology.edge_types.tolist()
    counts = Counter(types.tolist())
    return {
        "name": topology.name,
        "spacegroup": topology.spacegroup,
        "periodicity": topology.periodicity,
        "n_nodes": int(topology.n_nodes),
        "n_edges": int(topology.n_edges),
        "entries": opened.entries,
        "steps": opened.steps,
        "warnings": opened.warnings,
        "node_types": [
            {
                "type": t,
                "connections": cn,
                "count": counts[t],
            }
            for t, cn in node_coordination(topology).items()
        ],
        "edge_types": _describe_edge_types(topology),
        "strands": _describe_strands(topology),
        "cell": topology.atoms.cell.array.round(4).tolist(),
        "nodes": [
            {
                "slot": i,
                "type": int(types[i]),
                "position": positions[i].round(3).tolist(),
            }
            for i in topology.node_indices.tolist()
        ],
        "edges": [
            {
                "slot": i,
                "type": format_edge_type(pairs[i]),
                "symmetry_type": int(types[i]),
                "ends": [
                    {
                        "slot": int(n.index),
                        "position": (positions[i] + n.distance_vector)
                        .round(3)
                        .tolist(),
                    }
                    for n in topology.neighbor_list[i]
                ],
            }
            for i in topology.edge_indices.tolist()
        ],
    }


def _describe_edge_types(topology: Topology) -> list[Facts]:
    """Count the edges of every type, also by their class of symmetry."""
    slots = topology.edge_indices
    classes = {pair: Counter[int]() for pair in list_edge_types(topology)}
    for (first, second), symmetry_type in zip(
        topology.edge_types[slots].tolist(),
        topology.node_types[slots].tolist(),
        strict=True,
    ):
        classes[first, second][symmetry_type] += 1
    return [
        {
            "type": format_edge_type(pair),
            "count": counts.total(),
            "classes": [
                {"type": str(t), "count": counts[t]}
                for t in sorted(counts, reverse=True)
            ],
        }
        for pair, counts in classes.items()
    ]


def _describe_strands(topology: Topology) -> list[Facts]:
    """Tell where rods and sheets can lie on a net in three directions."""
    if topology.periodicity != 3:
        return []
    return [
        {
            "kind": kind,
            "classes": [str(t) for t in choice.classes],
            "node_types": list(choice.node_types),
            # The slots of the nodes of each strand.
            "strands": choice.strands,
        }
        for periodicity, kind in [(1, "rod"), (2, "sheet")]
        for choice in list_strands(topology, periodicity)
    ]
