"""Turn what a user chose into the objects that the Python API works with.

The command line and the web page share this module. It holds no chemistry:
it checks that a net and building blocks belong together, and says in plain
words what is wrong when they do not.
"""

import functools
import inspect
import re
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, NamedTuple, get_args

from ..assembly.builder import MAX_ENLARGED_ATOMS, Builder
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..blocks.single_atoms import ELEMENTS
from ..nets.topology import Topology
from ..rods_sheets.mixed_nets import list_strands
from .blocks import (
    BlockLoader,
    is_endless,
    is_file,
    is_periodic,
    kind_of,
    resolve_reference,
    short_name,
)
from .defects import (
    USUAL_CAP,
    Defects,
    Missing,
    check_cap,
    check_missing,
    find_missing,
    take_out,
)
from .messages import SelectionError, UnknownNameError
from .nets import (
    STACK,
    EdgeType,
    Net,
    format_edge_type,
    list_edge_types,
    node_coordination,
)
from .packings import Packing

#: Whether blocks may be placed as their mirror images.
type Mirror = Literal["auto", "allow", "forbid"]
MIRRORS: tuple[Mirror, ...] = get_args(Mirror.__value__)
#: The options of Builder that PeriodicBuilder has as well.
RODS_OPTIONS = frozenset({"max_enlarged_atoms"})
#: Whether Builder leaves the same choice for ordinary blocks.
BUILDER_MIRRORS = "mirror" in inspect.signature(Builder.build).parameters


@dataclass(frozen=True)
class Options:
    """Options of :meth:`pormake.Builder.build` with their defaults.

    Rods and sheets have only :data:`RODS_OPTIONS`.
    """

    accuracy: int = 6
    optimize_orientation: bool = True
    gap: float = 3.4
    settle: bool = True
    max_enlarged_atoms: int = MAX_ENLARGED_ATOMS
    symmetrize: bool = False

    def changed(self) -> dict[str, Any]:
        """Return the options that differ from the defaults.

        They are Any, as each is an argument with a type of its own.
        """
        return {
            option.name: getattr(self, option.name)
            for option in fields(self)
            if getattr(self, option.name) != option.default
        }


@dataclass(frozen=True)
class Selection:
    """A net and the building blocks to put on it.

    Blocks are given by reference, see :mod:`pormake.web.blocks`. An empty
    reference leaves an edge without a linker.

    Attributes
    ----------
    net : Net
        The net.
    nodes : dict of int to str
        Block reference by node type.
    edges : dict of tuple or int to str
        Block reference by edge type, which is a sorted pair of node types, or
        by the class of symmetry of the edges, a negative number. The class
        counts more.
    slots : dict of int to str
        Block reference of single slots, which count more than their types.
    turns : dict of int to tuple of int
        Fixed order of the connection points of single slots, as the builder
        takes them in ``permutations``.
    options : Options
        Options of the builder for ordinary blocks.
    mirror : Mirror
        One of :data:`MIRRORS`.
    defects : Defects
        What is left out in the end.
    packing : Packing
        How the finished structure is packed.
    number : int
        Tells apart selections whose titles would be the same, from 1.
    name : str
        Title to use instead of one that is made from the choice.
    """

    net: Net
    nodes: Mapping[int, str] = field(default_factory=dict)
    edges: Mapping[EdgeType | int, str] = field(default_factory=dict)
    slots: Mapping[int, str] = field(default_factory=dict)
    turns: Mapping[int, tuple[int, ...]] = field(default_factory=dict)
    options: Options = field(default_factory=Options)
    mirror: Mirror = "auto"
    defects: Defects = field(default_factory=Defects)
    packing: Packing = field(default_factory=Packing)
    number: int = 1
    name: str = ""

    @property
    def may_mirror(self) -> bool | None:
        """bool or None: The same as the builders take it."""
        match self.mirror:
            case "auto":
                return None
            case "allow":
                return True
            case "forbid":
                return False

    def title(self, arrangement: int = 1) -> str:
        """Return a short name for the structure, usable as a file name.

        Rods and sheets may fit together in several arrangements, which are
        counted from 1. Not every choice shows in the name, so it is up to
        the caller to give different selections different numbers.
        """
        title = self.name or self._describe()
        if self.number != 1:
            title += f"-{self.number}"
        if arrangement != 1:
            title += f"-arrangement-{arrangement}"
        return title

    def _describe(self) -> str:
        """Join the names of the net and the blocks."""
        references = [
            *(self.nodes[t] for t in sorted(self.nodes)),
            *(self.edges[t] for t in sorted(self.edges, key=edge_order)),
            *(self.slots[i] for i in sorted(self.slots)),
        ]
        name = self.net.name.removesuffix(".cgd")
        blocks = [short_name(r) for r in references if r]
        parts = [name, *dict.fromkeys(blocks)]
        if self.net.supercell != (1, 1, 1):
            parts.append("x".join(map(str, self.net.supercell)))
        if self.may_mirror is not None:
            parts.append(f"{self.mirror}-mirror")
        if missing := self.defects.describe():
            parts.append(missing)
        if self.packing:
            parts.append(self.packing.describe())
        return plain_text("-".join(parts))[:100]

    def builder_options(self) -> dict[str, Any]:
        """Return the arguments of Builder.build that differ from its own."""
        options = self.options.changed()
        if self.may_mirror is not None:
            options["mirror"] = self.may_mirror
        return options

    def rods_options(self) -> dict[str, Any]:
        """Return those of PeriodicBuilder.build that differ from its own."""
        options = self.builder_options()
        return {
            name: value
            for name, value in options.items()
            if name == "mirror" or name in RODS_OPTIONS
        }

    def find_missing(
        self, topology: Topology, endless: Collection[int]
    ) -> Missing:
        """Find the slots that lose their block, and check them.

        Parameters
        ----------
        topology : Topology
            The net.
        endless : collection of int
            Slots that hold rods or sheets.

        Raises
        ------
        SelectionError
            If there is nothing to take out, or if nothing would stay.
        """
        empty = self.empty_edges(topology)
        missing = find_missing(self.defects, topology, empty, endless)
        check_missing(missing, topology, empty, self.net.supercell, endless)
        return missing

    def references_by_slot(self, topology: Topology) -> list[str]:
        """Return the reference of every slot, an empty one without a block."""
        return [
            reference or ""
            for _, reference in _iter_slots(
                topology, self.nodes, self.edges, self.slots
            )
        ]

    def find_endless(
        self, topology: Topology, files: Collection[str] = ()
    ) -> list[int]:
        """Return the slots that get a rod or sheet.

        This needs no blocks. ``files`` names the files that hold a rod or
        sheet.
        """
        return [
            i
            for i, reference in enumerate(self.references_by_slot(topology))
            if reference and is_endless(reference, files)
        ]

    def empty_edges(self, topology: Topology) -> set[int]:
        """Return the edges without a linker."""
        references = self.references_by_slot(topology)
        return {i for i in topology.edge_indices.tolist() if not references[i]}

    def turns_without(
        self, missing: Collection[int]
    ) -> dict[int, tuple[int, ...]]:
        """Return the turns of the slots that keep their block."""
        return {i: t for i, t in self.turns.items() if i not in missing}

    def without_idle(self, missing: Missing | None) -> "Selection":
        """Return the same with a title that names only what is really out.

        Whether a share is too small to draw anything is known only with the
        net.
        """
        if missing is None:
            return self
        defects = replace(self.defects, idle=missing.idle_types)
        return replace(self, defects=defects)

    def numbered(self, taken: Collection[str]) -> "Selection":
        """Return the same selection with a title that is not taken yet."""
        numbered = replace(self, number=1)
        while numbered.title() in taken:
            numbered = replace(numbered, number=numbered.number + 1)
        return numbered


class Blocks(NamedTuple):
    """The blocks of a selection.

    Attributes
    ----------
    nodes, edges : dict
        Arguments of :meth:`pormake.Builder.make_bbs_by_type`.
    slots : dict of int to block or None
        What to put on single slots instead.
    missing : Missing or None
        What is taken out again.
    cap : str or BuildingBlock
        What closes the ends that this leaves.
    metal_cap : str, BuildingBlock or None
        What closes them at metal atoms, if that is something else.
    """

    nodes: dict[int, Block]
    edges: dict[EdgeType | int, Block | None]
    slots: dict[int, Block | None]
    missing: Missing | None = None
    cap: str | BuildingBlock = USUAL_CAP
    metal_cap: str | BuildingBlock | None = None

    @property
    def are_periodic(self) -> bool:
        """bool: Whether there are rods or sheets on some of the nodes."""
        return is_periodic(self.nodes) or is_periodic(self.slots)

    def by_slot(self, topology: Topology) -> list[Block | None]:
        """Return the block of every slot, as the builders take them."""
        bbs: list[Block | None]
        bbs = Builder().make_bbs_by_type(topology, self.nodes, self.edges)
        for i, block in self.slots.items():
            bbs[i] = None if block is None else block.copy()
        if self.missing:
            bbs = take_out(
                bbs, topology, self.missing, self.cap, self.metal_cap
            )
        return bbs


def plain_text(text: str) -> str:
    """Return a text in characters that suit the names of all files."""
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", text)


def edge_order(edge_type: EdgeType | int) -> tuple[int, ...]:
    """Sort types of edges before classes, and those from -1 downwards."""
    match edge_type:
        case int():
            return (1, -edge_type)
        case (first, second):
            return (0, first, second)


def parse_node_type(text: str) -> int:
    """Read a node type such as ``"0"``."""
    # int() would also take "+1", "1_0" and digits of other scripts.
    if not re.fullmatch(r"[0-9]{1,4}", text):
        raise SelectionError(f"{text!r} is not a node type, such as 0")
    return int(text)


def parse_edge_type(text: str) -> EdgeType | int:
    """Read an edge type such as ``"0-1"``, in any order, or class ``"-2"``."""
    if re.fullmatch(r"-[1-9][0-9]{0,3}", text):
        return int(text)
    if not re.fullmatch(r"[0-9]{1,4}-[0-9]{1,4}", text):
        raise SelectionError(
            f"{text!r} is not an edge type. Join its two node types with a "
            "hyphen, such as 0-1"
        )
    first, second = sorted(map(int, text.split("-")))
    return first, second


def parse_place_type(text: str) -> EdgeType | int:
    """Read a node type such as ``"0"``, or what :func:`parse_edge_type` reads."""
    is_node = text.isascii() and text.isdigit()
    return parse_node_type(text) if is_node else parse_edge_type(text)


def parse_slot(text: str) -> int:
    """Read the number of a slot such as ``"33"``."""
    if not re.fullmatch(r"[0-9]{1,6}", text):
        raise SelectionError(f"{text!r} is not a slot, such as 33")
    return int(text)


def parse_mirror(text: str) -> Mirror:
    """Read the choice for mirror images."""
    if text in MIRRORS:
        return text
    raise SelectionError(
        f"{text!r} is not a choice for mirror images. It must be one of "
        f"{', '.join(MIRRORS)}."
    )


def larger_cell(net: Net, repeats: tuple[int, int, int] | None) -> str | None:
    """Write the supercell that a builder recommends.

    Parameters
    ----------
    net : Net
        What was built on.
    repeats : tuple of int or None
        ``info["better_supercell"]`` of the framework, which counts the cells
        that were asked for.
    """
    # Repeating a net with lowered symmetry changes its later steps.
    if repeats is None or net.symmetry:
        return None
    return write_cells(net, repeats)


def write_cells(net: Net, repeats: tuple[int, int, int]) -> str:
    """Write how many cells of a net there are if it is repeated once more."""
    return "x".join(
        str(n * m) for n, m in zip(net.supercell, repeats, strict=True)
    )


class _Place(NamedTuple):
    """Where a block was chosen: its words, its block and what it has to hold.

    ``needed`` is the number of neighbors.
    """

    name: str
    reference: str
    block: Block
    needed: int


def resolve_blocks(
    selection: Selection, topology: Topology, load: BlockLoader
) -> Blocks:
    """Load the chosen blocks and check them against the net.

    Parameters
    ----------
    selection : Selection
        The choice to check.
    topology : Topology
        The net that ``selection.net`` stands for.
    load : callable
        Returns the building block with a name.

    Raises
    ------
    SelectionError
        If a type or slot does not exist in the net, a node type has no block,
        a block has the wrong number of connection points, or rods and sheets
        are used where they cannot be.
    """
    coordination = node_coordination(topology)
    check_places(selection, topology)

    @functools.cache
    def resolve(reference: str) -> Block:
        return resolve_reference(reference, load)

    blocks = Blocks(
        {t: resolve(selection.nodes[t]) for t in coordination},
        {t: resolve(r) if r else None for t, r in selection.edges.items()},
        {i: resolve(r) if r else None for i, r in selection.slots.items()},
    )
    nodes, edges = _list_places(selection, topology, blocks)

    if selection.defects:
        endless = [
            i
            for i, block in iter_blocks(topology, blocks)
            if isinstance(block, PeriodicBlock)
        ]
        blocks = blocks._replace(
            missing=selection.find_missing(topology, endless),
            cap=resolve_cap(selection.defects.cap, load),
            metal_cap=resolve_cap(selection.defects.metal_cap, load)
            if selection.defects.metal_cap
            else None,
        )

    if any(isinstance(p.block, PeriodicBlock) for p in [*nodes, *edges]):
        _check_periodic(selection, topology, nodes, edges)
        return blocks

    if selection.may_mirror is not None and not BUILDER_MIRRORS:
        raise SelectionError(
            "Only rods and sheets come with a choice for mirror images."
        )
    for place in [*nodes, *edges]:
        if place.block.n_connection_points != place.needed:
            raise SelectionError(
                f"{place.reference} has {place.block.n_connection_points} "
                f"connection points, but {place.name} needs {place.needed}."
            )
        if place.needed == 1:
            raise SelectionError(
                f"{place.name.capitalize()} has only one neighbor, which "
                "does not tell how to turn a block. Use a net without loose "
                "ends."
            )
    for i in selection.turns:
        _check_turn(selection, topology, i)
    return blocks


def _list_places(
    selection: Selection, topology: Topology, blocks: Blocks
) -> tuple[list[_Place], list[_Place]]:
    """Return the places on nodes and those on edges that hold a block."""
    coordination = node_coordination(topology)
    nodes, edges = [], []
    for t, cn in coordination.items():
        reference = selection.nodes[t]
        nodes.append(_Place(f"node type {t}", reference, blocks.nodes[t], cn))
    for edge_type, reference in selection.edges.items():
        name = f"edge type {format_edge_type(edge_type)}"
        linker = blocks.edges[edge_type]
        if linker is not None:
            edges.append(_Place(name, reference, linker, 2))
    for i, reference in selection.slots.items():
        t = int(topology.node_types[i])
        places = edges if t < 0 else nodes
        needed = 2 if t < 0 else coordination[t]
        block = blocks.slots[i]
        if block is not None:
            places.append(_Place(f"slot {i}", reference, block, needed))
    return nodes, edges


def resolve_cap(cap: str, load: BlockLoader) -> str | BuildingBlock:
    """Return the symbol of an element, or the block of a reference."""
    if cap in ELEMENTS:
        return cap
    try:
        block = resolve_reference(cap, load)
    except UnknownNameError as error:
        if is_file(cap):
            raise
        raise UnknownNameError(
            f"{cap!r} is neither the symbol of an element, such as H, nor a "
            "building block."
        ) from error
    return check_cap(cap, block)


def check_places(selection: Selection, topology: Topology) -> None:
    """Check that the net has what blocks were chosen for.

    Raises
    ------
    SelectionError
        If a type or slot does not exist, or a node has no block.
    """
    coordination = node_coordination(topology)
    for node_type in [*selection.nodes, *selection.defects.drawn_nodes]:
        if node_type not in coordination:
            raise SelectionError(
                f"{topology.name} has no node type {node_type}. Its node types are "
                f"{', '.join(map(str, coordination))}."
            )
    edge_types = list_edge_types(topology)
    known = {*edge_types, *topology.node_types[topology.edge_indices].tolist()}
    for t in [*selection.edges, *selection.defects.drawn_linkers]:
        if t not in known:
            raise SelectionError(
                f"{topology.name} has no edge type {format_edge_type(t)}. "
                "Its edge types are "
                f"{', '.join(map(format_edge_type, edge_types))}."
            )
    for i in [*selection.slots, *selection.turns]:
        if i >= topology.n_slots:
            raise SelectionError(
                f"{topology.name} has no slot {i}. Its slots are 0 to "
                f"{topology.n_slots - 1}."
            )
    for t, cn in coordination.items():
        if not selection.nodes.get(t):
            raise SelectionError(
                f"Node type {t} of {topology.name} needs a building block "
                f"with {cn} connection points."
            )
    for i, reference in selection.slots.items():
        if not reference and topology.node_types[i] >= 0:
            raise SelectionError(
                f"Slot {i} of {topology.name} is a node and needs a block."
            )


def _check_turn(selection: Selection, topology: Topology, i: int) -> None:
    """Check the order of the connection points that is set for a slot."""
    n = len(topology.neighbor_list[i])
    if sorted(selection.turns[i]) != list(range(n)):
        raise SelectionError(
            f"The turn of slot {i} has to name each of its connection points "
            f"0 to {n - 1} once."
        )


def _check_periodic(
    selection: Selection,
    topology: Topology,
    nodes: list[_Place],
    edges: list[_Place],
) -> None:
    """Check a selection with rods or sheets on some nodes.

    Whether the connection points come out even is left to the builder.
    """
    endless = [
        (p, p.block) for p in nodes if isinstance(p.block, PeriodicBlock)
    ]
    strands = [
        (p, p.block) for p in edges if isinstance(p.block, PeriodicBlock)
    ]
    for place, block in strands:
        kind = kind_of(block)
        if topology.periodicity != 3:
            raise SelectionError(
                f"{place.reference} is a {kind}, which goes on the nodes of a "
                "net and cannot be a linker."
            )
        if not endless:
            raise SelectionError(
                f"{place.reference} is a {kind}, which goes on edges only "
                "together with the nodes at their ends."
            )
    for place, block in endless:
        _check_room(place, block, topology, bool(strands))
    kind = kind_of(endless[0][1])
    if topology.periodicity == 3:
        linkers = [p for p in edges if isinstance(p.block, BuildingBlock)]
        for place in linkers:
            n = place.block.n_connection_points
            if n % 2:
                raise SelectionError(
                    f"{place.reference} has {n} connection points, but a "
                    f"linker on a net with {kind}s needs an even number, half "
                    "of them for each side."
                )
    if selection.turns or selection.options.changed().keys() - RODS_OPTIONS:
        raise SelectionError(
            "Turns of single blocks, the accuracy, the orientation, the gap, "
            "and whether blocks settle or are made symmetric can only be set "
            f"if all blocks are ordinary, not for {kind}s."
        )


def _check_room(
    place: _Place, block: PeriodicBlock, topology: Topology, is_marked: bool
) -> None:
    """Check that a rod or sheet can lie on a net.

    ``is_marked`` tells whether edges of the net hold rods or sheets.
    """
    kind = kind_of(block)
    if topology.periodicity == 3:
        if is_marked or list_strands(topology, block.periodicity):
            return
        directions, others = {
            "rod": ("one direction", "etb, or a layer, such as hcb"),
            "sheet": ("two directions", STACK),
        }[kind]
        raise SelectionError(
            f"{place.reference} is a {kind}, but no edges of {topology.name} "
            f"go on without end in {directions} only, where it could lie. "
            f"Lower the symmetry of the net, or use another one, such as "
            f"{others}."
        )
    if topology.periodicity != 3 - block.periodicity:
        needed = {
            "rod": "a layer net, such as hcb or sql",
            "sheet": f"a chain of sheets, which is the net {STACK}",
        }[kind]
        found = {1: "a chain", 2: "a layer"}[topology.periodicity]
        raise SelectionError(
            f"{place.reference} is a {kind} and needs {needed}, but "
            f"{topology.name} is {found}."
        )
    if block.n_connection_points < place.needed:
        raise SelectionError(
            f"{place.reference} has {block.n_connection_points} "
            f"connection points per period, but {place.name} has "
            f"{place.needed} neighbors to reach."
        )


def iter_blocks(
    topology: Topology, blocks: Blocks
) -> Iterator[tuple[int, Block | None]]:
    """Yield the number and the block of every slot without copying blocks."""
    return _iter_slots(topology, blocks.nodes, blocks.edges, blocks.slots)


def _iter_slots[Choice](
    topology: Topology,
    nodes: Mapping[int, Choice],
    edges: Mapping[EdgeType | int, Choice],
    slots: Mapping[int, Choice],
) -> Iterator[tuple[int, Choice | None]]:
    """Yield every slot with what was chosen for it or for its type."""
    pairs = topology.edge_types.tolist()
    for i, t in enumerate(topology.node_types.tolist()):
        if i in slots:
            yield i, slots[i]
        elif t >= 0:
            yield i, nodes.get(t)
        else:
            first, second = pairs[i]
            yield i, edges.get(t, edges.get((first, second)))
