"""Leave linkers and clusters out of a structure, as real ones have it.

What is left out is chosen by the numbers of the slots, or as a number or a
share of the linkers or nodes of one type, drawn at random. The functions that do it
are those of :mod:`pormake.assembly.capping`.
"""

import re
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import NamedTuple

from ..assembly.capping import remove_linkers, remove_nodes, whole_rods
from ..assembly.draws import draw_among_nodes, draw_linkers, linkers_by_type
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..blocks.single_atoms import ELEMENTS
from ..nets.topology import Topology
from .blocks import short_name
from .messages import SelectionError
from .nets import EdgeType, format_edge_type

MAX_SEED = 999_999
#: What closes an open end if nothing else is asked for.
USUAL_CAP = "H"

#: What chance can draw from: a type of nodes such as ``0``, or a type or class of
#: edges such as ``(0, 1)`` or ``-2``.
PlaceType = EdgeType | int


def is_node_type(place_type: PlaceType) -> bool:
    """Tell a type of nodes from the types and classes of edges."""
    return isinstance(place_type, int) and place_type >= 0


@dataclass(frozen=True)
class Defects:
    """What is left out of a structure.

    Attributes
    ----------
    slots : tuple of int
        Slots that lose their block. A node takes its linkers along.
    drawn : dict of tuple or int to str
        How many linkers or nodes to draw at random, such as ``"3"`` or
        ``"10%"``, by their type, as :func:`pormake.draw_linkers` and
        :func:`pormake.draw_nodes` take them.
    seed : int
        Another one draws others. The same one draws the same.
    cap : str
        What the neighbors get instead: the symbol of an element, or the
        reference of a block with one connection point.
    metal_cap : str
        The same for metal atoms, empty if they get what all others get.
    idle : collection of tuple or int
        Types of which nothing is drawn, which the name leaves out. They are
        known only with the net, see :attr:`Missing.idle`.
    """

    slots: tuple[int, ...] = ()
    drawn: Mapping[PlaceType, str] = field(default_factory=dict)
    seed: int = 1
    cap: str = USUAL_CAP
    metal_cap: str = ""
    idle: Collection[PlaceType] = ()

    def __bool__(self) -> bool:
        """Tell whether anything is left out."""
        return bool(self.slots or self.drawn)

    @property
    def drawn_nodes(self) -> dict[int, str]:
        """dict of int to str: The amounts of nodes to draw."""
        return {
            t: amount
            for t, amount in self.drawn.items()
            if isinstance(t, int) and is_node_type(t)
        }

    @property
    def drawn_linkers(self) -> dict[EdgeType | int, str]:
        """dict of tuple or int to str: The amounts of linkers to draw."""
        return {t: a for t, a in self.drawn.items() if not is_node_type(t)}

    @property
    def cap_block(self) -> str:
        """str: The reference of the cap, or an empty one for an element."""
        return "" if not self or self.cap in ELEMENTS else self.cap

    @property
    def metal_cap_block(self) -> str:
        """str: The same for metal atoms, also empty if they have no own cap."""
        return "" if not self or self.metal_cap in ELEMENTS else self.metal_cap

    def describe(self) -> str:
        """Return a few words for the name of the structure.

        They are empty if nothing is left out. A share that several types
        have in common stands there once.
        """
        linkers = self._name_amounts(self.drawn_linkers)
        nodes = self._name_amounts(self.drawn_nodes)
        drawn = [*linkers, *(f"{amount}-nodes" for amount in nodes)]
        amounts = [*([str(len(self.slots))] if self.slots else []), *drawn]
        if not amounts:
            return ""
        words = f"{'-'.join(amounts)}-missing"
        if drawn and self.seed != 1:
            words += f"-seed-{self.seed}"
        if self.cap != USUAL_CAP:
            words += f"-{short_name(self.cap)}-caps"
        if self.metal_cap:
            words += f"-{short_name(self.metal_cap)}-on-metals"
        return words

    def _name_amounts[Type: PlaceType](
        self, amounts: Mapping[Type, str]
    ) -> list[str]:
        """Return numbers, and then every share once."""
        drawn = [
            amounts[t] for t in sorted(amounts, key=str) if t not in self.idle
        ]
        shares = dict.fromkeys(a for a in drawn if a.endswith("%"))
        return [
            *(a for a in drawn if a not in shares),
            *(a.replace("%", "pct") for a in shares),
        ]


class Missing(NamedTuple):
    """The slots that stay without their block.

    Attributes
    ----------
    nodes, linkers : list of int
        Those that were chosen by their numbers.
    drawn : dict of tuple or int to list of int
        Those that chance chose, by type or class. A rod or sheet has a slot for
        each of its periods.
    counts : dict of tuple or int to int
        How many linkers or nodes these are. A rod or sheet is one node.
    pools : dict of tuple or int to int
        How many there were to draw from. None counts twice.
    beside : list of int
        Edges that lose their linker together with a node.
    idle : list of (str, list of tuple or int)
        Amounts that draw nothing, with the types they were asked of.
    """

    nodes: list[int]
    linkers: list[int]
    drawn: dict[PlaceType, list[int]]
    counts: dict[PlaceType, int]
    pools: dict[PlaceType, int]
    beside: list[int]
    idle: list[tuple[str, list[PlaceType]]]

    @property
    def slots(self) -> set[int]:
        """set of int: All of them."""
        return {*self.nodes, *self.linkers, *self.beside}.union(
            *self.drawn.values()
        )

    @property
    def idle_types(self) -> list[PlaceType]:
        """list of tuple or int: All types of which nothing is drawn."""
        return [t for _, types in self.idle for t in types]

    @property
    def notes(self) -> list[str]:
        """list of str: What was asked for and takes nothing out."""
        notes = []
        for amount, types in self.idle:
            n = sum(self.pools[t] for t in types)
            place, what = (
                ("Node", "node")
                if is_node_type(types[0])
                else ("Edge", "linker")
            )
            names = ", ".join(map(format_edge_type, types))
            if not n:
                notes.append(
                    f"{place} type {names} has no {what} left that chance could "
                    "take out."
                )
            elif is_less_than_one(amount, n):
                notes.append(
                    f"{amount} of {n} {what}{'s' if n > 1 else ''} is less than "
                    "one, so chance takes none out. Ask for more, or use a "
                    "larger cell."
                )
            else:
                notes.append(
                    f"Chance takes out no node of type {names}, as nothing "
                    "would be left. Use a larger cell."
                )
        return notes


def is_less_than_one(amount: str, n: int) -> bool:
    """Tell whether a share of some linkers or nodes rounds to none."""
    return amount.endswith("%") and round(float(amount[:-1]) * n / 100) < 1


def parse_amount(text: str) -> str:
    """Read a number such as ``"3"`` or a share such as ``"12.5%"``."""
    if re.fullmatch(r"[1-9][0-9]{0,4}", text) or (
        re.fullmatch(r"[0-9]{1,3}(\.[0-9]{1,3})?%", text)
        and 0 < float(text[:-1]) <= 100
    ):
        # The same share is always the same text.
        return f"{float(text[:-1]):g}%" if text.endswith("%") else text
    raise SelectionError(
        f"{text!r} is no number of linkers or nodes, such as 3, and no share of "
        "them, such as 10%."
    )


def find_missing(
    defects: Defects,
    topology: Topology,
    empty: Collection[int],
    endless: Collection[int] = (),
) -> Missing:
    """Find out which slots lose their block.

    Parameters
    ----------
    defects : Defects
        What was asked for.
    topology : Topology
        The net.
    empty : collection of int
        Edges without a linker, of which none can be drawn.
    endless : collection of int, optional
        Slots that hold rods or sheets, which can only be taken out as a
        whole, with all their periods. Edges among them have no linker.

    Raises
    ------
    SelectionError
        If the net has no such slot.
    """
    for i in defects.slots:
        if i >= topology.n_slots:
            raise SelectionError(
                f"{topology.name} has no slot {i}. Its slots are 0 to "
                f"{topology.n_slots - 1}."
            )
    is_node = topology.node_types >= 0
    slots = sorted(set(defects.slots))
    nodes = [i for i in slots if is_node[i]]
    nodes = whole_rods(topology, endless, nodes)
    slots = sorted({*slots, *nodes})
    by_chance = draw_among_nodes(
        topology,
        defects.drawn_nodes,
        seed=defects.seed,
        without=(),
        gone=nodes,
        empty=empty,
        endless=endless,
    )
    beside = edges_beside(topology, [*nodes, *by_chance.slots])
    taken = {*slots, *beside, *empty, *strand_edges(topology, endless)}
    amounts = defects.drawn_linkers
    pools = linkers_by_type(topology, amounts, taken)
    lost = set(
        draw_linkers(topology, amounts, seed=defects.seed, without=taken)
    )
    linkers = {t: [i for i in pool if i in lost] for t, pool in pools.items()}
    counts = {t: len(units) for t, units in by_chance.units.items()} | {
        t: len(found) for t, found in linkers.items()
    }
    return Missing(
        nodes,
        [i for i in slots if not is_node[i]],
        {t: sorted(chain(*units)) for t, units in by_chance.units.items()}
        | linkers,
        counts,
        by_chance.pools | {t: len(pool) for t, pool in pools.items()},
        beside,
        [
            *_find_idle(defects.drawn_nodes, counts),
            *_find_idle(amounts, counts),
        ],
    )


def edges_beside(topology: Topology, nodes: Collection[int]) -> list[int]:
    """Return the edges at some nodes, which lose their linkers with them."""
    return sorted({n.index for i in nodes for n in topology.neighbor_list[i]})


def strand_edges(topology: Topology, endless: Collection[int]) -> list[int]:
    """Return the edges among the slots of rods and sheets."""
    return [i for i in sorted(endless) if topology.node_types[i] < 0]


def _find_idle[Type: PlaceType](
    amounts: Mapping[Type, str], counts: Mapping[PlaceType, int]
) -> list[tuple[str, list[PlaceType]]]:
    """Return the amounts that draw nothing from any type, with the types.

    A share of several small types may come from some of them only, which is
    as it should be.
    """
    asked: defaultdict[str, list[PlaceType]] = defaultdict(list)
    for place_type, amount in amounts.items():
        asked[amount].append(place_type)
    return [
        (amount, types)
        for amount, types in asked.items()
        if not any(counts[t] for t in types)
    ]


def check_missing(
    missing: Missing,
    topology: Topology,
    empty: Collection[int],
    supercell: tuple[int, int, int],
    endless: Collection[int] = (),
) -> None:
    """Check that something can be taken out and that something stays.

    Raises
    ------
    SelectionError
        If not. If no node would stay, its choices name more ``cells``.
    """
    for i in missing.linkers:
        if i in endless:
            raise SelectionError(
                f"Slot {i} of {topology.name} is a part of a rod or sheet. "
                "Take out one of the nodes that it lies on, and all of it goes."
            )
        if i in empty:
            raise SelectionError(
                f"Slot {i} of {topology.name} has no linker that could be "
                "taken out. Put one on its edge type, or leave the slot as "
                "it is."
            )
    n = len(missing.nodes)
    if n == len(topology.node_indices):
        axis = _axis_to_others(topology, endless)
        a, b, c = (m * (1 + (k == axis)) for k, m in enumerate(supercell))
        every = "the only node" if n == 1 else f"all {n} nodes"
        raise SelectionError(
            f"This takes out {every} of {topology.name}, so nothing would be "
            f"left. Use a larger cell, such as {a}x{b}x{c}, in which "
            "other nodes stay.",
            {"cells": [a, b, c]},
        )


def _axis_to_others(topology: Topology, endless: Collection[int]) -> int:
    """Return the axis along which a cell twice as long has other nodes."""
    if topology.periodicity == 1:
        return 2
    if topology.periodicity == 2:
        return 0
    n = topology.n_slots
    nodes = topology.node_indices.tolist()
    for axis in range(3):
        larger = topology * [1 + (k == axis) for k in range(3)]
        # Copies of the cell follow one after the other.
        copies = [*endless, *(i + n for i in endless)]
        if len(whole_rods(larger, copies, nodes)) < 2 * len(nodes):
            return axis
    return 0


def take_out(
    bbs: Sequence[Block | None],
    topology: Topology,
    missing: Missing,
    cap: str | BuildingBlock,
    metal_cap: str | BuildingBlock | None = None,
) -> list[Block | None]:
    """Return the blocks by slot without those that are missing.

    Raises
    ------
    SelectionError
        If the caps have no room, or a removed node has no linkers.
    """
    try:
        nodes, linkers = [*missing.nodes], [*missing.linkers]
        for place_type, slots in missing.drawn.items():
            (nodes if is_node_type(place_type) else linkers).extend(slots)
        left: list[Block | None]
        left = remove_linkers(topology, bbs, linkers, cap, metal_cap)
        if nodes:
            left = remove_nodes(topology, left, nodes, cap, metal_cap)
        return left
    except ValueError as error:
        raise SelectionError(f"This cannot be taken out. {error}.") from error


def check_cap(reference: str, block: Block) -> BuildingBlock:
    """Return a block that is to be a cap after checking it.

    Raises
    ------
    SelectionError
        If it does not have one connection point with an atom behind it.
    """
    n = block.n_connection_points
    match block:
        case BuildingBlock() if n == 1:
            cap = block
        case BuildingBlock() | PeriodicBlock():
            raise SelectionError(
                f"{reference} has {n} connection points, but a cap needs "
                "exactly 1."
            )
    if cap.open_ends.size:
        raise SelectionError(
            f"{reference} cannot be a cap, as none of its atoms is bonded to "
            "its connection point."
        )
    return cap
