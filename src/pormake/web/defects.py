"""Leave linkers and clusters out of a structure, as real ones have it.

What is left out is chosen by the numbers of the slots, or as a number or a
share of the linkers of one type, drawn at random. The functions that do it
are those of :mod:`pormake.assembly.capping`.
"""

import re
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import NamedTuple

from ..assembly.capping import remove_linkers, remove_nodes, whole_rods
from ..assembly.draws import draw_linkers, linkers_by_type
from ..blocks.building_block import BuildingBlock
from ..blocks.single_atoms import ELEMENTS
from ..nets.topology import Topology
from .blocks import Block, short_name
from .messages import SelectionError
from .nets import EdgeType, format_edge_type

MAX_SEED = 999_999


@dataclass(frozen=True)
class Defects:
    """What is left out of a structure.

    Attributes
    ----------
    slots : tuple of int
        Slots that lose their block. A node takes its linkers along.
    drawn : dict of tuple or int to str
        How many linkers to draw at random, such as ``"3"`` or ``"10%"``, by
        the type or the class of their edges, as
        :func:`pormake.assembly.draws.draw_linkers` takes them.
    seed : int
        Another one draws other linkers. The same one draws the same.
    cap : str
        What the neighbors get instead: the symbol of an element, or the
        reference of a block with one connection point.
    idle : collection of str
        Amounts too small to draw anything, which the name leaves out. They
        are known only with the net, see :attr:`Missing.idle`.
    """

    slots: tuple[int, ...] = ()
    drawn: Mapping[EdgeType | int, str] = field(default_factory=dict)
    seed: int = 1
    cap: str = "H"
    idle: Collection[str] = ()

    def __bool__(self) -> bool:
        """Tell whether anything is left out."""
        return bool(self.slots or self.drawn)

    @property
    def cap_block(self) -> str:
        """str: The reference of the cap, or an empty one for an element."""
        return "" if not self or self.cap in ELEMENTS else self.cap

    def describe(self) -> str:
        """Return a few words for the name of the structure.

        They are empty if nothing is left out. A share that several types
        have in common stands there once.
        """
        drawn = [
            self.drawn[t]
            for t in sorted(self.drawn, key=str)
            if self.drawn[t] not in self.idle
        ]
        shares = dict.fromkeys(a for a in drawn if a.endswith("%"))
        amounts = [
            *([str(len(self.slots))] if self.slots else []),
            *(a for a in drawn if a not in shares),
            *(a.replace("%", "pct") for a in shares),
        ]
        if not amounts:
            return ""
        words = f"{'-'.join(amounts)}-missing"
        if drawn and self.seed != 1:
            words += f"-seed-{self.seed}"
        if self.cap != "H":
            words += f"-{short_name(self.cap)}-caps"
        return words


class Missing(NamedTuple):
    """The slots that stay without their block.

    Attributes
    ----------
    nodes, linkers : list of int
        Those that were chosen by their numbers.
    drawn : dict of tuple or int to list of int
        Those that chance chose, by type or class.
    pools : dict of tuple or int to int
        How many linkers there were to draw from. None counts twice.
    beside : list of int
        Edges that lose their linker together with a node.
    idle : dict of str to list of tuple or int
        Amounts that draw nothing, with the types they were asked of.
    """

    nodes: list[int]
    linkers: list[int]
    drawn: dict[EdgeType | int, list[int]]
    pools: dict[EdgeType | int, int]
    beside: list[int]
    idle: dict[str, list[EdgeType | int]]

    @property
    def slots(self) -> set[int]:
        """set of int: All of them."""
        return {*self.nodes, *self.linkers, *self.beside}.union(
            *self.drawn.values()
        )

    @property
    def notes(self) -> list[str]:
        """list of str: What was asked for and takes nothing out."""
        notes = []
        for amount, types in self.idle.items():
            n = sum(self.pools[t] for t in types)
            if n:
                linkers = f"{n} linker{'s' if n > 1 else ''}"
                notes.append(
                    f"{amount} of {linkers} is less than one, so chance takes "
                    "none out. Ask for more, or use a larger cell."
                )
            else:
                names = ", ".join(map(format_edge_type, types))
                notes.append(
                    f"Edge type {names} has no linker left that chance could "
                    "take out."
                )
        return notes


def parse_amount(text: str) -> str:
    """Read a number such as ``"3"`` or a share such as ``"12.5%"``."""
    if re.fullmatch(r"[1-9][0-9]{0,4}", text) or (
        re.fullmatch(r"[0-9]{1,3}(\.[0-9]{1,3})?%", text)
        and 0 < float(text[:-1]) <= 100
    ):
        # The same share is always the same text.
        return f"{float(text[:-1]):g}%" if text.endswith("%") else text
    raise SelectionError(
        f"{text!r} is no number of linkers, such as 3, and no share of them, "
        "such as 10%."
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
    beside = {n.index for i in nodes for n in topology.neighbor_list[i]}
    taken = {*slots, *beside, *empty, *strand_edges(topology, endless)}
    pools = linkers_by_type(topology, defects.drawn, taken)
    lost = set(
        draw_linkers(topology, defects.drawn, seed=defects.seed, without=taken)
    )
    drawn = {t: [i for i in pool if i in lost] for t, pool in pools.items()}
    return Missing(
        nodes,
        [i for i in slots if not is_node[i]],
        drawn,
        {t: len(pool) for t, pool in pools.items()},
        sorted(beside),
        _find_idle(defects.drawn, drawn),
    )


def strand_edges(topology: Topology, endless: Collection[int]) -> list[int]:
    """Return the edges among the slots of rods and sheets."""
    return [i for i in sorted(endless) if topology.node_types[i] < 0]


def _find_idle(
    amounts: Mapping[EdgeType | int, str],
    drawn: Mapping[EdgeType | int, list[int]],
) -> dict[str, list[EdgeType | int]]:
    """Return the amounts that draw nothing from any type, with the types.

    A share of several small types may come from some of them only, which is
    as it should be.
    """
    asked: defaultdict[str, list[EdgeType | int]] = defaultdict(list)
    for edge_type, amount in amounts.items():
        asked[amount].append(edge_type)
    return {
        amount: types
        for amount, types in asked.items()
        if not any(drawn[t] for t in types)
    }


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
) -> list[Block | None]:
    """Return the blocks by slot without those that are missing.

    Raises
    ------
    SelectionError
        If the caps have no room, or a removed node has no linkers.
    """
    try:
        linkers = [*missing.linkers, *chain(*missing.drawn.values())]
        left: list[Block | None] = remove_linkers(topology, bbs, linkers, cap)
        if missing.nodes:
            left = remove_nodes(topology, left, missing.nodes, cap)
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
    if not isinstance(block, BuildingBlock) or n != 1:
        raise SelectionError(
            f"{reference} has {n} connection points, but a cap needs exactly 1."
        )
    if block.open_ends.size:
        raise SelectionError(
            f"{reference} cannot be a cap, as none of its atoms is bonded to "
            "its connection point."
        )
    return block
