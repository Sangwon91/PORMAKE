"""Leave linkers and clusters out of a structure, as real ones have it.

What is left out is chosen by the numbers of the slots, or as a number or a
share of the linkers of one type, drawn at random. The functions that do it
are those of :mod:`pormake.capping`.
"""

import random
import re
from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from itertools import chain
from typing import NamedTuple

from ase.data import chemical_symbols

from ..building_block import BuildingBlock
from ..capping import remove_linkers, remove_nodes
from ..topology import Topology
from .blocks import Block, short_name
from .messages import SelectionError
from .nets import EdgeType

#: The elements that can be a cap. For the others no radius is known.
ELEMENTS = chemical_symbols[1:97]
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
        the type or the class of their edges.
    seed : int
        Another one draws other linkers. The same one draws the same.
    cap : str
        What the neighbors get instead: the symbol of an element, or the
        reference of a block with one connection point.
    """

    slots: tuple[int, ...] = ()
    drawn: Mapping[EdgeType | int, str] = field(default_factory=dict)
    seed: int = 1
    cap: str = "H"

    def __bool__(self) -> bool:
        """Tell whether anything is left out."""
        return bool(self.slots or self.drawn)

    @property
    def cap_block(self) -> str:
        """str: The reference of the cap, or an empty one for an element."""
        return "" if not self or self.cap in ELEMENTS else self.cap

    def describe(self) -> str:
        """Return a few words for the name of the structure."""
        amounts = [str(len(self.slots))] if self.slots else []
        amounts += [
            self.drawn[t].replace("%", "pct")
            for t in sorted(self.drawn, key=str)
        ]
        words = f"{'-'.join(amounts)}-missing"
        if self.drawn and self.seed != 1:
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
        How many linkers there were to draw from.
    beside : list of int
        Edges that lose their linker together with a node.
    """

    nodes: list[int]
    linkers: list[int]
    drawn: dict[EdgeType | int, list[int]]
    pools: dict[EdgeType | int, int]
    beside: list[int]

    @property
    def slots(self) -> set[int]:
        """set of int: All of them."""
        return {*self.nodes, *self.linkers, *self.beside}.union(
            *self.drawn.values()
        )


def parse_amount(text: str) -> str:
    """Read a number such as ``"3"`` or a share such as ``"12.5%"``."""
    if re.fullmatch(r"[1-9][0-9]{0,4}", text) or (
        re.fullmatch(r"[0-9]{1,3}(\.[0-9]{1,3})?%", text)
        and 0 < float(text[:-1]) <= 100
    ):
        return text
    raise SelectionError(
        f"{text!r} is no number of linkers, such as 3, and no share of them, "
        "such as 10%."
    )


def count_drawn(amount: str, n: int) -> int:
    """Return how many of ``n`` linkers an amount stands for."""
    if amount.endswith("%"):
        return round(n * float(amount[:-1]) / 100)
    return min(int(amount), n)


def find_missing(
    defects: Defects, topology: Topology, empty: Collection[int]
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
    beside = {n.index for i in nodes for n in topology.neighbor_list[i]}
    drawn, pools = {}, {}
    taken = {*slots, *beside, *empty}
    edges = edges_by_type(topology)
    for edge_type, amount in defects.drawn.items():
        pool = [i for i in edges.get(edge_type, []) if i not in taken]
        chance = random.Random(defects.seed)
        # Python promises the same sequence for random() alone, not for
        # sample(). A larger share contains the smaller ones.
        pool.sort(key=lambda i: chance.random())
        drawn[edge_type] = sorted(pool[: count_drawn(amount, len(pool))])
        pools[edge_type] = len(pool)
    return Missing(
        nodes,
        [i for i in slots if not is_node[i]],
        drawn,
        pools,
        sorted(beside),
    )


def edges_by_type(topology: Topology) -> dict[EdgeType | int, list[int]]:
    """Return the slots of the edges of every type and of every class."""
    pairs = topology.edge_types.tolist()
    classes = topology.node_types.tolist()
    edges = defaultdict(list)
    for i in topology.edge_indices.tolist():
        edges[tuple(pairs[i])].append(i)
        edges[classes[i]].append(i)
    return edges


def check_missing(
    missing: Missing,
    topology: Topology,
    empty: Collection[int],
    supercell: tuple[int, int, int],
) -> None:
    """Check that something can be taken out and that something stays.

    Raises
    ------
    SelectionError
        If not. If no node would stay, its choices name more ``cells``.
    """
    for i in missing.linkers:
        if i in empty:
            raise SelectionError(
                f"Slot {i} of {topology.name} has no linker that could be "
                "taken out. Put one on its edge type, or leave the slot as "
                "it is."
            )
    n = len(missing.nodes)
    if n == len(topology.node_indices):
        a, b, c = supercell
        every = "the only node" if n == 1 else f"all {n} nodes"
        raise SelectionError(
            f"This takes out {every} of {topology.name}, so nothing would be "
            f"left. Use a larger cell, such as {2 * a}x{b}x{c}, in which "
            "other nodes stay.",
            {"cells": [2 * a, b, c]},
        )


def take_out(
    bbs: list,
    topology: Topology,
    missing: Missing,
    cap: str | BuildingBlock,
) -> list:
    """Return the blocks by slot without those that are missing.

    Raises
    ------
    SelectionError
        If the caps have no room, or a removed node has no linkers.
    """
    try:
        linkers = [*missing.linkers, *chain(*missing.drawn.values())]
        bbs = remove_linkers(topology, bbs, linkers, cap)
        if missing.nodes:
            bbs = remove_nodes(topology, bbs, missing.nodes, cap)
        return bbs
    except ValueError as error:
        raise SelectionError(f"This cannot be taken out. {error}.") from error


def check_cap(reference: str, block: Block) -> None:
    """Check a block that is to be a cap.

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
