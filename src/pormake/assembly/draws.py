"""Draw linkers and nodes at random, to leave them out of a structure.

Real frameworks lack some of them, and nobody knows which ones.
:func:`draw_linkers` and :func:`draw_nodes` choose them before a net is built on, and
:func:`~pormake.assembly.capping.remove_linkers` and
:func:`~pormake.assembly.capping.remove_nodes` take them out. For finished frameworks,
there is :mod:`~pormake.assembly.framework_draws`.
"""

import random
import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain

from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.topology import Topology, check_topology
from ..platform.input_checks import check_type
from .capping import find_refusal, is_gone, whole_rods
from .edge_ends import check_slots, filled, read_slots

#: Two node types, or the class of symmetry of the edges, a negative number.
LinkerType = tuple[int, int] | int


def linkers_by_type(
    topology: Topology,
    types: Iterable[LinkerType],
    without: Collection[int] = (),
) -> dict[LinkerType, list[int]]:
    """Return the slots of the linkers that can be drawn of every type.

    No linker belongs to two types. If a class is among ``types``, its linkers
    count for the class and no longer for the type that it is a part of.

    Parameters
    ----------
    topology : Topology
        The net.
    types : iterable of tuple or int
        Types of edges, such as ``(0, 1)``, and classes of edges that are
        equal by symmetry, such as ``-2``.
    without : collection of int, optional
        Slots that have no linker, or whose linker is not to be drawn.
    """
    pairs = topology.edge_types.tolist()
    classes = topology.node_types.tolist()
    without = set(without)
    linkers: dict[LinkerType, list[int]] = {
        edge_type: [] for edge_type in types
    }
    for i in topology.edge_indices.tolist():
        edge_type = classes[i] if classes[i] in linkers else tuple(pairs[i])
        if edge_type in linkers and i not in without:
            linkers[edge_type].append(i)
    return linkers


def draw_linkers(
    topology: Topology,
    amounts: Mapping[LinkerType, int | str],
    *,
    seed: int = 1,
    without: Collection[int] = (),
) -> list[int]:
    """Draw linkers at random and return their slots.

    Every linker is assigned a random number determined solely by ``seed`` and
    its slot index, and the slots with the lowest numbers of each type are
    selected. Draws for different types are independent, so neither type
    ordering nor other types affect which linkers are selected first.

    Types with the same requested percentage are pooled: 25% across four types
    of six linkers each yields six linkers total, not four times 25% of six
    rounded separately. Each type contributes its share rounded up or down;
    where a choice remains, types with the largest remainder contribute one
    more, with ties broken randomly.

    Parameters
    ----------
    topology : Topology
        The net.
    amounts : dict of tuple or int to int or str
        How many linkers to draw, such as ``3`` or ``"10%"``, by the type or
        the class of their edges, see :func:`linkers_by_type`. If there are
        fewer, all are drawn.
    seed : int, optional
        Random seed; the same seed reproduces the same selection, and a
        different seed selects different linkers.
    without : collection of int, optional
        Slots that have no linker or should be excluded from selection.

    Returns
    -------
    list of int
        Slot indices for :func:`pormake.assembly.capping.remove_linkers`, in
        ascending order.

    Raises
    ------
    ValueError
        If the net lacks a requested type or an excluded slot, or an amount
        is neither a whole number nor a share up to 100%.

    Examples
    --------
    A quarter of the linkers between nodes of type 0, which
    :func:`~pormake.assembly.capping.remove_linkers` can then take out:

    >>> import pormake as pm
    >>> net = pm.Database().get_topo("pcu") * 2
    >>> pm.draw_linkers(net, {(0, 0): "25%"})
    [1, 11, 13, 18, 26, 27]
    """
    check_topology(topology)
    check_type(
        amounts, Mapping, 'a dictionary such as {(0, 0): "25%"} as amounts'
    )
    _refuse_unknown(amounts, _linker_types(topology), "edge", topology)
    chance = random.Random(seed)
    # Python promises the same sequence for random() alone, not for sample().
    lots = {i: chance.random() for i in topology.edge_indices.tolist()}
    linkers = linkers_by_type(topology, amounts, read_slots(topology, without))
    by_share: dict[Fraction, list[list[int]]] = defaultdict(list)
    drawn: list[int] = []
    for edge_type, amount in amounts.items():
        linkers[edge_type].sort(key=lots.__getitem__)
        number, is_share = _read_amount(amount)
        if is_share:
            by_share[number].append(linkers[edge_type])
        else:
            drawn += linkers[edge_type][: int(number)]
    for share, groups in by_share.items():
        drawn += _draw_share(share, groups, lots)
    return sorted(drawn)


def draw_nodes(
    topology: Topology,
    bbs: Sequence[Block | None],
    amounts: Mapping[int, int | str],
    *,
    seed: int = 1,
    without: Collection[int] = (),
) -> list[int]:
    """Draw nodes at random and return their slots.

    For example, a tenth of the nodes of type 0 is left out::

        nodes = pm.draw_nodes(topology, bbs, {0: "10%"})
        bbs = pm.remove_nodes(topology, bbs, nodes)

    Random selection works as in :func:`draw_linkers`. A rod or sheet counts as
    one node, and all of its periods are drawn together. At least one node is
    always left undrawn. In a net with rods or sheets, two directly bonded nodes
    (without a linker) are never both drawn, since
    :func:`~pormake.assembly.capping.remove_nodes` cannot remove both. Any
    candidate violating these rules is skipped in favor of the next candidate.

    Parameters
    ----------
    topology : Topology
        The net.
    bbs : list
        Building blocks by slot, which tell where rods, sheets and linkers are.
    amounts : dict of int to int or str
        How many nodes to draw, such as ``3`` or ``"10%"``, by node type. If
        fewer nodes can be drawn, all eligible ones are selected.
    seed : int, optional
        Random seed; the same seed reproduces the same selection, and a
        different seed selects different nodes.
    without : collection of int, optional
        Node slots to exclude from selection. Nodes already removed from ``bbs``
        are always excluded.

    Returns
    -------
    list of int
        Slot indices for :func:`~pormake.assembly.capping.remove_nodes`, in
        ascending order, including every period of any selected rod or sheet.

    Raises
    ------
    ValueError
        If the net lacks a requested type or an excluded slot, or an amount
        is neither a whole number nor a share up to 100%.
    """
    check_slots(topology, bbs)
    check_type(amounts, Mapping, "a dictionary such as {0: 2} as amounts")
    gone = [
        i for i in topology.node_indices.tolist() if is_gone(filled(bbs, i))
    ]
    return draw_among_nodes(
        topology,
        amounts,
        seed=seed,
        without=read_slots(topology, without),
        gone=gone,
        empty=[i for i in topology.edge_indices.tolist() if bbs[i] is None],
        endless=[
            i for i, bb in enumerate(bbs) if isinstance(bb, PeriodicBlock)
        ],
    ).slots


@dataclass(frozen=True)
class Drawn[Name]:
    """Blocks that chance chose, and from how many.

    Attributes
    ----------
    units : dict to list of list of int
        The slots of every block, by the type or name that was asked for. A rod or
        sheet is one block and has a slot for each of its periods.
    pools : dict to int
        How many blocks there were to draw from.
    """

    units: dict[Name, list[list[int]]]
    pools: dict[Name, int]

    @property
    def slots(self) -> list[int]:
        """list of int: All slots, in rising order."""
        units = chain.from_iterable(self.units.values())
        return sorted(chain.from_iterable(units))


def draw_among_nodes(
    topology: Topology,
    amounts: Mapping[int, int | str],
    *,
    seed: int,
    without: Collection[int],
    gone: Collection[int],
    empty: Collection[int],
    endless: Collection[int],
) -> Drawn[int]:
    """Draw nodes if only the kind of the blocks is known, see :func:`draw_nodes`.

    Parameters
    ----------
    topology, amounts, seed, without
        As for :func:`draw_nodes`.
    gone : collection of int
        Nodes that are removed anyway.
    empty : collection of int
        Edge slots without a linker.
    endless : collection of int
        The slots that hold rods and sheets.
    """
    _refuse_unknown(
        amounts, topology.unique_node_types.tolist(), "node", topology
    )
    chance = random.Random(seed)
    lots = {i: chance.random() for i in topology.node_indices.tolist()}
    types = topology.node_types.tolist()
    never = {*without, *gone}
    pools: dict[int, list[list[int]]] = {node_type: [] for node_type in amounts}
    for unit in _units_of(topology, endless):
        asked = sorted({types[i] for i in unit} & pools.keys())
        if asked and never.isdisjoint(unit):
            pools[asked[0]].append(unit)

    wanted = count_wanted(amounts, pools, lots, "nodes")
    drawn: dict[int, list[list[int]]] = {t: [] for t in pools}
    removed = set(gone)
    for node_type, unit in in_a_row(pools, lots):
        after = removed.union(unit)
        if (
            wanted[node_type] > 0
            and len(after) < len(lots)
            and not any(
                find_refusal(topology, i, after, empty, endless) for i in unit
            )
        ):
            wanted[node_type] -= 1
            removed = after
            drawn[node_type].append(unit)
    counts_of = {node_type: len(units) for node_type, units in pools.items()}
    return Drawn(drawn, counts_of)


def _linker_types(topology: Topology) -> list[LinkerType]:
    """Return the types of the edges of a net, and then their classes."""
    edges = topology.edge_indices
    pairs = {
        (first, second) for first, second in topology.edge_types[edges].tolist()
    }
    classes = set(topology.node_types[edges].tolist())
    return [*sorted(pairs), *sorted(classes, reverse=True)]


def _refuse_unknown[Name](
    asked: Iterable[Name],
    present: Collection[Name],
    what: str,
    topology: Topology,
) -> None:
    """Refuse types that a net lacks: nothing would be drawn, and nobody told."""
    for each in asked:
        if each not in present:
            names = ", ".join(map(str, present))
            raise ValueError(
                f"{topology.name} has no {what} type {each}. It has {names}"
            )


def in_a_row[Name](
    pools: Mapping[Name, list[list[int]]], lots: Mapping[int, float]
) -> list[tuple[Name, list[int]]]:
    """Return the blocks of all pools in the order in which they are drawn."""
    return sorted(
        ((name, unit) for name, units in pools.items() for unit in units),
        key=lambda entry: lots[entry[1][0]],
    )


def count_wanted[Name](
    amounts: Mapping[Name, int | str],
    pools: Mapping[Name, list[list[int]]],
    lots: Mapping[int, float],
    what: str,
) -> dict[Name, int]:
    """Return how many blocks to draw from each pool."""
    wanted: dict[Name, int] = {}
    by_share: dict[Fraction, dict[Name, list[int]]] = {}
    for name, amount in amounts.items():
        number, is_share = _read_amount(amount, what)
        if is_share:
            firsts = [unit[0] for unit in pools[name]]
            same_share = by_share.setdefault(number, {})
            same_share[name] = sorted(firsts, key=lots.__getitem__)
        else:
            wanted[name] = int(number)
    for share, same_share in by_share.items():
        counts = _count_shares(share, [*same_share.values()], lots)
        wanted.update(zip(same_share, counts, strict=True))
    return wanted


def _units_of(topology: Topology, endless: Collection[int]) -> list[list[int]]:
    """Return the slots of every node; a rod or sheet has one for each period."""
    units, seen = [], set[int]()
    for slot in topology.node_indices.tolist():
        if slot in seen:
            continue
        unit = whole_rods(topology, endless, [slot])
        seen.update(unit)
        units.append(unit)
    return units


def _read_amount(
    amount: int | str, what: str = "linkers"
) -> tuple[Fraction, bool]:
    """Return a number, or a share as a part of 1, and which one it is."""
    text = str(amount)
    if re.fullmatch(r"[0-9]+", text):
        return Fraction(text), False
    if re.fullmatch(r"[0-9]+(\.[0-9]+)?%", text):
        share = Fraction(text[:-1]) / 100
        if share <= 1:
            return share, True
    raise ValueError(
        f"{amount!r} is not a count of {what}, such as 3, or a percentage, "
        "such as '10%'"
    )


def _draw_share(
    share: Fraction, groups: list[list[int]], lots: Mapping[int, float]
) -> list[int]:
    """Draw a share of all linkers from groups that are sorted by lot."""
    counts = _count_shares(share, groups, lots)
    return [
        i for group, n in zip(groups, counts, strict=True) for i in group[:n]
    ]


def _count_shares(
    share: Fraction, groups: list[list[int]], lots: Mapping[int, float]
) -> list[int]:
    """Return how many each group gives to a share of all, see :func:`draw_linkers`."""
    counts = [int(share * len(group)) for group in groups]
    n_left = round(share * sum(map(len, groups))) - sum(counts)

    def precedence(k: int) -> tuple[Fraction, float]:
        remainder = share * len(groups[k]) - counts[k]
        return -remainder, lots[groups[k][counts[k]]]

    # A type that gives all of its linkers has none to add.
    able = [k for k, group in enumerate(groups) if counts[k] < len(group)]
    for k in sorted(able, key=precedence)[:n_left]:
        counts[k] += 1
    return counts
