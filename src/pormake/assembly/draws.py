"""Draw linkers at random, to leave them out of a structure.

Real frameworks lack some linkers, and nobody knows which ones.
:func:`draw_linkers` chooses them, and :func:`pormake.assembly.capping.remove_linkers`
takes them out.
"""

import random
import re
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from fractions import Fraction

from ..nets.topology import Topology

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

    For example, a tenth of the linkers between nodes of type 0 is left out::

        linkers = pm.draw_linkers(topology, {(0, 0): "10%"})
        bbs = pm.remove_linkers(topology, bbs, linkers)

    Every linker gets a number by chance, which depends on nothing but the
    seed and its slot. The lowest numbers of each type are drawn. So the draws
    of two types have nothing to do with each other, and neither the order of
    the types nor other types change which linkers come first.

    Types with the same share are drawn from as one: 25% of four types with
    six linkers each are six linkers, not four times 25% of six, rounded. Each
    type gives its share, rounded up or down. Where that leaves a choice,
    those with the largest remainder give one more, and among equal ones
    chance decides.

    Parameters
    ----------
    topology : Topology
        The net.
    amounts : dict of tuple or int to int or str
        How many linkers to draw, such as ``3`` or ``"10%"``, by the type or
        the class of their edges, see :func:`linkers_by_type`. If there are
        fewer, all are drawn.
    seed : int, optional
        Another one draws other linkers. The same one draws the same.
    without : collection of int, optional
        Slots that have no linker, or whose linker is not to be drawn.

    Returns
    -------
    list of int
        Slots for :func:`pormake.assembly.capping.remove_linkers`, in rising order.

    Raises
    ------
    ValueError
        If an amount is neither a whole number nor a share up to 100%.
    """
    chance = random.Random(seed)
    # Python promises the same sequence for random() alone, not for sample().
    lots = {i: chance.random() for i in topology.edge_indices.tolist()}
    linkers = linkers_by_type(topology, amounts, without)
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


def _read_amount(amount: int | str) -> tuple[Fraction, bool]:
    """Return a number, or a share as a part of 1, and which one it is."""
    text = str(amount)
    if re.fullmatch(r"[0-9]+", text):
        return Fraction(text), False
    if re.fullmatch(r"[0-9]+(\.[0-9]+)?%", text):
        share = Fraction(text[:-1]) / 100
        if share <= 1:
            return share, True
    raise ValueError(
        f"{amount!r} is no number of linkers, such as 3, and no share of "
        "them, such as '10%'"
    )


def _draw_share(
    share: Fraction, groups: list[list[int]], lots: Mapping[int, float]
) -> list[int]:
    """Draw a share of all linkers from groups that are sorted by lot."""
    counts = [int(share * len(group)) for group in groups]
    n_left = round(share * sum(map(len, groups))) - sum(counts)

    def precedence(k: int) -> tuple[Fraction, float]:
        remainder = share * len(groups[k]) - counts[k]
        return -remainder, lots[groups[k][counts[k]]]

    # A type that gives all of its linkers has none to add.
    able = [k for k, group in enumerate(groups) if counts[k] < len(group)]
    for k in sorted(able, key=precedence)[:n_left]:
        counts[k] += 1
    return [
        i for group, n in zip(groups, counts, strict=True) for i in group[:n]
    ]
