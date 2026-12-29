"""Draw blocks of a finished framework at random, by what they are called.

:func:`~pormake.assembly.defects.remove_blocks` takes them out. Chance works as in
:mod:`~pormake.assembly.draws`, which chooses blocks before a net is built on.
"""

import random
import re
from collections.abc import Collection, Mapping, Sequence
from itertools import chain

import numpy as np

from ..platform.input_checks import check_type
from .draws import Drawn, count_wanted, in_a_row
from .edge_ends import read_slots
from .framework import Framework
from .owners import blocks_of
from .whole_framework import Whole


def draw_blocks(
    framework: Framework,
    amounts: Mapping[str, int | str],
    *,
    seed: int = 1,
    without: Collection[int] = (),
) -> list[int]:
    """Draw blocks of a finished framework at random and return their slots.

    For example, a tenth of the linkers of a crystal is left out::

        framework = pm.make_supercell(pm.decompose("MOF-5.cif").build(), (2, 2, 2))
        slots = pm.draw_blocks(framework, {"linker1": "10%"})
        framework = pm.remove_blocks(framework, slots)

    Random selection works as in :func:`~pormake.assembly.draws.draw_linkers`:
    the same seed selects the same slots, and block names with the same
    requested fraction are sampled together as one pool. A rod or sheet counts
    as one block, and multiple linkers on one edge count as one block as well.
    Node blocks are drawn first; linkers attached to drawn nodes are excluded
    from subsequent linker draws so only remaining linkers are eligible. At
    least one node is always kept; any candidate that would leave no nodes is
    skipped in favor of the next candidate.

    Parameters
    ----------
    framework : Framework
        The whole framework, see :func:`~pormake.assembly.defects.remove_blocks`.
    amounts : dict of str to int or str
        How many blocks to draw, such as ``3`` or ``"10%"``, by name. This can
        be an entry of ``framework.info["units"]`` in a rebuilt decomposed
        crystal (where ``"linker1"`` matches both ``"linker1a"`` and
        ``"linker1b"``), or any building-block name. If fewer matching blocks
        are available, all available ones are drawn.
    seed : int, optional
        Random seed; the same seed reproduces the same selection, and a
        different seed produces a different one.
    without : collection of int, optional
        Slots to exclude from selection. Already missing blocks are always
        excluded.

    Returns
    -------
    list of int
        Selected slot indices in ascending order, including every period of any
        selected rod or sheet.

    Raises
    ------
    ValueError
        If a name or excluded slot is unknown, an amount is neither a
        non-negative integer nor a percentage up to 100%, or it is not
        known which atoms belong to which slot.
    """
    return draw_among_blocks(
        framework, amounts, seed=seed, without=without
    ).slots


def draw_among_blocks(
    framework: Framework,
    amounts: Mapping[str, int | str],
    *,
    seed: int,
    without: Collection[int] = (),
) -> Drawn[str]:
    """Draw blocks and tell from how many, see :func:`draw_blocks`."""
    whole = Whole(framework)
    check_type(amounts, Mapping, 'a dictionary such as {"N16": 1} as amounts')
    net = whole.net
    nodes = set(net.node_indices.tolist())
    lots: dict[int, float] = {}
    for indices in (net.node_indices, net.edge_indices):
        # Like this, the same linkers are drawn as by `draw_linkers`.
        chance = random.Random(seed)
        lots |= {i: chance.random() for i in indices.tolist()}

    left = read_slots(net, without)
    never = {*left, *np.flatnonzero(whole.is_stand_in).tolist()}
    units = [
        unit for unit in _blocks_in_one_piece(whole) if never.isdisjoint(unit)
    ]
    named = _sort_by_name(framework, amounts, units)
    # Those with a node among them take others along.
    first = [
        name
        for name, own in named.items()
        if not nodes.isdisjoint(chain.from_iterable(own))
    ]
    drawn: dict[str, list[list[int]]] = {name: [] for name in amounts}
    counts_of: dict[str, int] = {}
    removed: set[int] = set()
    for names in (first, [name for name in named if name not in first]):
        pools = {
            name: [unit for unit in named[name] if removed.isdisjoint(unit)]
            for name in names
        }
        counts_of |= {name: len(pool) for name, pool in pools.items()}
        asked = {name: amounts[name] for name in names}
        wanted = count_wanted(asked, pools, lots, "blocks")
        for name, unit in in_a_row(pools, lots):
            after = removed | whole.spread(unit)
            if (
                wanted[name] > 0
                and removed.isdisjoint(unit)
                and not nodes <= after | never.difference(left)
            ):
                wanted[name] -= 1
                removed = after
                drawn[name].append(unit)
    return Drawn(drawn, counts_of)


def _blocks_in_one_piece(whole: Whole) -> list[list[int]]:
    """Return the slots of every block; a rod or sheet has one for each period."""
    endless = [sorted(periods) for periods in whole.rods_and_sheets()]
    seen = set(chain.from_iterable(endless))
    located = whole.framework.info["located_bbs"]
    return endless + [
        [slot]
        for slot, entry in enumerate(located)
        if slot not in seen and blocks_of(entry)
    ]


def names_on(framework: Framework) -> list[list[str]]:
    """Return what the block on each slot is called, the most exact name first.

    A missing block keeps its names. A unit of a crystal has its own, that of its
    building block, and that of all units that are bonded alike, such as ``"linker1"``
    for ``"linker1a"``.
    """
    located = framework.info["located_bbs"]
    units: Sequence[str | Sequence[str] | None]
    units = framework.info.get("units") or [None] * len(located)
    names = []
    for entry, unit in zip(located, units, strict=True):
        own = _names_of(unit)
        blocks = [(bb.replaces or bb).name for bb in blocks_of(entry)]
        families = [re.sub(r"(?<=[0-9])[a-z]+$", "", name) for name in own]
        names.append(list(dict.fromkeys([*own, *blocks, *families])))
    return names


def _names_of(unit: str | Sequence[str] | None) -> list[str]:
    """Return the names on one slot, where several linkers can lie."""
    match unit:
        case None:
            return []
        case str():
            return [unit]
        case Sequence():
            return [*unit]


def _sort_by_name(
    framework: Framework, names: Collection[str], units: list[list[int]]
) -> dict[str, list[list[int]]]:
    """Return the blocks of each name. None belongs to two."""
    names_of = names_on(framework)
    known = dict.fromkeys(chain.from_iterable(names_of))
    for name in names:
        if name not in known:
            raise ValueError(
                f"There is no block {name!r} in this framework; available "
                f"blocks are {', '.join(sorted(known))}"
            )
    named: dict[str, list[list[int]]] = {name: [] for name in names}
    for unit in units:
        for name in names_of[unit[0]]:
            if name in named:
                named[name].append(unit)
                break
    return named
