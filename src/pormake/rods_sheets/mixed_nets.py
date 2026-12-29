"""Build frameworks from nets that hold rods, sheets and finite blocks together.

Two kinds of nets say what is joined to what:

- **A layer or chain**, as for parallel rods or sheets alone, with finite blocks on
  some of its nodes. Nothing is said about places along the rods. How many finite
  blocks there are per period follows from the connection points of the rods.
- **A net that repeats in three directions**, whose nodes are points of extension. A rod
  lies on a strand, i.e. on nodes and the edges between them that go on without end,
  and a sheet on a layer of the net. They may run in different directions.

Both are turned into the same thing: blocks, the ways to turn each of them, and the
bonds that they must have (:class:`~pormake.rods_sheets.wiring.Puzzle`). The best ways
to wire them are worked out by :func:`~pormake.rods_sheets.block_net.solve`, and what
fits is turned into frameworks. A net that was repeated is built in its smallest cell
first.
"""

import math
from collections.abc import Callable, Sequence

from ..assembly.capping import find_stand_ins
from ..assembly.contacts import CLASH_FRACTION
from ..assembly.framework import Framework
from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.repeats import repeat
from ..nets.topology import Topology
from .along_rods import AlongBlocks
from .block_net import PeriodicBuildError
from .given_time import time_limit
from .on_strands import OnStrands
from .rod_neighbors import match_rods
from .small_net import SmallNet
from .strand_choices import StrandChoice, find_strands, list_strands

__all__ = [
    "StrandChoice",
    "build_on_net",
    "find_strands",
    "is_mixed",
    "list_strands",
    "try_groups",
]


def is_mixed(topology: Topology, bbs: Sequence[Block | None]) -> bool:
    """Tell whether a net needs what this module does.

    Parameters
    ----------
    topology : Topology
    bbs : list
        Block of every slot, or ``None``.

    Returns
    -------
    bool
        ``False`` for a layer or chain with rods or sheets on all its nodes, if every
        linker has as many connection points on one side as on the other.
    """
    endless = [
        isinstance(bbs[i], PeriodicBlock)
        for i in topology.node_indices.tolist()
    ]
    if topology.periodicity == 3:
        return any(endless)
    linkers = [bbs[e] for e in topology.edge_indices.tolist()]
    is_uneven = any(
        linker is not None and linker.n_connection_points % 2
        for linker in linkers
    )
    return any(endless) and (is_uneven or not all(endless))


def build_on_net(
    topology: Topology,
    bbs: Sequence[Block | None],
    *,
    mirror: bool | None = None,
    wrap: bool = True,
    seconds: float | None = None,
) -> list[Framework]:
    """Return all frameworks that are found for a net with rods or sheets.

    Parameters
    ----------
    topology, bbs, mirror, wrap, seconds
        See :meth:`~pormake.rods_sheets.periodic_builder.PeriodicBuilder.build_all`.

    Returns
    -------
    list of Framework
        Those without overlapping atoms first, then by how well the blocks fit.

    Raises
    ------
    PeriodicBuildError
        If the blocks do not suit the net or do not fit together.
    """
    bbs, stand_ins = find_stand_ins(bbs)
    check = time_limit(seconds)
    errors: list[PeriodicBuildError] = []
    found = None
    whole = SmallNet.of(topology, bbs, smallest=False)
    small = SmallNet.of(topology, bbs, smallest=True)
    nets = (small, whole) if small.n_cells > whole.n_cells else (small,)
    for net in nets:
        kind = OnStrands if topology.periodicity == 3 else AlongBlocks
        try:
            found = kind(net, bbs, mirror, check).arrangements()
        except PeriodicBuildError as reason:
            check()
            errors.append(reason)
            continue
        if found[0].solution.min_contact >= CLASH_FRACTION or net is nets[-1]:
            break
        # Atoms overlap in the smallest cell, and may find room in a larger one.
    if found is None:
        # The whole cell is the one the user supplied. A rod can have
        # the right number of arms there but too many in the smaller cell.
        raise errors[-1]
    return [each.framework(topology, stand_ins, wrap) for each in found]


def try_groups(
    topology: Topology,
    bbs: Sequence[Block | None],
    mirror: bool | None,
    wrap: bool,
    max_atoms: int,
    check: Callable[[], None],
) -> list[Framework]:
    """After refusal, look for groups of matching bonds on parallel rods."""
    if topology.periodicity != 2:
        return []
    blocks, stand_ins = find_stand_ins(bbs)
    nodes = [blocks[i] for i in topology.node_indices.tolist()]
    if None in nodes or not any(isinstance(b, PeriodicBlock) for b in nodes):
        return []
    cells = [(1, 1, 1)]
    if is_mixed(topology, blocks) and max_atoms > 0:
        cells.extend([(2, 1, 1), (1, 2, 1)])
    trials = [(repeats, False) for repeats in cells]
    trials.extend((repeats, True) for repeats in cells)
    if len(cells) > 1:
        trials.append(((2, 2, 1), True))
    for repeats, refine in trials:
        n = math.prod(repeats)
        check()
        larger = topology if n == 1 else topology * repeats
        net = SmallNet.of(larger, blocks * n, smallest=False)
        try:
            task = AlongBlocks(net, blocks * n, mirror, check)
        except PeriodicBuildError:
            return []
        for found in match_rods(task, refine=refine, alternating=n == 4):
            count = sum(
                b.n_atoms - b.n_connection_points
                for b in found.solution.net.blocks
            )
            if n > 1 and count * net.n_cells > max_atoms:
                continue
            missing = repeat(stand_ins, topology.n_slots, n)
            framework = found.framework(larger, missing, wrap)
            framework.info["supercell"] = repeats
            return [framework]
    return []
