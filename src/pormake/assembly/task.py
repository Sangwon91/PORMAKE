"""What a build on one net is given, and what stays the same while it runs."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.partners import PARTNERS
from ..nets.topology import Topology
from .bond_partners import Point, points_of
from .edge_ends import Blocks, EdgeEnds, resolve_edge_ends
from .locator import Locator
from .scaler import Scaler


@dataclass(frozen=True)
class Options:
    """How to build, whatever the net and the blocks are.

    Attributes
    ----------
    locator : Locator
        Lays blocks on slots.
    scaler : Scaler
        Fits the cell and the nodes to the sizes of the blocks.
    gap : float
        Distance between layers or rods.
    accuracy : int
        Euler-angle grid resolution of the locator.
    optimize : bool
        Whether to choose the orientations and the twists of the blocks.
        Otherwise the locator decides alone.
    may_settle : bool
        Whether the blocks may move together with the cell in the end.
    keeps_given_hands : bool
        Whether the orientations are chosen without the mirror images of blocks
        whose permutation is given.
    """

    locator: Locator
    scaler: Scaler
    gap: float
    accuracy: int
    optimize: bool
    may_settle: bool
    keeps_given_hands: bool


@dataclass(frozen=True)
class Task:
    """Blocks that are to be put on one net.

    Attributes
    ----------
    topology : Topology
        The net before scaling.
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Building blocks by slot, as they were given.
    permutations : list
        Connection-point permutations of the linkers by slot, ``None`` for nodes
        and empty edges.
    given : dict
        Permutations by slot that must be kept.
    gains : dict
        Maps the ``id`` of every node block to the RMSD that its mirror image has to
        save, see :func:`~pormake.assembly.fits.mirror_gain`.
    options : Options
        How to build.
    """

    topology: Topology
    edges: list[EdgeEnds]
    bbs: list[BuildingBlock | None]
    permutations: list[NDArray[np.int64] | None]
    given: dict[int, NDArray[np.int64]]
    gains: dict[int, float]
    options: Options

    @cached_property
    def points(self) -> dict[int, list[Point]]:
        """The ends of bonds in slot order if any block records its cuts."""
        blocks = {id(b): b for b in self.bbs if b is not None}
        if not any(PARTNERS in b.atoms.arrays for b in blocks.values()):
            return {}
        points = {key: points_of(b) for key, b in blocks.items()}
        return {
            i: points[id(b)] for i, b in enumerate(self.bbs) if b is not None
        }


def make_task(
    topology: Topology,
    bbs: list[BuildingBlock | None],
    given: dict[int, NDArray[np.int64]],
    gains: dict[int, float],
    options: Options,
) -> Task:
    """Return the task for a net, see :class:`Task` for the arguments."""
    edges = resolve_edge_ends(topology)
    permutations: list[NDArray[np.int64] | None] = [None] * topology.n_slots
    for edge in edges:
        permutations[edge.slot] = _order_linker(topology, edge, bbs, given)
    return Task(topology, edges, bbs, permutations, given, gains, options)


def _order_linker(
    topology: Topology,
    edge: EdgeEnds,
    bbs: Blocks,
    given: dict[int, NDArray[np.int64]],
) -> NDArray[np.int64] | None:
    """Return which end of a linker goes to which end of its edge.

    By default the first connection point goes to the node of lower type.
    """
    if edge.slot in given:
        return given[edge.slot]
    if bbs[edge.slot] is None:
        return None
    first, second = (topology.node_types[i] for i in edge.nodes)
    return np.array([0, 1] if first <= second else [1, 0])
