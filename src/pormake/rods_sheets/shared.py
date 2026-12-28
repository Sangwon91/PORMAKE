"""Work out only once what nodes and edges that look alike have in common.

Copies of a node in a larger cell have the same block, and neighbors in the same
directions. So their blocks can be turned in the same ways, and joined in the same ways.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..blocks.periodic_block import PeriodicBlock
from ..platform.ase_values import partner_key
from .periodic_joints import Joint
from .poses import Orientation, find_orientations

# Unit vectors to neighbors that agree this well are the same.
_SAME_DIRECTION = 1e-6


@dataclass(frozen=True)
class Turns:
    """The ways to turn the block of a node.

    Attributes
    ----------
    kind : int
        Nodes with equal numbers have the same orientations in the same order.
    order : tuple of int
        For every edge end at the node, the number that the same neighbor has at the
        first node of this kind.
    orientations : list of Orientation
    """

    kind: int
    order: tuple[int, ...]
    orientations: list[Orientation]


class JointKey(NamedTuple):
    """What decides in which ways an edge can be joined.

    The kinds of its nodes, how each block is turned, the number of the neighbor at
    either node, and the linker. ``linker`` is the ``id`` of the block, which stays the
    same as long as the user's list of blocks is there. ``crosswise`` says how it lies.
    """

    kinds: tuple[int, int]
    poses: tuple[int, int]
    ends: tuple[int, int]
    linker: int
    crosswise: bool


class _Known(NamedTuple):
    """The first node of a kind."""

    block: bytes
    directions: NDArray[np.float64]
    orientations: list[Orientation]


class Shared:
    """What is known about the nodes and edges of a net with its blocks.

    The nets of one search share it: that in the cell as it is, in the smallest and in
    larger ones. All of them have the same common period and may mirror the same blocks.
    """

    def __init__(self) -> None:
        """Start with nothing."""
        self._known: list[_Known] = []
        self._joints: dict[JointKey, list[Joint]] = {}

    def turns(
        self,
        block: PeriodicBlock,
        directions: NDArray[np.float64],
        *,
        mirror: bool,
        slot: int,
        check: Callable[[], None],
    ) -> Turns:
        """Return the orientations of a block that serve its edges.

        See :func:`~pormake.rods_sheets.poses.find_orientations`.
        """
        units = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        content = b"".join(
            np.asarray(part).tobytes()
            for part in (
                block.atoms.numbers,
                block.atoms.positions,
                block.lattice,
                block.bonds,
                mirror,
            )
        )
        content += partner_key(block.atoms)
        for kind, known in enumerate(self._known):
            order = _match(units, known.directions)
            if known.block == content and order is not None:
                orientations = [
                    replace(each, ports=tuple(each.ports[k] for k in order))
                    for each in known.orientations
                ]
                return Turns(kind, order, orientations)
        orientations = find_orientations(
            block, directions, mirror=mirror, slot=slot, check=check
        )
        self._known.append(_Known(content, units, orientations))
        return Turns(
            len(self._known) - 1, tuple(range(len(units))), orientations
        )

    def joints(
        self,
        keys: Sequence[JointKey],
        find: Callable[[Sequence[JointKey]], list[list[Joint]]],
    ) -> list[list[Joint]]:
        """Return the joints for some keys, which ``find`` works out the first time."""
        missing = [key for key in keys if key not in self._joints]
        if missing:
            self._joints.update(zip(missing, find(missing), strict=True))
        return [self._joints[key] for key in keys]


def _match(
    units: NDArray[np.float64], known: NDArray[np.float64]
) -> tuple[int, ...] | None:
    """Return the known neighbor for each one, None if there are others."""
    if units.shape != known.shape:
        return None
    apart = np.linalg.norm(units[:, np.newaxis] - known, axis=2)
    is_same = apart < _SAME_DIRECTION
    # Two edges in the same direction could be exchanged, and so are not compared.
    if (is_same.sum(axis=0) != 1).any() or (is_same.sum(axis=1) != 1).any():
        return None
    return tuple(np.argmax(is_same, axis=1).tolist())
