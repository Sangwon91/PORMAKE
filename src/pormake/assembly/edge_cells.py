"""Put linkers into the same unit cell as the edges of the net.

A crystal does not change if a linker is placed on the same edge of another unit
cell. In a larger cell, though, the slot of the linker would be next to other nodes
than the net says, and with a node the wrong linkers would be taken out.
"""

import itertools
from collections import defaultdict
from collections.abc import Iterable, Sequence
from functools import cached_property
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from .owners import Placed, blocks_of

# The places of a block and of its slot differ by less than this (angstrom).
SAME_PLACE = 0.7
# Two linkers of one edge are joined where their connection points are this close
# (angstrom). Only points that no node is joined to are compared.
JOINED = 1.0


class Joint(Protocol):
    """Where the block on a node is joined to what lies on an edge."""

    @property
    def edge(self) -> int:
        """int: The slot of the edge."""
        ...

    @property
    def node(self) -> int:
        """int: The slot of the node."""
        ...

    @property
    def connection_point(self) -> int:
        """int: The index of the connection point in the block on the node."""
        ...

    @property
    def copy(self) -> int:
        """int: Which block on the node it is, if the slot holds several."""
        ...


class _Net:
    """The slots of a net and the blocks in them, in fractions of the cell."""

    def __init__(self, net: Topology, located: Sequence[Placed]) -> None:
        """Remember where the slots are."""
        self.net = net
        self.located = located
        self.cell = cell_of(net.atoms)
        self.inverse = np.linalg.inv(self.cell)
        self.slots = net.atoms.positions @ self.inverse

    @cached_property
    def _lattices(self) -> dict[int, NDArray[np.float64]]:
        """Dict: The periods of the rod or sheet in every slot with one."""
        return {
            slot: block.lattice
            for slot, entry in enumerate(self.located)
            for block in blocks_of(entry)
            if isinstance(block, PeriodicBlock)
        }

    def points(self, block: Block) -> NDArray[np.float64]:
        """Return the connection points, of the missing linker in case of caps."""
        whole = block if block.replaces is None else block.replaces
        points: NDArray[np.float64] = whole.connection_points @ self.inverse
        return points

    def closest(
        self, points: NDArray[np.float64], place: NDArray[np.float64]
    ) -> tuple[int, NDArray[np.int64], float]:
        """Find the point that is closest to a place in any unit cell.

        Returns
        -------
        (int, numpy.ndarray of int, float)
            Its number, the cell in which the place is next to it, and how far
            apart they are (angstrom).
        """
        ways = points - place
        steps = np.rint(ways)
        apart = np.linalg.norm((ways - steps) @ self.cell, axis=1)
        k = int(apart.argmin())
        return k, steps[k].astype(int), float(apart[k])

    def place(self, joint: Joint) -> NDArray[np.float64]:
        """Return the place of the connection point of a node."""
        block = blocks_of(self.located[joint.node])[joint.copy]
        place: NDArray[np.float64] = (
            block.atoms.positions[joint.connection_point] @ self.inverse
        )
        return place

    def has_end(self, edge: int, node: int, step: NDArray[np.int64]) -> bool:
        """Return whether an edge leads to the block on a node in some cell.

        Every period of a rod or sheet will do.
        """
        lattice = self._lattices.get(node)
        for end in self.net.neighbor_list[edge]:
            if lattice is None and end.index != node:
                continue
            away = (self.slots[node] + step - self.slots[edge]) @ self.cell
            away = away - end.distance_vector
            if lattice is not None:
                along = np.linalg.lstsq(lattice.T, away, rcond=None)[0]
                away = away - along @ lattice
            if np.linalg.norm(away) < SAME_PLACE:
                return True
        return False

    def best_step(
        self,
        edge: int,
        place: NDArray[np.float64],
        ends: Sequence[tuple[int, NDArray[np.int64]]],
    ) -> NDArray[np.int64]:
        """Return by how many cells something has to be moved to lie on an edge.

        Parameters
        ----------
        edge : int
        place : numpy.ndarray of shape (3,)
            About where it is.
        ends : list of (int, numpy.ndarray of int)
            The nodes that it is joined to, and in which cells.
        """
        guess = np.rint(self.slots[edge] - place).astype(int)
        steps = guess + np.array([*itertools.product((0, -1, 1), repeat=3)])
        away = (place + steps - self.slots[edge]) @ self.cell
        steps = steps[np.argsort(np.linalg.norm(away, axis=1), kind="stable")]
        best, most = steps[0], -1
        for step in steps:
            n = sum(
                self.has_end(edge, node, cell + step) for node, cell in ends
            )
            if n > most:
                best, most = step, n
            if n == len(ends):
                break
        return best


def cells_of_nodes(
    net: Topology, located: Sequence[Placed], joints: Iterable[Joint]
) -> list[NDArray[np.int64]]:
    """Return the unit cell of the node at every joint, as seen from its edge.

    Parameters
    ----------
    net : Topology
        The net in its final geometry.
    located : list
        What was placed into every slot, after :func:`on_their_edges`.
    joints : iterable of Joint
    """
    slots, joints = _Net(net, located), [*joints]
    places = [slots.place(joint) for joint in joints]
    cells = [np.zeros(3, dtype=int) for _ in joints]
    direct = defaultdict(list)
    for k, (joint, place) in enumerate(zip(joints, places, strict=True)):
        if blocks := blocks_of(located[joint.edge]):
            points = np.vstack([slots.points(block) for block in blocks])
            cells[k] = slots.closest(points, place)[1]
        else:
            direct[joint.edge].append(k)
    for edge, left in direct.items():
        # Two nodes meet at every bond, so the cell of one gives that of the other.
        while left:
            one = left.pop(0)
            ends = [(joints[one].node, cells[one])]
            cells[one] = slots.best_step(edge, places[one], ends)
            if left:
                points = np.array([places[k] for k in left])
                other, step, _ = slots.closest(points, places[one])
                cells[left.pop(other)] = cells[one] - step
    return cells


def on_their_edges(
    net: Topology, located: Sequence[Placed], joints: Iterable[Joint]
) -> list[Placed]:
    """Move every linker by whole cells to the edge of the net that it lies on.

    Parameters
    ----------
    net : Topology
        The net in its final geometry.
    located : list
        What was placed into every slot. Nothing of it is modified.
    joints : iterable of Joint
        Where the blocks on nodes are joined to the linkers.
    """
    slots = _Net(net, located)
    at_edge = defaultdict(list)
    for joint in joints:
        at_edge[joint.edge].append(joint)
    placed = list(located)
    for edge in net.edge_indices.tolist():
        entry = located[edge]
        if not (blocks := blocks_of(entry)):
            continue
        points = [slots.points(block) for block in blocks]
        numbers = np.repeat(np.arange(len(points)), [len(p) for p in points])
        is_free = np.ones(len(numbers), dtype=bool)
        ends_of = defaultdict(list)
        for joint in at_edge[edge]:
            point, cell, _ = slots.closest(
                np.vstack(points), slots.place(joint)
            )
            is_free[point] = False
            ends_of[int(numbers[point])].append((joint.node, cell))
        free = [p[is_free[numbers == k]] for k, p in enumerate(points)]
        steps = np.zeros((len(blocks), 3), dtype=int)
        for chain in _chains(slots, free):
            for k, step in chain.items():
                steps[k] = step
            ends = [
                (node, cell + steps[k])
                for k in chain
                for node, cell in ends_of[k]
            ]
            middle = np.vstack([points[k] + steps[k] for k in chain])
            move = slots.best_step(edge, middle.mean(axis=0), ends)
            steps[[*chain]] += move
        moved = tuple(
            _moved(block, step @ slots.cell) if step.any() else block
            for block, step in zip(blocks, steps, strict=True)
        )
        placed[edge] = moved if isinstance(entry, tuple) else moved[0]
    return placed


def _chains(
    slots: _Net, points: Sequence[NDArray[np.float64]]
) -> list[dict[int, NDArray[np.int64]]]:
    """Find the linkers that are joined to each other from end to end.

    Parameters
    ----------
    slots : _Net
    points : list of numpy.ndarray
        The connection points of every linker that no node is joined to.

    Returns
    -------
    list of dict
        For each chain the numbers of its linkers, and the cells from which they
        are taken in one piece.
    """
    left = [*range(len(points))]
    chains = []
    while left:
        chain = {left.pop(0): np.zeros(3, dtype=int)}
        waiting = [*chain]
        while waiting:
            one = waiting.pop()
            for other in tuple(left):
                if not len(points[one]) or not len(points[other]):
                    continue
                step, apart = min(
                    (slots.closest(points[one], p)[1:] for p in points[other]),
                    key=lambda found: found[1],
                )
                if apart < JOINED:
                    chain[other] = chain[one] + step
                    left.remove(other)
                    waiting.append(other)
        chains.append(chain)
    return chains


def _moved(block: Block, shift: NDArray[np.float64]) -> Block:
    """Return a copy of a block, and of the one that it replaces, elsewhere."""
    match block:
        case BuildingBlock():
            return _move(block, shift)
        case PeriodicBlock():
            return _move(block, shift)


def _move[Kind: (BuildingBlock, PeriodicBlock)](
    block: Kind, shift: NDArray[np.float64]
) -> Kind:
    """Do the same for a block of a known kind."""
    copy, original = block.transformed(np.eye(3), shift), block.replaces
    if original is not None:
        copy.replaces = _move(original, shift)
    return copy
