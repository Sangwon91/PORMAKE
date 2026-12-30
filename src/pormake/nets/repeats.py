"""Find out how a net with its blocks repeats within its unit cell.

A net can be given in a cell that is larger than it has to be: one that was
repeated on purpose, to have room for defects, or a centered one. Then
:func:`fold` tells the smallest cell. A layer that was repeated across its
plane becomes several layers, which :func:`count_layers` finds.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from ase import Atoms
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..platform.ase_values import partner_key
from .operations import primitive_basis

if TYPE_CHECKING:
    from .topology import Topology

# Slots of a net are at the same place if their fractional coordinates agree
# this well.
SAME_SLOT = 1e-4


class _Block(Protocol):
    """What building blocks of all kinds have, which this folder must not know."""

    @property
    def atoms(self) -> Atoms: ...

    @property
    def bonds(self) -> NDArray[np.int64]: ...

    @property
    def bond_types(self) -> list[str]: ...


@dataclass(frozen=True)
class Task:
    """A net with its blocks, as far as it matters for its repetition.

    Attributes
    ----------
    slots : numpy.ndarray of int, shape (n,)
        The slots to look at, in ascending order. The other arrays have a row
        for each of them.
    positions : numpy.ndarray of shape (n, 3)
        Their fractional coordinates.
    labels : numpy.ndarray of int, shape (n,)
        Slots with equal numbers have the same block.
    edges : list of tuple
        For every edge its slot, the slots of the two nodes, and the cell of
        the second one, three whole numbers.
    """

    slots: NDArray[np.int64]
    positions: NDArray[np.float64]
    labels: NDArray[np.int64] | NDArray[np.bool_]
    edges: list[tuple[int, int, int, NDArray[np.int64]]]

    def only(self, slots: Iterable[int]) -> "Task":
        """Return the task for some of the slots, which have all their ends."""
        chosen = np.isin(self.slots, list(slots))
        kept = set(self.slots[chosen].tolist())
        return Task(
            self.slots[chosen],
            self.positions[chosen],
            self.labels[chosen],
            [edge for edge in self.edges if edge[0] in kept],
        )


@dataclass(frozen=True)
class Folding:
    """How a net follows from a smaller cell.

    Attributes
    ----------
    originals : dict
        For every slot, the first one that it is a copy of.
    cells : dict
        For every slot, the cell of the small net in which it lies, seen from
        its original: a whole number for each direction that was asked for.
    vectors : numpy.ndarray of int, shape (d, d)
        The cell vectors of the net in terms of those of the small one.
    """

    originals: dict[int, int]
    cells: dict[int, NDArray[np.int64]]
    vectors: NDArray[np.int64]


def read_edges(
    topology: "Topology",
) -> list[tuple[int, int, int, NDArray[np.int64], NDArray[np.float64]]]:
    """Return the edges of a net.

    Parameters
    ----------
    topology : Topology
        The net.

    Returns
    -------
    list of tuple
        In the order of their slots, for each its slot, the slots of the two
        nodes, the cell of the second one (three whole numbers), and the
        vector from the first to it.
    """
    positions = topology.atoms.positions
    inverse = np.linalg.inv(topology.atoms.cell.array)
    edges = []
    for e in topology.edge_indices.tolist():
        first, second = topology.neighbor_list[e]
        i, j = int(first.index), int(second.index)
        vector = second.distance_vector - first.distance_vector
        cell = np.rint((positions[i] + vector - positions[j]) @ inverse)
        edges.append((e, i, j, cell.astype(int), vector))
    return edges


def number_blocks(blocks: Iterable[_Block | None]) -> list[int]:
    """Give the same number to blocks that are equal, not only identical.

    Parameters
    ----------
    blocks : iterable of BuildingBlock, PeriodicBlock or None

    Returns
    -------
    list of int
    """
    kinds: list[_Block | None] = []
    numbers: list[int] = []
    for block in blocks:
        for number, kind in enumerate(kinds):
            if block is kind or (
                block is not None
                and kind is not None
                and _are_equal(block, kind)
            ):
                numbers.append(number)
                break
        else:
            numbers.append(len(kinds))
            kinds.append(block)
    return numbers


def slot_labels(
    topology: "Topology", bbs: Sequence[_Block | None]
) -> list[int]:
    """A translation may identify slots only if their bundle sizes agree."""
    labels = number_blocks(bbs)
    counts = topology.atoms.arrays.get("pormake_linkers")
    if counts is None:
        return labels
    kinds: dict[tuple[int, int], int] = {}
    return [
        kinds.setdefault(pair, len(kinds))
        for pair in zip(labels, counts.tolist(), strict=True)
    ]


def _are_equal(block: _Block, other: _Block) -> bool:
    """Return whether two blocks have the same atoms and bonds."""
    return (
        block.atoms == other.atoms
        and partner_key(block.atoms) == partner_key(other.atoms)
        and np.array_equal(block.bonds, other.bonds)
        and list(block.bond_types) == list(other.bond_types)
    )


def describe_repetition(
    topology: "Topology",
    labels: Sequence[int] | NDArray[np.int64] | None = None,
) -> Task:
    """Return what :func:`fold` and :func:`count_layers` need to know.

    Parameters
    ----------
    topology : Topology
        The net.
    labels : sequence of int, optional
        By slot. Slots with equal numbers have the same block. By default, all
        nodes have the same, and so have all edges.

    Returns
    -------
    Task
    """
    kinds = topology.node_types < 0 if labels is None else np.asarray(labels)
    return Task(
        np.arange(topology.n_slots),
        topology.atoms.get_scaled_positions(wrap=False),
        kinds,
        [(e, i, j, cell) for e, i, j, cell, _ in read_edges(topology)],
    )


def fold(
    task: Task, axes: list[int], *, either_way: bool = False
) -> Folding | None:
    """Find the smallest cell that a net repeats with.

    Parameters
    ----------
    task : Task
        The net.
    axes : list of int
        Cell vectors along which it may repeat within its cell.
    either_way : bool, optional
        Whether an edge may be a copy of one whose nodes are listed the other way
        round.

    Returns
    -------
    Folding or None
        None if the cell is the smallest one already.
    """
    shifts, maps = _find_shifts(task, axes, either_way)
    if len(shifts) == 1:
        return None
    basis = primitive_basis(shifts)[np.ix_(axes, axes)]
    return _folding(task, axes, maps, np.linalg.inv(basis))


def fold_by(task: Task, axes: list[int], shift: ArrayLike) -> Folding:
    """Return half of a cell, which a net repeats with if it is moved by a shift.

    Parameters
    ----------
    task : Task
        The net. Moved by ``shift``, it has to fall onto itself.
    axes : list of int
        Cell vectors in whose directions the half cell is seen.
    shift : array_like of shape (3,)
        Fractional coordinates, each 0 or 1/2, and 0 along all other cell vectors.

    Returns
    -------
    Folding

    Raises
    ------
    ValueError
        If the net does not fall onto itself.
    """
    shift = np.asarray(shift, dtype=float)
    found = _copies(task, shift, either_way=False)
    if found is None:
        raise ValueError(f"the net does not repeat itself after {shift}")
    basis = primitive_basis(np.array([np.zeros(3), shift]))
    maps = np.array([np.arange(len(task.slots)), found])
    vectors = np.linalg.inv(basis[np.ix_(axes, axes)])
    return _folding(task, axes, maps, vectors)


def count_layers(
    task: Task, axes: list[int]
) -> tuple[list[int], Folding | None]:
    """Find out how many equal layers lie above each other.

    Parameters
    ----------
    task : Task
        The net.
    axes : list of int
        Cell vectors across the layers, or across the rods for two of them.

    Returns
    -------
    list of int
        Number of copies along each of these vectors.
    Folding or None
        None if there is only one.
    """
    shifts, maps = _find_shifts(task, axes)
    counts = []
    for k in axes:
        others = np.delete(shifts, k, axis=1)
        counts.append(int((np.abs(others).max(axis=1) < SAME_SLOT).sum()))
    if len(shifts) == 1 or np.prod(counts) != len(shifts):
        return [1] * len(axes), None
    return counts, _folding(task, axes, maps, np.diag(counts))


def find_all_layers(topology: "Topology", slots: Iterable[int]) -> list[int]:
    """Return the slots of all layers that lie above some.

    A net of rods has a layer for each of their periods, and a net of sheets a
    chain for each.

    Parameters
    ----------
    topology : Topology
        The net, which repeats in one or two directions.
    slots : iterable of int
        Some of its slots.

    Returns
    -------
    list of int
        In ascending order.
    """
    slots = [int(slot) for slot in slots]
    axes = [2] if topology.periodicity == 2 else [0, 1]
    _, layers = count_layers(describe_repetition(topology), axes)
    if layers is None:
        return sorted(set(slots))
    chosen = {layers.originals[slot] for slot in slots}
    return [i for i, original in layers.originals.items() if original in chosen]


def _folding(
    task: Task,
    axes: list[int],
    maps: NDArray[np.int64],
    vectors: NDArray[np.integer | np.floating],
) -> Folding:
    """Return where every slot lies in the small cell."""
    first = np.min(maps, axis=0)
    apart = (task.positions - task.positions[first])[:, axes]
    cells = np.rint(apart @ vectors).astype(int)
    slots = task.slots.tolist()
    return Folding(
        dict(zip(slots, task.slots[first].tolist(), strict=True)),
        dict(zip(slots, cells, strict=True)),
        np.rint(vectors).astype(int),
    )


def _find_shifts(
    task: Task, axes: list[int], either_way: bool = False
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return all shifts within the cell that map a net onto itself.

    Returns
    -------
    shifts : numpy.ndarray of shape (n_shifts, 3)
        From 0 to below 1. The first one is zero.
    maps : numpy.ndarray of int, shape (n_shifts, n)
        Onto which slot each one falls, both counted in ``task.slots``.
    """
    is_edge = np.isin(task.slots, [edge[0] for edge in task.edges])
    start, *others = np.flatnonzero(~is_edge)
    shifts, maps = [np.zeros(3)], [np.arange(len(task.slots))]
    for other in others:
        shift = task.positions[other] - task.positions[start]
        across = np.delete(shift, axes)
        if np.abs(across - np.rint(across)).max(initial=0.0) > SAME_SLOT:
            continue
        shift = np.where(np.isin(range(3), axes), shift, 0.0)
        found = _copies(task, shift, either_way)
        if found is not None:
            shifts.append(shift - np.floor(shift + SAME_SLOT))
            maps.append(found)
    return np.array(shifts), np.array(maps)


def _copies(
    task: Task, shift: NDArray[np.float64], either_way: bool
) -> NDArray[np.int64] | None:
    """Return the slot onto which each one falls when all are shifted.

    Returns
    -------
    numpy.ndarray of int or None
        None if this does not map the net and its blocks onto themselves.
    """
    # A tiny negative number gives exactly 1 at first.
    tree = cKDTree(task.positions % 1.0 % 1.0, boxsize=1.0)
    found: NDArray[np.int64]
    _, found = tree.query((task.positions + shift) % 1.0 % 1.0)
    offsets = task.positions + shift - task.positions[found]
    moves = np.rint(offsets).astype(int)
    if (
        np.abs(offsets - moves).max() > SAME_SLOT
        or len(set(found.tolist())) < len(found)
        or (task.labels[found] != task.labels).any()
    ):
        return None
    places = dict(zip(task.slots.tolist(), range(len(found)), strict=True))
    ends = {places[e]: (i, j, tuple(cell)) for e, i, j, cell in task.edges}
    for e, i, j, cell in task.edges:
        first, second = places[i], places[j]
        expected = np.array(cell) + moves[second] - moves[first]
        one, other = task.slots[found[[first, second]]].tolist()
        options = [(one, other, tuple(expected.tolist()))]
        if either_way:
            options.append((other, one, tuple((-expected).tolist())))
        if ends.get(found[places[e]]) not in options:
            return None
    return found


def repeat[Value](
    by_slot: Mapping[int, Value], n_slots: int, n_cells: int
) -> dict[int, Value]:
    """Return a mapping from slots for a net that is repeated."""
    return {
        slot + n_slots * cell: value
        for cell in range(n_cells)
        for slot, value in by_slot.items()
    }
