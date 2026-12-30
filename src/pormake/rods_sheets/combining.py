"""Combine orientations of the blocks and joints between them over a whole net.

The nodes are added one by one, and only the best partial combinations are kept. What
comes out are starts for :mod:`~pormake.rods_sheets.refinement`.
"""

import itertools
from collections.abc import Sequence
from itertools import product
from typing import NamedTuple, NoReturn

import numpy as np
from numpy.typing import NDArray

from ..blocks.periodic_block import nearest
from .block_net import PeriodicBuildError
from .copies import distinct
from .layouts import Start, lay, make_cell
from .overlays import SAME_MISFIT
from .pairings import Side, find_joints
from .parallel_task import Edge, ParallelTask, grow
from .periodic_joints import Joint, Link, ranked
from .shared import JointKey

# Combinations of orientations kept during the search, and refined after it.
# In 114 builds with database linkers, a search that was four times wider found
# nothing better.
BEAM_WIDTH = 300
N_REFINED = 48
# Pairings of connection points tried per edge and pair of orientations.
MAX_JOINTS = 4


class _State(NamedTuple):
    """A choice of a pose for every node and a joint for every edge.

    ``n_mirrored`` counts the blocks that are mirror images.
    """

    poses: dict[int, int]
    joints: dict[int, Joint]
    cost: float
    n_mirrored: int


class _Growth(NamedTuple):
    """A state with one more node, whose costs are known."""

    state: _State
    pose: int
    joints: tuple[Joint, ...]
    cost: float
    n_mirrored: int

    def changes(self, k: int) -> int:
        """Number of changed elements or surroundings in the partial net."""
        return sum(j.changes[k] for j in self.state.joints.values()) + sum(
            j.changes[k] for j in self.joints
        )


def search(task: ParallelTask, crosswise: bool = False) -> list[Start]:
    """Return the most promising combinations of poses and joints.

    Nodes are added one by one, each next to one that is already placed,
    and only the best partial combinations are kept.

    Parameters
    ----------
    task : ParallelTask
        The net and its blocks.
    crosswise : bool, optional
        Whether linkers that may turn about their bonds are laid at right
        angles to their preferred orientation.
    """
    states = [_State({}, {}, 0.0, 0)]
    for node, edges in grow(task):
        grown = _grow_states(task, states, node, edges, crosswise)
        if not grown:
            _raise_unpaired(task, edges)
        # Among equals, blocks as they are come before mirror images.
        best = ranked(
            grown,
            (lambda each: each.cost, SAME_MISFIT),
            (lambda each: each.changes(0), 0),
            (lambda each: each.changes(1), 0),
            (lambda each: each.n_mirrored, 0),
        )[:BEAM_WIDTH]
        states = [
            _State(
                {**each.state.poses, node: each.pose},
                each.state.joints
                | {
                    edge.slot: joint
                    for edge, joint in zip(edges, each.joints, strict=True)
                },
                each.cost,
                each.n_mirrored,
            )
            for each in best
        ]

    closed = ranked(
        [_close(task, state) for state in states],
        (lambda each: each.score, SAME_MISFIT),
        (lambda each: each.changes[0], 0),
        (lambda each: each.changes[1], 0),
    )
    # The net and the blocks have symmetries, so most combinations are
    # copies of others, which must not take the place of different ones.
    return distinct(task, (each.placed(task) for each in closed), N_REFINED)


def _grow_states(
    task: ParallelTask,
    states: list[_State],
    node: int,
    edges: list[Edge],
    crosswise: bool,
) -> list[_Growth]:
    """Return all ways to add a node, except for those that are too costly.

    Every edge leads from the node to itself or to one that has its pose.
    """
    poses = range(len(task.poses[node]))
    mirrored = [np.linalg.det(p.matrix) < 0 for p in task.poses[node]]

    def ends(edge: Edge, state: _State, pose: int) -> tuple[int, int]:
        """Return the poses of the two nodes of an edge."""
        one, two = (pose if i == node else state.poses[i] for i in edge.nodes)
        return one, two

    tables = [
        _join(
            task,
            edge,
            sorted({ends(edge, *each) for each in product(states, poses)}),
            crosswise,
        )
        for edge in edges
    ]
    costs = [
        {
            pair: np.array([j.cost for j in joints])
            for pair, joints in own.items()
        }
        for own in tables
    ]
    # First the costs alone: there may be millions, and few of them are kept.
    choices = list(product(states, poses))
    totals = []
    for state, pose in choices:
        total = np.array([state.cost])
        for edge, own_costs in zip(edges, costs, strict=True):
            total = np.add.outer(total, own_costs[ends(edge, state, pose)])
        totals.append(total.ravel())
    task.check_time()
    together = np.concatenate(totals)
    starts = np.cumsum([0, *map(len, totals)])
    kept = np.arange(len(together))
    if len(kept) > BEAM_WIDTH:
        last = np.partition(together, BEAM_WIDTH)[BEAM_WIDTH]
        kept = np.flatnonzero(together <= last + SAME_MISFIT)
    grown = []
    for k in kept.tolist():
        number = int(np.searchsorted(starts, k, side="right")) - 1
        state, pose = choices[number]
        options = [
            table[ends(edge, state, pose)]
            for edge, table in zip(edges, tables, strict=True)
        ]
        which = np.unravel_index(k - starts[number], [*map(len, options), 1])
        grown.append(
            _Growth(
                state,
                pose,
                tuple(
                    option[one]
                    for option, one in zip(options, which, strict=False)
                ),
                float(together[k]),
                state.n_mirrored + mirrored[pose],
            )
        )
    return grown


def _join(
    task: ParallelTask,
    edge: Edge,
    pairs: Sequence[tuple[int, int]],
    crosswise: bool,
) -> dict[tuple[int, int], list[Joint]]:
    """Return the best joints of an edge for pairs of poses, given by index."""
    i, j = edge.nodes
    start, end = edge.ends
    turns = task.turns
    keys = [
        JointKey(
            kinds=(turns[i].kind, turns[j].kind),
            poses=pair,
            ends=(turns[i].order[start], turns[j].order[end]),
            linker=id(task.linker_bbs[edge.slot]),
            crosswise=crosswise,
        )
        for pair in pairs
    ]

    def find(missing: Sequence[JointKey]) -> list[list[Joint]]:
        """Work them out."""
        found = find_joints(
            [Side(pose.sites, pose.ports[start]) for pose in task.poses[i]],
            [Side(pose.sites, pose.ports[end]) for pose in task.poses[j]],
            [key.poses for key in missing],
            task.linkers[edge.slot],
            task.lattice,
            crosswise,
            task.check_time,
        )
        return [joints[:MAX_JOINTS] for joints in found]

    options = dict(zip(pairs, task.shared.joints(keys, find), strict=True))
    counts = task.topology.atoms.arrays.get("pormake_linkers")
    if counts is not None:
        # The two ends must already agree to form a joint. Filter the
        # choices on this edge without changing shared joints of other edges.
        required = int(counts[edge.slot]) * task.linkers[edge.slot].size
        poses = task.poses[i]
        for pair in pairs:
            if len(poses[pair[0]].ports[start]) != required:
                options[pair] = []
    return options


def _raise_unpaired(task: ParallelTask, edges: list[Edge]) -> NoReturn:
    """Report why no joint was found on any of some edges."""
    for edge in edges:
        i, j = edge.nodes
        counts = [
            sorted({len(pose.ports[end]) for pose in task.poses[node]})
            for node, end in zip(edge.nodes, edge.ends, strict=True)
        ]
        size = 2 * task.linkers[edge.slot].size
        if counts[0] != counts[1] or any(
            n % (size // 2) for n in counts[0] + counts[1]
        ):
            raise PeriodicBuildError(
                f"edge slot {edge.slot} joins {task.blocks[i].name} "
                f"(node slot {i}), which has {counts[0]} connection "
                f"points per {_period_text(task)} on this side, to "
                f"{task.blocks[j].name} (node slot {j}) with {counts[1]}; "
                f"a linker with {size} connection points needs equal "
                f"multiples of {size // 2}"
            )
    required = task.topology.atoms.arrays.get("pormake_linkers")
    if required is not None:
        slots = {edge.slot: int(required[edge.slot]) for edge in edges}
        raise PeriodicBuildError(
            f"No arrangement fits the linker counts per period on edge slots {slots}. "
            "Check the connection points of the rods or sheets and the linkers."
        )
    names = [task.linker_bbs[edge.slot] for edge in edges]
    raise PeriodicBuildError(
        "no arrangement pairs up all connection points on the edge slots "
        f"{[edge.slot for edge in edges]} with the linkers {names}; the "
        f"distances between the connection points of {names[-1]} do not "
        "occur in the blocks"
    )


def _period_text(task: ParallelTask) -> str:
    """Return the size of the common period for messages."""
    return (
        " x ".join(f"{v:.2f}" for v in np.linalg.norm(task.lattice, axis=1))
        + " angstrom"
    )


class _Closed(NamedTuple):
    """A state whose cell is known, but where nothing was placed yet.

    Attributes
    ----------
    poses : dict of int
        Those of the state.
    positions : numpy.ndarray of shape (n, 3)
        Where the nodes are.
    cell : numpy.ndarray of shape (3, 3)
        The unit cell.
    links : dict
        The links of every edge slot.
    score : float
        See :class:`~pormake.rods_sheets.layouts.Layout`.
    """

    poses: dict[int, int]
    positions: NDArray[np.float64]
    cell: NDArray[np.float64]
    links: dict[int, list[Link]]
    score: float
    changes: tuple[int, int]

    def placed(self, task: ParallelTask) -> Start:
        """Return the start of a refinement."""
        angles = np.zeros(len(task.nodes))
        there = lay(
            task, self.poses, angles, self.positions, self.cell, self.links
        )
        return Start(
            there.cell,
            there.matrices,
            there.positions,
            there.links,
            score=self.score,
            poses=self.poses,
        )


def _close(task: ParallelTask, state: _State) -> _Closed:
    """Fit positions and cell to the displacements across all edges.

    Displacements are known up to a period of the blocks. The free
    vectors of the cell absorb this on some edges; on all others, the
    period has to be chosen such that the net closes.

    """
    inverse = np.linalg.pinv(task.lattice)
    # Follow the net from node to node, without wrapping into the cell.
    positions = {task.nodes[0]: np.zeros(3)}
    cells = {task.nodes[0]: np.zeros(3, dtype=int)}
    loops: list[Edge] = []
    remaining = list(task.edges)
    while remaining:
        for edge in list(remaining):
            i, j = edge.nodes
            joint = state.joints[edge.slot]
            if i in positions and j in positions:
                loops.append(edge)
            elif i in positions:
                positions[j] = positions[i] + joint.displacement
                cells[j] = cells[i] + edge.image
            elif j in positions:
                positions[i] = positions[j] - joint.displacement
                cells[i] = cells[j] - edge.image
            else:
                continue
            remaining.remove(edge)

    def crossing(edge: Edge) -> NDArray[np.int64]:
        """Return the free cell vectors an edge crosses."""
        i, j = edge.nodes
        return (edge.image + cells[i] - cells[j])[task.net_axes]

    # Cell vectors follow from as many loops as there are vectors.
    best = min(
        (
            chosen
            for chosen in itertools.combinations(loops, len(task.net_axes))
            if _volume([crossing(edge) for edge in chosen]) > 0
        ),
        key=lambda chosen: _volume([crossing(edge) for edge in chosen]),
    )
    vectors = np.linalg.solve(
        np.array([crossing(edge) for edge in best], dtype=float),
        np.array(
            [
                state.joints[edge.slot].displacement
                - positions[edge.nodes[1]]
                + positions[edge.nodes[0]]
                for edge in best
            ]
        ),
    )

    links: dict[int, list[Link]] = {}
    equations, wanted = [], []
    n_free = len(task.nodes) - 1
    for edge in task.edges:
        i, j = edge.nodes
        joint = state.joints[edge.slot]
        actual = positions[j] + crossing(edge) @ vectors - positions[i]
        shift = nearest((joint.displacement - actual) @ inverse)
        links[edge.slot] = [link.moved(shift) for link in joint.links]
        wanted.append(joint.displacement - shift @ task.lattice)
        row = np.zeros(n_free + len(task.net_axes))
        for node, sign in ((i, -1.0), (j, 1.0)):
            if node != task.nodes[0]:
                row[task.nodes.index(node) - 1] += sign
        row[n_free:] = edge.image[task.net_axes]
        equations.append(row)
    rows, displacements = np.array(equations), np.array(wanted)
    solution = np.linalg.lstsq(rows, displacements, rcond=None)[0]
    misfit = np.sum((rows @ solution - displacements) ** 2)
    return _Closed(
        state.poses,
        np.vstack([np.zeros(3), solution[:n_free]]),
        make_cell(task, solution[n_free:]),
        links,
        state.cost + float(misfit),
        (
            sum(j.changes[0] for j in state.joints.values()),
            sum(j.changes[1] for j in state.joints.values()),
        ),
    )


def _volume(vectors: Sequence[NDArray[np.int64]]) -> int:
    """Return the volume spanned by integer vectors, as an integer."""
    volume: float = np.linalg.det(np.array(vectors))
    return abs(round(volume))
