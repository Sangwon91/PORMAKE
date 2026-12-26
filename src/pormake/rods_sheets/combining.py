"""Combine orientations of the blocks and joints between them over a whole net.

The nodes are added one by one, and only the best partial combinations are kept. What
comes out are starts for :mod:`~pormake.rods_sheets.refinement`.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NoReturn

import numpy as np
from numpy.typing import NDArray

from ..blocks.periodic_block import nearest
from .block_net import PeriodicBuildError
from .copies import distinct
from .layouts import Start, lay, make_cell
from .parallel_task import Edge, ParallelTask, grow
from .periodic_joints import SAME_MISFIT, Joint, Link, find_joints, ranked
from .shared import JointKey

# Combinations of orientations kept during the search, and refined after it.
# In 114 builds with database linkers, a search that was four times wider found
# nothing better.
BEAM_WIDTH = 300
N_REFINED = 48
# Pairings of connection points tried per edge and pair of orientations.
MAX_JOINTS = 4


@dataclass(frozen=True)
class _State:
    """A choice of a pose for every node and a joint for every edge."""

    poses: dict[int, int]
    joints: dict[int, Joint]
    cost: float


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
    turns, all_poses = task.turns, task.poses
    mirrored = {
        i: [np.linalg.det(pose.matrix) < 0 for pose in poses]
        for i, poses in all_poses.items()
    }

    def joints(edge: Edge, pose: int, other_pose: int) -> list[Joint]:
        """Return the joints of an edge for two poses, given by index."""
        task.check_time()
        i, j = edge.nodes
        start, end = edge.ends
        one, two = all_poses[i][pose], all_poses[j][other_pose]
        key = JointKey(
            kinds=(turns[i].kind, turns[j].kind),
            poses=(pose, other_pose),
            ends=(turns[i].order[start], turns[j].order[end]),
            linker=id(task.linker_bbs[edge.slot]),
            crosswise=crosswise,
        )

        def find() -> list[Joint]:
            """Work them out."""
            return find_joints(
                one.sites,
                one.ports[start],
                two.sites,
                two.ports[end],
                task.linkers[edge.slot],
                task.lattice,
                crosswise,
                task.check_time,
            )[:MAX_JOINTS]

        return task.shared.joints(key, find)

    states = [_State({}, {}, 0.0)]
    for node, edges in grow(task):
        grown = []
        for state, pose in itertools.product(
            states, range(len(all_poses[node]))
        ):
            poses = {**state.poses, node: pose}
            options = [
                joints(edge, *(poses[i] for i in edge.nodes)) for edge in edges
            ]
            for chosen in itertools.product(*options):
                cost = state.cost + sum(joint.cost for joint in chosen)
                slots = (edge.slot for edge in edges)
                grown.append(
                    _State(
                        poses,
                        state.joints | dict(zip(slots, chosen, strict=True)),
                        cost,
                    )
                )
        if not grown:
            _raise_unpaired(task, edges)
        # Among equals, blocks as they are come before mirror images.
        states = ranked(
            grown,
            (lambda state: state.cost, SAME_MISFIT),
            (
                lambda state: sum(
                    mirrored[i][pose] for i, pose in state.poses.items()
                ),
                0,
            ),
        )[:BEAM_WIDTH]

    starts = ranked(
        [_close(task, state) for state in states],
        (lambda start: start.score, SAME_MISFIT),
    )
    # The net and the blocks have symmetries, so most combinations are
    # copies of others, which must not take the place of different ones.
    return distinct(task, starts, N_REFINED)


def _raise_unpaired(task: ParallelTask, edges: list[Edge]) -> NoReturn:
    """Report why no joint was found on any of some edges."""
    for edge in edges:
        i, j = edge.nodes
        counts = [
            sorted({len(pose.ports[end]) for pose in task.poses[node]})
            for node, end in zip(edge.nodes, edge.ends, strict=True)
        ]
        linker = task.linker_bbs[edge.slot]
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
    names = [task.linker_bbs[edge.slot] for edge in edges]
    raise PeriodicBuildError(
        "no arrangement pairs up all connection points on the edge slots "
        f"{[edge.slot for edge in edges]} with the linkers {names}; the "
        f"distances between the connection points of {linker} do not "
        "occur in the blocks"
    )


def _period_text(task: ParallelTask) -> str:
    """Return the size of the common period for messages."""
    return (
        " x ".join(f"{v:.2f}" for v in np.linalg.norm(task.lattice, axis=1))
        + " angstrom"
    )


def _close(task: ParallelTask, state: _State) -> Start:
    """Fit positions and cell to the displacements across all edges.

    Displacements are known up to a period of the blocks. The free
    vectors of the cell absorb this on some edges; on all others, the
    period has to be chosen such that the net closes.

    Returns
    -------
    Start
        The start of a refinement.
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
    placed = lay(
        task,
        state.poses,
        np.zeros(len(task.nodes)),
        np.vstack([np.zeros(3), solution[:n_free]]),
        make_cell(task, solution[n_free:]),
        links,
    )
    return Start(
        placed.cell,
        placed.matrices,
        placed.positions,
        placed.links,
        score=state.cost + misfit,
        poses=state.poses,
    )


def _volume(vectors: Sequence[NDArray[np.int64]]) -> int:
    """Return the volume spanned by integer vectors, as an integer."""
    volume: float = np.linalg.det(np.array(vectors))
    return abs(round(volume))
