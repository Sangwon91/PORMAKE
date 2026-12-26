"""Measure how well the bonds between blocks and linkers fit."""

import itertools

import numpy as np

from .block_net import MAX_BEND, MAX_GAP, Junction, PeriodicBuildError
from .placed_blocks import find_ends, layers_of


def measure(task, solution, located=None):
    """Return a junction for each side of every new bond.

    With the placed blocks, those at open ends are left out.
    """
    junctions = []
    for edge in task.edges:
        linker = task.linkers[edge.slot]
        measured = []
        for link, targets, matrix, shift in solution.links[edge.slot]:
            own = linker.sites.ordered(link.order).moved(matrix, shift)
            points, directions = own.points, own.directions
            if task.linker_bbs[edge.slot] is None:
                # Each block faces the other one.
                points = targets.points[::-1]
                directions = targets.directions[::-1]
            gaps = np.linalg.norm(points - targets.points, axis=1)
            misses = np.linalg.norm(directions + targets.directions, axis=1)
            bends = np.degrees(2 * np.arcsin(np.clip(misses / 2, 0, 1)))
            measured.append((gaps, bends, _twist_angles(linker, own, targets)))
        for step, n in itertools.product(
            range(len(task.steps)), range(len(measured))
        ):
            junctions += _junctions(
                task, edge, n, step, solution, located, measured[n]
            )
    return junctions


def _junctions(task, edge, n, step, solution, located, measured):
    """Return the junctions of one linker, given how well they fit."""
    link, targets, _, _ = solution.links[edge.slot][n]
    q = task.linkers[edge.slot].size
    is_bond = np.ones(2 * q, dtype=bool)
    if located is not None:
        (own, _), (others, _, _) = find_ends(
            task, edge, n, step, solution, located
        )
        is_bond = (own >= 0) & (others >= 0)
    points = link.first + link.second
    junctions = []
    for k in np.flatnonzero(is_bond).tolist():
        node, layer = edge.nodes[k // q], 0
        block = task.blocks[node] if located is None else located[node]
        atom = int(block.connection_point_indices[points[k]])
        if located is not None:
            place = targets.points[k] + task.steps[step] @ task.lattice
            place = place - (k // q) * edge.image @ solution.cell
            [layer] = layers_of(task, block, [atom], [place])
        gap, bend, twist = (float(values[k]) for values in measured)
        junctions.append(
            Junction(
                edge=task.slots[edge.slot, step],
                node=task.slots[node, int(layer)],
                connection_point=atom,
                gap=gap,
                bend=bend,
                twist=twist,
            )
        )
    return junctions


def is_joined(junctions):
    """Return whether all joints fit well enough to be bonds."""
    return all(j.gap <= MAX_GAP and j.bend <= MAX_BEND for j in junctions)


def refuse(task, solution):
    """Report the joint that is farthest from being a bond."""
    worst = max(
        measure(task, solution),
        key=lambda j: max(j.gap / MAX_GAP, j.bend / MAX_BEND),
    )
    linker = task.linker_bbs[worst.edge]
    raise PeriodicBuildError(
        f"the blocks do not fit together on {task.topology.name}: at "
        f"best, connection point {worst.connection_point} of "
        f"{task.blocks[worst.node].name} (node slot {worst.node}) is "
        f"{worst.gap:.2f} angstrom away from its partner and bent by "
        f"{worst.bend:.0f} degrees on edge slot {worst.edge} "
        f"({'no linker' if linker is None else linker.name}); the "
        f"limits are {MAX_GAP} angstrom and {MAX_BEND:.0f} degrees"
    )


def _twist_angles(linker, own, targets):
    """Return the angle in degrees between the planes at each joint."""
    facing = own.normals
    if linker.is_straight and not linker.has_planes:
        facing = targets.normals[::-1]
    angles = []
    for normal, other, axis in zip(
        targets.normals, facing, own.directions, strict=True
    ):
        # Compare the planes along the joint: drop what lies along its axis.
        one = normal - (normal @ axis) * axis
        two = other - (other @ axis) * axis
        norms = np.linalg.norm(one) * np.linalg.norm(two)
        angles.append(
            np.degrees(np.arccos(np.clip(abs(one @ two) / norms, 0.0, 1.0)))
            if norms > 0.1
            else np.nan
        )
    return angles
