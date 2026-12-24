"""Choose among the orientations in which a node block fits equally well.

A node block often fits its slot in several ways. The carbons of an
octahedral Zn4O(CO2)6 cluster form a regular octahedron, but its core is a
tetrahedron that can point two ways. The connection points cannot tell these
orientations apart; the neighbors can. If every cluster on a ``pcu`` net
points the same way, the two carboxylates across a linker are perpendicular.
If neighboring clusters are mirror images of each other, as in the crystal of
MOF-5, all of them are coplanar.

:func:`choose_node_fits` lists the good fits of every node, rates every
combination at both ends of every edge, and searches for the choice that is
best for the net as a whole. The number of combinations is finite, so there
is no need to perturb and relax anything, and the result is reproducible.
"""

from collections import deque
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment

from .twist import (
    connection_normals,
    cross,
    linker_twists,
    mismatch,
    twist_about,
    unit,
)

# Fits are equally good when their RMSDs differ by less than this.
RELATIVE_RMSD_TOLERANCE = 1e-2
ABSOLUTE_RMSD_TOLERANCE = 1e-3

# A block equals its mirror image when no atom is farther than this
# (angstrom) from its counterpart. It is less than a bond length, so no two
# atoms can have changed places.
MAX_MIRROR_DISPLACEMENT = 1.0

# Smallest improvement of the total mismatch worth turning a node over for.
# Two planes at right angles count as 2, planes 4 degrees apart as 0.01.
MIN_GAIN = 0.01

# A supercell is worth a hint when it brings the average mismatch per edge
# from above the first value to below the second. It must remove the twists,
# not just reduce them: with irregular blocks a partial gain on paper is
# often lost to the fit of the nodes.
MIN_MISMATCH_FOR_SUPERCELL = 0.1
MAX_MISMATCH_IN_SUPERCELL = 0.02

# Largest net (in nodes) for which supercells are tried.
MAX_SUPERCELL_NODES = 2000


@dataclass(frozen=True, slots=True)
class Fit:
    """One way to put a building block on a node slot.

    Attributes
    ----------
    permutation : numpy.ndarray of int
        Connection point for each neighbor of the slot.
    mirrored : bool
        Whether the mirror image of the block is used.
    rmsd : float
        Deviation of the connection points from the slot.
    """

    permutation: np.ndarray
    mirrored: bool
    rmsd: float


@dataclass(frozen=True, slots=True)
class NodeChoice:
    """Outcome of :func:`choose_node_fits`.

    Attributes
    ----------
    fits : dict
        Maps the slots of the nodes that should be placed differently to
        their new :class:`Fit`.
    supercell : tuple of int or None
        Smallest supercell in which the twists that this cell forces on the
        edges would vanish, or ``None`` when there is none.
    """

    fits: dict
    supercell: tuple[int, int, int] | None


@dataclass(frozen=True, slots=True)
class _Orientation:
    """A fit together with what the neighbors of the node see of it.

    ``planes`` holds the normal of the planar group at each connection of the
    slot and ``arms`` the direction in which the connection point lies.
    """

    fit: Fit
    planes: np.ndarray
    arms: np.ndarray


@dataclass(frozen=True, slots=True)
class _Joint:
    """An edge, rated for every pair of orientations of its nodes.

    ``twists[s, t]`` is the mismatch of planes left on the edge from node
    ``first`` in orientation ``s`` to node ``second``, ``image`` cells away,
    in orientation ``t``. ``costs`` adds the bend of the edge.
    """

    first: int
    second: int
    image: tuple[int, int, int]
    twists: np.ndarray
    costs: np.ndarray


def choose_node_fits(
    topology,
    scaled_topology,
    edges,
    bbs,
    permutations,
    *,
    bend_weight,
    fixed=(),
):
    """Pick node orientations that let the blocks along the edges line up.

    Among the fits that are equally good for their slots, those are chosen
    that leave the planes at the joints with the smallest twists. A block
    whose connection points are not perfectly regular also bends the edges
    of its slot a little, so at the same time both ends of an edge should
    bend it in opposite ways and leave it straight.

    A block may be replaced by its mirror image only if the two are the same.
    The builder must not turn a chiral molecule into its enantiomer for the
    sake of a smaller twist.

    Parameters
    ----------
    topology : Topology
        The net before scaling. Its regular slots tell which orientations
        fit equally well.
    scaled_topology : Topology
        The net after scaling, on which the planes are compared.
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Building blocks by slot.
    permutations : list
        Current connection-point permutations by slot.
    bend_weight : float
        Weight of the squared bend (radians) of an edge against the mismatch
        of its planes.
    fixed : collection of int, optional
        Node slots that keep their permutation.

    Returns
    -------
    NodeChoice
        The nodes to turn over. It is empty when the current orientations
        are already as good as any.
    """
    nodes = [int(i) for i in topology.node_indices]
    orientations = [
        _distinct_orientations(
            topology.local_structure(slot).positions,
            scaled_topology.local_structure(slot).positions,
            bbs[slot],
            permutations[slot],
            keep=slot in fixed,
        )
        for slot in nodes
    ]
    if all(len(options) == 1 for options in orientations):
        return NodeChoice({}, None)

    options_by_slot = dict(zip(nodes, orientations, strict=True))
    number = {slot: n for n, slot in enumerate(nodes)}
    joints = []
    for edge in edges:
        i, a = edge.nodes[0], edge.connections[0]
        axis = scaled_topology.neighbor_list[i][a].distance_vector
        twists, bends = _rate_edge(
            [options_by_slot[node] for node in edge.nodes],
            edge.connections,
            axis,
            linker_twists(bbs[edge.slot], permutations[edge.slot]),
        )
        joints.append(
            _Joint(
                *(number[node] for node in edge.nodes),
                edge.image,
                twists,
                twists + bend_weight * bends,
            )
        )

    sizes = [len(options) for options in orientations]
    states = _settle(sizes, joints)
    return NodeChoice(
        {
            slot: orientations[n][states[n]].fit
            for n, slot in enumerate(nodes)
            if states[n] != 0
        },
        _find_better_supercell(sizes, joints, states),
    )


def _rate_edge(options, connections, axis, linker):
    """Rate an edge for every pair of orientations of its two nodes.

    Returns
    -------
    twists : numpy.ndarray of shape (n_first, n_second)
        Mismatch of the planes along the edge.
    bends : numpy.ndarray of shape (n_first, n_second)
        Squared angle by which the arms of both nodes miss a straight line.
    """
    first, second = (
        twist_about(axis, np.array([o.planes[k] for o in nodes]))
        for nodes, k in zip(options, connections, strict=True)
    )
    twists = mismatch(first[:, np.newaxis], second[np.newaxis, :], linker)

    first, second = (
        np.array([o.arms[k] for o in nodes])
        for nodes, k in zip(options, connections, strict=True)
    )
    gaps = first[:, np.newaxis] + second[np.newaxis, :]
    return twists, np.sum(gaps**2, axis=-1)


def _distinct_orientations(slot, scaled_slot, bb, permutation, keep):
    """Return the good orientations of a node, the current one first.

    Fits related by a symmetry of the block look the same to the neighbors,
    so only the first of them is listed.
    """
    points = bb.local_structure().positions
    normals = connection_normals(bb)

    fits = [Fit(np.asarray(permutation), False, 0.0)]
    if not keep:
        fits += good_fits(slot, points, mirror=is_achiral(bb))

    distinct = []
    for fit in fits:
        hand = (-points if fit.mirrored else points)[fit.permutation]
        turn, _ = _superimpose(scaled_slot, hand)
        planes = normals[fit.permutation] @ turn
        turn, _ = _superimpose(slot, hand)
        arms = unit(hand @ turn)
        # Normals have no sign, their squares are compared instead.
        squares = planes[:, :, np.newaxis] * planes[:, np.newaxis, :]
        if not any(
            np.abs(arms - other.arms).max() < 1e-2
            and np.abs(
                squares
                - other.planes[:, :, np.newaxis] * other.planes[:, np.newaxis]
            ).max()
            < 1e-2
            for other in distinct
        ):
            distinct.append(_Orientation(fit, planes, arms))
    return distinct


def good_fits(target, points, mirror=False):
    """Find every way to fit connection points that is as good as the best.

    Every good fit brings two given points close to some pair of target
    directions, so trying all pairs finds them all.

    Parameters
    ----------
    target : numpy.ndarray of shape (n, 3)
        Directions of the slot.
    points : numpy.ndarray of shape (n, 3)
        Directions of the connection points of the building block.
    mirror : bool, optional
        Whether to fit the inverted points as well.

    Returns
    -------
    list of Fit
        Fits whose RMSD is within the tolerance of the smallest one. Fits
        without inversion come first, then those of smaller RMSD.
    """
    fits = []
    for inverted in (False, True) if mirror else (False,):
        hand = -points if inverted else points
        matches = np.array(_match_by_pairs(unit(target), unit(hand)))
        _, rmsds = _superimpose(target, hand[matches])
        fits += [
            Fit(match, inverted, float(rmsd))
            for match, rmsd in zip(matches, rmsds, strict=True)
        ]

    best = min(fit.rmsd for fit in fits)
    limit = max(
        best * (1 + RELATIVE_RMSD_TOLERANCE), best + ABSOLUTE_RMSD_TOLERANCE
    )
    # Rounding keeps noise from deciding the order of equal fits.
    return sorted(
        (fit for fit in fits if fit.rmsd <= limit),
        key=lambda fit: (
            fit.mirrored,
            round(fit.rmsd, 6),
            tuple(fit.permutation),
        ),
    )


def is_achiral(bb):
    """Return whether a building block and its mirror image are the same.

    They count as the same when the mirror image can be rotated so that
    every atom comes to lie within ``MAX_MIRROR_DISPLACEMENT`` of an atom of
    the same element. Blocks cut out of crystal structures are never exactly
    symmetric, but exchanging two different groups of a stereocenter moves
    atoms by more than that.
    """
    points = bb.local_structure().positions
    positions = bb.atoms.positions - bb.centroid
    numbers = bb.atoms.numbers
    other_element = numbers[:, np.newaxis] != numbers[np.newaxis, :]

    matches = np.array(_match_by_pairs(unit(points), unit(-points)))
    rotations, _ = _superimpose(points, -points[matches])
    for rotation in rotations:
        offsets = positions[:, np.newaxis] - (-positions @ rotation)
        squares = np.sum(offsets**2, axis=-1) + 1e6 * other_element
        pairs = linear_sum_assignment(squares)
        if squares[pairs].max() < MAX_MIRROR_DISPLACEMENT**2:
            return True
    return False


def _match_by_pairs(slot, directions):
    """Return the permutations that superimposing pairs of directions gives.

    The pair closest to a right angle is laid over every pair of the slot,
    and the remaining directions are matched to the nearest ones.
    """
    cosines = directions @ directions.T
    i, j = divmod(int(np.argmin(np.abs(cosines))), len(directions))
    if abs(cosines[i, j]) > 0.99:
        # All on one line: turning about it changes nothing.
        _, match = linear_sum_assignment(-slot @ directions.T)
        return [match]

    frame = _pair_frame(directions[i], directions[j])
    found = set()
    for k, m in product(range(len(slot)), repeat=2):
        if k == m or abs(slot[k] @ slot[m]) > 0.99:
            continue
        turned = directions @ frame.T @ _pair_frame(slot[k], slot[m])
        _, match = linear_sum_assignment(-slot @ turned.T)
        found.add(tuple(int(n) for n in match))
    return sorted(found)


def _pair_frame(first, second):
    """Return the right-handed frame, as rows, spanned by two unit vectors."""
    up = unit(cross(first, second))
    return np.array([first, cross(up, first), up])


def _superimpose(target, points):
    """Return the best rotations of point sets onto a target, and the RMSDs.

    Parameters
    ----------
    target : numpy.ndarray of shape (n, 3)
        Fixed points.
    points : numpy.ndarray of shape (..., n, 3)
        One or more point sets, matched element-wise with ``target``.

    Returns
    -------
    rotations : numpy.ndarray of shape (..., 3, 3)
        Proper rotations to apply as ``points @ rotation``.
    rmsds : numpy.ndarray of shape (...)
        Per-point deviation after rotation.
    """
    left, _, right = np.linalg.svd(np.swapaxes(points, -1, -2) @ target)
    # Flipping the weakest axis turns a reflection into a rotation.
    flip = np.sign(np.linalg.det(left @ right))
    left[..., :, 2] *= flip[..., np.newaxis]
    rotations = left @ right
    deviations = points @ rotations - target
    return rotations, np.sqrt(np.mean(np.sum(deviations**2, -1), -1))


def _settle(sizes, joints):
    """Choose one orientation per node so that the total cost is small.

    Finding the true minimum is a hard problem in general. Growing the
    choice from one node outwards solves it whenever all joints can be
    satisfied one after the other, and improving node by node afterwards
    repairs most of the rest. Everything is tried in a fixed order, so the
    result is reproducible.

    Parameters
    ----------
    sizes : list of int
        Number of orientations of every node.
    joints : list of _Joint
        Ratings of the edges.

    Returns
    -------
    list of int
        Chosen orientation of every node. All zero, the current orientations,
        unless something else is better by ``MIN_GAIN``.
    """
    own = [np.zeros(size) for size in sizes]
    neighbors = [[] for _ in sizes]
    for joint in joints:
        if joint.first == joint.second:
            own[joint.first] += np.diagonal(joint.costs)
        else:
            neighbors[joint.first].append((joint.second, joint.costs))
            neighbors[joint.second].append((joint.first, joint.costs.T))

    states = {}
    for seed in range(len(sizes)):
        if seed in states:
            continue
        members = _reachable(seed, neighbors)
        best = dict.fromkeys(members, 0)
        lowest = _total(best, own, neighbors)

        starts = [best]
        starts += [
            _grow(seed, state, members, own, neighbors)
            for state in range(sizes[seed])
        ]
        for start in starts:
            candidate = _improve(start, own, neighbors)
            cost = _total(candidate, own, neighbors)
            if cost < lowest - MIN_GAIN:
                best, lowest = candidate, cost
        states.update(best)
    return [states[n] for n in range(len(sizes))]


def _reachable(seed, neighbors):
    """Return the nodes connected to a seed, nearest first."""
    order, queue = [seed], deque([seed])
    seen = {seed}
    while queue:
        for other, _ in neighbors[queue.popleft()]:
            if other not in seen:
                seen.add(other)
                order.append(other)
                queue.append(other)
    return order


def _grow(seed, state, members, own, neighbors):
    """Choose node by node the best orientation next to those chosen before."""
    states = {seed: state}
    for node in members[1:]:
        costs = _costs(node, states, own, neighbors)
        states[node] = int(np.argmin(costs.round(6)))
    return states


def _improve(states, own, neighbors):
    """Change single nodes for the better until none is left to change."""
    states = dict(states)
    changed = True
    while changed:
        changed = False
        for node in states:
            costs = _costs(node, states, own, neighbors)
            best = int(np.argmin(costs))
            if costs[best] < costs[states[node]] - 1e-6:
                states[node] = best
                changed = True
    return states


def _costs(node, states, own, neighbors):
    """Return the cost around a node for each of its orientations.

    Neighbors without an orientation in ``states`` are left out.
    """
    costs = own[node].copy()
    for other, table in neighbors[node]:
        if other in states:
            costs += table[:, states[other]]
    return costs


def _total(states, own, neighbors):
    """Return the cost summed over all joints between given nodes."""
    total = 0.0
    for node, state in states.items():
        total += own[node][state]
        # Joints between two nodes are listed at both of them.
        total += 0.5 * sum(
            table[state, states[other]] for other, table in neighbors[node]
        )
    return total


def _find_better_supercell(sizes, joints, states):
    """Return the smallest supercell that removes the remaining twists.

    Only doublings are tried. They cover alternating arrangements, which a
    cell cannot hold when it links a node to its own image.
    """
    if (
        _twist_per_edge(joints, states) < MIN_MISMATCH_FOR_SUPERCELL
        or 8 * len(sizes) > MAX_SUPERCELL_NODES
    ):
        return None

    def removes_twists(repeats):
        """Return whether a supercell leaves next to no twist."""
        repeated = _repeat(sizes, joints, repeats)
        twist = _twist_per_edge(repeated[1], _settle(*repeated))
        return twist < MAX_MISMATCH_IN_SUPERCELL

    # The full doubling contains all the others.
    if not removes_twists((2, 2, 2)):
        return None
    doublings = sorted(product((1, 2), repeat=3), key=np.prod)
    return next(
        (repeats for repeats in doublings[1:-1] if removes_twists(repeats)),
        (2, 2, 2),
    )


def _twist_per_edge(joints, states):
    """Return the average mismatch of planes over all joints."""
    return np.mean(
        [j.twists[states[j.first], states[j.second]] for j in joints]
    )


def _repeat(sizes, joints, repeats):
    """Return the nodes and joints of a supercell."""
    cells = list(product(*(range(n) for n in repeats)))
    offset = {cell: k * len(sizes) for k, cell in enumerate(cells)}

    repeated = []
    for joint, cell in product(joints, cells):
        reached = tuple(
            (c + n) % m
            for c, n, m in zip(cell, joint.image, repeats, strict=True)
        )
        repeated.append(
            replace(
                joint,
                first=joint.first + offset[cell],
                second=joint.second + offset[reached],
            )
        )
    return sizes * len(cells), repeated
