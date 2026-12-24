"""Choose among the orientations in which a node block fits equally well.

A node block often fits its slot in several ways. The carbons of an
octahedral Zn4O(CO2)6 cluster form a regular octahedron, but its core is a
tetrahedron that can point two ways. The connection points cannot tell these
orientations apart; the neighbors can. If every cluster on a ``pcu`` net
points the same way, the two carboxylates across a linker are perpendicular.
If neighboring clusters are mirror images of each other, as in the crystal of
MOF-5, all of them are coplanar.

:class:`NodeOrientations` lists the good fits of every node and searches for
the combination that is best for the net as a whole. Two things count:

- the energy of the joints (:func:`~pormake.twist.joint_energy`), which is a
  table for every edge over the orientations of its two nodes;
- the shape of the net. Real blocks are not regular, so their orientation
  decides which way every edge leads and how long it is.

What the shape costs is only known once the net is scaled, so there are two
estimates. One looks at the net as a whole: all paths around a ring must lead
back to where they started, and what no positions of the nodes and no cell can
absorb is a strain. The other one looks at every edge alone, which should leave
its two nodes in opposite directions. The first is right more often, but where
it fails the second one frequently does not. The builder tries both.

The number of combinations is finite, so there is no need to perturb and relax
anything, and the result is reproducible.
"""

import math
from collections import deque
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment

from .twist import (
    BEND_WEIGHT,
    TWISTS,
    connection_groups,
    cross,
    is_straight,
    joint_energy,
    unit,
)

# Fits are equally good when their RMSDs differ by less than this.
RELATIVE_RMSD_TOLERANCE = 1e-2
ABSOLUTE_RMSD_TOLERANCE = 1e-3

# A block equals its mirror image when no atom is farther than this
# (angstrom) from its counterpart. It is less than a bond length, so no two
# atoms can have changed places.
MAX_MIRROR_DISPLACEMENT = 1.0

# Two orientations look the same to the neighbors when the arms and the atoms
# around the connection points differ by less than this (angstrom).
SAME_ORIENTATION = 0.02

# The search does not follow improvements of the total cost below this.
MIN_GAIN = 0.01

# A choice is only worth building if it improves the edges by this much on
# average. Two planes at right angles cost 2, planes 6 degrees apart 0.02.
MIN_GAIN_PER_EDGE = 0.01

# Weight of the strain on the net (per square angstrom) against the energy of the
# joints.
CLOSURE_WEIGHT = 10.0

# All choices are tried if there are at most this many.
MAX_LISTED_CHOICES = 5000

# How many times the search may force a node into another orientation. It is a
# limit on the work and not on the time, so that results are the same
# everywhere.
MAX_FORCED_MOVES = 50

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
    """A choice of one orientation for every node.

    Attributes
    ----------
    states : tuple of int
        Number of the orientation of every node, 0 for the current one.
    fits : dict
        Maps the slots of the nodes that should be placed differently to
        their new :class:`Fit`.
    is_optimal : bool
        Whether it is proven that no other choice is better.
    """

    states: tuple[int, ...]
    fits: dict
    is_optimal: bool


@dataclass(frozen=True, slots=True)
class _Joint:
    """An edge, rated for every pair of orientations of its nodes.

    ``energies[s, t]`` is what the joint costs from node ``first`` in
    orientation ``s`` to node ``second``, ``image`` cells away, in orientation
    ``t``, compared with the best twist it could have. The blocks want the
    edge to run along ``starts[s] - stops[t]``, and ``bends[s, t]`` is the
    square of the angle between the directions in which they send it off.
    """

    first: int
    second: int
    image: tuple[int, int, int]
    energies: np.ndarray
    bends: np.ndarray
    starts: np.ndarray
    stops: np.ndarray


class NodeOrientations:
    """All good orientations of the nodes of a net, and how they combine.

    A block may be replaced by its mirror image only if the two are the same.
    The builder must not turn a chiral molecule into its enantiomer for the
    sake of a smaller twist.

    Parameters
    ----------
    topology : Topology
        The net before scaling. Its regular slots tell which orientations
        fit equally well.
    scaled_topology : Topology
        The net after scaling, on which the joints are compared.
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Building blocks by slot.
    permutations : list
        Current connection-point permutations by slot.
    fixed : collection of int, optional
        Node slots that keep their permutation.
    """

    def __init__(
        self, topology, scaled_topology, edges, bbs, permutations, fixed=()
    ):
        """List the orientations of every node and rate every edge."""
        self.slots = [int(i) for i in topology.node_indices]
        # Slots often share a block.
        achiral = {}
        for slot in self.slots:
            if slot not in fixed and id(bbs[slot]) not in achiral:
                achiral[id(bbs[slot])] = is_achiral(bbs[slot])
        views = {
            slot: _View(
                topology.local_structure(slot).positions,
                scaled_topology.local_structure(slot).positions,
                bbs[slot],
                permutations[slot],
                keep=slot in fixed,
                mirror=achiral.get(id(bbs[slot]), False),
            )
            for slot in self.slots
        }
        self.fits = [views[slot].fits for slot in self.slots]
        self._sizes = [len(fits) for fits in self.fits]
        self._joints = []
        if max(self._sizes) == 1:
            return
        number = {slot: n for n, slot in enumerate(self.slots)}
        self._joints = [
            _rate_edge(
                [number[node] for node in edge.nodes],
                [views[node] for node in edge.nodes],
                edge,
                scaled_topology.neighbor_list[edge.slot][1].distance_vector,
                bbs[edge.slot],
                permutations[edge.slot],
            )
            for edge in edges
        ]

    def choices(self):
        """Yield promising choices of one orientation for every node.

        Yields
        ------
        NodeChoice
            At most one for each estimate of the shape. Choices that repeat an
            earlier one or hardly improve anything are left out.
        """
        if not self._joints:
            return
        bent = [
            replace(joint, energies=joint.energies + BEND_WEIGHT * joint.bends)
            for joint in self._joints
        ]
        current = (0,) * len(self._sizes)
        min_gain = MIN_GAIN_PER_EDGE * len(self._joints)
        seen = set()
        for joints, weight in ((self._joints, CLOSURE_WEIGHT), (bent, 0.0)):
            problem = _Problem(self._sizes, joints, weight)
            states, cost, is_optimal = problem.solve()
            (now,) = problem.costs([current])
            if states in seen or now - cost < min_gain:
                continue
            seen.add(states)
            yield NodeChoice(
                states,
                {
                    slot: fits[state]
                    for slot, fits, state in zip(
                        self.slots, self.fits, states, strict=True
                    )
                    if state != 0
                },
                is_optimal,
            )

    def find_better_supercell(self, min_gain):
        """Return the smallest supercell that allows a better arrangement.

        Only doublings are tried. They cover alternating arrangements, which
        a cell cannot hold when it links a node to its own image.

        Parameters
        ----------
        min_gain : float
            How much the cost must decrease per cell of the net.

        Returns
        -------
        tuple of int or None
            ``None`` if there is none.
        """
        if not self._joints or 8 * len(self.slots) > MAX_SUPERCELL_NODES:
            return None
        problem = _Problem(self._sizes, self._joints, CLOSURE_WEIGHT)
        _, cost = problem.solve_quickly()
        wanted = cost - min_gain
        if problem.least_energy > wanted:
            return None

        def cost_per_cell(repeats):
            """Return the lowest cost found in a supercell, per small cell."""
            _, cost = problem.repeated(repeats).solve_quickly()
            return cost / np.prod(repeats)

        # The full doubling contains all the others.
        best = cost_per_cell((2, 2, 2))
        if best > wanted:
            return None
        doublings = sorted(product((1, 2), repeat=3), key=np.prod)
        return next(
            (
                repeats
                for repeats in doublings[1:-1]
                if cost_per_cell(repeats) < best + 0.1 * (cost - best)
            ),
            (2, 2, 2),
        )


class _View:
    """The good orientations of one node, the current one first.

    Attributes
    ----------
    fits : list of Fit
        Fits related by a symmetry of the block look the same to the
        neighbors, so only the first of them is listed.
    rotations : numpy.ndarray of shape (m, 3, 3)
        Matrices that orient the block on the scaled net, reflections for
        mirror images.
    arms : numpy.ndarray of shape (m, n, 3)
        Vectors from the center of the node to its connection points, in the
        order of the neighbors of the slot, on the regular net.
    groups : Groups
        The atoms around the connection points.
    """

    def __init__(self, slot, scaled_slot, bb, permutation, keep, mirror):
        points = bb.local_structure().positions
        self.groups = connection_groups(bb)
        fits = [Fit(np.asarray(permutation), False, 0.0)]
        if not keep:
            fits += good_fits(slot, points, mirror=mirror)

        hands = np.array([-1.0 if fit.mirrored else 1.0 for fit in fits])
        hands = hands[:, np.newaxis, np.newaxis]
        orders = np.array([fit.permutation for fit in fits])
        turns, _ = _superimpose(slot, hands * points[orders])
        arms = (hands * (bb.connection_points - bb.centroid)[orders]) @ turns
        turns, _ = _superimpose(scaled_slot, hands * points[orders])
        rotations = hands * turns

        looks = np.concatenate(
            [arms, *self._describe_groups(orders, rotations)], axis=2
        )
        kept = []
        for n, look in enumerate(looks):
            if all(
                np.abs(look - looks[m]).max() > SAME_ORIENTATION for m in kept
            ):
                kept.append(n)
        self.fits = [fits[n] for n in kept]
        self.rotations = rotations[kept]
        self.arms = arms[kept]

    def _describe_groups(self, orders, rotations):
        """Return numbers that are equal for groups that look the same.

        These are the first and second moments of the atoms, weighted with
        their atomic numbers.
        """
        weights = self.groups.numbers * (self.groups.bonds > 0)
        weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1)
        weights = weights[orders][..., np.newaxis]
        vectors = self.groups.vectors[orders] @ rotations[:, np.newaxis]
        first = np.sum(weights * vectors, axis=2)
        second = np.swapaxes(weights * vectors, 2, 3) @ vectors
        # Of the order of 1 angstrom like the others.
        return first, second.reshape(*first.shape[:2], 9) / 3

    def tips(self, connection, axis, side):
        """Return what the neighbor at a connection sees."""
        points = np.array([fit.permutation[connection] for fit in self.fits])
        return self.groups.tips(points, axis, side, self.rotations)


def _rate_edge(numbers, views, edge, axis, linker, permutation):
    """Return the :class:`_Joint` of an edge."""
    first, second = (
        view.tips(connection, axis, side)
        for view, connection, side in zip(
            views, edge.connections, (1, -1), strict=True
        )
    )
    length = 0.0
    if linker is not None:
        order = np.asarray(permutation)
        start, stop = linker.connection_points[order]
        length = np.linalg.norm(stop - start)

    if linker is None or is_straight(linker):
        # The nodes face each other.
        energies = joint_energy(
            first[:, np.newaxis], second[np.newaxis], length
        )
        best = joint_energy(first[:1], second[0].turned(TWISTS), length).min()
    else:
        # The linker is free to turn, so every angle between the nodes and
        # the linker is possible, but not independently of each other.
        groups = connection_groups(linker)
        energies = []
        for tips, point, side in zip(
            (first, second), order, (-1, 1), strict=True
        ):
            own = groups.tips(point, stop - start, side).turned(TWISTS)
            energies.append(joint_energy(tips[:, np.newaxis], own))
        best = energies[0].min() + energies[1].min()
        energies = np.min(energies[0][:, np.newaxis] + energies[1], axis=-1)

    starts, stops = (
        view.arms[:, connection]
        for view, connection in zip(views, edge.connections, strict=True)
    )
    bends = unit(starts)[:, np.newaxis] + unit(stops)[np.newaxis]
    return _Joint(
        *numbers,
        edge.image,
        np.maximum(energies - best, 0.0),
        np.sum(bends**2, axis=-1),
        _reach(starts, length / 2),
        _reach(stops, length / 2),
    )


def _reach(arms, extra):
    """Return vectors made longer by a fixed amount."""
    return arms * (1 + extra / np.linalg.norm(arms, axis=1, keepdims=True))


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


class _Problem:
    """Choose one orientation per node so that the total cost is smallest.

    The cost of a choice is the sum of the energies of all joints plus the
    strain on the net: the sum of the squared deviations between the vectors
    that the blocks want for the edges and those of the best possible net.
    Finding the best net is a linear least-squares problem whose matrix does
    not depend on the choice, so the strain is a fixed quadratic function of
    the wanted vectors.

    Parameters
    ----------
    sizes : list of int
        Number of orientations of every node.
    joints : list of _Joint
        Ratings of the edges, at least one.
    shape_weight : float
        Weight of the strain (square angstrom) against the energies.
    """

    def __init__(self, sizes, joints, shape_weight):
        self.sizes = sizes
        self.joints = joints
        self.shape_weight = shape_weight
        #: Sum of the lowest energy of every joint.
        self.least_energy = sum(joint.energies.min() for joint in joints)

        # Energies of a node with itself, and tables towards its neighbors.
        self.own = [np.zeros(size) for size in sizes]
        self.tables = [{} for _ in sizes]
        self.edges = [[] for _ in sizes]
        for e, joint in enumerate(joints):
            i, j = joint.first, joint.second
            self.edges[i].append(e)
            if i == j:
                self.own[i] += np.diagonal(joint.energies)
                continue
            self.edges[j].append(e)
            for n, m, table in (
                (i, j, joint.energies),
                (j, i, joint.energies.T),
            ):
                self.tables[n][m] = self.tables[n].get(m, 0.0) + table

        # Wanted vectors of the edges of a node for each of its orientations,
        # as far as the node itself contributes to them.
        self.shares = []
        for n, edges in enumerate(self.edges):
            share = np.zeros((sizes[n], len(edges), 3))
            for k, e in enumerate(edges):
                if joints[e].first == n:
                    share[:, k] += joints[e].starts
                if joints[e].second == n:
                    share[:, k] -= joints[e].stops
            self.shares.append(share)

        # An edge runs from its first node to an image of its second one. The
        # projection removes from the wanted vectors what such a net can have.
        design = np.zeros((len(joints), len(sizes) + 3))
        rows = np.arange(len(joints))
        np.add.at(design, (rows, [joint.second for joint in joints]), 1.0)
        np.add.at(design, (rows, [joint.first for joint in joints]), -1.0)
        design[:, -3:] = [joint.image for joint in joints]
        self._design = design
        self._solver = np.linalg.pinv(design.T @ design, hermitian=True)
        self._blocks = [
            np.eye(len(edges)) - design[edges] @ self._solver @ design[edges].T
            for edges in self.edges
        ]

    def _residuals(self, wanted, edges=slice(None)):
        """Return the part of the wanted vectors that no net can have.

        ``wanted`` has shape ``(..., n_edges, 3)`` and holds the vectors of
        the given edges, while the others are zero.
        """
        design = self._design
        residuals = -design @ (self._solver @ (design[edges].T @ wanted))
        residuals[..., edges, :] += wanted
        return residuals

    def _wanted(self, choices):
        """Return the wanted vectors of all edges for each of some choices."""
        wanted = np.zeros((len(choices), len(self.joints), 3))
        for n, states in enumerate(np.transpose(choices)):
            wanted[:, self.edges[n]] += self.shares[n][states]
        return wanted

    def _strain_changes(self, node, shares, residuals):
        """Return how the strain changes when a node contributes shares.

        Parameters
        ----------
        node : int
            The node.
        shares : numpy.ndarray of shape (m, n_edges_of_node, 3)
            Changes of its contribution to the wanted vectors.
        residuals : numpy.ndarray of shape (n_edges, 3)
            Residuals before the change.
        """
        slopes = 2 * residuals[self.edges[node]]
        slopes = slopes + self._blocks[node] @ shares
        return np.sum(shares * slopes, axis=(1, 2))

    def costs(self, choices):
        """Return the total cost of each of some choices.

        Parameters
        ----------
        choices : array_like of int, shape (m, n_nodes)
            Orientations of all nodes, one choice per row.

        Returns
        -------
        numpy.ndarray of shape (m,)
        """
        states = np.transpose(choices)
        energies = sum(
            joint.energies[states[joint.first], states[joint.second]]
            for joint in self.joints
        )
        residuals = self._residuals(self._wanted(choices))
        return energies + self.shape_weight * np.sum(residuals**2, axis=(1, 2))

    def solve(self):
        """Search for the best choice.

        If there are few, all are tried. Otherwise the search starts from the
        result of :meth:`solve_quickly`. Every node is once put into each of
        its other orientations while the rest settles around it. This gets
        out of most choices that no single change improves.

        Returns
        -------
        states : tuple of int
            Chosen orientation of every node. All zero, the current
            orientations, unless something else is better by ``MIN_GAIN``.
        cost : float
            Its total cost.
        is_optimal : bool
            Whether it is proven that nothing else is better, because all
            choices were tried, or because no joint could have less energy
            and the net is not strained.
        """
        if math.prod(self.sizes) <= MAX_LISTED_CHOICES:
            choices = list(product(*map(range, self.sizes)))
            costs = self.costs(choices)
            # Of equally good choices the first is taken.
            best = int(np.argmin(costs.round(6)))
            if costs[best] >= costs[0] - MIN_GAIN:
                best = 0
            return choices[best], costs[best], True

        best, lowest = self.solve_quickly()
        moves = deque(
            (n, state)
            for n, size in enumerate(self.sizes)
            for state in range(size)
            if size > 1
        )
        failed = 0
        for _ in range(MAX_FORCED_MOVES):
            if lowest <= self.least_energy + MIN_GAIN:
                return best, lowest, True
            if failed == len(moves):
                break
            node, state = move = moves.popleft()
            moves.append(move)
            failed += 1
            if state == best[node]:
                continue
            states = [*best[:node], state, *best[node + 1 :]]
            states = self._improve(states, fixed=node)
            states = self._improve(states)
            (cost,) = self.costs([states])
            if cost < lowest - MIN_GAIN:
                best, lowest = states, cost
                failed = 0
        return best, lowest, lowest <= self.least_energy + MIN_GAIN

    def solve_quickly(self):
        """Search for a good choice.

        The choice is grown from one node outwards, which finds the best one
        whenever all joints can be satisfied one after the other, and then
        improved node by node.

        Returns
        -------
        states : tuple of int
            Chosen orientation of every node.
        cost : float
            Its total cost.
        """
        best = (0,) * len(self.sizes)
        (lowest,) = self.costs([best])

        order = self._order()
        starts = [best]
        starts += [
            self._grow(order, state) for state in range(self.sizes[order[0]])
        ]
        for start in starts:
            states = self._improve(start)
            (cost,) = self.costs([states])
            if cost < lowest - MIN_GAIN:
                best, lowest = states, cost
        return best, lowest

    def _order(self):
        """Return the nodes so that each one is next to earlier ones."""
        order = []
        for seed in range(len(self.sizes)):
            if seed in order:
                continue
            order.append(seed)
            queue = deque([seed])
            while queue:
                for other in self.tables[queue.popleft()]:
                    if other not in order:
                        order.append(other)
                        queue.append(other)
        return order

    def _grow(self, order, state):
        """Choose node by node the best orientation next to earlier ones."""
        states = {order[0]: state}
        for n in order[1:]:
            costs = self.own[n].copy()
            for other, table in self.tables[n].items():
                if other in states:
                    costs += table[:, states[other]]
            states[n] = int(np.argmin(costs.round(6)))
        return [states[n] for n in range(len(states))]

    def _improve(self, states, fixed=None):
        """Change single nodes for the better until none is left to change.

        The node ``fixed`` keeps its orientation.
        """
        states = list(states)
        (residuals,) = self._residuals(self._wanted([states]))
        changed = True
        while changed:
            changed = False
            for n, now in enumerate(states):
                if self.sizes[n] == 1 or n == fixed:
                    continue
                costs = self.own[n].copy()
                for other, table in self.tables[n].items():
                    costs += table[:, states[other]]
                shares = self.shares[n] - self.shares[n][now]
                costs += self.shape_weight * self._strain_changes(
                    n, shares, residuals
                )
                best = int(np.argmin(costs))
                if costs[best] < costs[now] - 1e-6:
                    states[n] = best
                    residuals += self._residuals(shares[best], self.edges[n])
                    changed = True
        return tuple(states)

    def repeated(self, repeats):
        """Return the problem for a supercell."""
        cells = list(product(*(range(n) for n in repeats)))
        offset = {cell: k * len(self.sizes) for k, cell in enumerate(cells)}

        joints = []
        for cell, joint in product(cells, self.joints):
            reached = np.add(cell, joint.image)
            image, home = np.divmod(reached, repeats)
            joints.append(
                replace(
                    joint,
                    first=joint.first + offset[cell],
                    second=joint.second + offset[tuple(home.tolist())],
                    image=tuple(image.tolist()),
                )
            )
        return _Problem(self.sizes * len(cells), joints, self.shape_weight)
