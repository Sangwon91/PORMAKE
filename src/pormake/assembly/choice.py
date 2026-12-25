"""Choose one state for every node of a net so that the whole costs least.

Every pair of neighbors has a table of energies over the states of the two,
and every state asks for certain vectors along the edges. What no net can
absorb of these vectors is a strain. The number of choices grows exponentially
with the number of nodes, but good ones are found quickly by growing them node
by node and letting single nodes change until nothing improves any more.
"""

import math
from collections import deque
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

# Costs that differ by less than this are equal, and the first of them counts.
# They are calculated from scaled nets, which agree to about 1e-5 angstrom
# between computers.
SAME_COST = 1e-3
# Most of a high cost is a sum of squares: of overlaps, gaps and bends. An error of
# the positions changes the root of such a sum, whatever its value, so roots that
# differ by less than this are equal, too.
SAME_ROOT = 1e-3

# The search does not follow improvements of the total cost below this.
MIN_GAIN = 0.01

# All choices are tried if there are at most this many.
MAX_LISTED_CHOICES = 5000

# How many times the search may force a node into another orientation. It is a
# limit on the work and not on the time, so that results are the same
# everywhere.
MAX_FORCED_MOVES = 50


def nearly(cost):
    """Return up to which cost others are the same as a given one.

    Unlike :func:`first_lowest`, this is for costs that are sums of squares.
    """
    return cost + 2 * SAME_ROOT * np.sqrt(np.maximum(cost, 0.0)) + SAME_COST


def first_lowest(costs, tolerance=SAME_COST):
    """Return the index of the first cost that is as low as any other."""
    return int(np.argmax(costs <= np.min(costs) + tolerance))


def _pick_best(choices, costs, n_best):
    """Return the best choices of different cost, each with its cost."""
    picked = []
    left = np.ones(len(costs), dtype=bool)
    while len(picked) < n_best and left.any():
        best = first_lowest(np.where(left, costs, np.inf))
        picked.append((choices[best], float(costs[best])))
        left &= costs > costs[best] + SAME_COST
    return picked


@dataclass(frozen=True, slots=True)
class Joint:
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


class Problem:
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
    joints : list of Joint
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
        # Moving the whole net changes nothing, and neither does a cell
        # vector along which it does not repeat. The smallest other
        # eigenvalue of a net of 2000 nodes is about 0.01.
        self._solver = np.linalg.pinv(
            design.T @ design, rcond=1e-9, hermitian=True
        )
        # What it costs a node to change from one orientation to another
        # depends on the residuals and on these products of its shares.
        self._products = []
        for share, edges in zip(self.shares, self.edges, strict=True):
            projection = (
                np.eye(len(edges))
                - design[edges] @ self._solver @ design[edges].T
            )
            size = len(share)
            self._products.append(
                share.reshape(size, -1)
                @ (projection @ share).reshape(size, -1).T
            )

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

    def _node_costs(self, node, states, residuals):
        """Return the cost of every orientation of a node.

        The other nodes stay as they are, and what does not depend on this
        node is left out.

        Parameters
        ----------
        node : int
            The node.
        states : list of int
            Orientations of all nodes.
        residuals : numpy.ndarray of shape (n_edges, 3)
            Residuals of the wanted vectors for these orientations.
        """
        costs = self.own[node].copy()
        for other, table in self.tables[node].items():
            costs += table[:, states[other]]
        if self.shape_weight == 0:
            return costs
        shares, products = self.shares[node], self._products[node]
        slopes = shares.reshape(len(shares), -1) @ (
            residuals[self.edges[node]].ravel()
        )
        return costs + self.shape_weight * (
            2 * slopes + np.diagonal(products) - 2 * products[:, states[node]]
        )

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

    def solve(self, n_best=1, start=None):
        """Search for the best choices.

        If there are few, all are tried. Otherwise the search starts from the
        result of :meth:`solve_quickly`. Every node is once put into each of
        its other orientations while the rest settles around it. This gets
        out of most choices that no single change improves.

        Parameters
        ----------
        n_best : int, optional
            How many choices to return. Of those with the same cost, which
            are mostly equivalent by symmetry, only the first counts.
        start : tuple of int, optional
            A choice to begin with.

        Returns
        -------
        choices : list of tuple
            States of every node and their total cost, the best one first.
        is_optimal : bool
            Whether it is proven that nothing is better than the first one,
            because all choices were tried, or because no joint could have
            less energy and the net is not strained.
        """
        if math.prod(self.sizes) <= MAX_LISTED_CHOICES:
            choices = list(product(*map(range, self.sizes)))
            return _pick_best(choices, self.costs(choices), n_best), True

        best, lowest = self.solve_quickly(start)
        found = {best: lowest}
        moves = deque(
            (n, state)
            for n, size in enumerate(self.sizes)
            for state in range(size)
            if size > 1
        )
        failed = 0
        for _ in range(MAX_FORCED_MOVES):
            if lowest <= self.least_energy + MIN_GAIN or failed == len(moves):
                break
            node, state = move = moves.popleft()
            moves.append(move)
            failed += 1
            if state == best[node]:
                continue
            states = [*best[:node], state, *best[node + 1 :]]
            around = self._improve(states, fixed=node)
            # The others have settled already.
            states = self._improve(around, first=node)
            found[around], cost = self.costs([around, states])
            found[states] = cost
            if cost < lowest - MIN_GAIN:
                best, lowest = states, cost
                failed = 0
        choices = _pick_best([*found], np.array([*found.values()]), n_best)
        return choices, lowest <= self.least_energy + MIN_GAIN

    def solve_quickly(self, start=None):
        """Search for a good choice.

        The choice is grown from one node outwards, which finds the best one
        whenever all joints can be satisfied one after the other, and then
        improved node by node.

        Parameters
        ----------
        start : tuple of int, optional
            A choice to begin with.

        Returns
        -------
        states : tuple of int
            Chosen orientation of every node.
        cost : float
            Its total cost.
        """
        best = start or (0,) * len(self.sizes)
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
            states[n] = first_lowest(costs)
        return [states[n] for n in range(len(states))]

    def _improve(self, states, fixed=None, first=0):
        """Change single nodes for the better until none is left to change.

        The node ``fixed`` keeps its orientation. The search begins with the
        node ``first``.
        """
        states = list(states)
        (residuals,) = self._residuals(self._wanted([states]))
        nodes = deque(
            n for n, size in enumerate(self.sizes) if size > 1 and n != fixed
        )
        nodes.rotate(-sum(n < first for n in nodes))
        unchanged = 0
        while unchanged < len(nodes):
            node = nodes[0]
            nodes.rotate(-1)
            unchanged += 1
            now = states[node]
            costs = self._node_costs(node, states, residuals)
            best = first_lowest(costs)
            if costs[best] < costs[now] - SAME_COST:
                states[node] = best
                shares = self.shares[node]
                residuals += self._residuals(
                    shares[best] - shares[now], self.edges[node]
                )
                unchanged = 0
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
        return Problem(self.sizes * len(cells), joints, self.shape_weight)
