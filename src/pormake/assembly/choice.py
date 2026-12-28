"""Choose one state for every node of a net so that the whole costs least.

Every pair of neighbors has a table of energies over the states of the two,
and every state asks for certain vectors along the edges. What no net can
absorb of these vectors is a strain. The number of choices grows exponentially
with the number of nodes, but good ones are found quickly by growing them node
by node and letting single nodes change until nothing improves any more.
"""

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from numpy.typing import NDArray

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


#: The state of every node, and what this choice costs.
type Rated = tuple[tuple[int, ...], float]

#: The states of all nodes, one choice per row.
type Choices = Sequence[Sequence[int]] | NDArray[np.int64]


def nearly(cost: float) -> float:
    """Return up to which cost others are the same as a given one.

    Unlike :func:`first_lowest`, this is for costs that are sums of squares.
    """
    limit: float = (
        cost + 2 * SAME_ROOT * np.sqrt(np.maximum(cost, 0.0)) + SAME_COST
    )
    return limit


def first_lowest(
    costs: NDArray[np.float64], tolerance: float = SAME_COST
) -> int:
    """Return the index of the first cost that is as low as any other."""
    return int(np.argmax(costs <= np.min(costs) + tolerance))


def _offsets(lengths: Sequence[int]) -> NDArray[np.int64]:
    """Return where each of several arrays begins if they are joined."""
    return np.cumsum([0, *lengths[:-1]])


def _pick_best(
    choices: Sequence[tuple[int, ...]], costs: NDArray[np.float64], n_best: int
) -> list[Rated]:
    """Return the best choices of different cost, each with its cost."""
    picked: list[Rated] = []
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
    energies: NDArray[np.float64]
    bends: NDArray[np.float64]
    starts: NDArray[np.float64]
    stops: NDArray[np.float64]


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

    def __init__(
        self, sizes: list[int], joints: list[Joint], shape_weight: float
    ) -> None:
        self.sizes = sizes
        self.joints = joints
        self.shape_weight = shape_weight
        #: Sum of the lowest energy of every joint.
        self.least_energy = sum(joint.energies.min() for joint in joints)

        # Energies of a node with itself, and tables towards its neighbors.
        self.own = [np.zeros(size) for size in sizes]
        self.tables: list[dict[int, NDArray[np.float64]]] = [{} for _ in sizes]
        self.edges: list[list[int]] = [[] for _ in sizes]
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

        # Rate every joint of a choice in one lookup, even when the
        # tables have different numbers of rows and columns.
        self._firsts = np.array([joint.first for joint in joints])
        self._seconds = np.array([joint.second for joint in joints])
        self._widths = np.array([joint.energies.shape[1] for joint in joints])
        self._offsets = _offsets([joint.energies.size for joint in joints])
        self._energies = np.concatenate(
            [joint.energies.ravel() for joint in joints]
        )
        if not shape_weight:
            return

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
        np.add.at(design, (rows, self._seconds), 1.0)
        np.add.at(design, (rows, self._firsts), -1.0)
        # What all joints want, one below the other, and where each begins.
        self._starts = np.concatenate([joint.starts for joint in joints])
        self._stops = np.concatenate([joint.stops for joint in joints])
        self._first_starts = _offsets([len(joint.starts) for joint in joints])
        self._first_stops = _offsets([len(joint.stops) for joint in joints])
        self._images = np.array([joint.image for joint in joints], dtype=float)
        design[:, -3:] = self._images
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
        # The same for the residuals of all edges: only the node, its neighbors and
        # the cell are pulled if it turns.
        self._pulls = []
        for share, edges in zip(self.shares, self.edges, strict=True):
            pulled = np.flatnonzero(design[edges].any(axis=0))
            pull = self._solver[:, pulled] @ design[np.ix_(edges, pulled)].T
            self._pulls.append(pull)
            projection = np.eye(len(edges)) - design[edges] @ pull
            size = len(share)
            self._products.append(
                share.reshape(size, -1)
                @ (projection @ share).reshape(size, -1).T
            )

    def _residuals(self, wanted: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the part of the wanted vectors that no net can have.

        ``wanted`` has shape ``(..., n_edges, 3)``.
        """
        net = self._solver @ (self._design.T @ wanted)
        residuals: NDArray[np.float64] = wanted - self._span(net)
        return residuals

    def _change(
        self, node: int, wanted: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the residuals if only the edges of one node want something.

        ``wanted`` has shape ``(n_edges_of_the_node, 3)``.
        """
        residuals = -self._span(self._pulls[node] @ wanted)
        residuals[self.edges[node]] += wanted
        return residuals

    def _span(self, net: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the vectors of all edges of a net.

        ``net`` has shape ``(..., n_nodes + 3, 3)``: the places of the nodes and the
        vectors of the cell. The matrix that does this is mostly zeros.
        """
        nodes, cell = net[..., :-3, :], net[..., -3:, :]
        vectors: NDArray[np.float64] = (
            nodes[..., self._seconds, :]
            - nodes[..., self._firsts, :]
            + self._images @ cell
        )
        return vectors

    def _wanted(self, choices: Choices) -> NDArray[np.float64]:
        """Return the wanted vectors of all edges for each of some choices."""
        states = np.asarray(choices)
        starts = self._first_starts + states[:, self._firsts]
        stops = self._first_stops + states[:, self._seconds]
        wanted: NDArray[np.float64] = self._starts[starts] - self._stops[stops]
        return wanted

    def _node_costs(
        self, node: int, states: Sequence[int], residuals: NDArray[np.float64]
    ) -> NDArray[np.float64]:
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
        costs += self.shape_weight * (
            2 * slopes + np.diagonal(products) - 2 * products[:, states[node]]
        )
        return costs

    def costs(self, choices: Choices) -> NDArray[np.float64]:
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
        indices = (
            self._offsets[:, None]
            + states[self._firsts] * self._widths[:, None]
            + states[self._seconds]
        )
        energies = np.cumsum(self._energies[indices], axis=0)[-1]
        if not self.shape_weight:
            return energies
        residuals = self._residuals(self._wanted(choices))
        return energies + self.shape_weight * np.sum(residuals**2, axis=(1, 2))

    def solve(
        self, n_best: int = 1, start: tuple[int, ...] | None = None
    ) -> tuple[list[Rated], bool]:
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
            everything = list(product(*map(range, self.sizes)))
            costs = self.costs(everything)
            return _pick_best(everything, costs, n_best), True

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
            forced = [*best[:node], state, *best[node + 1 :]]
            around = self._improve(forced, fixed=node)
            # The others have settled already.
            states = self._improve(around, first=node)
            found[around], cost = self.costs([around, states])
            found[states] = cost
            if cost < lowest - MIN_GAIN:
                best, lowest = states, cost
                failed = 0
        choices = _pick_best([*found], np.array([*found.values()]), n_best)
        return choices, lowest <= self.least_energy + MIN_GAIN

    def solve_quickly(
        self, start: tuple[int, ...] | None = None
    ) -> tuple[tuple[int, ...], float]:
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
        starts: list[Sequence[int]] = [best]
        starts += [
            self._grow(order, state) for state in range(self.sizes[order[0]])
        ]
        for first in starts:
            states = self._improve(first)
            (cost,) = self.costs([states])
            if cost < lowest - MIN_GAIN:
                best, lowest = states, cost
        return best, lowest

    def _order(self) -> list[int]:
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

    def _grow(self, order: list[int], state: int) -> list[int]:
        """Choose node by node the best orientation next to earlier ones."""
        states = {order[0]: state}
        for n in order[1:]:
            costs = self.own[n].copy()
            for other, table in self.tables[n].items():
                if other in states:
                    costs += table[:, states[other]]
            states[n] = first_lowest(costs)
        return [states[n] for n in range(len(states))]

    def _improve(
        self, states: Sequence[int], fixed: int | None = None, first: int = 0
    ) -> tuple[int, ...]:
        """Change single nodes for the better until none is left to change.

        The node ``fixed`` keeps its orientation. The search begins with the
        node ``first``.
        """
        states = list(states)
        residuals = (
            self._residuals(self._wanted([states]))[0]
            if self.shape_weight
            else np.empty((0, 3))
        )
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
                if self.shape_weight:
                    shares = self.shares[node]
                    residuals += self._change(node, shares[best] - shares[now])
                unchanged = 0
        return tuple(states)

    def repeated(self, repeats: Sequence[int]) -> "Problem":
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
