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

- the energy of the joints (:func:`~pormake.assembly.twist.joint_energy`), which is a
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
anything. The orientations of a node are listed in an order that depends on
how they look on the net and not on how the block was drawn. So a block that is
turned, or whose atoms are numbered differently, gives the same structure.
"""

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import product

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from .choice import Joint, Problem, Rated
from .contacts import clash_radii
from .edge_ends import Blocks, EdgeEnds, Image, Permutations, filled
from .fits import Fit, superimpose
from .regular_nodes import NodeSymmetry
from .twist import (
    BEND_WEIGHT,
    CLASH_WEIGHT,
    TWISTS,
    Groups,
    Tips,
    axis_frame,
    connection_groups,
    groups_by_slot,
    joint_energy,
    unit,
)

# Two orientations look the same to the neighbors when the arms and the atoms
# around the connection points differ by less than this (angstrom).
SAME_ORIENTATION = 0.02

# Parts of a net whose vectors differ by less than this (angstrom) are equal.
SAME_VECTORS = 1e-4

# Each pair needs several real and complex arrays in joint_energy.
MAX_ATOM_PAIRS = 500_000

# How many choices each estimate of the shape contributes. They ignore atoms
# that overlap far from the joints, so the best one is not always the first.
# With three, the average strain is 4% lower than with one.
N_CHOICES = 3

# A choice is only worth building if it improves the edges by this much on
# average. Two planes at right angles cost 2, planes 6 degrees apart 0.02.
MIN_GAIN_PER_EDGE = 0.01

# Weight of the strain on the net (per square angstrom) against the energy of the
# joints.
CLOSURE_WEIGHT = 10.0

# Weight of an atom that has no partner, because the other block has an open end
# there. It is as bad as a gap of 1 angstrom.
LONELY_WEIGHT = 100.0

# Largest net (in nodes) for which supercells are tried.
MAX_SUPERCELL_NODES = 2000


@dataclass(frozen=True, slots=True)
class NodeChoice:
    """A choice of one orientation for every node.

    Attributes
    ----------
    states : tuple of int
        Number of the orientation of every node.
    fits : dict
        Maps every node slot to its :class:`~pormake.assembly.fits.Fit`.
    is_optimal : bool
        Whether it is proven that no other choice is better.
    """

    states: tuple[int, ...]
    fits: dict[int, Fit]
    is_optimal: bool


class NodeOrientations:
    """All good orientations of the nodes of a net, and how they combine.

    Parameters
    ----------
    topology : Topology
        The net before scaling.
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Building blocks by slot.
    permutations : list
        Connection-point permutations by slot. Only those of linkers count.
    fits : dict
        Maps every node slot to the list of its :class:`~pormake.assembly.fits.Fit`.
        Slots of the same shape may share a list.
    """

    def __init__(
        self,
        topology: Topology,
        edges: Sequence[EdgeEnds],
        bbs: Blocks,
        permutations: Permutations,
        fits: Mapping[int, list[Fit]],
    ) -> None:
        """List the orientations of every node that differ for others."""
        self._topology = topology
        self.slots = [int(i) for i in topology.node_indices]
        self._edges = edges
        self._bbs = bbs
        self._permutations = permutations
        linkers: list[BuildingBlock | None] = [None] * len(bbs)
        for edge in edges:
            linkers[edge.slot] = bbs[edge.slot]
        self._linker_groups = groups_by_slot(linkers)
        views: dict[int, _View] = {}
        for slot in self.slots:
            key = id(fits[slot])
            if key not in views:
                positions = topology.local_structure(slot).positions
                views[key] = _View(positions, filled(bbs, slot), fits[slot])
        self._views = [views[id(fits[slot])] for slot in self.slots]
        #: The fits that can be chosen for every node.
        self.fits = [view.fits for view in self._views]
        self._sizes = [len(fits) for fits in self.fits]

    @property
    def has_choice(self) -> bool:
        """Whether any node can be placed in more than one way."""
        return max(self._sizes) > 1

    def choices(
        self, net: Topology, current: tuple[int, ...] | None = None
    ) -> list[list[NodeChoice]]:
        """Return promising choices of one orientation for every node.

        Parameters
        ----------
        net : Topology
            The net on which the joints are compared. The better its shape
            is known, the better are the choices.
        current : tuple of int, optional
            Choice to improve on. Others are only given if they promise to be
            better.

        Returns
        -------
        list of list of NodeChoice
            At most ``N_CHOICES`` for each estimate of the shape, the best
            one first.
        """
        if not self.has_choice:
            if current is None:
                return [[self._choice((0,) * len(self._sizes), True)]]
            return []
        joints = self._rate_edges(net)
        bent = [
            replace(joint, energies=joint.energies + BEND_WEIGHT * joint.bends)
            for joint in joints
        ]
        min_gain = MIN_GAIN_PER_EDGE * len(joints)
        seen: set[tuple[int, ...]] = set()
        choices = []
        for rated, weight in ((joints, CLOSURE_WEIGHT), (bent, 0.0)):
            problem = Problem(self._sizes, rated, weight)
            found, is_optimal = problem.solve(N_CHOICES, current)
            found = self._regular_first(problem, found, min_gain)
            limit = np.inf
            if current is not None:
                limit = problem.costs([current])[0] - min_gain
            choices.append(
                [
                    self._choice(states, is_optimal)
                    for states, cost in found
                    if states not in seen and cost < limit
                ]
            )
            seen.update(states for states, _ in found)
        return choices

    def list_choices(self, most: int) -> list[NodeChoice]:
        """Return every choice there is, or none if these are too many."""
        if math.prod(self._sizes) > most:
            return []
        return [
            self._choice(states, False)
            for states in product(*map(range, self._sizes))
        ]

    @cached_property
    def _symmetry(self) -> NodeSymmetry:
        """The operations of the net, and what they do to the orientations."""
        _, rotations = self._turn(self._topology)
        return NodeSymmetry(self._topology, self.slots, self._bbs, rotations)

    def _regular_first(
        self, problem: Problem, found: list[Rated], tolerance: float
    ) -> list[Rated]:
        """Put choices that keep more of the symmetry before the others.

        They must cost as little as the best one, up to a tolerance.
        """
        if len(self.slots) == 1 or not self._symmetry.is_small:
            return found
        best, lowest = found[0]
        regular = self._symmetry.most_regular(
            problem,
            lowest + tolerance,
            self._symmetry.count_operations(best),
        )
        known = {states for states, _ in regular}
        return regular + [pair for pair in found if pair[0] not in known]

    def _choice(self, states: tuple[int, ...], is_optimal: bool) -> NodeChoice:
        """Return a choice together with the fits it stands for."""
        fits = {
            slot: fits[state]
            for slot, fits, state in zip(
                self.slots, self.fits, states, strict=True
            )
        }
        return NodeChoice(states, fits, is_optimal)

    def find_better_supercell(
        self, net: Topology, min_gain: float
    ) -> Image | None:
        """Return the smallest supercell that allows a better arrangement.

        Only doublings are tried. They cover alternating arrangements, which
        a cell cannot hold when it links a node to its own image.

        Parameters
        ----------
        net : Topology
            The net on which the joints are compared.
        min_gain : float
            How much the cost must decrease per cell of the net.

        Returns
        -------
        tuple of int or None
            ``None`` if there is none.
        """
        if not self.has_choice or 8 * len(self.slots) > MAX_SUPERCELL_NODES:
            return None
        problem = Problem(self._sizes, self._rate_edges(net), CLOSURE_WEIGHT)
        _, cost = problem.solve_quickly()
        wanted = cost - min_gain
        if problem.least_energy > wanted:
            return None

        def cost_per_cell(repeats: Image) -> float:
            """Return the lowest cost found in a supercell, per small cell."""
            _, cost = problem.repeated(repeats).solve_quickly()
            return cost / np.prod(repeats)

        # The full doubling contains all the others.
        best = cost_per_cell((2, 2, 2))
        if best > wanted:
            return None
        doublings = sorted(product((1, 2), (1, 2), (1, 2)), key=math.prod)
        return next(
            (
                repeats
                for repeats in doublings[1:-1]
                if cost_per_cell(repeats) < best + 0.1 * (cost - best)
            ),
            (2, 2, 2),
        )

    def _rate_edges(self, net: Topology) -> list[Joint]:
        """Return the :class:`~pormake.assembly.choice.Joint` of every edge."""
        # Large nets consist of many equal parts, which are rated only once.
        firsts, rotations = self._turn(net)
        numbers = {slot: n for n, slot in enumerate(self.slots)}
        axes, kinds = [], []
        for edge in self._edges:
            axes.append(unit(net.neighbor_list[edge.slot][1].distance_vector))
            order = self._permutations[edge.slot]
            kinds.append(
                (
                    *(firsts[numbers[i]] for i in edge.nodes),
                    edge.connections,
                    id(self._bbs[edge.slot]),
                    None if order is None else tuple(order),
                )
            )

        rated, joints = {}, []
        for edge, axis, first in zip(
            self._edges, axes, _find_firsts(kinds, axes), strict=True
        ):
            start, stop = nodes = [numbers[i] for i in edge.nodes]
            if first not in rated:
                rated[first] = _rate_edge(
                    [(self._views[n], rotations[n]) for n in nodes],
                    edge,
                    axis,
                    self._bbs[edge.slot],
                    self._linker_groups[edge.slot],
                    self._permutations[edge.slot],
                )
            joints.append(Joint(start, stop, edge.image, *rated[first]))
        return joints

    def _turn(
        self, net: Topology
    ) -> tuple[list[int], list[NDArray[np.float64]]]:
        """Turn the blocks of all nodes into their slots.

        Returns
        -------
        firsts : list of int
            For every node the first one that looks the same in the net.
        rotations : list of numpy.ndarray
            See :meth:`_View.rotations`. Nodes that look the same share them.
        """
        positions = [net.local_structure(slot).positions for slot in self.slots]
        firsts = _find_firsts([id(view) for view in self._views], positions)
        turned = {
            n: self._views[n].rotations(positions[n]) for n in set(firsts)
        }
        return firsts, [turned[n] for n in firsts]


def _find_firsts(
    kinds: Sequence[Hashable], vectors: Sequence[NDArray[np.float64]]
) -> list[int]:
    """Return for every part of a net the first part that is equal to it.

    Rounded vectors would do as keys, too, but those next to a border of the
    rounding would be told apart by the smallest error.

    Parameters
    ----------
    kinds : list
        Only parts of the same kind can be equal.
    vectors : list of numpy.ndarray
        Those of one kind have the same shape.
    """
    rows: dict[Hashable, list[int]] = {}
    for n, kind in enumerate(kinds):
        rows.setdefault(kind, []).append(n)
    firsts = [0] * len(kinds)
    for members in rows.values():
        left = np.array(members)
        values = np.array([np.ravel(vectors[n]) for n in members])
        while left.size:
            same = np.abs(values - values[0]).max(axis=1) < SAME_VECTORS
            for n in left[same].tolist():
                firsts[n] = int(left[0])
            left, values = left[~same], values[~same]
    return firsts


class _View:
    """The good orientations of a node, and how they look to its neighbors.

    Parameters
    ----------
    slot : numpy.ndarray of shape (n, 3)
        Directions to the neighbors on the regular net.
    bb : BuildingBlock
        The block of the node.
    fits : list of Fit
        The ways to put it there.

    Attributes
    ----------
    fits : list of Fit
        Fits related by a symmetry of the block look the same to the
        neighbors, so only one of them is listed.
    arms : numpy.ndarray of shape (m, n, 3)
        Vectors from the center of the node to its connection points, in the
        order of the neighbors of the slot, on the regular net.
    groups : Groups
        The atoms around the connection points.
    """

    def __init__(
        self, slot: NDArray[np.float64], bb: BuildingBlock, fits: list[Fit]
    ) -> None:
        """Sort the fits by their looks and drop those that look alike."""
        self._bb = bb
        self._widths = (
            np.array([len(atoms) for atoms in bb.holders])
            if bb.has_several_bonds
            else None
        )
        self.groups = connection_groups(bb)
        self._points = bb.local_structure().positions
        self._select(fits)
        rotations = self.rotations(slot)
        arms = (bb.connection_points - bb.centroid)[self._orders] @ rotations
        details = [arms, *self._describe_groups(rotations)]
        if self._widths is not None:
            details.append(self._widths[self._orders, np.newaxis])
        looks = np.concatenate(details, axis=2).reshape(len(fits), -1)

        # The order must not depend on how the block was drawn.
        numbers = np.column_stack(
            [
                [[fit.mirrored, fit.rmsd] for fit in fits],
                looks,
                _describe_atoms(bb, rotations),
            ]
        )
        # Regular shapes give round numbers. The offset keeps these away from
        # where rounding could go either way.
        keys = np.floor(numbers * 1000 + 0.2371).astype(int)
        kept: list[int] = []
        for n in sorted(range(len(fits)), key=lambda n: tuple(keys[n])):
            if all(
                np.abs(looks[n] - looks[m]).max() > SAME_ORIENTATION
                for m in kept
            ):
                kept.append(n)
        self._select([fits[n] for n in kept])
        self.arms = arms[kept]

    def _select(self, fits: list[Fit]) -> None:
        """Keep some fits and what is needed to rotate the block for them."""
        self.fits = fits
        self._orders = np.array([fit.permutation for fit in fits])
        hands = np.array([-1.0 if fit.mirrored else 1.0 for fit in fits])
        self._hands = hands[:, np.newaxis, np.newaxis]

    def rotations(self, slot: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the matrices that orient the block on a slot.

        They include a reflection for mirror images. The slot may have
        another shape than the regular one.
        """
        points = self._hands * self._points[self._orders]
        rotations, _ = superimpose(slot, points)
        turns: NDArray[np.float64] = self._hands * rotations
        return turns

    def _describe_groups(
        self, rotations: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return numbers that are equal for groups that look the same.

        These are the first and second moments of the atoms, weighted with
        their atomic numbers.
        """
        numbers = self.groups.numbers * (self.groups.bonds > 0)
        weights = numbers / np.maximum(numbers.sum(axis=1, keepdims=True), 1)
        weights = weights[self._orders][..., np.newaxis]
        vectors = self.groups.vectors[self._orders] @ rotations[:, np.newaxis]
        first = np.sum(weights * vectors, axis=2)
        second = np.swapaxes(weights * vectors, 2, 3) @ vectors
        # Of the order of 1 angstrom like the others.
        return first, second.reshape(*first.shape[:2], 9) / 3

    def surroundings(
        self, connection: int, rotations: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
        """Return the atoms around a connection point for every orientation.

        Returns
        -------
        positions : numpy.ndarray of shape (m, n_atoms, 3)
            Atoms relative to the connection point.
        radii : numpy.ndarray of shape (n_atoms,)
            See :func:`~pormake.assembly.contacts.clash_radii`.
        bonds : numpy.ndarray of int, shape (m, n_atoms)
            Number of bonds to the atom at the joint, at most 2.
        """
        points = self._orders[:, connection]
        real = self._bb.atoms.numbers > 0
        atoms = self._bb.atoms.positions[real]
        origins = self._bb.connection_points[points][:, np.newaxis]
        bonds = np.full((len(points), len(real)), 2)
        for row, point in zip(bonds, points, strict=True):
            atom = self.groups.attached[point]
            if atom < 0:
                continue
            holders = (
                self._bb.holders[point]
                if self._bb.has_several_bonds
                else [atom]
            )
            for k in holders:
                row[self.groups.bonded[k]] = 1
            row[list(holders)] = 0
        return (
            (atoms - origins) @ rotations,
            clash_radii(self._bb.atoms.numbers[real]),
            bonds[:, real],
        )

    def is_open(self, connection: int) -> NDArray[np.bool_]:
        """Return for every orientation if an open end is at a connection."""
        attached = np.array(self.groups.attached)
        is_open: NDArray[np.bool_] = attached[self._orders[:, connection]] < 0
        return is_open

    def widths(self, connection: int) -> NDArray[np.int64] | None:
        """Return the bond counts at a connection in all orientations."""
        if self._widths is None:
            return None
        return self._widths[self._orders[:, connection]]

    def tips(
        self,
        connection: int,
        frame: NDArray[np.float64],
        side: int,
        rotations: NDArray[np.float64],
    ) -> Tips:
        """Return what the neighbor at a connection sees."""
        return self.groups.tips(
            self._orders[:, connection], frame, side, rotations
        )


#: A node at one end of an edge, and how its block is turned in each of its
#: orientations.
type _Placed = tuple[_View, NDArray[np.float64]]


def _describe_atoms(
    bb: BuildingBlock, rotations: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return numbers that tell apart how a rotated block fills space.

    These are the third moments of the atoms. They are the lowest ones that
    differ between a tetrahedron and its inverted copy.
    """
    positions = bb.atoms.positions - bb.centroid
    weights = bb.atoms.numbers / max(bb.atoms.numbers.sum(), 1)
    size = np.sqrt(np.sum(weights @ positions**2)) or 1.0
    moments = np.einsum(
        "n,ni,nj,nk->ijk", weights, *[positions / size] * 3, optimize=True
    )
    turned = np.einsum(
        "ijk,mia,mjb,mkc->mabc", moments, *[rotations] * 3, optimize=True
    )
    numbers: NDArray[np.float64] = turned.reshape(len(rotations), -1)
    return numbers


def _rate_edge(
    ends: Sequence[_Placed],
    edge: EdgeEnds,
    axis: NDArray[np.float64],
    linker: BuildingBlock | None,
    groups: Groups | None,
    permutation: NDArray[np.int64] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Return all but the place of the joint that an edge makes.

    ``ends`` holds the :class:`_View` and the rotations of the nodes
    at both ends, and ``groups`` are those of the linker.
    """
    frame = axis_frame(axis)
    first, second = (
        view.tips(connection, frame, side, rotations)
        for (view, rotations), connection, side in zip(
            ends, edge.connections, (1, -1), strict=True
        )
    )
    if linker is None:
        length = 0.0
        energies, best = _face_each_other(first, second, length)
        energies = energies + CLASH_WEIGHT * _overlap(ends, edge)
    else:
        order = np.asarray(permutation)
        start, stop = linker.connection_points[order]
        span = stop - start
        length = float(np.linalg.norm(span))
        if groups is None or groups.joins_nodes:
            energies, best = _face_each_other(first, second, length)
        else:
            # The linker is free to turn, so every angle between the nodes and
            # the linker is possible, but not independently of each other.
            both = []
            own_frame = axis_frame(span)
            for tips, point, side in zip(
                (first, second), order, (-1, 1), strict=True
            ):
                own = groups.tips(point, own_frame, side).turned(TWISTS)
                both.append(_joint_table(tips, own, 0.0))
            best = both[0].min() + both[1].min()
            energies = np.empty((len(both[0]), len(both[1])))
            batch = max(1, MAX_ATOM_PAIRS // both[1].size)
            for i in range(0, len(energies), batch):
                part = slice(i, i + batch)
                energies[part] = np.min(both[0][part, None] + both[1], axis=-1)

    starts, stops = (
        view.arms[:, connection]
        for (view, _), connection in zip(ends, edge.connections, strict=True)
    )
    bends = unit(starts)[:, np.newaxis] + unit(stops)[np.newaxis]
    return (
        np.maximum(energies - best, 0.0)
        + _count_lonely(ends, edge, groups)
        + _unmatched(ends, edge, linker, permutation),
        np.sum(bends**2, axis=-1),
        _reach(starts, length / 2),
        _reach(stops, length / 2),
    )


def _unmatched(
    ends: Sequence[_Placed],
    edge: EdgeEnds,
    linker: BuildingBlock | None,
    permutation: NDArray[np.int64] | None,
) -> NDArray[np.float64] | float:
    """Prefer to put like bond counts together wherever there is a choice."""
    left, right = (
        view.widths(p)
        for (view, _), p in zip(ends, edge.connections, strict=True)
    )
    if left is None and right is None:
        return 0.0
    a = 1 if left is None else left[:, None]
    b = 1 if right is None else right[None, :]
    if linker is None:
        return LONELY_WEIGHT * (a != b)
    assert permutation is not None
    start, stop = (len(linker.holders[p]) for p in permutation)
    return LONELY_WEIGHT * ((a != start) + 1 * (b != stop))


def _count_lonely(
    ends: Sequence[_Placed], edge: EdgeEnds, groups: Groups | None
) -> NDArray[np.float64]:
    """Return what the atoms cost that lose their partner on an edge.

    The table has the form of that of :func:`_overlap`. A linker is turned so
    that there are as few as possible.
    """
    first, second = (
        view.is_open(connection)
        for (view, _), connection in zip(ends, edge.connections, strict=True)
    )
    first, second = first[:, np.newaxis], second[np.newaxis]
    if groups is None:
        direct: NDArray[np.float64] = LONELY_WEIGHT * (first != second)
        return direct
    one, other = (atom < 0 for atom in groups.attached)
    costs: NDArray[np.float64] = LONELY_WEIGHT * np.minimum(
        (first != one) + 1 * (second != other),
        (first != other) + 1 * (second != one),
    )
    return costs


def _by_size(tips: Tips) -> list[tuple[NDArray[np.int64], Tips]]:
    """Group orientations by the number of atoms at the joint, without padding."""
    sizes = np.count_nonzero(tips.bonds, axis=1)
    groups = []
    for size in np.unique(sizes):
        rows = np.flatnonzero(sizes == size)
        groups.append(
            (
                rows,
                Tips(
                    tips.planes[rows],
                    tips.depths[rows, :size],
                    tips.offsets[rows, :size],
                    tips.bonds[rows, :size],
                    tips.numbers[rows, :size],
                ),
            )
        )
    return groups


def _joint_table(
    first: Tips, second: Tips, length: float
) -> NDArray[np.float64]:
    """Compare orientations with other orientations or twists of a linker."""
    # Turning a linker repeats its offsets at each angle but shares depths.
    per_row = first.depths.shape[1] * second.offsets.size
    batch = max(1, MAX_ATOM_PAIRS // max(1, per_row))
    if len(first.planes) <= batch:
        return joint_energy(first[:, None], second, length)
    table = np.empty((len(first.planes), len(second.planes)))
    for i in range(0, len(table), batch):
        part = slice(i, i + batch)
        table[part] = joint_energy(first[part, None], second, length)
    return table


def _face_each_other(
    first: Tips, second: Tips, length: float
) -> tuple[NDArray[np.float64], float]:
    """Return the energies of nodes that face each other, and the lowest possible.

    ``length`` is that of a straight linker between them.
    """
    if first.depths.size * second.depths.size <= MAX_ATOM_PAIRS:
        energies = joint_energy(first[:, None], second, length)
    else:
        energies = np.empty((len(first.planes), len(second.planes)))
        for (rows, a), (columns, b) in product(
            _by_size(first), _by_size(second)
        ):
            energies[np.ix_(rows, columns)] = _joint_table(a, b, length)
    best = joint_energy(first[:1], second[0].turned(TWISTS), length).min()
    return energies, best


def _overlap(ends: Sequence[_Placed], edge: EdgeEnds) -> NDArray[np.float64]:
    """Return how much two blocks joined without a linker overlap.

    The rows stand for the orientations of the first block, the columns for
    those of the second one. The blocks touch at their connection points.
    """
    sides = [
        view.surroundings(connection, rotations)
        for (view, rotations), connection in zip(
            ends, edge.connections, strict=True
        )
    ]
    (here, radii, bonds), (there, other_radii, other_bonds) = sides
    if bonds.size * other_bonds.size > MAX_ATOM_PAIRS:
        # The second block in all orientations is one cloud of atoms.
        # Only atoms within the largest contact distance can contribute.
        cloud = cKDTree(there.reshape(-1, 3))
        reach = radii.max() + other_radii.max()
        table = np.zeros((len(here), len(there)))
        for s, atoms in enumerate(here):
            pairs = cKDTree(atoms).sparse_distance_matrix(
                cloud, reach, output_type="ndarray"
            )
            i = pairs["i"]
            t, j = np.divmod(pairs["j"], len(other_radii))
            counted = bonds[s, i] + other_bonds[t, j] > 1
            depth = 1 - pairs["v"] / (radii[i] + other_radii[j])
            table[s] = np.bincount(
                t, np.maximum(depth, 0.0) ** 2 * counted, minlength=len(there)
            )
        return table
    limits = radii[:, np.newaxis] + other_radii
    table = np.zeros((len(here), len(there)))
    for s, atoms in enumerate(here):
        squares = np.sum(
            (atoms[np.newaxis, :, np.newaxis] - there[:, np.newaxis]) ** 2, -1
        )
        # Atoms at most two bonds apart are close anyway.
        counted = bonds[s][:, np.newaxis] + other_bonds[:, np.newaxis] > 1
        depth = 1 - np.sqrt(squares) / limits
        table[s] = np.sum(np.maximum(depth, 0.0) ** 2 * counted, axis=(1, 2))
    return table


def _reach(arms: NDArray[np.float64], extra: float) -> NDArray[np.float64]:
    """Return vectors made longer by a fixed amount."""
    return arms * (1 + extra / np.linalg.norm(arms, axis=1, keepdims=True))
