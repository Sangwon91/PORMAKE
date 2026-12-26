"""Cell rescaling that fits a net to its building blocks.

This module defines :class:`Scaler`, the geometry-optimization stage of
the build pipeline. An abstract net has arbitrary edge lengths, so before
real molecular fragments can be placed the unit cell and slot positions
must be resized to match the actual sizes of the chosen building blocks.
:class:`Scaler` formulates that as a least-squares problem over the lengths
of the edges and the angles between them, and solves it with an analytic
gradient driving SciPy's L-BFGS-B optimizer.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

import numpy as np
import scipy.optimize
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from ..platform.log import logger
from .edge_ends import Blocks, EdgeEnds, Permutations, filled, resolve_edge_ends
from .layers import finite_axes

if TYPE_CHECKING:
    # The types of SciPy have no public name for this one.
    from scipy.optimize._minimize import (
        _MinimizeOptions,  # pyright: ignore[reportPrivateUsage]
    )

# Some nets can fold up without changing any length or angle, until nodes
# that share no edge lie on top of each other. The nets of sound frameworks
# keep more than the first fraction of the volume they have with regular
# nodes. Below it, or if the blocks do not determine the volume, the net is
# scaled again with resistance against volumes under the second one.
MIN_VOLUME_FRACTION = 0.3
FOLDING_VOLUME_FRACTION = 0.5

# Other nets can change their shape freely without folding up. Among shapes
# that suit the blocks equally well, the one closest to the regular net is
# wanted, so deviations from it are penalized with this small weight. It
# raises the misfit by less than 0.001.
SHAPE_WEIGHT = 0.01

# The objective is almost flat along such changes of the shape, so it takes a
# strict tolerance and a long memory to reach the same end from everywhere.
SOLVER_OPTIONS: "_MinimizeOptions" = {
    "maxiter": 3000,
    "ftol": 1e-15,
    "gtol": 1e-8,
    "maxcor": 80,
}

# Much more than rounding errors, much less than the changes by scaling.
START_OFFSET = 1e-4

# The blocks do not determine the cell if a strain of 10% raises the misfit by
# less than 1% of this. For most nets it takes ten times as much.
MIN_STIFFNESS = 0.2


#: What building blocks can leave open of a cell.
type LooseCell = Literal["volume", "shape"]


class ScalerResult(scipy.optimize.OptimizeResult):
    """What the optimizer returns, and what the blocks leave open of the cell.

    Attributes
    ----------
    x : numpy.ndarray
        Scaled positions of all slots followed by the nine cell entries.
    fun : float
        The remaining misfit.
    loose_cell : "volume", "shape" or None
        What the building blocks do not determine of the cell.
    """

    x: NDArray[np.float64]
    fun: float
    loose_cell: LooseCell | None


@dataclass(frozen=True, slots=True)
class _Spokes:
    """Every edge seen from both of its nodes, with its wanted geometry.

    A spoke points from one node to the next one along an edge, so each
    edge contributes two of them. The net fits its building blocks when
    the dot products between the spokes of each node equal those between
    the ``wanted`` vectors: equal pairs fix the lengths, the others fix
    the angles.

    Attributes
    ----------
    start, stop : numpy.ndarray of int, shape (m,)
        Slots of the nodes a spoke leaves from and arrives at.
    image : numpy.ndarray of int, shape (m, 3)
        Cell offset of the arrival node.
    wanted : numpy.ndarray, shape (m, 3)
        Direction and length the building blocks ask for, in the frame of
        the building block at ``start``.
    regular : numpy.ndarray, shape (m, 3)
        The same length along the direction in the regular net.
    """

    start: NDArray[np.int64]
    stop: NDArray[np.int64]
    image: NDArray[np.int64]
    wanted: NDArray[np.float64]
    regular: NDArray[np.float64]


class _Goal(NamedTuple):
    """The scalar products that a net should have.

    Attributes
    ----------
    pairs : tuple of numpy.ndarray
        Ordered pairs of spokes that share a node.
    targets, weights : numpy.ndarray
        Wanted dot product and weight of every pair, the same for both
        orders of a pair.
    """

    pairs: tuple[NDArray[np.int64], NDArray[np.int64]]
    targets: NDArray[np.float64]
    weights: NDArray[np.float64]


class Scaler:
    """Resize an abstract net so chosen building blocks fit without strain.

    A :class:`~pormake.nets.topology.Topology` read from a ``.cgd`` file is a
    purely abstract net: its unit cell and node spacing are arbitrary
    and do not reflect the real sizes of the molecular fragments that
    will be placed on it. ``Scaler`` solves that mismatch. Given the
    building blocks assigned to each node and edge, it rescales the
    topology's unit cell and node positions so that node-to-node
    distances and inter-edge angles agree with the actual building-block
    geometry. Producing a net whose dimensions match the fragments is
    what makes the final framework chemically reasonable rather than
    distorted.

    Internally, :meth:`scale` derives a set of target dot products
    between connection-point vectors (encoding both bond lengths and
    angles) from the building blocks, then runs an L-BFGS-B geometry
    optimization over the scaled atomic positions and the 3x3 cell matrix
    to match those targets. Of several shapes that match them equally well,
    it takes the one closest to the regular net. If the net folds up on the
    way, the optimization is repeated with a penalty on small volumes, and if
    it turns into its mirror image, it is turned back. The method finishes by
    rebuilding the topology's neighbor list with the rescaled edge geometry.

    Parameters
    ----------
    length_weight : float, optional
        Relative weight given to length (self dot-product) terms versus
        angle (cross dot-product) terms in the optimization objective.
        Values above 1 emphasize matching edge lengths over angles.

    Attributes
    ----------
    length_weight : float
        The stored length-versus-angle weighting used by :meth:`scale`.
    """

    def __init__(self, length_weight: float = 1.0) -> None:
        """Store the length-versus-angle weighting for the objective."""
        self.length_weight = length_weight

    @overload
    def scale(
        self,
        topology: Topology,
        bbs: Blocks,
        perms: Permutations,
        return_result: Literal[False] = False,
    ) -> Topology: ...

    @overload
    def scale(
        self,
        topology: Topology,
        bbs: Blocks,
        perms: Permutations,
        return_result: Literal[True],
    ) -> tuple[Topology, ScalerResult]: ...

    def scale(
        self,
        topology: Topology,
        bbs: Blocks,
        perms: Permutations,
        return_result: bool = False,
    ) -> Topology | tuple[Topology, ScalerResult]:
        """Rescale a topology to match its assigned building blocks.

        Forms length/angle targets from the building blocks placed on
        each node and edge, then optimizes the scaled atomic positions
        and the unit-cell matrix so the net's geometry matches those
        targets. The returned topology is a rescaled copy whose neighbor
        list has been rebuilt with the new edge centers, ready for the
        builder to assemble the final framework. Both edge lengths and
        node-edge-node angles are optimized simultaneously.

        Parameters
        ----------
        topology : pormake.nets.topology.Topology
            The abstract net to rescale. Not modified in place.
        bbs : list of pormake.blocks.building_block.BuildingBlock or None
            Building blocks indexed by slot. Node slots must hold a
            building block; edge slots may be ``None`` when no edge
            building block is present.
        perms : list
            Per-node connection-point permutations, indexed by slot,
            describing how each building block's connection points map
            onto the node's edges.
        return_result : bool, optional
            If ``True``, also return the raw SciPy optimization result.

        Returns
        -------
        scaled_topology : pormake.nets.topology.Topology
            A rescaled copy of ``topology`` with updated cell, positions,
            and neighbor list.
        result : ScalerResult
            The optimizer result, returned only when ``return_result``
            is ``True``. Its ``fun`` is the remaining misfit, and its
            ``loose_cell`` is what the building blocks do not determine of
            the cell: its ``"volume"``, only its ``"shape"``, or ``None``.
        """
        edges = resolve_edge_ends(topology)
        spokes = self.collect_spokes(topology, edges, bbs, perms)
        pairs = _pair_spokes(spokes)
        targets = np.sum(
            spokes.wanted[pairs[0]] * spokes.wanted[pairs[1]], axis=-1
        )
        weights = self._weigh_pairs(spokes, pairs)

        # The optimizer converges best when the numbers are close to one.
        unit = np.mean(np.abs(targets))

        # Folding -1e-17 to 1 would contradict the edge images.
        scaled = topology.atoms.get_scaled_positions(wrap=False)
        # Nets of crystals are in angstrom. From there the search can miss the
        # shape that it finds with edges of 1, which the nets of RCSR have.
        cell = cell_of(topology.atoms)
        cell = cell / np.mean(_edge_lengths(scaled, cell, spokes))
        start = np.concatenate([scaled.reshape(-1), cell.reshape(-1)])
        goal = _Goal(pairs, targets / unit, weights)
        regular = spokes.regular / np.sqrt(unit)
        natural = _natural_volume(start, spokes, np.sqrt(unit))

        min_volume = 0.0
        result = _minimize(start, min_volume, regular, spokes, goal)
        fraction = _volume(result.x) / natural
        shape, volume = _cell_stiffness(
            result.x, finite_axes(topology), spokes, goal
        )
        can_fold = volume < MIN_STIFFNESS or fraction < MIN_VOLUME_FRACTION
        if can_fold and fraction < FOLDING_VOLUME_FRACTION:
            min_volume = FOLDING_VOLUME_FRACTION * natural
            result = _minimize(start, min_volume, regular, spokes, goal)
        if _signed_volume(result.x) * _signed_volume(start) < 0:
            # The search went through a flat cell and ended at the mirror
            # image of the net. The scalar products are the same there, but
            # the blocks do not fit. So it goes on from the reflected cell.
            result.x[[-7, -4, -1]] *= -1
            result = _minimize(result.x, min_volume, regular, spokes, goal)
        result.fun, _ = _strain(result.x, spokes, *goal)
        result.loose_cell = None
        if can_fold:
            result.loose_cell = "volume"
        elif shape < MIN_STIFFNESS:
            result.loose_cell = "shape"
        logger.debug(
            "Scaled %s in %d steps to a misfit of %.3f: %s",
            topology.name,
            result.nit,
            result.fun,
            result.message,
        )

        scaled_positions = result.x[:-9].reshape(-1, 3)
        cell = result.x[-9:].reshape(3, 3) * np.sqrt(unit)
        scaled_topology = resize(topology, edges, scaled_positions, cell)

        if return_result:
            return scaled_topology, result
        else:
            return scaled_topology

    def collect_spokes(
        self,
        topology: Topology,
        edges: Sequence[EdgeEnds],
        bbs: Blocks,
        perms: Permutations,
    ) -> _Spokes:
        """Return the edges as seen from their nodes, with their targets.

        Subclasses that know more about the wanted geometry than what the
        connection points of the building blocks say can override this.

        Parameters
        ----------
        topology, bbs, perms
            See :meth:`scale`.
        edges : list of EdgeEnds
            The edges of the topology.

        Returns
        -------
        _Spokes
            Two for every edge.
        """
        return _collect_spokes(topology, edges, bbs, perms)

    def _weigh_pairs(
        self,
        spokes: _Spokes,
        pairs: tuple[NDArray[np.int64], NDArray[np.int64]],
    ) -> NDArray[np.float64]:
        """Return the weight of every pair of spokes in the objective.

        A pair of different spokes occurs twice, once in each order, while
        a spoke is paired with itself only once. The factor of two evens
        that out before ``length_weight`` is applied.
        """
        a, b = pairs
        same = (spokes.stop[a] == spokes.stop[b]) & np.all(
            spokes.image[a] == spokes.image[b], axis=1
        )
        return np.where(same, 2.0 * self.length_weight, 1.0)


def _collect_spokes(
    topology: Topology,
    edges: Sequence[EdgeEnds],
    bbs: Blocks,
    perms: Permutations,
) -> _Spokes:
    """Return the spokes of all edges with the lengths and directions wanted.

    The wanted length of an edge is the sum of its parts: the reach of the
    connection point of both node blocks plus the length of the linker.
    """
    start, stop, image, wanted, regular = [], [], [], [], []
    for edge in edges:
        arms = []
        for node, point in edge.points(perms):
            bb = filled(bbs, node)
            arms.append(bb.connection_points[point] - bb.centroid)
        reaches = [np.linalg.norm(arm) for arm in arms]

        length = sum(reaches)
        linker = bbs[edge.slot]
        if linker is not None:
            length += 2 * linker.lengths[0]

        i, j = edge.nodes
        start += [i, j]
        stop += [j, i]
        image += [edge.image, [-n for n in edge.image]]
        wanted += [
            arm / r * length for arm, r in zip(arms, reaches, strict=True)
        ]
        # From the middle of the edge to its two ends.
        back, forth = (
            n.distance_vector for n in topology.neighbor_list[edge.slot]
        )
        regular += [
            vector / np.linalg.norm(vector) * length for vector in (forth, back)
        ]

    return _Spokes(
        *map(np.array, (start, stop, image, wanted, regular)),
    )


def _pair_spokes(
    spokes: _Spokes,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return index arrays of all ordered pairs of spokes sharing a node."""
    first, second = [], []
    for node in np.unique(spokes.start):
        members = np.flatnonzero(spokes.start == node)
        first.append(np.repeat(members, len(members)))
        second.append(np.tile(members, len(members)))
    return np.concatenate(first), np.concatenate(second)


def _strain(
    x: NDArray[np.float64],
    spokes: _Spokes,
    pairs: tuple[NDArray[np.int64], NDArray[np.int64]],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    """Return the misfit between net and building blocks, and its gradient.

    Parameters
    ----------
    x : numpy.ndarray
        Scaled positions of all slots followed by the nine cell entries.
    spokes : _Spokes
        The edges as seen from their nodes.
    pairs, targets, weights
        See :class:`_Goal`.

    Returns
    -------
    value : float
        Weighted mean squared error of the dot products.
    gradient : numpy.ndarray
        Its derivative with respect to ``x``.
    """
    s = x[:-9].reshape(-1, 3)
    fractional = s[spokes.stop] - s[spokes.start] + spokes.image
    vectors = fractional @ x[-9:].reshape(3, 3)
    value, d_vectors = _misfit(vectors, pairs, targets, weights)
    return value, _chain(x, spokes, fractional, d_vectors)


def _misfit(
    vectors: NDArray[np.float64],
    pairs: tuple[NDArray[np.int64], NDArray[np.int64]],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    """Return the misfit and its derivative with respect to the spokes."""
    a, b = pairs
    errors = np.sum(vectors[a] * vectors[b], axis=-1) - targets
    value = np.mean(weights * errors**2)

    # Both orders of a pair are present, hence 4 instead of 2.
    slopes = 4.0 * weights * errors / len(errors)
    d_vectors = np.zeros_like(vectors)
    np.add.at(d_vectors, a, slopes[:, np.newaxis] * vectors[b])
    return value, d_vectors


def _objective(
    x: NDArray[np.float64],
    min_volume: float,
    regular: NDArray[np.float64],
    spokes: _Spokes,
    goal: _Goal,
) -> tuple[float, NDArray[np.float64]]:
    """Return the quantity to minimize, and its gradient.

    To the misfit of :func:`_strain` it adds the pull towards the regular net,
    and a penalty on volumes below a minimum.
    """
    s = x[:-9].reshape(-1, 3)
    cell = x[-9:].reshape(3, 3)
    fractional = s[spokes.stop] - s[spokes.start] + spokes.image
    vectors = fractional @ cell
    value, d_vectors = _misfit(vectors, *goal)
    deviations = vectors - regular
    value += SHAPE_WEIGHT * np.mean(np.sum(deviations**2, axis=1))
    d_vectors += 2 * SHAPE_WEIGHT / len(deviations) * deviations
    gradient = _chain(x, spokes, fractional, d_vectors)

    if min_volume > 0:
        shortfall = np.log(_volume(x) / min_volume)
        if shortfall < 0:
            value += shortfall**2
            inverse = np.linalg.inv(cell)
            gradient[-9:] += 2 * shortfall * inverse.T.reshape(-1)
    return value, gradient


def _chain(
    x: NDArray[np.float64],
    spokes: _Spokes,
    fractional: NDArray[np.float64],
    d_vectors: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Turn the derivative by the spokes into the one by the variables."""
    d_fractional = d_vectors @ x[-9:].reshape(3, 3).T
    d_s = np.zeros((len(x) // 3 - 3, 3))
    np.add.at(d_s, spokes.stop, d_fractional)
    np.subtract.at(d_s, spokes.start, d_fractional)
    d_cell = fractional.T @ d_vectors
    return np.concatenate([d_s.reshape(-1), d_cell.reshape(-1)])


def _minimize(
    start: NDArray[np.float64],
    min_volume: float,
    regular: NDArray[np.float64],
    spokes: _Spokes,
    goal: _Goal,
) -> ScalerResult:
    """Return the result of minimizing :func:`_objective`.

    A symmetric net can be on the ridge between two equal optima, where
    rounding errors would choose one. So it starts a little beside it.
    """
    x = start + START_OFFSET * np.cos(np.arange(len(start)) ** 2)
    # The slots of edges have no part in this, and leaving them out saves time.
    nodes = np.unique(spokes.start)[:, np.newaxis]
    free = np.append(3 * nodes + np.arange(3), np.arange(len(x) - 9, len(x)))

    def objective(
        values: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        """Return the objective and its gradient for the free variables."""
        x[free] = values
        value, gradient = _objective(x, min_volume, regular, spokes, goal)
        return value, gradient[free]

    found: scipy.optimize.OptimizeResult = scipy.optimize.minimize(
        objective,
        x0=x[free],
        jac=True,
        method="L-BFGS-B",
        options=SOLVER_OPTIONS,
    )
    result = ScalerResult()
    result.update(found)
    x[free] = result.x
    result.x = x
    return result


def _cell_stiffness(
    x: NDArray[np.float64],
    finite: list[int],
    spokes: _Spokes,
    goal: _Goal,
) -> tuple[float, float]:
    """Return how fast the misfit rises when the cell is strained.

    The nodes are free to move with it. Near the optimum the misfit is a
    quadratic function of the changes of the scalar products, and these are
    linear in small movements.

    Returns
    -------
    shape : float
        Misfit per square of the strain that raises it least.
    volume : float
        The same for the easiest way to change the volume.
    """
    cell = x[-9:].reshape(3, 3)
    s = x[:-9].reshape(-1, 3)
    vectors = (s[spokes.stop] - s[spokes.start] + spokes.image) @ cell
    (a, b), _, weights = goal
    scale = np.sqrt(weights / len(weights))[:, np.newaxis]

    # Layers and rods can only be strained along themselves.
    axes, _ = np.linalg.qr(np.delete(cell, finite, axis=0).T)
    by_strain, traces = [], []
    for first, second in combinations_with_replacement(axes.T, 2):
        strain = np.outer(first, second) + np.outer(second, first)
        strain /= np.linalg.norm(strain)
        by_strain.append(2 * np.sum(vectors[a] @ strain * vectors[b], axis=1))
        traces.append(np.trace(strain))
    by_strain = scale * np.transpose(by_strain)
    traces = np.array(traces) / np.linalg.norm(traces)

    pair = np.arange(len(a))
    first_part, *other_parts = (
        sign
        * scipy.sparse.csc_array(
            (
                (scale * vectors[other]).ravel(),
                (
                    np.repeat(pair, 3),
                    (3 * ends[spoke][:, np.newaxis] + np.arange(3)).ravel(),
                ),
            ),
            shape=(len(a), s.size),
        )
        for spoke, other in ((a, b), (b, a))
        for ends, sign in ((spokes.stop, 1.0), (spokes.start, -1.0))
    )
    by_position = sum(other_parts, start=first_part)
    # A little stiffness against any movement keeps the equations solvable.
    diagonal = np.arange(s.size)
    normal = by_position.T @ by_position + scipy.sparse.csc_array(
        (np.full(s.size, 1e-9), (diagonal, diagonal))
    )
    coupling = by_position.T @ by_strain
    movement = scipy.sparse.linalg.splu(normal.tocsc()).solve(coupling)
    stiffness = by_strain.T @ by_strain - coupling.T @ movement
    stiffness += 1e-9 * np.eye(len(stiffness))
    return (
        float(np.linalg.eigvalsh(stiffness)[0]),
        float(1 / (traces @ np.linalg.solve(stiffness, traces))),
    )


def _signed_volume(x: NDArray[np.float64]) -> float:
    """Return the volume of the cell among the variables of the scaler.

    It is negative if the cell vectors are left-handed.
    """
    return np.linalg.det(x[-9:].reshape(3, 3))


def _volume(x: NDArray[np.float64]) -> float:
    """Return the volume of the cell without its sign."""
    return abs(_signed_volume(x))


def _natural_volume(
    start: NDArray[np.float64], spokes: _Spokes, unit: float
) -> float:
    """Return the volume of the net at its original shape.

    It is resized as a whole so that the average edge has the length that
    the building blocks ask for, in multiples of ``unit``.
    """
    cell = start[-9:].reshape(3, 3)
    length = np.mean(_edge_lengths(start[:-9].reshape(-1, 3), cell, spokes))
    wanted = np.mean(np.linalg.norm(spokes.wanted, axis=1))
    return _volume(start) * (wanted / unit / length) ** 3


def _edge_lengths(
    scaled: NDArray[np.float64], cell: NDArray[np.float64], spokes: _Spokes
) -> NDArray[np.float64]:
    """Return the length of every spoke for given positions and cell."""
    fractional = scaled[spokes.stop] - scaled[spokes.start] + spokes.image
    return np.linalg.norm(fractional @ cell, axis=1)


def resize(
    topology: Topology,
    edges: Iterable[EdgeEnds],
    scaled_positions: NDArray[np.float64],
    cell: NDArray[np.float64],
) -> Topology:
    """Return a copy of a topology with new node positions and cell.

    Edge slots are put back halfway between their nodes, and the neighbor
    list keeps its order so that permutations found on the original
    topology stay valid.
    """
    positions = scaled_positions @ cell
    neighbors: list[list[tuple[int, NDArray[np.float64]]]] = [
        [(0, np.zeros(3))] * len(topology.neighbor_list[slot])
        for slot in range(topology.n_slots)
    ]
    for edge in edges:
        i, j = edge.nodes
        span = positions[j] - positions[i] + np.array(edge.image) @ cell

        positions[edge.slot] = positions[i] + 0.5 * span
        neighbors[edge.slot] = [(i, -0.5 * span), (j, 0.5 * span)]
        neighbors[i][edge.connections[0]] = (edge.slot, 0.5 * span)
        neighbors[j][edge.connections[1]] = (edge.slot, -0.5 * span)

    scaled_topology = topology.copy()
    scaled_topology.atoms.set_positions(positions)
    scaled_topology.atoms.set_cell(cell)
    scaled_topology.neighbor_list.set_data(neighbors)
    return scaled_topology
