"""Cell rescaling that fits a net to its building blocks.

This module defines :class:`Scaler`, the geometry-optimization stage of
the build pipeline. An abstract net has arbitrary edge lengths, so before
real molecular fragments can be placed the unit cell and slot positions
must be resized to match the actual sizes of the chosen building blocks.
:class:`Scaler` formulates that as a least-squares problem over the lengths
of the edges and the angles between them, and solves it with an analytic
gradient driving SciPy's L-BFGS-B optimizer.
"""

from dataclasses import dataclass

import numpy as np
import scipy.optimize

from .edge_ends import resolve_edge_ends
from .log import logger

# Some nets can fold up without changing any length or angle, until nodes
# that share no edge lie on top of each other. The nets of sound frameworks
# keep more than the first fraction of the volume they have with regular
# nodes. Below it, the net is scaled again with resistance against volumes
# under the second one.
MIN_VOLUME_FRACTION = 0.3
FOLDING_VOLUME_FRACTION = 0.5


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
    """

    start: np.ndarray
    stop: np.ndarray
    image: np.ndarray
    wanted: np.ndarray


class Scaler:
    """Resize an abstract net so chosen building blocks fit without strain.

    A :class:`~pormake.topology.Topology` read from a ``.cgd`` file is a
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
    to match those targets. If the net folds up on the way, the optimization
    is repeated with a penalty on small volumes. It finishes by rebuilding the topology's
    neighbor list with the rescaled edge geometry.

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

    def __init__(self, length_weight=1.0):
        """Store the length-versus-angle weighting for the objective."""
        self.length_weight = length_weight

    def scale(self, topology, bbs, perms, return_result=False):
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
        topology : pormake.topology.Topology
            The abstract net to rescale. Not modified in place.
        bbs : list of pormake.building_block.BuildingBlock or None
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
        scaled_topology : pormake.topology.Topology
            A rescaled copy of ``topology`` with updated cell, positions,
            and neighbor list.
        result : scipy.optimize.OptimizeResult
            The optimizer result, returned only when ``return_result``
            is ``True``. Its ``fun`` is the remaining misfit, and its
            ``folded`` tells whether the net had to be kept from folding up,
            so that the building blocks do not determine its volume.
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
        cell = topology.atoms.cell[:]
        cell = cell * _resize_factor(scaled, cell, spokes) / np.sqrt(unit)
        start = np.concatenate([scaled.reshape(-1), cell.reshape(-1)])
        problem = (spokes, pairs, targets / unit, weights)
        natural = _volume(start)

        # A cell that turned inside out holds the mirror image of the net.
        result = _minimize(_strain, start, problem)
        folded = _volume(result.x) / natural < MIN_VOLUME_FRACTION
        if folded:
            result = _minimize(
                _strain_with_room,
                start,
                (FOLDING_VOLUME_FRACTION * abs(natural), *problem),
            )
            result.fun, _ = _strain(result.x, *problem)
        result.folded = folded
        logger.debug(
            "Scaled %s in %d steps to a misfit of %.3f: %s",
            topology.name,
            result.nit,
            result.fun,
            result.message,
        )

        scaled_positions = result.x[:-9].reshape(-1, 3)
        cell = result.x[-9:].reshape(3, 3) * np.sqrt(unit)
        scaled_topology = _resize(topology, edges, scaled_positions, cell)

        if return_result:
            return scaled_topology, result
        else:
            return scaled_topology

    def collect_spokes(self, topology, edges, bbs, perms):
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
        return _collect_spokes(edges, bbs, perms)

    def _weigh_pairs(self, spokes, pairs):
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


def _collect_spokes(edges, bbs, perms):
    """Return the spokes of all edges with the lengths and directions wanted.

    The wanted length of an edge is the sum of its parts: the reach of the
    connection point of both node blocks plus the length of the linker.
    """
    start, stop, image, wanted = [], [], [], []
    for edge in edges:
        arms = []
        for node, connection in zip(edge.nodes, edge.connections, strict=True):
            bb = bbs[node]
            point = np.asarray(perms[node])[connection]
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

    return _Spokes(
        np.array(start), np.array(stop), np.array(image), np.array(wanted)
    )


def _pair_spokes(spokes):
    """Return index arrays of all ordered pairs of spokes sharing a node."""
    first, second = [], []
    for node in np.unique(spokes.start):
        members = np.flatnonzero(spokes.start == node)
        first.append(np.repeat(members, len(members)))
        second.append(np.tile(members, len(members)))
    return np.concatenate(first), np.concatenate(second)


def _strain(x, spokes, pairs, targets, weights):
    """Return the misfit between net and building blocks, and its gradient.

    Parameters
    ----------
    x : numpy.ndarray
        Scaled positions of all slots followed by the nine cell entries.
    spokes : _Spokes
        The edges as seen from their nodes.
    pairs : tuple of numpy.ndarray
        Ordered pairs of spokes that share a node.
    targets, weights : numpy.ndarray
        Wanted dot product and weight of every pair, the same for both
        orders of a pair.

    Returns
    -------
    value : float
        Weighted mean squared error of the dot products.
    gradient : numpy.ndarray
        Its derivative with respect to ``x``.
    """
    s = x[:-9].reshape(-1, 3)
    cell = x[-9:].reshape(3, 3)
    a, b = pairs

    fractional = s[spokes.stop] - s[spokes.start] + spokes.image
    vectors = fractional @ cell

    errors = np.sum(vectors[a] * vectors[b], axis=-1) - targets
    value = np.mean(weights * errors**2)

    # Both orders of a pair are present, hence 4 instead of 2.
    slopes = 4.0 * weights * errors / len(errors)
    d_vectors = np.zeros_like(vectors)
    np.add.at(d_vectors, a, slopes[:, np.newaxis] * vectors[b])

    d_fractional = d_vectors @ cell.T
    d_s = np.zeros_like(s)
    np.add.at(d_s, spokes.stop, d_fractional)
    np.subtract.at(d_s, spokes.start, d_fractional)
    d_cell = fractional.T @ d_vectors

    return value, np.concatenate([d_s.reshape(-1), d_cell.reshape(-1)])


def _strain_with_room(x, min_volume, *problem):
    """Return :func:`_strain` plus a penalty on volumes below a minimum."""
    value, gradient = _strain(x, *problem)
    shortfall = np.log(abs(_volume(x)) / min_volume)
    if shortfall < 0:
        value += shortfall**2
        inverse = np.linalg.inv(x[-9:].reshape(3, 3))
        gradient[-9:] += 2 * shortfall * inverse.T.reshape(-1)
    return value, gradient


def _minimize(function, start, args):
    """Return the result of minimizing a function that has a gradient."""
    return scipy.optimize.minimize(
        function,
        x0=start,
        args=args,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000},
    )


def _volume(x):
    """Return the volume of the cell, negative if it is left-handed."""
    return np.linalg.det(x[-9:].reshape(3, 3))


def _resize_factor(scaled_positions, cell, spokes):
    """Return how much larger the net has to be for its building blocks.

    A net resized by this factor has edges as long as the blocks ask for on
    average, and its original shape.
    """
    fractional = (
        scaled_positions[spokes.stop]
        - scaled_positions[spokes.start]
        + spokes.image
    )
    length, wanted = (
        np.mean(np.linalg.norm(vectors, axis=1))
        for vectors in (fractional @ cell, spokes.wanted)
    )
    return wanted / length


def _resize(topology, edges, scaled_positions, cell):
    """Return a copy of a topology with new node positions and cell.

    Edge slots are put back halfway between their nodes, and the neighbor
    list keeps its order so that permutations found on the original
    topology stay valid.
    """
    positions = scaled_positions @ cell
    neighbors = [
        [None] * len(topology.neighbor_list[slot])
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
