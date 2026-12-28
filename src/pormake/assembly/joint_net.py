"""The net that joined blocks form, and one way to describe it.

Every block is put at the mean of its neighbors, which has one solution for a
connected net [1]_. So these positions follow from the joints alone.

Separate parts, such as layers in one cell or nets that interpenetrate, are
not joined, so the joints do not tell where they are relative to each other.
This is taken from the blocks at hand, and corrected a little so that the
parts have all the symmetry that they nearly have.

The same structure can be described in many ways: its blocks can have any
numbers, its lattice vectors any names, and it can be turned. Where several
arrangements are equally good, none of this may decide between them. So
:func:`standard_frame` numbers and names everything by the net itself, and
turns it to a standard orientation.

References
----------
.. [1] O. Delgado-Friedrichs and M. O'Keeffe, Identification of and symmetry
   computation for crystal nets, Acta Cryst. A 59, 351 (2003).
"""

import itertools
from collections.abc import Sequence
from typing import NamedTuple, override

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from ase.geometry import minkowski_reduce
from numpy.typing import ArrayLike, NDArray
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..blocks.periodic_block import Block
from ..nets.operations import NetSlots, Operations, wrap_into_cell

# Positions are compared in steps of this many to a lattice vector, and the
# borders between the steps are shifted by this fraction of it.
STEPS = 1000
BORDER = 2.71828e-4

# Separate parts have a symmetry if none of their blocks is farther than this
# from the image of another one. The unit is the root mean square distance
# between joined blocks. The first value that gives a group is used.
PART_TOLERANCES = (0.2, 0.05, 0.01)

# Lattice vectors of the net that differ in length by less than this fraction
# are equally short.
SAME_LENGTH = 1e-3

# Blocks that are closer than this fraction of the lattice vectors are at one
# place. Rounding errors are smaller, and other blocks are farther apart.
SAME_PLACE = 1e-6

# If the squares of all fractional vectors between joined blocks add up to
# less than this, all are zero but for rounding errors.
CLOSED = 1e-12


class JointNet(NetSlots):
    """Blocks as nodes and joints as edges.

    Parameters
    ----------
    kinds : numpy.ndarray of int, shape (n,)
        Blocks of different kinds are not equivalent.
    joints : numpy.ndarray of int, shape (m, 7)
        As for :class:`~pormake.assembly.rigid_blocks.RigidBlocks`.
    placed : numpy.ndarray of shape (n, 3)
        Fractional positions of the blocks at hand.

    Attributes
    ----------
    x : numpy.ndarray of shape (n, 3)
        Fractional positions with each block at the mean of its neighbors.
    cell : numpy.ndarray of shape (3, 3)
        The cell in which these positions leave the net most open, for a root
        mean square distance of 1 between joined blocks.
    layers, connected : numpy.ndarray of shape (d, 3), (3 - d, 3)
        Reciprocal directions (fractional) along which nothing is connected,
        and those along which something is.
    have_own_places : bool
        Whether no two blocks are at the same place.
    """

    # NetSlots takes everything from a Topology, and here there is none.
    def __init__(  # pyright: ignore[reportMissingSuperCall]
        self,
        kinds: NDArray[np.int64],
        joints: NDArray[np.int64],
        placed: NDArray[np.float64],
    ) -> None:
        """Find the positions."""
        n, m = len(kinds), len(joints)
        first, second, images = joints[:, 0], joints[:, 2], joints[:, 4:]
        self.n_slots = n + m
        self.nodes, self.edges = np.arange(n), np.arange(n, n + m)
        self.node_types = kinds
        self.edge_ends = first, second
        self.edge_cells = images
        self.edge_tags = np.zeros(m, dtype=int)
        rows = self._edge_rows(first, second, images)
        self.edge_order = np.lexsort(rows)
        self.sorted_edges = rows[:, self.edge_order]

        self.parts, x = _barycenters(n, first, second, images)
        vectors = x[second] + images - x[first]
        # Of all cells with the same sum of squared distances between joined
        # blocks, the one with this metric is the largest. Moving the blocks
        # away from the mean of their neighbors makes that sum larger.
        spread, axes = np.linalg.eigh(vectors.T @ vectors)
        if spread[-1] < CLOSED:
            # Nothing repeats, as in a cage. Then all vectors are zero.
            self._stay_closed(x, placed)
            return
        flat = spread < 1e-9 * spread[-1]
        self.layers, self.connected = axes[:, flat].T, axes[:, ~flat].T
        spread[flat] = spread[-1]
        self.cell = np.linalg.cholesky((axes / spread) @ axes.T)
        self.cell /= rms_length(vectors @ self.cell)

        # The positions solve linear equations, so only rounding errors have
        # to be tolerated.
        lengths = np.linalg.norm(vectors @ self.cell, axis=1)
        self._place(x, 1e-3 * lengths.mean())
        self.is_simple = bool(lengths.min() > 10 * self.tolerance)
        if self.parts.any():
            self._place(x + self._shifts(x, placed), self.tolerance)

    def _stay_closed(
        self, x: NDArray[np.float64], placed: NDArray[np.float64]
    ) -> None:
        """Describe closed parts, of which each has all blocks at one place.

        The joints tell nothing about the cell and which blocks are
        equivalent. So no direction is connected and no block has a place of
        its own.
        """
        self.layers, self.connected = np.eye(3), np.empty((0, 3))
        self.cell = np.eye(3)
        self.is_simple = False
        self._place(x, SAME_PLACE)
        if self.parts.any():
            self._place(x + self._shifts(x, placed), SAME_PLACE)

    def _place(self, x: NDArray[np.float64], tolerance: float) -> None:
        """Set the positions and how far apart equal ones may be."""
        self.x = x
        self.tree = cKDTree(wrap_into_cell(x), boxsize=1.0)
        self.have_own_places = not self.tree.query_pairs(SAME_PLACE)
        self.tolerance = tolerance
        self.fractional_tolerance = tolerance * np.linalg.norm(
            np.linalg.inv(self.cell), 2
        )

    @override
    def permutation(
        self, rotation: NDArray[np.int64], offset: NDArray[np.float64]
    ) -> NDArray[np.int32] | None:
        """Return the slot that every slot is mapped to.

        Returns
        -------
        numpy.ndarray or None
            None if the operation is not a symmetry, or if two blocks are at
            one place, such as two linkers side by side. The place does not
            tell which of them is the image.
        """
        if not self.have_own_places:
            return None
        return super().permutation(rotation, offset)

    def vectors(self) -> NDArray[np.float64]:
        """Return the fractional vector of every joint."""
        first, second = self.edge_ends
        vectors: NDArray[np.float64] = (
            self.x[second] + self.edge_cells - self.x[first]
        )
        return vectors

    def _shifts(
        self, x: NDArray[np.float64], placed: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return how far each block is moved with the part it belongs to.

        Parameters
        ----------
        x : numpy.ndarray of shape (n, 3)
            Positions, with the mean of each part at zero.
        placed : numpy.ndarray of shape (n, 3)
            Positions of the blocks at hand.
        """
        shifts = np.zeros((self.parts.max() + 1, 3))
        np.add.at(shifts, self.parts, placed - x)
        shifts /= np.bincount(self.parts)[:, None]
        shifts -= shifts[0]
        strict = self.tolerance
        for tolerance in PART_TOLERANCES if self.is_simple else ():
            self._place(x + shifts[self.parts], tolerance)
            corrected = self._corrected(x, shifts)
            if corrected is not None:
                shifts = corrected
                break
        self.tolerance = strict
        return shifts[self.parts]

    def _corrected(
        self, x: NDArray[np.float64], shifts: NDArray[np.float64]
    ) -> NDArray[np.float64] | None:
        """Return the shifts closest to given ones with an exact symmetry.

        Parameters
        ----------
        x : numpy.ndarray of shape (n, 3)
            Exact positions within each part.
        shifts : numpy.ndarray of shape (p, 3)
            Shifts of the parts, which are close to having a symmetry.

        Returns
        -------
        numpy.ndarray of shape (p, 3) or None
            None if there are none that have all operations.
        """
        identity = np.eye(3, dtype=int)
        if self.permutation(identity, np.zeros(3)) is None:
            return None
        found = self.symmetry()
        moves = [(identity, t) for t in found.translations]
        moves += zip(found.rotations, found.offsets, strict=True)
        firsts = np.unique(self.parts, return_index=True)[1]
        matrices, goals = [], []
        for rotation, offset in moves:
            match = self._match_nodes(self.x @ rotation.T + offset)
            assert match is not None
            image, cells = match
            # If part p is mapped to part q, R s_p + t - s_q is this vector.
            sums = (x[image] + cells - x @ rotation.T)[firsts]
            targets = self.parts[image[firsts]]
            for p in range(1, len(firsts)):
                matrix = np.zeros((3, len(firsts), 3))
                matrix[:, p] += rotation
                matrix[:, 0] -= rotation
                matrix[:, targets[p]] -= identity
                matrix[:, targets[0]] += identity
                matrices.append(matrix.reshape(3, -1))
                goals.append(sums[p] - sums[0])
        matrix, goal = np.vstack(matrices), np.concatenate(goals)
        missing = goal - matrix @ shifts.ravel()
        step = np.linalg.lstsq(matrix, missing, rcond=1e-9)[0]
        if np.abs(matrix @ step - missing).max() > 1e-6:
            return None
        corrected: NDArray[np.float64] = shifts + step.reshape(-1, 3)
        return corrected


class Frame(NamedTuple):
    """How a structure is numbered, named and turned to describe it.

    Attributes
    ----------
    order : numpy.ndarray of int, shape (n,)
        The old number of each block.
    joints : numpy.ndarray of int, shape (m, 7)
        With the new numbers and lattice vectors.
    basis : numpy.ndarray of int, shape (3, 3)
        The new lattice vectors, as rows, in terms of the old ones.
    turn : numpy.ndarray of shape (3, 3)
        The rotation of all positions, for row vectors.
    """

    order: NDArray[np.integer]
    joints: NDArray[np.int64]
    basis: NDArray[np.int64]
    turn: NDArray[np.float64]


def standard_frame(
    blocks: Sequence[Block],
    joints: ArrayLike,
    cell: NDArray[np.float64],
) -> Frame:
    """Describe joined blocks in a way that only the net decides.

    The lattice vectors are the shortest ones of the net. Blocks are sorted by
    their kind and by their position from one of them. The names of the
    vectors and the first block are chosen so that the list of these keys
    comes first. If this leaves a choice, a symmetry of the net connects the
    possible ones. That which changes the names least is taken.

    Parameters
    ----------
    blocks : list of BuildingBlock
    joints : array_like of int, shape (m, 7)
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.

    Returns
    -------
    Frame
    """
    joints = np.array(joints, dtype=int).reshape(-1, 7)
    if not len(joints):
        same = np.eye(3, dtype=int)
        return Frame(np.arange(len(blocks)), joints, same, np.eye(3))
    kinds = kinds_of(blocks)
    centers = np.array([block.centroid for block in blocks])
    net = JointNet(kinds, joints, centers @ np.linalg.inv(cell))
    # Several joints may connect the same places. They count as well.
    middles = net.x[joints[:, 0]] + net.vectors() / 2
    places = np.vstack([net.x, middles])
    labels = np.append(kinds, np.full(len(joints), kinds.max() + 1))

    operations = _proper_operations(net)
    origins = _different_origins(net, operations)
    best = None
    for basis in _shortest_bases(_metric(net, cell), np.linalg.det(cell)):
        moved = places @ np.linalg.inv(basis)
        for origin in origins:
            # No simple fraction is on the border between two steps.
            steps = (moved - moved[origin]) % 1.0 + BORDER
            codes = _place_codes(labels, np.floor(steps * STEPS) % STEPS)
            key = np.sort(codes)
            if best is None or _comes_first(key, best[0]):
                best = key, codes[: len(kinds)], basis
    assert best is not None
    _, codes, basis = best
    order: NDArray[np.integer] = np.argsort(codes, kind="stable")
    if operations is not None:
        bases = basis @ np.swapaxes(operations.rotations, 1, 2)
        changes = np.abs(bases - np.eye(3)).sum(axis=(1, 2))
        least = int(np.argmin(changes))
        images = _images(
            net, operations.rotations[least], operations.offsets[least]
        )
        order, basis = images[order], bases[least]
    axes, upright = np.linalg.qr((basis @ cell).T)
    turn = axes * np.sign(np.diag(upright))
    return Frame(order, _renamed(joints, order, basis), basis, turn)


def _renamed(
    joints: NDArray[np.int64],
    order: NDArray[np.integer],
    basis: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Return sorted joints with other numbers of blocks and vectors."""
    joints = joints.copy()
    number = np.argsort(order)
    joints[:, [0, 2]] = number[joints[:, [0, 2]]]
    joints[:, 4:] = np.rint(joints[:, 4:] @ np.linalg.inv(basis))
    turned = np.array([-1, -1, -1])
    back = np.hstack([joints[:, [2, 3, 0, 1]], joints[:, 4:] * turned])
    swapped = [
        a > b for a, b in zip(joints.tolist(), back.tolist(), strict=True)
    ]
    joints[swapped] = back[swapped]
    return joints[np.lexsort(joints.T[::-1])]


def _metric(net: JointNet, cell: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the products of the lattice vectors of the net with each other.

    Nothing in the net tells the size and direction of the vectors between
    layers or rods, so there those of the given cell count.
    """
    if not len(net.layers):
        return net.cell @ net.cell.T
    if not len(net.connected):
        return cell @ cell.T
    vectors = net.vectors()
    normals = net.layers @ np.linalg.inv(cell).T
    apart = np.linalg.svd(normals)[2][: len(normals)] @ np.linalg.inv(cell)
    scale = np.sum((vectors @ cell) ** 2) / len(net.connected)
    return np.linalg.inv(vectors.T @ vectors + scale * apart.T @ apart)


def _shortest_bases(
    metric: NDArray[np.float64], hand: float
) -> NDArray[np.int64]:
    """Return all sets of three lattice vectors that are the shortest ones.

    Of those with the same lengths, the angles decide. What is left are the
    images of one of them under the rotations of the lattice.

    Parameters
    ----------
    metric : numpy.ndarray of shape (3, 3)
        Products of the lattice vectors with each other.
    hand : float
        The sets have a determinant with the same sign.

    Returns
    -------
    numpy.ndarray of int, shape (k, 3, 3)
        Coefficients of the vectors, as rows. The sets are in a fixed order.
    """
    cell = np.linalg.cholesky(metric)
    basis, to_basis = minkowski_reduce(cell)
    steps = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    lengths = np.linalg.norm(steps @ basis, axis=1)
    shortest = np.sort(np.linalg.norm(basis, axis=1))
    chosen = [
        np.flatnonzero(np.abs(lengths - wanted) <= SAME_LENGTH * wanted)
        for wanted in shortest
    ]
    triples = np.stack(np.meshgrid(*chosen, indexing="ij"), axis=-1)
    triples = steps[triples.reshape(-1, 3)] @ np.rint(to_basis).astype(int)
    hands = np.rint(np.linalg.det(triples))
    triples = triples[hands == np.sign(hand)]
    products = triples @ metric @ np.swapaxes(triples, 1, 2)
    # Different angles do not have the same sum with these factors.
    sums = products[:, [0, 0, 1], [1, 2, 2]] @ [1.0, 2**0.5, np.pi]
    limit = sums.min() + SAME_LENGTH * shortest[-1] ** 2
    # Rounding decides which of equally short vectors a reduction names first.
    shortest_triples: NDArray[np.int64] = np.unique(
        triples[sums <= limit], axis=0
    )[::-1]
    return shortest_triples


def _proper_operations(net: JointNet) -> Operations | None:
    """Return the operations of a net that keep every hand, None if unknown."""
    identity = np.eye(3, dtype=int)
    if not net.is_simple or net.permutation(identity, np.zeros(3)) is None:
        return None
    found = net.symmetry()
    proper = np.linalg.det(found.rotations) > 0
    return Operations(
        found.rotations[proper], found.offsets[proper], found.translations
    )


def _images(
    net: JointNet, rotation: NDArray[np.int64], offset: NDArray[np.float64]
) -> NDArray[np.integer]:
    """Return the image of every slot under an operation that the net has."""
    images = net.permutation(rotation, offset)
    assert images is not None
    return images


def _different_origins(
    net: JointNet, operations: Operations | None
) -> NDArray[np.integer]:
    """Return blocks of the rarest kind that no rotation maps to each other."""
    kinds = net.node_types
    rarest = np.flatnonzero(kinds == np.argmin(np.bincount(kinds)))
    if operations is None:
        return rarest
    n = len(kinds)
    identity = operations.rotations[0]
    # Every operation is one of the rotations followed by a translation.
    shifted = [_images(net, identity, t)[:n] for t in operations.translations]
    first = np.min(shifted, axis=0)
    turned = [
        first[_images(net, rotation, offset)[:n]]
        for rotation, offset in zip(
            operations.rotations, operations.offsets, strict=True
        )
    ]
    first = np.min(turned, axis=0)
    return np.unique(first[rarest])


def _comes_first(key: NDArray[np.int64], other: NDArray[np.int64]) -> bool:
    """Return whether a list of numbers comes before another one."""
    different = np.flatnonzero(key != other)
    if not len(different):
        return False
    return bool(key[different[0]] < other[different[0]])


def _place_codes(
    kinds: NDArray[np.int64], steps: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Return an integer for each block that sorts by kind and position.

    Parameters
    ----------
    kinds : numpy.ndarray of int, shape (n,)
    steps : numpy.ndarray of shape (n, 3)
        Whole numbers from 0 to ``STEPS - 1``.
    """
    strides = np.array([STEPS**2, STEPS, 1], dtype=np.int64)
    return kinds.astype(np.int64) * STEPS**3 + steps.astype(np.int64) @ strides


def _barycenters(
    n: int,
    first: NDArray[np.int64],
    second: NDArray[np.int64],
    images: NDArray[np.int64],
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Return fractional positions with each node at its neighbors' mean.

    Parameters
    ----------
    n : int
        Number of nodes.
    first, second : numpy.ndarray of int, shape (m,)
        Ends of the edges.
    images : numpy.ndarray of int, shape (m, 3)
        Lattice translations of the second ends.

    Returns
    -------
    parts : numpy.ndarray of int, shape (n,)
        To which connected part each node belongs.
    x : numpy.ndarray of shape (n, 3)
        The positions. The mean of each part is zero.
    """
    joined = scipy.sparse.csr_matrix(
        (np.ones(len(first)), (first, second)), shape=(n, n)
    )
    joined = joined + joined.T
    degrees = np.asarray(joined.sum(axis=1)).ravel()
    laplacian = scipy.sparse.diags(degrees) - joined
    pull = np.zeros((n, 3))
    np.add.at(pull, first, images)
    np.add.at(pull, second, -images)
    # Each connected part can be shifted. One of its nodes is held at first,
    # and then the mean position becomes zero.
    n_parts, parts = connected_components(joined, directed=False)
    held = np.zeros(n)
    held[np.unique(parts, return_index=True)[1]] = 1.0
    x = scipy.sparse.linalg.spsolve(
        (laplacian + scipy.sparse.diags(held)).tocsc(), pull
    ).reshape(n, 3)
    means = np.zeros((n_parts, 3))
    np.add.at(means, parts, x)
    return parts, x - (means / np.bincount(parts)[:, None])[parts]


def kinds_of(
    blocks: Sequence[Block],
) -> NDArray[np.int64]:
    """Return a number for each block that only its composition decides."""
    keys = [
        (b.n_connection_points, *np.sort(b.atoms.numbers).tolist())
        for b in blocks
    ]
    numbers = {key: i for i, key in enumerate(sorted(set(keys)))}
    return np.array([numbers[key] for key in keys])


def rms_length(vectors: NDArray[np.float64]) -> float:
    """Return the root mean square of the lengths of vectors."""
    return float(np.mean(np.sum(np.square(vectors), axis=1)) ** 0.5)
