"""Find the symmetry that joined blocks can have, and give it to them.

The joints alone tell which operations could map a structure onto itself.
Every block is put at the mean of its neighbors, which has one solution, and
the operations are those that map these positions and the joints onto each
other [1]_. No measured position enters, so there is no tolerance to choose.
Each group of these operations says how a symmetric arrangement may move
without losing its symmetry.

:mod:`pormake.settling` uses this module to relax arrangements.

References
----------
.. [1] O. Delgado-Friedrichs and M. O'Keeffe, Identification of and symmetry
   computation for crystal nets, Acta Cryst. A 59, 351 (2003).
"""

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .rigid_blocks import STRAINS, Arrangement
from .scaler import FOLDING_VOLUME_FRACTION
from .subgroups import (
    _IDENTITY,
    _Group,
    _maximal_subgroups,
    _Net,
    _space_group,
    _wrap,
)
from .twist import unit

# A block may deviate this much (angstrom) from the symmetry of its place, as
# blocks that were cut out of crystals do.
MAX_ASYMMETRY = 0.2

# Two atoms count as images of each other up to this distance (angstrom),
# which is half the length of a triple bond between two carbon atoms.
MAX_ATOM_SHIFT = 0.6

# Positions in a net are compared in steps of this many to a lattice vector,
# and the borders between the steps are shifted by this fraction of it.
STEPS = 1000
BORDER = 2.71828e-4

# A structure with more operations times blocks than this, like a supercell of
# thousands of blocks, is relaxed without symmetry, to save memory.
MAX_IMAGES = 1_000_000


def put_in_order(blocks, joints):
    """Number blocks and joints by their place in the net.

    Where several choices are equally good the first one is taken, and the
    numbers that the blocks happen to have must not decide which one that is.
    Blocks are sorted by their kind and by their position from one of them.
    That one is chosen so that the list of these keys comes first. If this
    leaves a choice, a symmetry of the net connects the possible ones.

    Parameters
    ----------
    blocks : list of BuildingBlock
    joints : array_like of int, shape (m, 7)

    Returns
    -------
    order : numpy.ndarray of int, shape (n,)
        The old number of each block.
    joints : numpy.ndarray of int, shape (m, 7)
        With the new numbers.
    """
    joints = np.array(joints, dtype=int).reshape(-1, 7)
    x = _barycenters(len(blocks), joints[:, 0], joints[:, 2], joints[:, 4:])
    kinds = _kinds(blocks)
    origins = np.flatnonzero(kinds == np.argmin(np.bincount(kinds)))

    def keys(origin):
        # No simple fraction is on the border between two steps.
        steps = np.floor(((x - x[origin]) % 1.0 + BORDER) * STEPS) % STEPS
        return _place_codes(kinds, steps)

    best = min(origins, key=lambda origin: np.sort(keys(origin)).tolist())
    order = np.argsort(keys(best), kind="stable")

    number = np.argsort(order)
    joints[:, [0, 2]] = number[joints[:, [0, 2]]]
    turned = np.array([-1, -1, -1])
    back = np.hstack([joints[:, [2, 3, 0, 1]], joints[:, 4:] * turned])
    swapped = [
        a > b for a, b in zip(joints.tolist(), back.tolist(), strict=True)
    ]
    joints[swapped] = back[swapped]
    return order, joints[np.lexsort(joints.T[::-1])]


def _place_codes(kinds, steps):
    """Return an integer for each block that sorts by kind and position.

    Parameters
    ----------
    kinds : numpy.ndarray of int, shape (n,)
    steps : numpy.ndarray of shape (n, 3)
        Whole numbers from 0 to ``STEPS - 1``.
    """
    strides = np.array([STEPS**2, STEPS, 1], dtype=np.int64)
    return kinds.astype(np.int64) * STEPS**3 + steps.astype(np.int64) @ strides


class JointNet(_Net):
    """Blocks as nodes and joints as edges, to find their symmetry."""

    def __init__(self, x, cell, ends, images, node_types):
        """Take the fractional positions of the blocks and their joints."""
        n, m = len(x), len(images)
        self.cell = cell
        self.n_slots = n + m
        self.nodes, self.edges = np.arange(n), np.arange(n, n + m)
        self.node_types = node_types
        self.x = x
        self.tree = cKDTree(_wrap(x), boxsize=1.0)
        self.edge_ends = ends
        self.edge_cells = images
        self.edge_tags = np.zeros(m, dtype=int)
        rows = self._edge_rows(*ends, images)
        self.edge_order = np.lexsort(rows)
        self.sorted_edges = rows[:, self.edge_order]
        # The positions solve linear equations, so only rounding errors have
        # to be tolerated.
        lengths = np.linalg.norm(self.vectors() @ cell, axis=1)
        self.tolerance = 1e-3 * lengths.mean()
        self.fractional_tolerance = self.tolerance * np.linalg.norm(
            np.linalg.inv(cell), 2
        )
        self.is_simple = bool(lengths.min() > 10 * self.tolerance)

    def vectors(self):
        """Return the fractional vector of every joint."""
        first, second = self.edge_ends
        return self.x[second] + self.edge_cells - self.x[first]


@dataclass(frozen=True, slots=True)
class Action:
    """What the operations of a group do to blocks in a cell.

    Attributes
    ----------
    rotations : numpy.ndarray of int, shape (g, 3, 3)
        Acting on fractional coordinates as columns.
    turns : numpy.ndarray of shape (g, 3, 3)
        The same for Cartesian vectors as rows, exactly orthogonal.
    hands : numpy.ndarray of shape (g,)
        -1 for operations that turn a left hand into a right one, else 1.
    bodies : numpy.ndarray of int, shape (g, n)
        The block that each block is mapped to.
    points : numpy.ndarray of int, shape (g, k)
        The same for connection points, counted through all blocks.
    cell : numpy.ndarray of shape (3, 3)
        A cell that has the symmetry.
    """

    rotations: np.ndarray
    turns: np.ndarray
    hands: np.ndarray
    bodies: np.ndarray
    points: np.ndarray
    cell: np.ndarray

    def subset(self, members):
        """Return the action of some of the operations."""
        return Action(
            self.rotations[members],
            self.turns[members],
            self.hands[members],
            self.bodies[members],
            self.points[members],
            self.cell,
        )

    def orbits(self):
        """Return the first image of each block and what leads back.

        Returns
        -------
        first : numpy.ndarray of int, shape (n,)
            The equivalent block with the lowest number.
        element : numpy.ndarray of int, shape (n,)
            An operation that maps this one to the block.
        """
        first = self.bodies.min(axis=0)
        images = self.bodies[:, first]
        return first, np.argmax(images == np.arange(len(first)), axis=0)


class Subgroup(NamedTuple):
    """A group and the numbers of its elements in the full group."""

    group: _Group
    members: np.ndarray


class Symmetry:
    """All operations that the joints allow.

    Parameters
    ----------
    model : RigidBlocks
        The joined blocks.

    Attributes
    ----------
    x : numpy.ndarray of shape (n, 3)
        Fractional positions with each block at the mean of its neighbors.
    lattice : numpy.ndarray of shape (3, 3)
        The cell in which these positions leave the net most open, for a root
        mean square distance of 1 between joined blocks.
    layers : numpy.ndarray of shape (d, 3)
        Reciprocal directions (fractional) along which nothing is connected.
    full : Subgroup
        The group of all operations.
    """

    def __init__(self, model):
        """Find the group."""
        self.model = model
        first, second = model.first[:, 0], model.second[:, 0]
        self.x = _barycenters(model.n, first, second, model.images)
        vectors = self.x[second] + model.images - self.x[first]
        # Of all cells with the same sum of squared distances between joined
        # blocks, the one with this metric is the largest. Moving the blocks
        # away from the mean of their neighbors makes that sum larger.
        spread, axes = np.linalg.eigh(vectors.T @ vectors)
        flat = spread < 1e-9 * spread[-1]
        self.layers, self._connected = axes[:, flat].T, axes[:, ~flat].T
        spread[flat] = spread[-1]
        self.lattice = np.linalg.cholesky((axes / spread) @ axes.T)
        self.lattice /= _rms_length(vectors @ self.lattice)

        self.net = JointNet(
            self.x,
            self.lattice,
            (first, second),
            model.images,
            _kinds(model.blocks),
        )
        unique = self.net.permutation(np.eye(3, dtype=int), np.zeros(3))
        operations = _IDENTITY
        if self.net.is_simple and unique is not None:
            found = self.net.symmetry()
            n_images = len(found.rotations) * found.n_t * model.n
            operations = found if n_images <= MAX_IMAGES else _IDENTITY
        group = _Group(operations, self.net) if unique is not None else None
        self.full = Subgroup(group, np.arange(group.order if group else 1))

    def min_volume(self, cell):
        """Return the volume below which the net counts as folded up.

        It is a fraction of the volume of the most open form, in which all
        joints are straight and the mean squared distance between joined
        blocks is that of the blocks at hand. A cell that is smaller already
        must not lose more.
        """
        model = self.model
        reach = sum(
            np.linalg.norm([model.points[b][p] for b, p in side], axis=1)
            for side in (model.first, model.second)
        )
        size = _rms_length(reach[:, None])
        # Along directions without joints the cell keeps its size.
        given, widest = (
            np.linalg.det(edges @ edges.T) ** 0.5
            for edges in (
                self._connected @ cell,
                self._connected @ self.lattice * size,
            )
        )
        share = min(1.0, FOLDING_VOLUME_FRACTION * widest / given)
        return share * abs(np.linalg.det(cell))

    def action(self, members, cell):
        """Return what some operations do in a cell made symmetric for them.

        Parameters
        ----------
        members : numpy.ndarray of int
            Numbers of the operations in the full group.
        cell : numpy.ndarray of shape (3, 3)
            Lattice vectors as rows.
        """
        n = self.model.n
        if self.full.group is None:
            slots = np.arange(self.net.n_slots)[None]
            rotations = np.eye(3, dtype=int)[None]
        else:
            slots = self.full.group.slot_permutations[members]
            rotations = self.full.group.operations.rotations[
                members // self.full.group.n_t
            ]
        cell = _symmetric_cell(cell, rotations)
        inverse = np.linalg.inv(cell)
        return Action(
            rotations,
            inverse @ np.swapaxes(rotations, 1, 2) @ cell,
            np.rint(np.linalg.det(rotations)),
            slots[:, :n],
            self._image_points(rotations, slots[:, n:] - n),
            cell,
        )

    @cached_property
    def _point_numbers(self):
        """Return the numbers of the points on both sides of all joints."""
        starts = np.cumsum([0, *map(len, self.model.points)])
        return tuple(
            starts[side[:, 0]] + side[:, 1]
            for side in (self.model.first, self.model.second)
        )

    def _image_points(self, rotations, joints):
        """Return the image of every connection point under operations."""
        first, second = self._point_numbers
        n_points = sum(map(len, self.model.points))
        images = np.tile(np.arange(n_points), (len(rotations), 1))
        vectors = self.net.vectors()
        for image, rotation, target in zip(
            images, rotations, joints, strict=True
        ):
            # A joint may be mapped to another one with its sides exchanged.
            moved = vectors @ rotation.T @ self.lattice
            along = vectors[target] @ self.lattice
            # Blocks at the same place are joined by a vector of length zero.
            # Then there is no operation but the identity.
            same = np.einsum("mi,mi->m", moved, along) >= 0
            image[first] = np.where(same, first[target], second[target])
            image[second] = np.where(same, second[target], first[target])
        return images

    def closed_groups(self, chosen):
        """Yield those sets of operations that are groups.

        Parameters
        ----------
        chosen : iterable of numpy.ndarray of int
            Sets of operations. Those that are not closed under products are
            left out.
        """
        for members in chosen:
            if self.full.group is None or _is_closed(self.full.group, members):
                yield members

    def common(self, comparison):
        """Return the group of the operations that all blocks can have.

        Blocks are bound to their joints, so an operation is ruled out if it
        maps one of them onto a block of another shape or hand.

        Parameters
        ----------
        comparison : Comparison
            An arrangement compared with its images under all operations.

        Returns
        -------
        Subgroup
            The full group if there is no such group.
        """
        elements = np.flatnonzero(np.isfinite(comparison.turns).all(axis=1))
        if len(elements) == len(comparison.turns) or not _is_closed(
            self.full.group, elements
        ):
            return self.full
        return self.subgroup(elements)

    def subgroup(self, members):
        """Return the group that consists of some operations.

        Parameters
        ----------
        members : numpy.ndarray of int
            Their numbers in the full group, in any order.
        """
        group = self.full.group
        if group is None:
            return self.full
        members = np.sort(members)
        return Subgroup(
            _Group(group.subset(members), self.net),
            _subset_elements(group, members),
        )

    def subgroups(self, parent, seen):
        """Return the maximal subgroups of a group, one of each kind.

        Parameters
        ----------
        parent : Subgroup
            The group.
        seen : set of bytes
            Groups that are left out. Those returned are added.
        """
        if parent.group is None or parent.group.order == 1:
            return []
        found = []
        for _, elements, _ in _maximal_subgroups(parent.group):
            members = parent.members[_subset_elements(parent.group, elements)]
            key = np.sort(members).tobytes()
            if key not in seen:
                seen.add(key)
                group = _Group(parent.group.subset(elements), self.net)
                found.append(Subgroup(group, members))
        return found

    def symbol(self, members):
        """Return the symbol of the group with the given elements.

        It is empty where there is no spglib, as in web browsers, but for
        the group of the identity alone.
        """
        if self.full.group is None or len(members) == 1:
            return "P1"
        operations = self.full.group.subset(np.sort(members))
        try:
            return _space_group(self.lattice, operations)[0]
        except ModuleNotFoundError:
            return ""


def _rms_length(vectors):
    """Return the root mean square of the lengths of vectors."""
    return np.mean(np.sum(np.square(vectors), axis=1)) ** 0.5


def _barycenters(n, first, second, images):
    """Return fractional positions with each node at its neighbors' mean.

    Parameters
    ----------
    n : int
        Number of nodes.
    first, second : numpy.ndarray of int, shape (m,)
        Ends of the edges.
    images : numpy.ndarray of int, shape (m, 3)
        Lattice translations of the second ends.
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
    return x - (means / np.bincount(parts)[:, None])[parts]


def _kinds(blocks):
    """Return a number for each block that only its composition decides."""
    keys = [
        (b.n_connection_points, *np.sort(b.atoms.numbers).tolist())
        for b in blocks
    ]
    numbers = {key: i for i, key in enumerate(sorted(set(keys)))}
    return np.array([numbers[key] for key in keys])


def _symmetric_cell(cell, rotations):
    """Return the cell closest to a given one that has a symmetry."""
    metrics = np.swapaxes(rotations, 1, 2) @ (cell @ cell.T) @ rotations
    symmetric = np.linalg.cholesky(metrics.mean(axis=0))
    left, _, right = np.linalg.svd(symmetric.T @ cell)
    return symmetric @ (left @ right)


def cell_operations(cell, rotations, tolerance):
    """Return which operations a cell has, whatever is in it.

    Parameters
    ----------
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    rotations : numpy.ndarray of int, shape (g, 3, 3)
        The operations, acting on fractional coordinates as columns.
    tolerance : float
        How much they may change a length, relative to it.

    Returns
    -------
    numpy.ndarray of int
        Their numbers.
    """
    turns = cell.T @ rotations @ np.linalg.inv(cell).T
    changes = np.swapaxes(turns, 1, 2) @ turns - np.eye(3)
    return np.flatnonzero(
        np.linalg.norm(changes, 2, axis=(1, 2)) <= 2 * tolerance
    )


def skew(cell, rotations):
    """Return how far a cell is from having a symmetry.

    Parameters
    ----------
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    rotations : numpy.ndarray of int, shape (g, 3, 3)
        The operations, acting on fractional coordinates as columns.

    Returns
    -------
    float
        Largest relative change of a length that makes the cell symmetric.
    """
    strained = np.linalg.solve(cell, _symmetric_cell(cell, rotations))
    return float(np.linalg.norm(strained - np.eye(3), 2))


def _codes(vectors, modulus):
    """Return one integer for each translation modulo the cell."""
    return (vectors % modulus) @ np.array([modulus**2, modulus, 1])


def _element(group, rotations, translations):
    """Return the numbers of elements given by rotation and translation."""
    codes = _codes(group.t, group.modulus)
    order = np.argsort(codes)
    found = order[
        np.searchsorted(
            codes, _codes(translations, group.modulus), sorter=order
        )
    ]
    return rotations * group.n_t + found


def _is_closed(group, members):
    """Return whether the products of some elements are among them."""
    if len(members) in (1, group.order):
        return True
    p, t = np.divmod(members, group.n_t)
    pairs = np.ix_(p, p)
    products = _element(
        group,
        group.product[pairs],
        group.t[group.excess[pairs]]
        + group.t[group.rotated[np.ix_(p, t)]]
        + group.t[t][:, None],
    )
    return bool(np.isin(products, members).all())


def _subset_elements(group, members):
    """Return the elements in the order of ``group.subset(members)``."""
    p, t = np.divmod(members, group.n_t)
    rotations, first = np.unique(p, return_index=True)
    translations = group.t[t[first]][:, None] + group.t[t[p == 0]]
    return _element(group, rotations[:, None], translations).ravel()


# --- Symmetric arrangements -------------------------------------------------


@dataclass(frozen=True, slots=True)
class Comparison:
    """How an arrangement differs from its images under operations.

    Attributes
    ----------
    corrections : numpy.ndarray of shape (g, n, 3, 3)
        Per operation the rotation that turns each block onto the image of
        the block that is mapped to it.
    turns : numpy.ndarray of shape (g, n)
        The angles of these rotations in degrees, infinite where the image is
        another block or has the other hand.
    """

    corrections: np.ndarray
    turns: np.ndarray

    def subset(self, members):
        """Return the comparison for some of the operations."""
        return Comparison(self.corrections[members], self.turns[members])


class Shapes:
    """Compares blocks with their images under the operations of a group."""

    def __init__(self, model):
        """Number the connection points and atoms of all blocks."""
        self.model = model
        self.owners = np.repeat(np.arange(model.n), [*map(len, model.points)])
        self.points = np.concatenate(model.points)
        self.directions = np.concatenate(model.directions)
        # The angle of a hinge is free, so it has no shape to compare.
        self.solid = ~model.hinges

    def compare(self, action, arrangement):
        """Compare an arrangement with its images.

        Parameters
        ----------
        action : Action
            The operations.
        arrangement : Arrangement
            Where the blocks are.

        Returns
        -------
        Comparison
        """
        n = self.model.n
        corrections = np.tile(np.eye(3), (len(action.turns), n, 1, 1))
        turns = np.zeros((len(action.turns), n))
        points = np.stack(
            [
                _turned(v, self.owners, arrangement)
                for v in (self.points, self.directions)
            ]
        )[:, self.solid[self.owners]]
        match_atoms = self._atom_matcher(arrangement)
        rows = np.flatnonzero(self.solid[self.owners])
        number = np.full(len(self.owners), -1)
        number[rows] = np.arange(len(rows))
        for g, turn in enumerate(action.turns):
            own = points[:, number[action.points[g][rows]]]
            goal = self.owners[action.points[g][rows]]
            images = points @ turn
            products = _summed_products(
                n, np.tile(goal, 2), np.vstack(own), np.vstack(images)
            )
            rotation = self._block_rotations(products)
            more, fits = match_atoms(turn, action.bodies[g], rotation)
            rotation = self._block_rotations(products + more)
            errors = np.einsum("smi,mij->smj", own, rotation[goal]) - images
            off = np.linalg.norm(errors, axis=2).max(axis=0) > MAX_ASYMMETRY
            fits[goal[off]] = False
            corrections[g] = rotation
            turns[g] = np.where(fits, _angles(rotation), np.inf)
        return Comparison(corrections, turns)

    def _block_rotations(self, products):
        """Return the rotations of all blocks. Hinges do not turn."""
        rotations = np.tile(np.eye(3), (len(products), 1, 1))
        rotations[self.solid] = best_rotations(products[self.solid])
        return rotations

    def _atom_matcher(self, arrangement):
        """Return a function that finds the images of all atoms.

        Returns
        -------
        callable
            Takes the matrix of an operation, the image of each block and
            the rotations that bring each block close to what is mapped to
            it. It returns for each block the summed products of its atoms
            and their images, and whether all atoms have one.
        """
        model = self.model
        # Hydrogen atoms follow the atom they are bonded to or, as in a methyl
        # group, turn about it so easily that no symmetry depends on them.
        solid = self.solid[model.atoms.bodies] & (model.numbers > 1)
        bodies, numbers = model.atoms.bodies[solid], model.numbers[solid]
        atoms = _turned(model.atoms.vectors[solid], bodies, arrangement)

        # Other blocks and elements are far away in additional dimensions.
        def labeled(positions, blocks):
            return np.column_stack([positions, 100.0 * blocks, 100.0 * numbers])

        tree = cKDTree(labeled(atoms, bodies)) if len(atoms) else None

        def match(turn, images, rotations):
            fits = np.ones(model.n, dtype=bool)
            if tree is None:
                return 0.0, fits
            goal, moved = images[bodies], atoms @ turn
            back = np.einsum("mj,mij->mi", moved, rotations[goal])
            distances, found = tree.query(
                labeled(back, goal), distance_upper_bound=MAX_ATOM_SHIFT
            )
            near = np.isfinite(distances)
            fits[goal[~near]] = False
            fits[bodies[np.bincount(found[near], minlength=len(atoms)) > 1]] = (
                False
            )
            return (
                _summed_products(
                    model.n, goal[near], atoms[found[near]], moved[near]
                ),
                fits,
            )

        return match

    def average(self, action, arrangement):
        """Return connection points that have the symmetry of a group.

        They are the means over all blocks that are mapped to each block.

        Returns
        -------
        points, directions : list of numpy.ndarray of shape (k, 3)
            In the frame of each block.
        """
        means = []
        for vectors in (self.points, self.directions):
            placed = _turned(vectors, self.owners, arrangement)
            total = np.zeros_like(placed)
            for turn, target in zip(action.turns, action.points, strict=True):
                np.add.at(total, target, placed @ turn)
            mean = np.einsum(
                "mj,mij->mi",
                total / len(action.turns),
                arrangement.rotations[self.owners],
            )
            solid = self.solid[self.owners]
            means.append(np.where(solid[:, None], mean, vectors))
        means[1] = unit(means[1])
        ends = np.cumsum([*map(len, self.model.points)])[:-1]
        return tuple(np.split(mean, ends) for mean in means)


def _turned(vectors, bodies, arrangement):
    """Return vectors in space that are given in the frames of blocks."""
    return np.einsum("mi,mij->mj", vectors, arrangement.rotations[bodies])


def _summed_products(n, bodies, vectors, others):
    """Return the sum of the outer products of vectors for each block."""
    total = np.zeros((n, 3, 3))
    np.add.at(total, bodies, vectors[:, :, None] * others[:, None])
    return total


def _angles(rotations):
    """Return the angles of rotation matrices in degrees."""
    trace = np.trace(rotations, axis1=1, axis2=2)
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def best_rotations(products):
    """Return proper rotations that turn vectors onto others.

    Parameters
    ----------
    products : numpy.ndarray of shape (n, 3, 3)
        Sums of the products of the components of vectors (rows) and of those
        they should become (columns).
    """
    # Where the vectors leave a rotation open, the smallest one is taken.
    size = np.abs(products).max(axis=(1, 2), keepdims=True) + 1e-9
    left, _, right = np.linalg.svd(products + 1e-6 * size * np.eye(3))
    left[:, :, 2] *= np.sign(np.linalg.det(left @ right))[:, None]
    return left @ right


def symmetrized(symmetry, action, comparison, arrangement):
    """Return the mean of an arrangement and all its images.

    Parameters
    ----------
    symmetry : Symmetry
        Symmetry of the joints.
    action : Action
        The operations.
    comparison : Comparison
        The arrangement compared with its images under these operations.
    arrangement : Arrangement
        Where the blocks are.
    """
    # The operations act on deviations from the positions that have them all.
    fractional = arrangement.centers @ np.linalg.inv(arrangement.cell)
    deviations = fractional - symmetry.x
    origin = deviations.mean(axis=0)
    total = np.zeros_like(deviations)
    for rotation, bodies in zip(action.rotations, action.bodies, strict=True):
        total[bodies] += (deviations - origin) @ rotation.T
    centers = symmetry.x + origin + total / len(action.bodies)
    return Arrangement(
        centers @ action.cell,
        arrangement.rotations
        @ best_rotations(comparison.corrections.mean(axis=0)),
        action.cell,
    )


def symmetric_motions(action, layers):
    """Return the motions of all blocks and the cell that keep a symmetry.

    Every block moves as the first of its equivalents, turned by the
    operation that leads to it, and that one moves only in ways that the
    operations keep that leave it in place.

    Parameters
    ----------
    action : Action
        The operations.
    layers : numpy.ndarray of shape (d, 3)
        Reciprocal directions along which the cell must not be strained.

    Returns
    -------
    scipy.sparse.csr_matrix of shape (6 n + 6, m)
        Orthonormal motions as columns.
    """
    n = action.bodies.shape[1]
    first, element = action.orbits()
    rows, columns, entries = [], [], []
    count = 0
    # Rotation vectors do not change sign with an inversion.
    signs = (np.ones(len(action.hands)), action.hands)
    for body in np.unique(first):
        fixed = action.bodies[:, body] == body
        members = np.flatnonzero(first == body)
        leads = element[members]
        for offset, sign in zip((0, 3 * n), signs, strict=True):
            turns = action.turns * sign[:, None, None]
            for axis in kept_directions(turns[fixed]):
                moved = axis @ turns[leads] / len(members) ** 0.5
                rows.append(offset + 3 * members[:, None] + np.arange(3))
                columns.append(np.full(moved.size, count))
                entries.append(moved)
                count += 1
    for strain in kept_strains(action, layers):
        rows.append(6 * n + np.arange(6))
        columns.append(np.full(6, count))
        entries.append(strain)
        count += 1
    rows, columns, entries = (
        np.concatenate([np.ravel(part) for part in parts])
        for parts in (rows, columns, entries)
    )
    return scipy.sparse.csr_matrix(
        (entries, (rows, columns)), shape=(6 * n + 6, count)
    )


def breaking_motions(action, subgroup, layers):
    """Return the motions that keep a subgroup but not the whole group.

    Parameters
    ----------
    action : Action
        The operations of the whole group.
    subgroup : Action
        Some of these operations.
    layers : numpy.ndarray of shape (d, 3)
        Reciprocal directions along which the cell must not be strained.

    Returns
    -------
    scipy.sparse.csr_matrix of shape (6 n + 6, m)
        Orthonormal motions as columns.
    """
    motions = symmetric_motions(subgroup, layers)
    shared = (symmetric_motions(action, layers).T @ motions).toarray()
    values, vectors = np.linalg.eigh(shared.T @ shared)
    return scipy.sparse.csr_matrix(motions @ vectors[:, values < 0.5])


def kept_directions(turns):
    """Return an orthonormal basis of the vectors that a group keeps."""
    projector = turns.mean(axis=0)
    values, vectors = np.linalg.eigh((projector + projector.T) / 2)
    return vectors[:, values > 0.5].T


def kept_strains(action, layers):
    """Return the strains of a cell that keep a symmetry and layers apart."""
    images = np.einsum("gji,kjl,glm->gkim", action.turns, STRAINS, action.turns)
    projector = np.einsum("gkim,lim->kl", images, STRAINS) / len(images)
    normals = layers @ np.linalg.inv(action.cell).T
    if len(normals):
        axes = np.linalg.svd(normals)[2][: len(normals)]
        inside = np.eye(3) - axes.T @ axes
        within = inside @ STRAINS @ inside
        projector = projector @ np.einsum("kij,lij->kl", within, STRAINS)
    values, vectors = np.linalg.eigh((projector + projector.T) / 2)
    return vectors[:, values > 0.5].T
