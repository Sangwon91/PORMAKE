"""Let all blocks of a structure settle, together with its cell.

A builder that puts every linker on the straight line between two nodes bends
the joints of linkers that are themselves bent, like an imidazolate or the
oxygen of a zeolite. In the crystal the nodes turn, the linkers move off the
line and nothing is strained. :func:`settle` finds such an arrangement: it
moves and turns rigid blocks, and strains the cell, until the joints are as
good as they can be (:mod:`pormake.rigid_blocks`). Joints, bonds and their
lattice translations stay as they are, and so does the hand of every block.

Three things make the result more than the nearest minimum.

Symmetry
    The joints alone tell which operations could map the structure onto
    itself. Every block is put at the mean of its neighbors, which has one
    solution, and the operations are those that map these positions and the
    joints onto each other [1]_. No measured position enters, so there is no
    tolerance to choose. An arrangement that obeys a group of operations is
    relaxed with motions that keep the group. Forces cannot break a symmetry,
    so a minimum among these motions is a stationary point for all others,
    too. Blocks that were cut out of crystals are not quite symmetric. They
    are replaced by their mean over the group meanwhile, and find their own
    place in the symmetric cell at the end.

Starts
    A bent linker may point to several sides of the line. Which sides are
    equivalent is again a matter of symmetry: a group leaves each linker only
    those directions that the operations keep that map it onto itself. So
    the groups are tried from the full one downwards, and in each of them the
    bends start towards the other arms of the neighboring nodes, away from
    them, and to either side.

Choice
    The least strain wins. Differences below ``SAME_STRAIN`` say nothing,
    because blocks are not known better than that, and then the more
    symmetric arrangement is taken. If the gain over the given arrangement is
    that small, nothing is changed at all.

Some nets fold up like a scissor lift when their linkers are bent, and lose
their pores without any strain. The positions at the mean of the neighbors
tell the largest volume that the joints allow, and less than half of it is not
taken for a framework any more.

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
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .rigid_blocks import MAX_STEPS, STRAINS, Arrangement, RigidBlocks
from .scaler import FOLDING_VOLUME_FRACTION
from .subgroups import (
    _IDENTITY,
    _Group,
    _maximal_subgroups,
    _Net,
    _space_group,
    _wrap,
)
from .twist import REFERENCE, unit

# Strains per joint that differ by less than this are equal. It is the strain
# of a gap of 0.01 angstrom or a bend of 1.5 degrees, about the accuracy of
# the shapes of blocks.
SAME_STRAIN = 0.01

# A block may deviate this much (angstrom) from the symmetry of its place, as
# blocks that were cut out of crystals do.
MAX_ASYMMETRY = 0.2

# Two atoms count as images of each other up to this distance (angstrom). It
# is less than half the distance between any two atoms of the same element.
MAX_ATOM_SHIFT = 0.6

# An arrangement is made symmetric if no block has to turn farther than one
# of these limits (degrees). The first that gives a group is used, and the
# next ones as alternatives.
TURN_LIMITS = (20.0, 5.0, 1.0)

# Bounds of the search over groups: groups looked at, steps down from the
# full group, and blocks relaxed, counted once for each start.
MAX_GROUPS = 40
MAX_DEPTH = 3
MAX_RELAXED_BLOCKS = 6000

# Starts are compared after this many steps, and only the best goes on.
FIRST_STEPS = 10

# Two starts are the same if no bend differs by more than this (radians).
SAME_BEND = 1e-2

# Directions of a bend, as angles about the line between the neighbors that
# are counted from the other arms of these neighbors.
BEND_ANGLES = (0, 180, 90, 270)


@dataclass(frozen=True, slots=True)
class Settled:
    """Result of :func:`settle`.

    Attributes
    ----------
    blocks : list of BuildingBlock
        Placed copies of the blocks.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    changed : bool
        False if the given arrangement was kept.
    strain_before, strain : float
        Strain of all joints and contacts, before and after.
    space_group : str
        Symbol of the symmetry that was kept while the blocks moved.
    folded : bool
        Whether the net had to be kept from folding up, so that the blocks do
        not determine its volume.
    """

    blocks: list
    cell: np.ndarray
    changed: bool
    strain_before: float
    strain: float
    space_group: str
    folded: bool


class _Candidate(NamedTuple):
    """An arrangement, its strain and the symmetry it was relaxed with.

    Attributes
    ----------
    arrangement : Arrangement
    strain : float
        With blocks that are made symmetric.
    strains : numpy.ndarray of shape (k, 6)
        What the cell may do without losing the symmetry.
    order : int
        Number of operations.
    space_group : str
    """

    arrangement: Arrangement
    strain: float
    strains: np.ndarray
    order: int
    space_group: str


def settle(blocks, joints, cell):
    """Move rigid blocks and the cell until the joints fit best.

    Parameters
    ----------
    blocks : list of BuildingBlock
        Placed blocks. They are not modified.
    joints : array_like of int, shape (m, 7)
        Per joint a block, the number of its connection point, the other
        block and its connection point, and the lattice translation of the
        other block.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.

    Returns
    -------
    Settled
        Has the given blocks and cell if they cannot be improved noticeably.
    """
    model = RigidBlocks(blocks, joints, cell)
    before = model.strain(model.placed)
    same = SAME_STRAIN * len(model.first)
    unchanged = Settled(
        blocks, model.placed.cell, False, before, before, "", False
    )
    if before <= same:
        return unchanged

    given = _Given(model)
    model.min_volume = given.symmetry.min_volume(model.placed.cell)
    candidates = _settle_bends(given, same) if model.bent.any() else []
    if not any(c.strain <= same for c in candidates):
        candidates += _settle_as_placed(given, freely=not candidates)
    best = _choose(candidates, same)
    arrangement, strain = _with_own_shapes(model, best, same)
    if not strain < before - same:
        return unchanged
    arrangement = model.lay_hinges(arrangement)
    return Settled(
        model.placed_blocks(arrangement),
        arrangement.cell,
        True,
        before,
        strain,
        best.space_group,
        bool(abs(np.linalg.det(arrangement.cell)) < model.min_volume),
    )


def _with_own_shapes(model, candidate, same):
    """Let the blocks find their own place in a cell that stays symmetric.

    Returns
    -------
    arrangement : Arrangement
    strain : float
    """
    strain = model.strain(candidate.arrangement)
    if strain <= candidate.strain + same:
        return candidate.arrangement, strain
    motions = scipy.sparse.block_diag(
        [scipy.sparse.identity(6 * model.n), candidate.strains.T], "csr"
    )
    return model.relax(candidate.arrangement, motions, FIRST_STEPS)


def _choose(candidates, same):
    """Return the most symmetric of the candidates with the least strain.

    Among equally symmetric ones the largest cell wins, since the pores of a
    crystal are filled when it grows.
    """
    least = min(c.strain for c in candidates)
    good = [c for c in candidates if c.strain <= least + same]
    order = max(c.order for c in good)
    good = [c for c in good if c.order == order]
    volumes = np.array([abs(np.linalg.det(c.arrangement.cell)) for c in good])
    return good[int(np.argmax(volumes > volumes.max() * (1 - 1e-4)))]


# --- Symmetry of the joints -------------------------------------------------


class _JointNet(_Net):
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
class _Action:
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
        return _Action(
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


class _Subgroup(NamedTuple):
    """A group and the numbers of its elements in the full group."""

    group: _Group
    members: np.ndarray


class _Symmetry:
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
        The cell in which these positions leave the net most open.
    layers : numpy.ndarray of shape (d, 3)
        Reciprocal directions (fractional) along which nothing is connected.
    full : _Subgroup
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

        self.net = _JointNet(
            self.x,
            self.lattice,
            (first, second),
            model.images,
            _kinds(model.blocks),
        )
        unique = self.net.permutation(np.eye(3, dtype=int), np.zeros(3))
        operations = (
            self.net.symmetry()
            if self.net.is_simple and unique is not None
            else _IDENTITY
        )
        group = _Group(operations, self.net) if unique is not None else None
        self.full = _Subgroup(group, np.arange(group.order if group else 1))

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
        lengths = np.linalg.norm(self.net.vectors() @ self.lattice, axis=1)
        size = (np.sum(reach**2) / np.sum(lengths**2)) ** 0.5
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
        return _Action(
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
            same = np.einsum("mi,mi->m", moved, along) > 0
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

    def subgroups(self, parent, seen):
        """Return the maximal subgroups of a group, one of each kind.

        Parameters
        ----------
        parent : _Subgroup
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
                found.append(_Subgroup(group, members))
        return found

    def symbol(self, members):
        """Return the symbol of the group with the given elements."""
        if self.full.group is None or len(members) == 1:
            return "P1"
        operations = self.full.group.subset(np.sort(members))
        return _space_group(self.lattice, operations)[0]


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
    laplacian = np.zeros((n, n))
    np.add.at(laplacian, (first, first), 1.0)
    np.add.at(laplacian, (second, second), 1.0)
    np.add.at(laplacian, (first, second), -1.0)
    np.add.at(laplacian, (second, first), -1.0)
    pull = np.zeros((n, 3))
    np.add.at(pull, first, images)
    np.add.at(pull, second, -images)
    # Each connected part can be shifted. Its mean position becomes zero.
    _, parts = connected_components(laplacian != 0, directed=False)
    return np.linalg.solve(laplacian + (parts[:, None] == parts), pull)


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
class _Comparison:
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
        return _Comparison(self.corrections[members], self.turns[members])


class _Shapes:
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
        action : _Action
            The operations.
        arrangement : Arrangement
            Where the blocks are.

        Returns
        -------
        _Comparison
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
            rotation = self._best_rotations(products)
            more, fits = match_atoms(turn, action.bodies[g], rotation)
            rotation = self._best_rotations(products + more)
            errors = np.einsum("smi,mij->smj", own, rotation[goal]) - images
            off = np.linalg.norm(errors, axis=2).max(axis=0) > MAX_ASYMMETRY
            fits[goal[off]] = False
            corrections[g] = rotation
            turns[g] = np.where(fits, _angles(rotation), np.inf)
        return _Comparison(corrections, turns)

    def _best_rotations(self, products):
        """Return the rotations of all blocks. Hinges do not turn."""
        rotations = np.tile(np.eye(3), (len(products), 1, 1))
        rotations[self.solid] = _best_rotations(products[self.solid])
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


def _best_rotations(products):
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


def _symmetrized(symmetry, action, comparison, arrangement):
    """Return the mean of an arrangement and all its images.

    Parameters
    ----------
    symmetry : _Symmetry
        Symmetry of the joints.
    action : _Action
        The operations.
    comparison : _Comparison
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
        @ _best_rotations(comparison.corrections.mean(axis=0)),
        action.cell,
    )


def _symmetric_motions(action, layers):
    """Return the motions of all blocks and the cell that keep a symmetry.

    Every block moves as the first of its equivalents, turned by the
    operation that leads to it, and that one moves only in ways that the
    operations keep that leave it in place.

    Parameters
    ----------
    action : _Action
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
            for axis in _kept_directions(turns[fixed]):
                moved = axis @ turns[leads] / len(members) ** 0.5
                rows.append(offset + 3 * members[:, None] + np.arange(3))
                columns.append(np.full(moved.size, count))
                entries.append(moved)
                count += 1
    for strain in _kept_strains(action, layers):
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


def _kept_directions(turns):
    """Return an orthonormal basis of the vectors that a group keeps."""
    projector = turns.mean(axis=0)
    values, vectors = np.linalg.eigh((projector + projector.T) / 2)
    return vectors[:, values > 0.5].T


def _kept_strains(action, layers):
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


def _relax(model, symmetry, shapes, action, arrangement, steps):
    """Relax a symmetric arrangement with symmetric motions and shapes."""
    model.set_shapes(*shapes.average(action, arrangement))
    motions = _symmetric_motions(action, symmetry.layers)
    relaxed, strain = model.relax(arrangement, motions, steps)
    model.set_shapes(model.points, model.directions)
    return relaxed, strain


# --- Candidates -------------------------------------------------------------


class _Given:
    """The given arrangement, its symmetry and how well it obeys it.

    Attributes
    ----------
    model : RigidBlocks
        The joined blocks.
    symmetry : _Symmetry
        Symmetry of the joints.
    shapes : _Shapes
        Compares the blocks.
    action : _Action
        All operations of the joints.
    comparison : _Comparison
        The arrangement compared with its images under them.
    """

    def __init__(self, model):
        """Compare the given arrangement with all its images."""
        self.model = model
        self.symmetry = _Symmetry(model)
        self.shapes = _Shapes(model)
        self.action = self.symmetry.action(
            self.symmetry.full.members, model.placed.cell
        )
        self.comparison = self.shapes.compare(self.action, model.placed)


def _settle_as_placed(given, freely):
    """Relax the given arrangement with the symmetry that it nearly has.

    Parameters
    ----------
    given : _Given
        The arrangement to start from.
    freely : bool
        Whether to relax it without any symmetry, too.

    Returns
    -------
    list of _Candidate
    """
    model, symmetry, shapes = given.model, given.symmetry, given.shapes
    turns = given.comparison.turns.max(axis=1)
    chosen = [np.flatnonzero(turns <= limit) for limit in TURN_LIMITS]
    if freely:
        chosen.append(np.array([0]))

    candidates, done = [], set()
    for members in symmetry.closed_groups(chosen):
        if members.tobytes() in done:
            continue
        done.add(members.tobytes())
        action, comparison = given.action, given.comparison
        if len(members) < len(turns):
            action = symmetry.action(members, model.placed.cell)
            comparison = shapes.compare(action, model.placed)
        start = _symmetrized(symmetry, action, comparison, model.placed)
        relaxed = _relax(model, symmetry, shapes, action, start, MAX_STEPS)
        candidates.append(_candidate(symmetry, members, action, relaxed))
    return candidates


def _candidate(symmetry, members, action, relaxed):
    """Describe a relaxed arrangement and the group it was relaxed with."""
    return _Candidate(
        *relaxed,
        _kept_strains(action, symmetry.layers),
        len(members),
        symmetry.symbol(members),
    )


def _settle_bends(given, same):
    """Lay the bent linkers anew in every way that is worth trying.

    The groups are visited from the full one downwards. An arrangement
    without noticeable strain ends the search after the groups of the same
    size, as no smaller one can do better. Otherwise it goes on below the
    best group of a step, as long as that is noticeably better than those
    above it, and below all groups that the blocks cannot have.

    Parameters
    ----------
    given : _Given
        The arrangement to start from.
    same : float
        Strain that is not noticeable.

    Returns
    -------
    list of _Candidate
    """
    bends = _Bends(given)
    symmetry = given.symmetry
    candidates, best = [], np.inf
    budget = MAX_RELAXED_BLOCKS
    fitting = 0  # Size of the groups that leave no noticeable strain.
    seen = set()
    level = [symmetry.full]
    n_groups = 1
    for _ in range(MAX_DEPTH + 1):
        impossible, possible = [], []
        for group in level:
            if len(group.members) < fitting:
                return candidates
            attempt = bends.settle(group.members, same)
            budget -= attempt.n_relaxed * given.model.n
            if attempt.strain is None:
                impossible.append(group)
                continue
            possible.append((attempt.strain, group))
            if attempt.candidate is not None:
                candidates.append(attempt.candidate)
            if attempt.strain <= same:
                fitting = len(group.members)
            if budget < 0:
                return candidates
        if fitting:
            return candidates
        parents = impossible
        if possible:
            strain, group = min(possible, key=lambda pair: pair[0])
            if strain < best - same:
                best = strain
                parents = [*impossible, group]
        level = []
        for parent in parents:
            level += symmetry.subgroups(parent, seen)
        level.sort(key=lambda group: -len(group.members))
        level = level[: MAX_GROUPS - n_groups]
        n_groups += len(level)
    return candidates


class _Attempt(NamedTuple):
    """What came out of the starts that a group allows.

    Attributes
    ----------
    strain : float or None
        The least strain, or None if the blocks cannot have the symmetry.
    candidate : _Candidate or None
        The arrangement with this strain, unless a larger group led to it
        already.
    n_relaxed : int
        How many arrangements were relaxed.
    """

    strain: float | None
    candidate: _Candidate | None
    n_relaxed: int


class _Bends:
    """Starts of the search for the sides that bent linkers point to.

    Parameters
    ----------
    given : _Given
        The arrangement to start from.
    """

    def __init__(self, given):
        """Find the line and the sides of every bent linker."""
        self.given = given
        self.model = model = given.model
        self.action = given.action
        self.linkers = np.flatnonzero(model.bent)
        self.tried = []
        self.back = np.swapaxes(self.action.turns, 1, 2)
        cell = self.action.cell
        self.reference = unit(REFERENCE @ cell)
        self.axes, self.leans = self._sides(given.symmetry.net.vectors() @ cell)

    def _sides(self, vectors):
        """Return the line of every bent linker and where its bend may go.

        Parameters
        ----------
        vectors : numpy.ndarray of shape (m, 3)
            Vectors of the joints when every block is at the mean of its
            neighbors.

        Returns
        -------
        axes : dict of int to numpy.ndarray
            Direction of the line between the neighbors, per linker.
        leans : dict of int to numpy.ndarray
            Direction across it towards the other joints of the neighbors.
            It is zero if they cancel each other.
        """
        model = self.model
        arms = unit(vectors)
        total = np.zeros((model.n, 3))
        np.add.at(total, model.first[:, 0], arms)
        np.add.at(total, model.second[:, 0], -arms)
        outward = {int(k): {} for k in self.linkers}
        for sides, others, sign in (
            (model.first, model.second, 1),
            (model.second, model.first, -1),
        ):
            for (body, point), (other, _), arm in zip(
                sides.tolist(), others.tolist(), sign * arms, strict=True
            ):
                if body in outward:
                    outward[body][point] = arm, total[other] + arm
        axes, leans = {}, {}
        for body, ends in outward.items():
            (start, near), (stop, far) = ends[0], ends[1]
            axis = unit(stop - start)
            axes[body] = axis * (1 if axis @ self.reference > 0 else -1)
            lean = near + far
            leans[body] = lean - (lean @ axis) * axis
        return axes, leans

    def _choices(self, action, body):
        """Return the directions for the bend of a linker, best guess first.

        Only a direction that all operations keep that leave the linker in
        place is possible.
        """
        axis, lean = self.axes[body], self.leans[body]
        across = np.eye(3) - np.outer(axis, axis)
        kept = _kept_directions(
            across @ action.turns[action.bodies[:, body] == body] @ across
        )
        if not len(kept):
            return []
        clear = np.linalg.norm(lean) > 1e-3
        toward = lean if clear else across @ self.reference
        if len(kept) == 1:
            side = kept[0] @ toward
            if abs(side) < 1e-3:
                side = kept[0] @ self.reference
            return [
                kept[0] * sign * (1 if side > 0 else -1) for sign in (1, -1)
            ]
        toward = unit(toward)
        beside = np.cross(axis, toward)
        return [
            np.cos(angle) * toward + np.sin(angle) * beside
            for angle in np.radians(BEND_ANGLES)
        ]

    def settle(self, members, same):
        """Relax the starts that a group allows.

        Parameters
        ----------
        members : numpy.ndarray of int
            Its elements in the full group.
        same : float
            Strain that is not noticeable.

        Returns
        -------
        _Attempt
        """
        given = self.given
        action = self.action.subset(members)
        first, element = action.orbits()
        bodies = [int(k) for k in self.linkers if first[k] == k]
        choices = [self._choices(action, body) for body in bodies]
        if not all(choices):
            return _Attempt(None, None, 0)

        placed = _symmetrized(
            given.symmetry,
            action,
            given.comparison.subset(members),
            self.model.placed,
        )
        best, least, n_relaxed = None, np.inf, 0
        for k in range(max(map(len, choices))):
            sides = [directions[k % len(directions)] for directions in choices]
            start = self._laid(
                action, element, placed, dict(zip(bodies, sides, strict=True))
            )
            if k == 0 and not self._obeys(action, start):
                return _Attempt(None, None, 0)
            strain, relaxed = self._try(action, start)
            n_relaxed += relaxed is not None
            if strain < least - same:
                best, least = relaxed, strain
        if best is None:
            return _Attempt(least, None, n_relaxed)
        relaxed = self._relax(action, best, MAX_STEPS)
        candidate = _candidate(given.symmetry, members, action, relaxed)
        return _Attempt(candidate.strain, candidate, n_relaxed + 1)

    def _try(self, action, start):
        """Relax a start with a few steps unless it was tried before.

        A start that a larger group has led to keeps the symmetry of that
        group while it relaxes, so nothing new can come out of it. The same
        holds for the image of a start under any operation of the joints.

        Returns
        -------
        strain : float
            Afterwards.
        relaxed : Arrangement or None
            None if the start is known.
        """
        bends = np.zeros((self.model.n, 3))
        for body in self.linkers:
            directions = self.model.directions[body]
            bends[body] = unit(directions.sum(axis=0) @ start.rotations[body])
        for known, strain in self.tried:
            # Operation g maps block b onto bodies[g, b].
            images = np.einsum(
                "gbi,gij->gbj", known[self.action.bodies], self.back
            )
            if (np.abs(images - bends).max(axis=(1, 2)) < SAME_BEND).any():
                return strain, None
        relaxed, strain = self._relax(action, start, FIRST_STEPS)
        self.tried.append((bends, strain))
        return strain, relaxed

    def _relax(self, action, start, steps):
        """Relax a symmetric arrangement."""
        given = self.given
        return _relax(
            self.model, given.symmetry, given.shapes, action, start, steps
        )

    def _obeys(self, action, arrangement):
        """Return whether all blocks have the symmetry of a group."""
        turns = self.given.shapes.compare(action, arrangement).turns
        return bool(turns.max() < TURN_LIMITS[-1])

    def _laid(self, action, element, arrangement, sides):
        """Turn bent linkers so that they bend to the given sides.

        Parameters
        ----------
        action : _Action
            Operations of the group.
        element : numpy.ndarray of int, shape (n,)
            What leads to each block from the first of its equivalents.
        arrangement : Arrangement
            A symmetric arrangement.
        sides : dict of int to numpy.ndarray
            Direction for the first linker of each set of equivalents.
        """
        model = self.model
        centers = arrangement.centers.copy()
        rotations = arrangement.rotations.copy()
        first = action.bodies.min(axis=0)
        for body, side in sides.items():
            own = model.points[body]
            axis = self.axes[body]
            span = (own[1] - own[0]) @ rotations[body]
            axis = axis if span @ axis > 0 else -axis
            directions = model.directions[body]
            # The atoms are on the side that the connections point away from.
            local = np.array([unit(own[1] - own[0]), -directions.sum(axis=0)])
            local = _axes_of(*local)
            rotation = local.T @ _axes_of(axis, side)
            # The center of the connection points stays on the line. That of
            # a hinge is its atom.
            shift = -own.mean(axis=0) @ rotation
            for image in np.flatnonzero(first == body):
                g = element[image]
                rotations[image] = self._image(action, g, body, image, rotation)
                centers[image] += shift @ action.turns[g]
        return Arrangement(centers, rotations, arrangement.cell)

    def _image(self, action, g, body, image, rotation):
        """Return the rotation of a block that is the image of another."""
        if image == body:
            return rotation
        owners = self.given.shapes.owners
        source = np.flatnonzero(owners == body)
        target = action.points[g][source]
        turn = rotation @ action.turns[g]
        shapes = (self.given.shapes.points, self.given.shapes.directions)
        products = sum(v[target].T @ v[source] for v in shapes) @ turn
        return _best_rotations(products[None])[0]


def _axes_of(along, towards):
    """Return a right-handed set of axes from a direction and a side."""
    across = unit(towards - (towards @ along) * along)
    return np.array([along, across, np.cross(along, across)])
