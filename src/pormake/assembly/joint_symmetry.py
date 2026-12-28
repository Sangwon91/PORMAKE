"""Find the symmetry that joined blocks can have, and give it to them.

The joints alone tell which operations could map a structure onto itself.
Every block is put at the mean of its neighbors, which has one solution, and
the operations are those that map these positions and the joints onto each
other [1]_. Measured positions enter only where a structure has parts that are
not joined, to put them where they are (:mod:`pormake.assembly.joint_net`).
Each group of these operations says how a symmetric arrangement may move
without losing its symmetry.

:mod:`pormake.assembly.settling` uses this module to relax arrangements.

References
----------
.. [1] O. Delgado-Friedrichs and M. O'Keeffe, Identification of and symmetry
   computation for crystal nets, Acta Cryst. A 59, 351 (2003).
"""

from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import cached_property
from typing import NamedTuple

import numpy as np
import scipy.sparse
from numpy.typing import NDArray

from ..nets.group_names import name_space_group
from ..nets.operations import IDENTITY, NetGroup, subgroups_of
from .block_images import Action, Comparison, Shapes, best_rotations
from .group_elements import (
    inverse_of,
    is_closed,
    product_table,
    subset_elements,
)
from .joint_net import JointNet, kinds_of, rms_length
from .moving_vectors import Arrangement
from .rigid_blocks import STRAINS, RigidBlocks
from .scaler import FOLDING_VOLUME_FRACTION

# The same where only the largest turn counts, which is compared with a degree or
# more. Blocks from crystals are not quite as symmetric as their type.
NEARLY_EXACT = 0.02

# A structure with more operations times blocks than this, like a supercell of
# thousands of blocks, is relaxed without symmetry, to save memory.
MAX_IMAGES = 1_000_000


class Subgroup(NamedTuple):
    """A group and the numbers of its elements in the full group.

    There is no group, but the identity, if equal places cannot be told apart.
    """

    group: NetGroup | None
    members: NDArray[np.int64]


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

    def __init__(self, model: RigidBlocks) -> None:
        """Find the group."""
        self.model = model
        joints = np.hstack([model.first, model.second, model.images])
        centers = np.array([block.centroid for block in model.blocks])
        self.net = JointNet(
            kinds_of(model.blocks),
            joints,
            centers @ np.linalg.inv(model.placed.cell),
        )
        self.x, self.lattice = self.net.x, self.net.cell
        self.layers = self.net.layers
        unique = self.net.permutation(np.eye(3, dtype=int), np.zeros(3))
        operations = IDENTITY
        if self.net.is_simple and unique is not None:
            found = self.net.symmetry()
            n_images = len(found.rotations) * found.n_t * model.n
            operations = found if n_images <= MAX_IMAGES else IDENTITY
        group = NetGroup(operations, self.net) if unique is not None else None
        self.full = Subgroup(group, np.arange(group.order if group else 1))
        self._symbols: dict[bytes, str] = {}

    def min_volume(self, cell: NDArray[np.float64]) -> float:
        """Return the volume below which the net counts as folded up.

        It is a fraction of the volume of the most open form, in which all
        joints are straight and the mean squared distance between joined
        blocks is that of the blocks at hand. A cell that is smaller already
        must not lose more.
        """
        model = self.model
        first, second = (
            np.linalg.norm([model.points[b][p] for b, p in side], axis=1)
            for side in (model.first, model.second)
        )
        size = rms_length((first + second)[:, None])
        # Along directions without joints the cell keeps its size.
        given, widest = (
            np.linalg.det(edges @ edges.T) ** 0.5
            for edges in (
                self.net.connected @ cell,
                self.net.connected @ self.lattice * size,
            )
        )
        share = min(1.0, FOLDING_VOLUME_FRACTION * widest / given)
        return share * abs(float(np.linalg.det(cell)))

    def action(
        self, members: NDArray[np.int64], cell: NDArray[np.float64]
    ) -> Action:
        """Return what some operations do in a cell made symmetric for them.

        Parameters
        ----------
        members : numpy.ndarray of int
            Numbers of the operations in the full group.
        cell : numpy.ndarray of shape (3, 3)
            Lattice vectors as rows.
        """
        all_rotations, hands, bodies, points = self._images
        rotations = all_rotations[members]
        cell = _symmetric_cell(cell, np.unique(rotations, axis=0))
        inverse = np.linalg.inv(cell)
        return Action(
            rotations,
            inverse @ np.swapaxes(rotations, 1, 2) @ cell,
            hands[members],
            bodies[members],
            points[members],
            cell,
            self.full.group,
            members,
        )

    @cached_property
    def _images(
        self,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.integer],
        NDArray[np.int64],
    ]:
        """Return what all operations do, whatever the cell.

        Returns
        -------
        tuple of numpy.ndarray
            The attributes ``rotations``, ``hands``, ``bodies`` and ``points``
            of :class:`Action`.
        """
        n, group = self.model.n, self.full.group
        slots: NDArray[np.integer]
        if group is None:
            slots = np.arange(self.net.n_slots)[None]
            rotations, n_t = np.eye(3, dtype=int)[None], 1
        else:
            slots, n_t = group.slot_permutations, group.n_t
            rotations = group.operations.rotations
        return (
            np.repeat(rotations, n_t, axis=0),
            np.repeat(np.rint(np.linalg.det(rotations)), n_t),
            slots[:, :n],
            self._image_points(rotations, slots[:, n:] - n),
        )

    @cached_property
    def _point_numbers(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Return the numbers of the points on both sides of all joints."""
        starts = np.cumsum([0, *map(len, self.model.points)])
        first, second = self.model.first, self.model.second
        return (
            starts[first[:, 0]] + first[:, 1],
            starts[second[:, 0]] + second[:, 1],
        )

    def _image_points(
        self, rotations: NDArray[np.int64], joints: NDArray[np.integer]
    ) -> NDArray[np.int64]:
        """Return the image of every connection point under operations.

        Parameters
        ----------
        rotations : numpy.ndarray of int, shape (p, 3, 3)
        joints : numpy.ndarray of int, shape (p t, m)
            The joint that each joint is mapped to by each rotation, followed
            by each translation.
        """
        first, second = self._point_numbers
        n_points = sum(map(len, self.model.points))
        images = np.tile(np.arange(n_points), (len(joints), 1))
        vectors = self.net.vectors() @ self.lattice
        n_t = len(joints) // len(rotations)
        for p, rotation in enumerate(rotations):
            rows = slice(p * n_t, (p + 1) * n_t)
            target = joints[rows]
            # A joint may be mapped to another one with its sides exchanged.
            moved = self.net.vectors() @ rotation.T @ self.lattice
            # Blocks at the same place are joined by a vector of length zero.
            # Then there is no operation but the identity.
            same = np.einsum("mi,tmi->tm", moved, vectors[target]) >= 0
            images[rows, first] = np.where(same, first[target], second[target])
            images[rows, second] = np.where(same, second[target], first[target])
        return images

    def closed_groups(
        self, chosen: Iterable[NDArray[np.int64]]
    ) -> Iterator[NDArray[np.int64]]:
        """Yield those sets of operations that are groups.

        Parameters
        ----------
        chosen : iterable of numpy.ndarray of int
            Sets of operations. Those that are not closed under products are
            left out.
        """
        for members in chosen:
            if self.full.group is None or is_closed(self.full.group, members):
                yield members

    def images(
        self, members: NDArray[np.int64]
    ) -> Iterator[tuple[int, NDArray[np.int64]]]:
        """Yield what becomes of a group under all other operations.

        A cube that keeps only one of its threefold axes can keep any of the
        four.

        Parameters
        ----------
        members : numpy.ndarray of int
            Numbers of the operations of the group.

        Yields
        ------
        element : int
            An operation of the full group, but none that differs from an
            earlier one only by an operation of the group.
        images : numpy.ndarray of int
            Numbers of the operations of the group that has its axes where
            this one maps those of the given group.
        """
        group = self.full.group
        if group is None or len(members) == 1:
            return
        left = np.ones(group.order, dtype=bool)
        left[members] = False
        while left.any():
            element = int(np.argmax(left))
            coset = product_table(group, [element], members)[0]
            left[coset] = False
            back = inverse_of(group, element)
            yield element, np.sort(product_table(group, coset, [back])[:, 0])

    def image(
        self, shapes: "Shapes", element: int, arrangement: Arrangement
    ) -> Arrangement:
        """Return an arrangement as one of the operations maps it.

        It is the same structure if the blocks have the symmetry. Otherwise
        each of them is turned as well as possible.

        Parameters
        ----------
        shapes : Shapes
            Compares the blocks.
        element : int
            Number of the operation in the full group.
        arrangement : Arrangement
            Where the blocks are.
        """
        operation = self.action(np.array([element]), arrangement.cell)
        (rotation,) = operation.rotations
        back = np.rint(np.linalg.inv(rotation)).astype(int)
        cell = _symmetric_cell(arrangement.cell, back[None])
        turn = np.linalg.solve(arrangement.cell, rotation.T @ cell)
        operation = replace(operation, turns=turn[None], cell=cell, group=None)
        comparison = shapes.compare(operation, arrangement)
        return symmetrized(self, operation, comparison, arrangement)

    def common(self, comparison: "Comparison") -> Subgroup:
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
        group = self.full.group
        elements = np.flatnonzero(np.isfinite(comparison.turns))
        if (
            group is None
            or len(elements) == len(comparison.turns)
            or not is_closed(group, elements)
        ):
            return self.full
        return self.subgroup(elements)

    def subgroup(self, members: NDArray[np.int64]) -> Subgroup:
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
            group.subgroup(members), subset_elements(group, members)
        )

    def subgroups(self, parent: Subgroup, seen: set[bytes]) -> list[Subgroup]:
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
        for _, elements, _ in subgroups_of(parent.group):
            members = parent.members[subset_elements(parent.group, elements)]
            key = np.sort(members).tobytes()
            if key not in seen:
                seen.add(key)
                group = parent.group.subgroup(elements)
                found.append(Subgroup(group, members))
        return found

    def symbol(self, members: NDArray[np.int64]) -> str:
        """Return the symbol of the group with the given elements."""
        if self.full.group is None or len(members) == 1:
            return "P1"
        members = np.sort(members)
        key = members.tobytes()
        if key not in self._symbols:
            operations = self.full.group.subset(members)
            self._symbols[key], _ = name_space_group(self.lattice, operations)
        return self._symbols[key]


def _symmetric_cell(
    cell: NDArray[np.float64], rotations: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Return the cell closest to a given one that has a symmetry."""
    metrics = np.swapaxes(rotations, 1, 2) @ (cell @ cell.T) @ rotations
    symmetric = np.linalg.cholesky(metrics.mean(axis=0))
    left, _, right = np.linalg.svd(symmetric.T @ cell)
    return symmetric @ (left @ right)


def cell_operations(
    cell: NDArray[np.float64], rotations: NDArray[np.int64], tolerance: float
) -> NDArray[np.int64]:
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


def skew(cell: NDArray[np.float64], rotations: NDArray[np.int64]) -> float:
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


def symmetrized(
    symmetry: Symmetry,
    action: Action,
    comparison: Comparison,
    arrangement: Arrangement,
) -> Arrangement:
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
    mean = action.mean(
        deviations - origin,
        action.bodies,
        np.swapaxes(action.rotations, 1, 2),
    )
    return Arrangement(
        (symmetry.x + origin + mean) @ action.cell,
        arrangement.rotations @ best_rotations(comparison.mean_correction()),
        action.cell,
    )


def symmetric_motions(
    action: Action, layers: NDArray[np.float64]
) -> scipy.sparse.csr_matrix:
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
    all_rows, all_columns, all_entries = (
        np.concatenate([np.ravel(part) for part in parts])
        for parts in (rows, columns, entries)
    )
    return scipy.sparse.csr_matrix(
        (all_entries, (all_rows, all_columns)), shape=(6 * n + 6, count)
    )


def breaking_motions(
    action: Action,
    subgroup: Action,
    layers: NDArray[np.float64],
    *,
    max_motions: int | None = None,
) -> scipy.sparse.csr_matrix:
    """Return the motions that keep a subgroup but not the whole group.

    Parameters
    ----------
    action : Action
        The operations of the whole group.
    subgroup : Action
        Some of these operations.
    layers : numpy.ndarray of shape (d, 3)
        Reciprocal directions along which the cell must not be strained.
    max_motions : int, optional
        Return no columns if more motions than this would be needed.

    Returns
    -------
    scipy.sparse.csr_matrix of shape (6 n + 6, m)
        Orthonormal motions as columns.
    """
    motions = symmetric_motions(subgroup, layers)
    whole = symmetric_motions(action, layers)
    # Every motion of the whole group also keeps the subgroup. The
    # difference in dimensions is the number of directions left over.
    # Count them before forming a square matrix for the eigensolver.
    if (
        max_motions is not None
        and motions.shape[1] - whole.shape[1] > max_motions
    ):
        return scipy.sparse.csr_matrix((motions.shape[0], 0))
    shared = (whole.T @ motions).toarray()
    values, vectors = np.linalg.eigh(shared.T @ shared)
    return scipy.sparse.csr_matrix(motions @ vectors[:, values < 0.5])


def kept_directions(turns: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an orthonormal basis of the vectors that a group keeps."""
    projector = turns.mean(axis=0)
    values, vectors = np.linalg.eigh((projector + projector.T) / 2)
    return vectors[:, values > 0.5].T


def kept_strains(
    action: Action, layers: NDArray[np.float64]
) -> NDArray[np.float64]:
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
