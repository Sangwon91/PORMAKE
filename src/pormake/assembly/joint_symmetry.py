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

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from typing import NamedTuple

import numpy as np
import scipy.sparse
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..nets.operations import IDENTITY, NetGroup, name_space_group, subgroups_of
from ..platform.time_limit import check_time
from .joint_net import JointNet, kinds_of, rms_length
from .rigid_blocks import STRAINS, Arrangement, RigidBlocks
from .scaler import FOLDING_VOLUME_FRACTION
from .twist import unit

# A block may deviate this much (angstrom) from the symmetry of its place, as
# blocks that were cut out of crystals do.
MAX_ASYMMETRY = 0.2

# Two atoms count as images of each other up to this distance (angstrom),
# which is half the length of a triple bond between two carbon atoms.
MAX_ATOM_SHIFT = 0.6

# An operation maps an arrangement onto itself if every atom and connection
# point ends this close (angstrom) to its image, and every block is turned as its
# image (degrees). Copies of a draft in a larger cell differ by 1e-5.
EXACT = 1e-3

# The same where only the largest turn counts, which is compared with a degree or
# more. Blocks from crystals are not quite as symmetric as their type.
NEARLY_EXACT = 0.02

# A structure with more operations times blocks than this, like a supercell of
# thousands of blocks, is relaxed without symmetry, to save memory.
MAX_IMAGES = 1_000_000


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
    group : pormake.nets.operations.NetGroup or None
        The group that the operations are from, None if they are no group.
    members : numpy.ndarray of int, shape (g,)
        Their numbers in it.
    """

    rotations: NDArray[np.int64]
    turns: NDArray[np.float64]
    hands: NDArray[np.float64]
    bodies: NDArray[np.integer]
    points: NDArray[np.int64]
    cell: NDArray[np.float64]
    group: NetGroup | None
    members: NDArray[np.int64]

    def subset(self, members: NDArray[np.int64]) -> "Action":
        """Return the action of some of the operations."""
        return Action(
            self.rotations[members],
            self.turns[members],
            self.hands[members],
            self.bodies[members],
            self.points[members],
            self.cell,
            self.group,
            self.members[members],
        )

    def factors(self) -> list[NDArray[np.int64]]:
        """Return short lists of operations whose products are all.

        Returns
        -------
        list of numpy.ndarray of int
            One operation for each rotation, and the translations that follow.
            Lists with nothing but the identity are left out.
        """
        if self.group is None:
            return [np.arange(len(self.members))]
        kinds = self.members // self.group.n_t
        rotations = np.unique(kinds, return_index=True)[1]
        lists = rotations, np.flatnonzero(kinds == 0)
        return [chosen for chosen in lists if len(chosen) > 1]

    def mean(
        self,
        values: NDArray[np.float64],
        images: NDArray[np.integer],
        turns: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the mean of what all operations make of some vectors.

        Parameters
        ----------
        values : numpy.ndarray of shape (k, 3)
            The vectors.
        images : numpy.ndarray of int, shape (g, k)
            The place that each operation moves each of them to.
        turns : numpy.ndarray of shape (g, 3, 3)
            What it does to vectors as rows.
        """
        for chosen in self.factors():
            total = np.zeros_like(values)
            for image, turn in zip(images[chosen], turns[chosen], strict=True):
                total[image] += values @ turn
            values = total / len(chosen)
        return values

    def orbits(self) -> tuple[NDArray[np.integer], NDArray[np.int64]]:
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
        return tuple(
            starts[side[:, 0]] + side[:, 1]
            for side in (self.model.first, self.model.second)
        )

    def _image_points(
        self, rotations: NDArray[np.int64], joints: NDArray[np.int64]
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
            if self.full.group is None or _is_closed(self.full.group, members):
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
            coset = _products(group, [element], members)[0]
            left[coset] = False
            back = _inverse(group, element)
            yield element, np.sort(_products(group, coset, [back])[:, 0])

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
            or not _is_closed(group, elements)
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
            group.subgroup(members), _subset_elements(group, members)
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
            members = parent.members[_subset_elements(parent.group, elements)]
            key = np.sort(members).tobytes()
            if key not in seen:
                seen.add(key)
                group = parent.group.subgroup(elements)
                found.append(Subgroup(group, members))
        return found

    def symbol(self, members: NDArray[np.int64]) -> str:
        """Return the symbol of the group with the given elements.

        It is empty where there is no spglib, as in web browsers, but for
        the group of the identity alone.
        """
        if self.full.group is None or len(members) == 1:
            return "P1"
        members = np.sort(members)
        key = members.tobytes()
        if key not in self._symbols:
            operations = self.full.group.subset(members)
            try:
                self._symbols[key] = name_space_group(self.lattice, operations)[
                    0
                ]
            except ModuleNotFoundError:
                self._symbols[key] = ""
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


def _codes(vectors: NDArray[np.int64], modulus: int) -> NDArray[np.int64]:
    """Return one integer for each translation modulo the cell."""
    codes: NDArray[np.int64] = (vectors % modulus) @ np.array(
        [modulus**2, modulus, 1]
    )
    return codes


def _element(
    group: NetGroup,
    rotations: NDArray[np.int64],
    translations: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Return the numbers of elements given by rotation and translation."""
    codes = _codes(group.t, group.modulus)
    order = np.argsort(codes)
    found = order[
        np.searchsorted(
            codes, _codes(translations, group.modulus), sorter=order
        )
    ]
    return rotations * group.n_t + found


def _products(
    group: NetGroup, first: ArrayLike, second: ArrayLike
) -> NDArray[np.int64]:
    """Return the elements that act like one element after another one.

    Parameters
    ----------
    group : pormake.nets.operations.NetGroup
        The group.
    first, second : array_like of int, shapes (a,) and (b,)
        Elements. Those of ``second`` act before those of ``first``.

    Returns
    -------
    numpy.ndarray of int, shape (a, b)
    """
    (p, t), (q, s) = (np.divmod(x, group.n_t) for x in (first, second))
    pairs = np.ix_(p, q)
    return _element(
        group,
        group.product[pairs],
        group.t[group.excess[pairs]]
        + group.t[group.rotated[np.ix_(p, s)]]
        + group.t[t][:, None],
    )


def _generated(group: NetGroup, generators: Iterable[int]) -> NDArray[np.int64]:
    """Return the numbers of all elements of the group that some generate."""
    found = np.zeros(group.order, dtype=bool)
    found[0] = True
    elements, used = np.zeros(1, dtype=int), []
    for generator in generators:
        if found[generator]:
            continue
        used.append(generator)
        # The new group consists of parts as large as the old one.
        parts, smaller = [0], elements
        for part in parts:
            for image in _products(group, used, [part])[:, 0].tolist():
                if not found[image]:
                    parts.append(image)
                    found[_products(group, [image], smaller)[0]] = True
        elements = np.flatnonzero(found)
    return elements


def _inverse(group: NetGroup, element: int) -> int:
    """Return the element that undoes another one."""
    back = int(np.argmin(group.product[element // group.n_t]))
    candidates = back * group.n_t + np.arange(group.n_t)
    left_over = _products(group, [element], candidates)[0]
    return int(candidates[np.argmin(left_over)])


def _is_closed(group: NetGroup, members: NDArray[np.int64]) -> bool:
    """Return whether the products of some elements are among them."""
    if len(members) in (1, group.order):
        return True
    # A table of all products takes hundreds of megabytes for a large group.
    return len(_generated(group, members)) == len(members)


def _subset_elements(
    group: NetGroup, members: NDArray[np.int64]
) -> NDArray[np.int64]:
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
    corrections : numpy.ndarray of shape (u, n, 3, 3)
        The rotations that turn each block onto the image of the block that is
        mapped to it. Many operations share them.
    rows : numpy.ndarray of int, shape (g,)
        Which of them belong to each operation.
    turns : numpy.ndarray of shape (g,)
        The largest angle of these rotations in degrees, infinite where some
        image is another block or has the other hand.
    """

    corrections: NDArray[np.float64]
    rows: NDArray[np.int64]
    turns: NDArray[np.float64]

    def subset(self, members: NDArray[np.int64]) -> "Comparison":
        """Return the comparison for some of the operations."""
        return Comparison(
            self.corrections, self.rows[members], self.turns[members]
        )

    def mean_correction(self) -> NDArray[np.float64]:
        """Return the mean of the corrections over all operations.

        Returns
        -------
        numpy.ndarray of shape (n, 3, 3)
        """
        weights = np.bincount(self.rows, minlength=len(self.corrections))
        return np.tensordot(weights / len(self.rows), self.corrections, 1)


class Shapes:
    """Compares blocks with their images under the operations of a group."""

    def __init__(self, model: RigidBlocks) -> None:
        """Number the connection points and atoms of all blocks."""
        self.model = model
        self.owners = np.repeat(np.arange(model.n), [*map(len, model.points)])
        self.points = np.concatenate(model.points)
        self.directions = np.concatenate(model.directions)
        # The angle of a hinge is free, so it has no shape to compare.
        self.solid = ~model.hinges

    def compare(
        self, action: Action, arrangement: Arrangement, exact: float = EXACT
    ) -> Comparison:
        """Compare an arrangement with its images.

        An arrangement often has some operations already, such as the
        translations of a net in a larger cell. Two operations that differ by
        one of these do the same.

        Parameters
        ----------
        action : Action
            The operations.
        arrangement : Arrangement
            Where the blocks are.
        exact : float, optional
            How far (angstrom and degrees) the arrangement may be from having an
            operation that is treated like this.

        Returns
        -------
        Comparison
        """
        compare_one = self._comparer(action, arrangement)
        group, n_operations = action.group, len(action.members)
        rows = np.full(n_operations, -1)
        corrections: list[NDArray[np.float64]] = []
        turns: list[float] = []
        if group is None or n_operations == 1:
            for g in range(n_operations):
                correction, turn, _ = compare_one(g)
                corrections.append(correction)
                turns.append(turn)
            rows = np.arange(n_operations)
            return Comparison(np.array(corrections), rows, np.array(turns))

        compared: list[int] = []
        place = np.full(group.order, -1)
        place[action.members] = np.arange(n_operations)
        kept, generators = np.zeros(1, dtype=int), []
        # Translations come first, as they are kept most often.
        order = np.argsort(action.members // group.n_t, kind="stable")
        for g in order.tolist():
            if rows[g] >= 0:
                continue
            correction, turn, deviation = compare_one(g)
            is_exact = deviation < exact
            element = int(action.members[g])
            if is_exact and compared:
                generators.append(element)
                kept = _generated(group, generators)
            else:
                compared.append(element)
                corrections.append(correction)
                turns.append(turn)
            alike = compared if is_exact else compared[-1:]
            first = len(compared) - len(alike)
            for row, images in enumerate(
                place[_products(group, alike, kept)], start=first
            ):
                rows[images[rows[images] < 0]] = row
        return Comparison(np.array(corrections), rows, np.array(turns)[rows])

    def _comparer(
        self, action: Action, arrangement: Arrangement
    ) -> Callable[[int], tuple[NDArray[np.float64], float, float]]:
        """Return a function that compares blocks with their images.

        Returns
        -------
        callable
            Takes the number of an operation. It returns the rotations that
            turn each block onto its image, the largest angle of them, and
            how far the arrangement is from having the operation already.
        """
        n = self.model.n
        rows = np.flatnonzero(self.solid[self.owners])
        points = np.stack(
            [
                _turned(v[rows], self.owners[rows], arrangement)
                for v in (self.points, self.directions)
            ]
        )
        match_atoms = self._atom_matcher(arrangement)
        number = np.full(len(self.owners), -1)
        number[rows] = np.arange(len(rows))

        def compare(g: int) -> tuple[NDArray[np.float64], float, float]:
            check_time()
            targets, turn = action.points[g][rows], action.turns[g]
            own, goal = points[:, number[targets]], self.owners[targets]
            images = points @ turn
            products = _summed_products(
                n, np.tile(goal, 2), own.reshape(-1, 3), images.reshape(-1, 3)
            )
            rotation = self._block_rotations(products)
            more, fits, farthest = match_atoms(turn, action.bodies[g], rotation)
            rotation = self._block_rotations(products + more)
            errors = np.einsum("smi,mij->smj", own, rotation[goal]) - images
            errors = np.linalg.norm(errors, axis=2).max(axis=0)
            fits[goal[errors > MAX_ASYMMETRY]] = False
            turned = _angles(rotation).max() if fits.all() else np.inf
            farthest = max(turned, farthest, errors.max(initial=0.0))
            return rotation, turned, farthest

        return compare

    def _block_rotations(
        self, products: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the rotations of all blocks. Hinges do not turn."""
        rotations = np.tile(np.eye(3), (len(products), 1, 1))
        rotations[self.solid] = best_rotations(products[self.solid])
        return rotations

    def _atom_matcher(
        self, arrangement: Arrangement
    ) -> Callable[
        [NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]],
        tuple[NDArray[np.float64] | float, NDArray[np.bool_], float],
    ]:
        """Return a function that finds the images of all atoms.

        Returns
        -------
        callable
            Takes the matrix of an operation, the image of each block and
            the rotations that bring each block close to what is mapped to
            it. It returns for each block the summed products of its atoms
            and their images, and whether all atoms have one, and the largest
            distance between an atom and an image.
        """
        model = self.model
        # Hydrogen atoms follow the atom they are bonded to or, as in a methyl
        # group, turn about it so easily that no symmetry depends on them.
        solid = self.solid[model.atoms.bodies] & (model.numbers > 1)
        bodies, numbers = model.atoms.bodies[solid], model.numbers[solid]
        atoms = _turned(model.atoms.vectors[solid], bodies, arrangement)

        # Other blocks and elements are far away in additional dimensions.
        def labeled(
            positions: NDArray[np.float64], blocks: NDArray[np.int64]
        ) -> NDArray[np.float64]:
            return np.column_stack([positions, 100.0 * blocks, 100.0 * numbers])

        tree = cKDTree(labeled(atoms, bodies)) if len(atoms) else None

        def match(
            turn: NDArray[np.float64],
            images: NDArray[np.int64],
            rotations: NDArray[np.float64],
        ) -> tuple[NDArray[np.float64] | float, NDArray[np.bool_], float]:
            fits = np.ones(model.n, dtype=bool)
            if tree is None:
                return 0.0, fits, 0.0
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
                distances.max(),
            )

        return match

    def average(
        self, action: Action, arrangement: Arrangement
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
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
            mean = np.einsum(
                "mj,mij->mi",
                action.mean(placed, action.points, action.turns),
                arrangement.rotations[self.owners],
            )
            solid = self.solid[self.owners]
            means.append(np.where(solid[:, None], mean, vectors))
        points, directions = means
        ends = np.cumsum([*map(len, self.model.points)])[:-1]
        return np.split(points, ends), np.split(unit(directions), ends)


def _turned(
    vectors: NDArray[np.float64],
    bodies: NDArray[np.int64],
    arrangement: Arrangement,
) -> NDArray[np.float64]:
    """Return vectors in space that are given in the frames of blocks."""
    turned: NDArray[np.float64] = np.einsum(
        "mi,mij->mj", vectors, arrangement.rotations[bodies]
    )
    return turned


def _summed_products(
    n: int,
    bodies: NDArray[np.int64],
    vectors: NDArray[np.float64],
    others: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the sum of the outer products of vectors for each block."""
    products = (vectors[:, :, None] * others[:, None]).reshape(-1, 9)
    places = 9 * bodies[:, None] + np.arange(9)
    return np.bincount(
        places.ravel(), products.ravel(), minlength=9 * n
    ).reshape(n, 3, 3)


def _angles(rotations: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the angles of rotation matrices in degrees."""
    trace = np.trace(rotations, axis1=1, axis2=2)
    angles: NDArray[np.float64] = np.degrees(
        np.arccos(np.clip((trace - 1) / 2, -1, 1))
    )
    return angles


def best_rotations(products: NDArray[np.float64]) -> NDArray[np.float64]:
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
    action: Action, subgroup: Action, layers: NDArray[np.float64]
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

    Returns
    -------
    scipy.sparse.csr_matrix of shape (6 n + 6, m)
        Orthonormal motions as columns.
    """
    motions = symmetric_motions(subgroup, layers)
    shared = (symmetric_motions(action, layers).T @ motions).toarray()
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
