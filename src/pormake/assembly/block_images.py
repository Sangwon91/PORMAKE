"""Compare blocks with their images under the operations of a group.

A block that is mapped onto another one has to look like it. Blocks from crystals
are not quite symmetric, so their images are matched up to a small turn.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..nets.operations import NetGroup
from ..platform.time_limit import check_time
from .group_elements import generated_by, product_table
from .moving_vectors import Arrangement
from .rigid_blocks import RigidBlocks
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
        turns: NDArray[np.float64] | NDArray[np.int64],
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
                kept = generated_by(group, generators)
            else:
                compared.append(element)
                corrections.append(correction)
                turns.append(turn)
            alike = compared if is_exact else compared[-1:]
            first = len(compared) - len(alike)
            for row, images in enumerate(
                place[product_table(group, alike, kept)], start=first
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
        far_by_element = 100.0 * numbers.astype(np.float64)

        def labeled(
            positions: NDArray[np.float64], blocks: NDArray[np.int64]
        ) -> NDArray[np.float64]:
            far = 100.0 * blocks.astype(np.float64)
            return np.column_stack([positions, far, far_by_element])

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
