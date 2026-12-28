"""Follow vectors that are fixed to rigid blocks, and rate where they end up.

All that a joint asks for can be said with the vectors between points of blocks:
whether they are zero, straight or long enough. This module knows how such
vectors change when the blocks turn and shift, and collects the residuals, whose
squares add up to the strain, with their derivatives. What is asked for is
up to :mod:`pormake.assembly.rigid_blocks`.

Vectors are rows, so a rotation is applied as ``vector @ rotation``.
"""

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np
import scipy.sparse
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from .twist import BEND_WEIGHT, cross_rows

UNIT = np.eye(3)

# The matrices of the cross products with the three axes.
_CROSSED = np.array(
    [
        [0, 0, 0, 0, 0, -1, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, -1, 0, 0],
        [0, -1, 0, 1, 0, 0, 0, 0, 0],
    ],
    dtype=float,
)

# The six symmetric strains, as an orthonormal basis.
STRAINS = np.array(
    [
        [[1.0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 1.0, 0], [0, 0, 0]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 1.0]],
        [[0, 0, 0], [0, 0, 0.5**0.5], [0, 0.5**0.5, 0]],
        [[0, 0, 0.5**0.5], [0, 0, 0], [0.5**0.5, 0, 0]],
        [[0, 0.5**0.5, 0], [0.5**0.5, 0, 0], [0, 0, 0]],
    ]
)

# What each of them adds to the parts of a vector, for vectors as rows.
STRAINED = STRAINS.transpose(1, 2, 0).reshape(3, 18)

_STEPS = np.arange(6)


class Arrangement(NamedTuple):
    """Where all blocks are.

    Attributes
    ----------
    centers : numpy.ndarray of shape (n, 3)
        Positions of the blocks.
    rotations : numpy.ndarray of shape (n, 3, 3)
        How each block is turned from where it was at first.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    """

    centers: NDArray[np.float64]
    rotations: NDArray[np.float64]
    cell: NDArray[np.float64]


def moved_block(
    block: Block,
    start: NDArray[np.float64],
    center: NDArray[np.float64],
    rotation: NDArray[np.float64],
) -> Block:
    """Return a copy of a block that is turned about its center and shifted.

    ``start`` and ``center`` are where its center is before and after.
    """
    match block:
        case PeriodicBlock():
            return block.transformed(rotation, center - start @ rotation)
        case BuildingBlock():
            copy = block.copy()
            copy.atoms.set_positions(
                (block.atoms.positions - start) @ rotation + center
            )
            return copy


@dataclass(frozen=True, slots=True)
class Ends:
    """One vector fixed to a block for every row of a list of interactions.

    Attributes
    ----------
    bodies : numpy.ndarray of int, shape (m,)
        The blocks.
    vectors : numpy.ndarray of shape (m, 3)
        The vectors in the frame of their block.
    """

    bodies: NDArray[np.int64]
    vectors: NDArray[np.float64]


#: A block and a vector in its frame.
type Fixed = tuple[int, NDArray[np.float64]]


#: Gives the vectors of one of the parts of a :class:`Table` in space, or only
#: those with some numbers.
type Turned = Callable[..., Moving]


class Table:
    """Vectors fixed to blocks, turned all at once.

    Parameters
    ----------
    parts : list of Ends
        The vectors of each kind of interaction.
    offset : int
        The motion that turns the first block.
    """

    def __init__(self, parts: list[Ends], offset: int) -> None:
        """Put all vectors below each other."""
        self.bodies = np.concatenate([p.bodies for p in parts])
        self.vectors = np.concatenate([p.vectors for p in parts])
        self.motions = offset + 3 * self.bodies
        ends = np.cumsum([0, *(len(p.bodies) for p in parts)]).tolist()
        self._rows = {
            id(part): slice(*rows)
            for part, rows in zip(parts, itertools.pairwise(ends), strict=True)
        }

    def turned(self, arrangement: Arrangement) -> Turned:
        """Return a function that gives the vectors of a part in space."""
        rotations = arrangement.rotations[self.bodies]
        values = np.einsum("mi,mij->mj", self.vectors, rotations)

        def of(part: Ends, chosen: NDArray[np.int64] | None = None) -> Moving:
            rows = self._rows[id(part)]
            value, motions = values[rows], self.motions[rows]
            if chosen is not None:
                value, motions = value[chosen], motions[chosen]
            return spinning(value, motions)

        return of


#: The first of some motions, shape (m,), and the derivatives of ``m`` vectors
#: with respect to it and the following ones, shape (m, r, k). A number stands
#: for this multiple of the unit matrix.
type Change = tuple[NDArray[np.int64], NDArray[np.float64] | float]


def _of_rows(change: Change, rows: slice | NDArray[np.int64]) -> Change:
    """Return the change of some of the vectors."""
    motions, derivatives = change
    match derivatives:
        case float() | int():
            return motions[rows], derivatives
        case np.ndarray():
            return motions[rows], derivatives[rows]


def _through(matrices: NDArray[np.float64], change: Change) -> Change:
    """Return the change of a function of vectors with these derivatives."""
    motions, derivatives = change
    match derivatives:
        case float() | int():
            return motions, matrices * derivatives
        case np.ndarray():
            return motions, matrices @ derivatives


def _written_out(
    change: Change,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Return the change with a matrix for every vector."""
    motions, derivatives = change
    match derivatives:
        case float() | int():
            each = np.tile(derivatives * UNIT, (len(motions), 1, 1))
            return motions, each
        case np.ndarray():
            return motions, derivatives


class Moving:
    """Vectors in space and how they change with the motions of the blocks.

    Most steps of a relaxation only need the strain, so the changes are not
    calculated before they are used.

    Parameters
    ----------
    value : numpy.ndarray of shape (m, 3)
        The vectors.
    find_changes : callable
        Returns the attribute ``changes``.

    Attributes
    ----------
    changes : list of (numpy.ndarray, numpy.ndarray or float)
        First motion, shape (m,), and derivative with respect to it and the
        following ones, shape (m, 3, k). A number stands for this multiple of
        the unit matrix.
    """

    def __init__(
        self,
        value: NDArray[np.float64],
        find_changes: Callable[[], list[Change]],
    ) -> None:
        """Remember how to find the changes."""
        self.value = value
        self._find_changes = find_changes

    @cached_property
    def changes(self) -> list[Change]:
        """Derivatives with respect to the motions."""
        return self._find_changes()

    def __add__(self, other: "Moving") -> "Moving":
        """Return the sums of two lists of vectors."""
        return Moving(
            self.value + other.value, lambda: self.changes + other.changes
        )

    def __neg__(self) -> "Moving":
        """Return the opposite vectors."""
        return Moving(-self.value, lambda: self.scaled(-1.0))

    def __sub__(self, other: "Moving") -> "Moving":
        """Return the differences of two lists of vectors."""
        return Moving(
            self.value - other.value,
            lambda: self.changes + other.scaled(-1.0),
        )

    def __getitem__(self, rows: slice | NDArray[np.int64]) -> "Moving":
        """Return some of the vectors."""
        return Moving(
            self.value[rows],
            lambda: [_of_rows(change, rows) for change in self.changes],
        )

    def scaled(self, factor: float) -> list[Change]:
        """Return the changes of a multiple of the vectors."""
        return [(c, factor * d) for c, d in self.changes]

    def through(self, matrices: NDArray[np.float64]) -> list[Change]:
        """Return the changes of a function of the vectors.

        Parameters
        ----------
        matrices : numpy.ndarray of shape (m, r, 3)
            Its derivative with respect to each vector.
        """
        return [_through(matrices, change) for change in self.changes]

    def cross(self, other: "Moving") -> "Moving":
        """Return the cross products with other vectors."""
        return Moving(
            cross_rows(self.value, other.value),
            lambda: (
                self.through(-_cross_matrix(other.value))
                + other.through(_cross_matrix(self.value))
            ),
        )

    def normalized(self) -> "Moving":
        """Return the directions of the vectors."""
        lengths = lengths_of(self.value)
        value = self.value / lengths[:, None]

        def changes() -> list[Change]:
            across = UNIT - value[:, :, None] * value[:, None, :]
            return self.through(across / lengths[:, None, None])

        return Moving(value, changes)


class Residuals:
    """Collects residuals and their derivatives."""

    def __init__(self, n_motions: int) -> None:
        """Start without any row."""
        self.n_motions = n_motions
        self.values: list[NDArray[np.float64]] = []
        self.changes: list[Callable[[], list[Change]]] = []

    def add(
        self, values: NDArray[np.float64], changes: Callable[[], list[Change]]
    ) -> None:
        """Append residuals.

        Parameters
        ----------
        values : numpy.ndarray of shape (m, r)
            ``r`` residuals for each of ``m`` interactions.
        changes : callable
            Returns their derivatives as a list of the first motion, shape
            (m,), and derivatives for it and the following ones, shape
            (m, r, k). A number stands for this multiple of the unit matrix.
        """
        if values.size:
            self.values.append(values)
            self.changes.append(changes)

    def strain(self) -> float:
        """Return the sum of the squares of all residuals."""
        return float(sum(np.vdot(v, v) for v in self.values))

    def vector(self) -> NDArray[np.float64]:
        """Return all residuals."""
        return np.concatenate([np.zeros(0), *(v.ravel() for v in self.values)])

    def jacobian(self) -> scipy.sparse.csr_matrix:
        """Return their derivatives as a sparse matrix.

        A motion can appear twice in a row, and both entries count.
        """
        entries, columns = [np.zeros(0)], [np.zeros(0, np.int32)]
        sizes = [np.zeros(1, np.int32)]
        for values, changes in zip(self.values, self.changes, strict=True):
            (m, r), parts, motions = values.shape, [], []
            for first, derivative in map(_written_out, changes()):
                parts.append(derivative)
                motions.append(first[:, None] + _STEPS[: derivative.shape[2]])
            blocks = np.concatenate(parts, axis=2)
            entries.append(blocks.ravel())
            row = np.concatenate(motions, axis=1)
            columns.append(np.repeat(row, r, axis=0).ravel())
            sizes.append(np.full(m * r, blocks.shape[2], np.int32))
        starts = np.cumsum(np.concatenate(sizes), dtype=np.int32)
        return scipy.sparse.csr_matrix(
            (
                np.concatenate(entries),
                np.concatenate(columns).astype(np.int32),
                starts,
            ),
            shape=(len(starts) - 1, self.n_motions),
        )


def fixed_vectors(rows: Sequence[Fixed]) -> Ends:
    """Return vectors that are fixed to blocks as arrays."""
    return Ends(
        np.array([body for body, _ in rows], dtype=int),
        np.array([vector for _, vector in rows]).reshape(-1, 3),
    )


def add_twist(
    rows: Residuals, axes: Moving, first: Moving, second: Moving
) -> None:
    """Add the loss of conjugation between planar groups.

    It is ``1 - cos(2 * angle)``, twice the square of the sine.

    Parameters
    ----------
    rows : Residuals
        Where to add it.
    axes : Moving
        Directions of the bonds between the groups.
    first, second : Moving
        Normals of the groups.
    """
    n, m, t = first.value, second.value, axes.value
    weight = 2**0.5
    across = weight * cross_rows(n, m)
    rows.add(
        np.einsum("mi,mi->m", t, across)[:, None],
        lambda: (
            axes.through(across[:, None])
            + first.through(weight * cross_rows(m, t)[:, None])
            + second.through(weight * cross_rows(t, n)[:, None])
        ),
    )


def add_bends(rows: Residuals, sums: Moving) -> None:
    """Add the squared angles by which joints are bent.

    Parameters
    ----------
    rows : Residuals
        Where to add them.
    sums : Moving
        Sums of the unit vectors on both sides, which are zero for a straight
        joint. The angle is twice the arcsine of half their length.
    """
    value = sums.value
    squares = np.einsum("mi,mi->m", value, value)
    lengths = np.sqrt(squares)
    small = lengths < 1e-4
    safe = np.where(small, 1.0, lengths)
    scale = np.where(
        small,
        1 + squares / 24,
        2 * np.arcsin(np.minimum(lengths / 2, 1.0)) / safe,
    )
    weight = BEND_WEIGHT**0.5

    def changes() -> list[Change]:
        cosines = np.sqrt(np.maximum(1 - squares / 4, 1e-12))
        slope = np.where(small, 1 / 12, (1 / cosines - scale) / safe**2)
        matrices = scale[:, None, None] * UNIT + slope[:, None, None] * (
            value[:, :, None] * value[:, None, :]
        )
        return sums.through(weight * matrices)

    rows.add(weight * scale[:, None] * value, changes)


def add_closeness(
    rows: Residuals,
    apart: NDArray[np.float64],
    limits: NDArray[np.float64],
    weight: float | NDArray[np.float64],
    moving: Callable[[NDArray[np.int64]], Moving],
) -> None:
    """Add by how much distances fall below their limits.

    Parameters
    ----------
    rows : Residuals
        Where to add them.
    apart : numpy.ndarray of shape (m, 3)
        Vectors between the atoms.
    limits : numpy.ndarray of shape (m,)
        Distances (angstrom) that are far enough.
    weight : float or numpy.ndarray of shape (m,)
        Factor of the difference.
    moving : callable
        Returns some of the vectors, given by their numbers, as
        :class:`Moving`. Only few are ever close enough.
    """
    squares = np.einsum("mi,mi->m", apart, apart)
    close = np.flatnonzero(squares < limits**2)
    if not len(close):
        return
    match weight:
        case float() | int():
            factor = weight
        case np.ndarray():
            factor = weight[close]
    distances = np.sqrt(squares[close])

    def changes() -> list[Change]:
        inward = -factor / np.maximum(distances, 1e-9)
        return moving(close).through((inward[:, None] * apart[close])[:, None])

    rows.add((factor * (limits[close] - distances))[:, None], changes)


def spinning(value: NDArray[np.float64], motions: NDArray[np.int64]) -> Moving:
    """Return vectors that turn with blocks.

    Parameters
    ----------
    value : numpy.ndarray of shape (m, 3)
        The vectors.
    motions : numpy.ndarray of int, shape (m,)
        The first of the motions that turn the block of each.
    """
    return Moving(value, lambda: [(motions, -_cross_matrix(value))])


def lengths_of(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the lengths of vectors."""
    lengths: NDArray[np.float64] = np.sqrt(
        np.einsum("mi,mi->m", vectors, vectors)
    )
    return lengths


def _cross_matrix(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the matrices ``C`` with ``C @ u = cross(vector, u)``."""
    entries: NDArray[np.float64] = vectors @ _CROSSED
    return entries.reshape(-1, 3, 3)


def rotation_matrices(turns: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the rotation matrices of rotation vectors, for row vectors."""
    angles = lengths_of(turns)[:, None, None]
    cross = -_cross_matrix(turns)
    return (
        UNIT
        + np.sinc(angles / np.pi) * cross
        + 0.5 * np.sinc(angles / (2 * np.pi)) ** 2 * (cross @ cross)
    )
