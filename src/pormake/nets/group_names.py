"""Find the symbol and number of a space group from its operations.

The operations can refer to any cell and any origin. Instead of searching for the
change of axes that leads to the setting of the International Tables, this module
describes a group by whole numbers that no choice of axes or origin changes. The
230 groups have 230 different descriptions, so equal descriptions mean the same group.
``src/pormake/nets/tests/test_group_names.py`` proves this by comparing them all.

A description has three parts. ``W`` is the rotation of an operation ``x -> W x + w``
in a primitive cell.

1. Every operation alone: its kind, how it lies in the lattice (the divisors of
   ``1 - W``), whether some point stays in place up to a lattice vector, and how
   far a screw axis moves along itself. The sign of a screw tells P41 from P43.
2. Every operation next to every other: how far it moves along the axis of the other,
   or across its mirror plane. This tells Pba2, Pnc2 and Pnn2 apart, whose glide
   planes move along different axes.
3. All operations together: the same as in 1 for the points that all of them keep.
   This tells P312 from P321, and I222 from I212121, whose axes do not meet.
"""

import itertools
import math
from collections.abc import Iterable
from functools import cache
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .net import with_default_setting
from .operations import Operations, primitive_basis
from .space_groups import symmetry_operations

# The symbols in the order of their numbers, one line for each crystal class.
_CRYSTAL_CLASSES = """\
P1
P-1
P2 P21 C2
Pm Pc Cm Cc
P2/m P21/m C2/m P2/c P21/c C2/c
P222 P2221 P21212 P212121 C2221 C222 F222 I222 I212121
Pmm2 Pmc21 Pcc2 Pma2 Pca21 Pnc2 Pmn21 Pba2 Pna21 Pnn2 Cmm2 Cmc21 Ccc2 Amm2 Aem2 Ama2 \
Aea2 Fmm2 Fdd2 Imm2 Iba2 Ima2
Pmmm Pnnn Pccm Pban Pmma Pnna Pmna Pcca Pbam Pccn Pbcm Pnnm Pmmn Pbcn Pbca Pnma Cmcm \
Cmce Cmmm Cccm Cmme Ccce Fmmm Fddd Immm Ibam Ibca Imma
P4 P41 P42 P43 I4 I41
P-4 I-4
P4/m P42/m P4/n P42/n I4/m I41/a
P422 P4212 P4122 P41212 P4222 P42212 P4322 P43212 I422 I4122
P4mm P4bm P42cm P42nm P4cc P4nc P42mc P42bc I4mm I4cm I41md I41cd
P-42m P-42c P-421m P-421c P-4m2 P-4c2 P-4b2 P-4n2 I-4m2 I-4c2 I-42m I-42d
P4/mmm P4/mcc P4/nbm P4/nnc P4/mbm P4/mnc P4/nmm P4/ncc P42/mmc P42/mcm P42/nbc \
P42/nnm P42/mbc P42/mnm P42/nmc P42/ncm I4/mmm I4/mcm I41/amd I41/acd
P3 P31 P32 R3
P-3 R-3
P312 P321 P3112 P3121 P3212 P3221 R32
P3m1 P31m P3c1 P31c R3m R3c
P-31m P-31c P-3m1 P-3c1 R-3m R-3c
P6 P61 P65 P62 P64 P63
P-6
P6/m P63/m
P622 P6122 P6522 P6222 P6422 P6322
P6mm P6cc P63cm P63mc
P-6m2 P-6c2 P-62m P-62c
P6/mmm P6/mcc P63/mcm P63/mmc
P23 F23 I23 P213 I213
Pm-3 Pn-3 Fm-3 Fd-3 Im-3 Pa-3 Ia-3
P432 P4232 F432 F4132 I432 P4332 P4132 I4132
P-43m F-43m I-43m P-43n F-43c I-43d
Pm-3m Pn-3n Pm-3n Pn-3m Fm-3m Fm-3c Fd-3m Fd-3c Im-3m Ia-3d
"""

# The products of two operations agree with a third one up to a lattice vector.
# Larger errors than this, in edges of the primitive cell, leave doubt about which.
_LARGEST_ERROR = 0.25

# Every rotation of a crystal gives the identity if it is repeated 12 times.
_FULL_TURN = 12

# For any plane and any line through the origin, one of these is on neither.
_PROBES = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]],
    dtype=np.int64,
)

type _Lattice = tuple[tuple[int, ...], int]
type _Description = tuple[object, ...]


class NotASpaceGroup(ValueError):
    """The operations do not form a space group."""


class _PrimitiveGroup(NamedTuple):
    """The operations ``x -> rotations[p] @ x + offsets[p] / len(rotations)``.

    They refer to a primitive cell, so each rotation occurs once.
    """

    rotations: NDArray[np.int64]
    offsets: NDArray[np.int64]


def name_space_group(
    cell: NDArray[np.float64], operations: Operations
) -> tuple[str, int]:
    """Return the symbol and number of the group with these operations.

    The type is derived from the operations themselves. Analysing the typed
    net instead would report a supergroup whenever slots happen to be more
    symmetric than the subgroup.

    Parameters
    ----------
    cell : numpy.ndarray of shape (3, 3)
        The lattice vectors as rows. It only matters whether they are
        right-handed or left-handed, which tells P41 from P43.
    operations : Operations
        The group in fractional coordinates of the cell. The cell need not be
        primitive nor conventional, and the origin can be anywhere.

    Returns
    -------
    symbol : str
        In the standard setting, without underscores, such as ``"P63/mmc"``.
    number : int
        The number in the International Tables.

    Raises
    ------
    NotASpaceGroup
        If the operations do not form a group.
    """
    group = _in_primitive_cell(cell, operations)
    try:
        first, symbols = _crystal_classes()[_kinds(group.rotations)]
        position = _descriptions(symbols)[_describe(group)]
    except KeyError:
        raise NotASpaceGroup("No space group has these operations.") from None
    return symbols[position], first + position


@cache
def _crystal_classes() -> dict[bytes, tuple[int, tuple[str, ...]]]:
    """Return the first number and the symbols for the rotations of a class."""
    classes = {}
    number = 1
    for line in _CRYSTAL_CLASSES.splitlines():
        symbols = tuple(line.split())
        classes[_kinds(_tabulated(symbols[0]).rotations)] = number, symbols
        number += len(symbols)
    return classes


@cache
def _descriptions(symbols: tuple[str, ...]) -> dict[_Description, int]:
    """Return the position in ``symbols`` by the description of the group."""
    return {_describe(_tabulated(s)): i for i, s in enumerate(symbols)}


def _tabulated(symbol: str) -> _PrimitiveGroup:
    """Return a group of the table by its symbol."""
    rotations, shifts = symmetry_operations(with_default_setting(symbol))
    distinct, first = np.unique(rotations, axis=0, return_index=True)
    is_translation = (rotations == np.eye(3)).all(axis=(1, 2))
    return _in_primitive_cell(
        np.eye(3),
        Operations(
            np.rint(distinct).astype(np.int64),
            shifts[first],
            shifts[is_translation],
        ),
    )


def _kinds(rotations: NDArray[np.int64]) -> bytes:
    """Return how many rotations of each kind there are.

    The trace and the determinant tell the kind.
    """
    traces = np.trace(rotations, axis1=1, axis2=2)
    kinds = np.where(_determinants(rotations) > 0, traces, traces + 10)
    counted: bytes = np.sort(kinds).astype(np.int8).tobytes()
    return counted


def _determinants(matrices: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return the determinants of matrices of whole numbers."""
    a, b, c = np.moveaxis(matrices, 1, 0)
    volumes: NDArray[np.int64] = (a * np.cross(b, c)).sum(axis=1)
    return volumes


def _in_primitive_cell(
    cell: NDArray[np.float64], operations: Operations
) -> _PrimitiveGroup:
    """Express a group in a right-handed primitive cell with exact offsets.

    Raises
    ------
    NotASpaceGroup
        If the operations do not form a group.
    """
    basis = primitive_basis(operations.translations)
    if np.linalg.det(basis) * np.linalg.det(cell) < 0:
        basis = -basis
    to_primitive = np.linalg.inv(basis.T)
    matrices = to_primitive @ operations.rotations @ basis.T
    rotations = np.rint(matrices).astype(np.int64)
    offsets = operations.offsets @ to_primitive.T

    n = len(rotations)
    product = _products(rotations)
    # Rotation q and then p, both with their offsets, is their product with its
    # offset, but for a lattice vector.
    moved = np.einsum("pij,qj->pqi", rotations, offsets)
    excess = moved + offsets[:, None] - offsets[product]
    vectors = np.rint(excess).astype(np.int64)
    if (
        np.abs(matrices - rotations).max() > _LARGEST_ERROR
        or np.abs(excess - vectors).max() > _LARGEST_ERROR
    ):
        raise NotASpaceGroup(
            "The operations are not closed under multiplication."
        )

    # The mean of the equation above over q says that these offsets differ from
    # the given ones only by a shift of the origin. They are exact, whatever the
    # origin was and however large the errors of the positions.
    exact = vectors.sum(axis=1)
    moved = np.einsum("pij,qj->pqi", rotations, exact)
    if ((moved + exact[:, None] - exact[product]) % n).any():
        raise NotASpaceGroup(
            "The products of the operations do not form a group."
        )
    return _PrimitiveGroup(rotations, exact % n)


def _products(rotations: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return the multiplication table of the rotations.

    Raises
    ------
    NotASpaceGroup
        If a product is missing.
    """
    n = len(rotations)
    # Two members of a finite group of such matrices also differ modulo 3
    # (Minkowski), so that the remainders make a short key.
    digits = 3 ** np.arange(9, dtype=np.int64)
    position = np.zeros(3**9, dtype=np.int64)
    position[rotations.reshape(n, 9) % 3 @ digits] = np.arange(n)
    products = rotations[:, None] @ rotations
    table: NDArray[np.int64] = position[products.reshape(n, n, 9) % 3 @ digits]
    if (rotations[table] != products).any():
        raise NotASpaceGroup(
            "The rotations are not closed under multiplication."
        )
    return table


def _describe(group: _PrimitiveGroup) -> _Description:
    """Describe a group by numbers that axes and origin do not change."""
    rotations, offsets = group
    n = len(rotations)
    signs = _determinants(rotations)
    traces = np.trace(rotations, axis1=1, axis2=2)

    # What is left of a movement if the operation is repeated for a full turn.
    # It is a lattice vector, and known up to the same sum of lattice vectors.
    turned = _sum_over_turn(rotations)
    shifts = np.einsum("pij,pj->pi", turned, offsets) // n
    axes = _axes(rotations * signs[:, None, None])
    along = axes @ shifts.T
    steps = np.gcd.reduce(np.einsum("pi,qij->pqj", axes, turned), axis=2)

    screws = np.diagonal(along) * _handedness(rotations, axes) % _FULL_TURN
    equations = np.dstack([np.eye(3, dtype=np.int64) - rotations, offsets])
    rows = equations.tolist()
    alone = [
        (sign, trace, screw, *_fixed_points(own, n))
        for sign, trace, screw, own in zip(
            signs.tolist(), traces.tolist(), screws.tolist(), rows, strict=True
        )
    ]
    kinds = sorted(set(alone))
    kind = np.array([kinds.index(a) for a in alone])

    # One row for each operation: its kind, then the others in a fixed order.
    pairs = np.sort(1000 * kind + np.gcd(along, steps).T, axis=1)
    table = np.column_stack([kind, pairs]).tolist()
    together = _fixed_points(itertools.chain.from_iterable(rows), n)
    return tuple(kinds), tuple(sorted(map(tuple, table))), together


def _sum_over_turn(matrices: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return the sum of the first twelve powers of every matrix."""
    one = np.eye(3, dtype=np.int64)
    second = matrices @ matrices
    fourth = second @ second
    total: NDArray[np.int64] = (
        (one + matrices) @ (one + second) @ (one + fourth + fourth @ fourth)
    )
    return total


def _axes(proper: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return what measures the height of a point along each axis.

    The height of ``x`` is ``axes[p] @ x``, in steps between lattice planes. The
    direction of the axis is arbitrary. The identity has no axis and gets zeros.
    """
    # The mean over a turn projects on the axis, so all rows are multiples.
    projections = _sum_over_turn(proper)
    row = np.argmax(projections.any(axis=2), axis=1)
    axes = projections[np.arange(len(proper)), row]
    axes //= np.gcd.reduce(axes, axis=1)[:, None]
    axes[(proper == np.eye(3)).all(axis=(1, 2))] = 0
    return axes


def _handedness(
    rotations: NDArray[np.int64], axes: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Return 1 for a right-handed rotation about its axis and -1 for a left-handed.

    Rotations by 180° get 1, because both senses are the same.
    """
    once = _PROBES @ np.swapaxes(rotations, 1, 2)
    twice = once @ np.swapaxes(rotations, 1, 2)
    # A point above the origin and its next two images are right-handed.
    volumes = (_PROBES * np.cross(once, twice)).sum(axis=2)
    senses = np.sign((volumes * (axes @ _PROBES.T)).sum(axis=1))
    return np.where(senses == 0, 1, senses)


def _fixed_points(rows: Iterable[list[int]], n: int) -> _Lattice:
    """Describe the points that operations keep up to lattice vectors.

    Parameters
    ----------
    rows : iterable of list of int
        Equations ``a x + b y + c z = d / n`` modulo 1, as ``[a, b, c, d]``.
    n : int
        The denominator.

    Returns
    -------
    divisors : tuple of int
        The common divisors of the coefficients, of their minors with two rows, and
        of those with three, as far as they are not zero.
    order : int
        1 if there is a solution. Otherwise, how many times finer the lattice
        would have to be along the axes and planes.
    """
    echelon: list[list[int] | None] = [None, None, None]
    rest = n
    for row in rows:
        for column in range(3):
            # Euclid's algorithm for the entries in this column
            while row[column]:
                pivot = echelon[column]
                if pivot is None:
                    echelon[column] = row
                    row = [0, 0, 0, 0]
                    break
                factor = row[column] // pivot[column]
                row = [a - factor * b for a, b in zip(row, pivot, strict=True)]
                if row[column]:
                    echelon[column], row = row, pivot
        rest = math.gcd(rest, row[3])

    left = [row for row in echelon if row is not None]
    minors = [
        math.gcd(*(entry for row in left for entry in row[:3])),
        math.gcd(
            *(
                a[i] * b[j] - a[j] * b[i]
                for a, b in itertools.combinations(left, 2)
                for i, j in ((0, 1), (0, 2), (1, 2))
            )
        ),
        math.prod(row[i] for i, row in enumerate(left))
        if len(left) == 3
        else 0,
    ]
    return tuple(abs(m) for m in minors if m), n // rest
