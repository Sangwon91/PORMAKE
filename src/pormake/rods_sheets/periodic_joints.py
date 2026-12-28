"""Fit linkers between connection points of rods and sheets.

Everything here works on :class:`Sites`, the connection points of a block
reduced to three arrays, and answers local questions: how does a linker lie
best between given connection points, how well does it fit there, and in which
ways can the connection points of two blocks be paired up through linkers?

Two blocks are bonded through a pair of connection points. In a perfect joint
the bonds they belong to point in opposite directions, and the two points
coincide, or are as far apart as :mod:`~pormake.rods_sheets.joint_lengths` says
for their elements. The *gap* is the distance missing to that, the *bend* the
angle missing to opposite directions. Both count in one sum of squares, in
which a bend of one radian weighs as much as a gap of ``BEND_LENGTH``.

What is left open by gap and bend, the rotation of a straight linker about
its axis, is decided by its *twist*: planar groups that meet at a joint, such
as a carboxylate and an aromatic ring, prefer to be coplanar.
"""

import itertools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache

import numpy as np
from numpy.typing import NDArray

from ..assembly.twist import MAX_CHAIN_BEND, unit
from .joint_lengths import Arm, extension, total_strangeness
from .overlays import (
    Ends,
    lay,
    superpose,
    turn_about_axis,
    twist_mismatches,
)
from .sites import Sites

# The two ends of a linker are equal if a turn lays one on the other this well (angstrom,
# or parts of a unit vector).
EQUAL_ENDS = 1e-3

# Stands for a linker where two blocks are bonded directly: both of its ends
# are the middle of that bond.
NO_LINKER = Sites(
    points=np.zeros((2, 3)),
    directions=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]),
    normals=np.zeros((2, 3)),
    anchors=np.zeros(2, dtype=int),
    lengths=np.zeros(2),
    arms=(Arm(0, 0.0, False),) * 2,
)


@dataclass(frozen=True)
class Linker:
    """A linker, or none, as seen by the fit.

    Attributes
    ----------
    sites : Sites
        Connection points, an even number. ``NO_LINKER`` for none.
    more_turns : bool
        Try both orders even for equal ends and let an offset linker
        turn away from its first orientation during refinement.
    """

    sites: Sites
    more_turns: bool = False
    compare_neighbors: bool = False

    @property
    def size(self) -> int:
        """int: Number of connection points at each of the two ends."""
        return len(self.sites.points) // 2

    @cached_property
    def is_straight(self) -> bool:
        """bool: Whether it can turn about its axis without moving its ends.

        The bonds at both ends have to lie on the line between them. That they
        are antiparallel is not enough: the two bonds of 2,6-naphthalene are
        parallel, but next to each other.
        """
        if self.sites is NO_LINKER:
            return True
        if self.size != 1:
            return False
        axis = self.sites.points[1] - self.sites.points[0]
        along = self.sites.directions @ unit(axis)
        limit = np.cos(np.radians(MAX_CHAIN_BEND))
        return bool(along[0] < -limit and along[1] > limit)

    @cached_property
    def has_planes(self) -> bool:
        """bool: Whether it has a planar group at both ends."""
        return bool(np.abs(self.sites.normals).max(axis=1).all())

    @cached_property
    def known_ways(
        self,
    ) -> dict[tuple[tuple[int, ...], bytes], list[list[int]]]:
        """dict: Results of the search for places of its ends."""
        return {}

    @cached_property
    def _reached(self) -> dict[tuple[tuple[int, ...], tuple[Arm, ...]], Sites]:
        """dict: Results of :meth:`reaching`."""
        return {}

    @cached_property
    def splits(self) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        """list of tuple: All ways to divide the points into two ends.

        If the ends match, try one order first. Exchanging them can still
        put other atoms on the opposite side of the axis.
        """
        if self.sites is NO_LINKER or (
            not self.more_turns and self.has_equal_ends
        ):
            return [((0,), (1,))]
        everything = range(2 * self.size)
        return [
            (first, tuple(k for k in everything if k not in first))
            for first in itertools.combinations(everything, self.size)
        ]

    @cached_property
    def has_equal_ends(self) -> bool:
        """bool: Whether a turn exchanges its two connection points."""
        if self.size != 1:
            return False
        own, other = self.sites, self.sites.ordered((1, 0))
        # The directions of a joint are opposite to each other, and here they are equal.
        [matrix] = superpose(
            own.points[np.newaxis],
            own.directions[np.newaxis],
            other.points[np.newaxis],
            -other.directions[np.newaxis],
            np.eye(3)[np.newaxis],
        )
        shift = other.points.mean(axis=0) - own.points.mean(axis=0) @ matrix
        turned = own.moved(matrix, shift)
        # A plane has no front or back.
        signs = np.sign(np.sum(turned.normals * other.normals, axis=1))
        a, b = own.arms
        compare = self.compare_neighbors or a.end.partner or b.end.partner
        return (
            np.allclose(own.lengths, other.lengths, atol=EQUAL_ENDS)
            and (a.end == b.end if compare else a.number == b.number)
            and np.allclose(turned.points, other.points, atol=EQUAL_ENDS)
            and np.allclose(
                turned.directions, other.directions, atol=EQUAL_ENDS
            )
            and np.allclose(
                turned.normals * signs[:, np.newaxis],
                other.normals,
                atol=EQUAL_ENDS,
            )
        )

    @cached_property
    def has_offset(self) -> bool:
        """bool: Whether its two ends are not in line with its bonds.

        If such a linker turns about its bonds, one block moves around the
        other.
        """
        return self.size == 1 and not self.is_straight

    def reaching(self, order: Sequence[int], targets: Sites) -> Sites:
        """Return the connection points moved to where a joint needs them.

        Parameters
        ----------
        order : sequence of int
            Which connection point of the linker belongs to each target.
        targets : Sites
            Connection points of the blocks to join.

        Returns
        -------
        Sites
            In this order. The joints are perfect if these points coincide with
            the targets.
        """
        key = tuple(order), targets.arms
        if key not in self._reached:
            own = self.sites.ordered(order)
            moves = self.steps(order, targets.arms)
            points = np.array(moves)[:, np.newaxis] * own.directions
            self._reached[key] = replace(own, points=own.points + points)
        return self._reached[key]

    def steps(self, order: Sequence[int], arms: Sequence[Arm]) -> list[float]:
        """Return how far each point has to move out for perfect joints.

        Parameters
        ----------
        order : sequence of int
            Which connection point of the linker belongs to each target.
        arms : sequence of Arm
            Those of the targets.

        Returns
        -------
        list of float
            In this order (angstrom).
        """
        steps = [extension(*pair) for pair in self.pairs(order, arms)]
        if self.sites is NO_LINKER:
            # Its two ends share the bond.
            return [steps[0] / 2] * 2
        return steps

    def strangeness(self, order: Sequence[int], arms: Sequence[Arm]) -> float:
        """Return how little its ends were made for some connection points.

        See :func:`~pormake.rods_sheets.joint_lengths.strangeness`. The parameters
        are those of :meth:`steps`.
        """
        return total_strangeness(self.pairs(order, arms))

    def pairs(
        self, order: Sequence[int], arms: Sequence[Arm]
    ) -> list[tuple[Arm, Arm]]:
        """Return the two sides of every bond that it makes."""
        if self.sites is NO_LINKER:
            return [(arms[0], arms[1])]
        return [
            (self.sites.arms[k], arm)
            for k, arm in zip(order, arms, strict=True)
        ]

    def lay(
        self, own: Ends, targets: Ends, references: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return how to lay the linker onto connection points in many places.

        Parameters
        ----------
        own, targets : Ends
            Its points where a joint needs them, and those they belong to.
        references : numpy.ndarray of shape (m, 3, 3)
            How the linker lies approximately.

        Returns
        -------
        matrices : numpy.ndarray of shape (m, 3, 3)
            Rotations, applied to row vectors from the right.
        shifts : numpy.ndarray of shape (m, 3)
            Translations applied afterwards.
        """
        turns = self.is_straight and self.sites is not NO_LINKER
        return lay(own, targets, references, turns)

    def mismatches(self, own: Ends, targets: Ends) -> NDArray[np.float64]:
        """Return how far the planes at its joints are from coplanar.

        Parameters
        ----------
        own, targets : Ends
            Its points after it was placed, and those they belong to.

        Returns
        -------
        numpy.ndarray of shape (m,)
            The sum of ``1 - cos(2 * angle)`` in every place. Without a linker, or
            with one that has no planes itself, the planes of the two blocks face
            each other directly.
        """
        through = self.is_straight and not self.has_planes
        total: NDArray[np.float64] = twist_mismatches(
            own, targets, through
        ).sum(axis=1)
        return total

    def placed(
        self, links: Sequence["Link"], targets: Sequence[Sites]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return how to lay the linker onto connection points in many places.

        Parameters
        ----------
        links : sequence of Link
            Which connection points belong together, and how the linker lies
            approximately.
        targets : sequence of Sites
            Connection points of the blocks to join.

        Returns
        -------
        matrices : numpy.ndarray of shape (m, 3, 3)
            Rotations, applied to row vectors from the right.
        shifts : numpy.ndarray of shape (m, 3)
            Translations applied afterwards.
        """
        own = [
            self.reaching(link.order, there)
            for link, there in zip(links, targets, strict=True)
        ]
        references = np.array([link.matrix for link in links])
        return self.lay(stacked(own), stacked(targets), references)

    def turned(
        self,
        order: Sequence[int],
        targets: Sites,
        matrix: NDArray[np.float64],
        shift: NDArray[np.float64],
        angle: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return a placement turned about the line between two ends.

        This moves the ends of the bonds of a linker with two connection
        points, but not the points.

        Parameters
        ----------
        order, targets, matrix, shift
            As for and from :meth:`placed`.
        angle : float
            Angle in radians, seen from the first end.

        Returns
        -------
        matrix : numpy.ndarray of shape (3, 3)
        shift : numpy.ndarray of shape (3,)
        """
        points = self.reaching(order, targets).points
        axis = unit(points[1] - points[0]) @ matrix
        [turn] = turn_about_axis(axis[np.newaxis], angle)
        new_matrix = matrix @ turn
        center = points.mean(axis=0)
        return new_matrix, shift + center @ (matrix - new_matrix)


@dataclass(frozen=True)
class Link:
    """One linker between two blocks.

    Attributes
    ----------
    order : tuple of int
        Connection points of the linker, those at the first block first.
    first, second : tuple of int
        Connection points of the two blocks, in the same order.
    first_shifts, second_shifts : tuple of tuple of int
        Period of the block each of these belongs to.
    matrix : numpy.ndarray of shape (3, 3)
        Rotation of the linker when it was found. Later fits stay close to it
        where the connection points leave a choice.
    """

    order: tuple[int, ...]
    first: tuple[int, ...]
    second: tuple[int, ...]
    first_shifts: tuple[tuple[int, ...], ...]
    second_shifts: tuple[tuple[int, ...], ...]
    matrix: NDArray[np.float64] = field(compare=False)

    def moved(self, shift: NDArray[np.int64]) -> "Link":
        """Return the link to the second block ``shift`` periods further."""
        return replace(
            self,
            second_shifts=tuple(
                tuple((np.array(own) + shift).tolist())
                for own in self.second_shifts
            ),
        )


@dataclass(frozen=True)
class Joint:
    """All linkers on one edge of the net.

    Attributes
    ----------
    links : tuple of Link
        The linkers of one period.
    displacement : numpy.ndarray of shape (3,)
        Translation of the second block, relative to the first, that suits
        the linkers best while both keep their orientations.
    cost : float
        Remaining misfit in square angstrom.
    """

    links: tuple[Link, ...]
    displacement: NDArray[np.float64]
    cost: float
    changes: tuple[int, int] = (0, 0)


@lru_cache(maxsize=8)
def order_cost(n: int, tolerance: float) -> NDArray[np.float64]:
    """Prefer the input order for bonds with equal assignment costs.

    Two bonds to the same place give identical rows. An exchange that
    crosses their order always increases the sum of squared index changes.
    Add the preference to the original costs. Rounding each entry can
    split a tie. The sum of all n preferences is below the tolerance.
    """
    indices = np.arange(n, dtype=float)
    costs = np.square(indices[:, None] - indices) * (tolerance / n**3)
    costs.flags.writeable = False
    return costs


def ranked[Item](
    items: Sequence[Item],
    *criteria: tuple[Callable[[Item], float], float],
) -> list[Item]:
    """Sort items such that rounding errors do not decide.

    Parameters
    ----------
    items : list
        What to sort.
    *criteria : tuple of (callable, float)
        A function that returns a number for each item, small for the best,
        and the difference up to which two numbers are equal. Each criterion
        decides among those that are equal by the one before.

    Returns
    -------
    list
        The best comes first. Those that are equal by all criteria keep their
        order.
    """
    if not criteria or len(items) < 2:
        return list(items)
    (key, tolerance), *others = criteria
    values = np.array([key(item) for item in items])
    result = []
    for group in _equal_groups(values, tolerance):
        result += ranked([items[k] for k in group], *others)
    return result


def rank(values: NDArray[np.float64], tolerance: float) -> Iterator[int]:
    """Yield the places of some numbers, in the order of :func:`ranked`."""
    for group in _equal_groups(values, tolerance):
        yield from group


def _equal_groups(
    values: NDArray[np.float64], tolerance: float
) -> Iterator[list[int]]:
    """Yield the places of numbers that are equal, the smallest first."""
    order = np.argsort(values, kind="stable")
    ordered, places = values[order].tolist(), order.tolist()
    start, limit = 0, ordered[0] + tolerance if ordered else 0.0
    for stop, value in enumerate(ordered):
        if value > limit:
            yield sorted(places[start:stop])
            start, limit = stop, value + tolerance
    if places:
        yield sorted(places[start:])


def stacked(sites: Sequence[Sites]) -> Ends:
    """Return the connection points of several blocks, one place for each."""
    return Ends(
        np.array([each.points for each in sites]),
        np.array([each.directions for each in sites]),
        np.array([each.normals for each in sites]),
    )


def joined(
    link: Link, first: Sites, second: Sites, lattice: NDArray[np.float64]
) -> Sites:
    """Return the connection points of two blocks that a link connects."""
    one, two = first.ordered(link.first), second.ordered(link.second)
    return Sites(
        np.vstack(
            [
                one.points + np.array(link.first_shifts) @ lattice,
                two.points + np.array(link.second_shifts) @ lattice,
            ]
        ),
        np.vstack([one.directions, two.directions]),
        np.vstack([one.normals, two.normals]),
        np.concatenate([one.anchors, two.anchors]),
        np.concatenate([one.lengths, two.lengths]),
        one.arms + two.arms,
    )
