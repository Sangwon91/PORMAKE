"""What the linkers of a structure look like and touch in every state.

A linker has a state of two numbers: the order of its ends, and its twist. Which
states are a good choice is up to :mod:`pormake.assembly.equivalence`.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from .contacts import CLASH_FRACTION
from .edge_ends import Blocks, EdgeEnds, Permutations, filled
from .laying_linkers import find_surroundings, gather_crowd, mount
from .methyl import find_methyls
from .twist import STRAIGHT_LINKER_RADIUS, Groups

# Two blocks lie alike if their atoms differ by less than this (angstrom, root
# mean square), and no atom by more than the second value.
SAME_SHAPE = 0.2
SAME_ATOM = 0.5

# Radius (angstrom) of a methyl group as one sphere. With 2.0, hydrogen atoms
# overlap in the windows of ZIF-8, where three groups meet, however they turn.
METHYL_RADIUS = CLASH_FRACTION * 2.1

# Upper bound for how many distances are found at once, which take 16 MB.
MAX_AT_ONCE = 1_000_000

# Twists closer than this (radians) are the same position of a linker.
SAME_TWIST = np.radians(8.0)


def angle_between(first: ArrayLike, second: ArrayLike) -> NDArray[np.float64]:
    """Return the absolute difference of angles (radians)."""
    turns = (
        np.asarray(first, dtype=np.float64)
        - np.asarray(second, dtype=np.float64)
        + np.pi
    )
    return np.abs(turns % (2 * np.pi) - np.pi)


def distinct_angles(angles: Iterable[float]) -> list[float]:
    """Return angles without those that are the same position.

    They are sorted, and rounding does not make 0 the last instead of the
    first one.
    """
    kept: list[float] = []
    for angle in sorted(angles, key=lambda a: (np.degrees(a) + 1) % 360):
        if all(angle_between(angle, other) > SAME_TWIST for other in kept):
            kept.append(float(angle))
    return kept


@dataclass(frozen=True, slots=True)
class Shape:
    """A linker as seen along its axis.

    Attributes
    ----------
    numbers : numpy.ndarray of int, shape (n,)
        Atomic numbers.
    along : numpy.ndarray of shape (2, n)
        How far the atoms are along the edge from its middle. The first row is
        for the order of its ends that was given, the second for the reverse.
    across : numpy.ndarray of complex, shape (2, n)
        The same for the two directions across the edge.
    """

    numbers: NDArray[np.int64]
    along: NDArray[np.float64]
    across: NDArray[np.complex128]

    def equals(self, other: "Shape") -> bool:
        """Return whether this is the same linker."""
        return (
            np.array_equal(self.numbers, other.numbers)
            and np.allclose(self.along, other.along, atol=1e-3)
            and np.allclose(self.across, other.across, atol=1e-3)
        )

    def matches(
        self, order: int, image_order: int, is_reversed: bool, is_mirrored: bool
    ) -> list[float]:
        """Return which twists of a linker look like an image of it.

        Hydrogen atoms count only if nothing else is beside the axis: methyl
        groups turn freely. The twist of a straight linker means nothing, so
        there is only the angle 0, if its ends are where they should be.

        Parameters
        ----------
        order, image_order : int
            Order of the ends of the linker and of the one to compare with.
        is_reversed, is_mirrored : bool
            Whether the image is reversed along the axis, and whether the
            directions across it are mirrored.

        Returns
        -------
        list of float
            Angles by which the linker with ``image_order`` has to be turned.
        """
        chosen = self.numbers > 1
        if (
            np.abs(self.across[0][chosen]).max(initial=0)
            < STRAIGHT_LINKER_RADIUS
        ):
            chosen = np.full(len(chosen), True)
        numbers = self.numbers[chosen]
        along = self.along[order][chosen] * (-1 if is_reversed else 1)
        across = self.across[order][chosen]
        if is_mirrored:
            across = across.conj()
        target_along = self.along[image_order][chosen]
        target = self.across[image_order][chosen]

        far = 10.0 * numbers.astype(np.float64)

        def point(
            along: NDArray[np.float64], across: NDArray[np.complex128]
        ) -> NDArray[np.float64]:
            # Atoms of different elements are never close.
            return np.column_stack([along, across.real, across.imag, far])

        if np.abs(across).max(initial=0) < STRAIGHT_LINKER_RADIUS:
            across, target = 0 * across, 0 * target
            distances, _ = cKDTree(point(target_along, target)).query(
                point(along, across)
            )
            return [] if distances.max(initial=0) > SAME_ATOM else [0.0]
        tree = cKDTree(point(target_along, target))
        radii = np.abs(across)
        first = int(np.argmax(radii >= radii.max() - 1e-3))
        partners = (
            (numbers == numbers[first])
            & (np.abs(target_along - along[first]) < SAME_ATOM)
            & (np.abs(np.abs(target) - np.abs(across[first])) < SAME_ATOM)
        )

        def fitted(
            angle: float,
        ) -> tuple[NDArray[np.float64], NDArray[np.int64], float]:
            # How far each atom is from the nearest one of the image, which one
            # that is, and an angle that suits all of these pairs better.
            turned = across * np.exp(-1j * angle)
            distances, nearest = tree.query(point(along, turned))
            better = np.angle(np.sum(turned * target[nearest].conj()))
            return distances, nearest, angle + better

        found = []
        for partner in np.flatnonzero(partners):
            _, _, angle = fitted(np.angle(across[first] / target[partner]))
            distances, nearest, angle = fitted(angle)
            if (
                distances.max() < SAME_ATOM
                and np.sqrt(np.mean(distances**2)) < SAME_SHAPE
                and len(np.unique(nearest)) == len(nearest)
            ):
                found.append(angle)
        return distinct_angles(found)


class _Contacts(NamedTuple):
    """The atoms that may touch a linker.

    Attributes
    ----------
    own : numpy.ndarray of int, shape (a,)
        The atoms of the linker.
    rows : numpy.ndarray of int, shape (b,)
        The others.
    shifts : numpy.ndarray of shape (b, 3)
        How far these are shifted from where they are listed.
    owners : numpy.ndarray of int, shape (b,)
        The linkers that these belong to, or -1.
    limits : numpy.ndarray of shape (a, b)
        The squares of the distances below which atoms overlap, or -1 for
        pairs that never do.
    """

    own: NDArray[np.int64]
    rows: NDArray[np.int64]
    shifts: NDArray[np.float64]
    owners: NDArray[np.int64]
    limits: NDArray[np.float64]


class Linkers:
    """The linkers of a structure, free to turn and to swap their ends.

    A linker has a state of two numbers: 0 or 1 for the order of its ends, and
    its twist.

    Parameters
    ----------
    edges : list of EdgeEnds
        Ends of all edge slots.
    cell : numpy.ndarray of shape (3, 3)
        Unit cell of the structure.
    bbs : list of BuildingBlock or None
        Placed blocks in the node slots, linkers in the edge slots.
    permutations : list
        Connection-point permutations by slot.
    groups : list of Groups or None
        The groups of ``bbs``.
    fixed : set of int
        Slots of linkers whose ends must not be swapped.
    """

    def __init__(
        self,
        edges: Iterable[EdgeEnds],
        cell: NDArray[np.float64],
        bbs: Blocks,
        permutations: Permutations,
        groups: Sequence[Groups | None],
        fixed: Collection[int],
    ) -> None:
        """Mount the linkers with both orders of their ends."""
        edges = [edge for edge in edges if bbs[edge.slot] is not None]
        self.n = len(edges)
        self.slots = np.array([edge.slot for edge in edges], dtype=int)
        swapped = list(permutations)
        for slot in self.slots:
            swapped[slot] = np.asarray(permutations[slot])[::-1]
        self.rods = [
            mount(edges, cell, bbs, groups, orders)
            for orders in (permutations, swapped)
        ]
        self.is_straight = np.array([r.is_straight for r in self.rods[0]])
        self.can_swap = np.array([slot not in fixed for slot in self.slots])
        self.frames = np.array([rod.frame for rod in self.rods[0]])
        self._centers = np.array([rod.center for rod in self.rods[0]])
        self._crowd = gather_crowd(self.rods[0], [0.0] * self.n, bbs)
        self._surroundings = [
            find_surroundings(rods, self._crowd, cell, with_own_images=True)
            for rods in self.rods
        ]
        # The hydrogen atoms of a methyl group can still get out of the way,
        # so the whole group is one sphere.
        self._radii = self._crowd.radii.copy()
        self._is_loose = np.full(len(self._radii), False)
        for slot, rows in self._crowd.rows.items():
            atoms = self._crowd.atoms[slot]
            for _, atom, light in find_methyls(filled(bbs, slot)):
                self._radii[rows][atoms == atom] = METHYL_RADIUS
                self._is_loose[rows] |= np.isin(atoms, light)
        self._contacts: dict[tuple[int, int], _Contacts | None] = {}
        self._matches: dict[
            tuple[int, tuple[int, int, bool, bool]], list[float]
        ] = {}
        self.n_distances = 0

        self._shapes: list[Shape] = []
        # Equal linkers have the same kind. A linker that was given to its
        # edge the other way round is a flipped one of the same kind.
        self.kinds = np.full(self.n, -1)
        self.is_flipped = np.full(self.n, False)
        n_atoms = len(self._crowd.radii)
        self._owners = np.full(n_atoms, -1)
        self._along = np.zeros((2, n_atoms))
        self._across = np.zeros((2, n_atoms), dtype=complex)
        for n, slot in enumerate(self.slots):
            if slot not in self._crowd.rows:
                continue
            rows, atoms = self._crowd.rows[slot], self._crowd.atoms[slot]
            bodies = np.array([rods[n].body[atoms] for rods in self.rods])
            self._owners[rows] = n
            self._along[:, rows] = bodies[..., 0]
            self._across[:, rows] = bodies[..., 1] + 1j * bodies[..., 2]
            self.kinds[n], self.is_flipped[n] = self._kind_of(
                Shape(
                    filled(bbs, slot).atoms.numbers[atoms],
                    self._along[:, rows],
                    self._across[:, rows],
                )
            )
        #: Linkers that nothing can change: they have no twist, and look the
        #: same the other way round or must not be swapped.
        self.is_still = np.array(
            [
                self.is_straight[n]
                and (
                    not self.can_swap[n]
                    or bool(self.matches(n, n, 0, 1, False, False))
                )
                for n in range(self.n)
            ],
            dtype=bool,
        )

    def twists_of(self, bbs: Blocks) -> NDArray[np.float64]:
        """Return the twists of linkers that lie somewhere already."""
        twists = np.zeros(self.n)
        for n, rod in enumerate(self.rods[0]):
            positions = filled(bbs, rod.slot).atoms.positions
            parts = (positions - rod.center) @ rod.frame.T
            across = parts[:, 1] + 1j * parts[:, 2]
            twists[n] = np.angle(
                np.sum(across * (rod.body[:, 1] - 1j * rod.body[:, 2]))
            )
        return twists

    def _kind_of(self, shape: Shape) -> tuple[int, bool]:
        """Return a number that equal linkers share, and whether it is flipped."""
        flipped = Shape(shape.numbers, shape.along[::-1], shape.across[::-1])
        for kind, other in enumerate(self._shapes):
            if other.equals(shape):
                return kind, False
            if other.equals(flipped):
                return kind, True
        self._shapes.append(shape)
        return len(self._shapes) - 1, False

    def matches(
        self,
        first: int,
        second: int,
        order: int,
        image_order: int,
        is_reversed: bool,
        is_mirrored: bool,
    ) -> list[float]:
        """Return which twists of a linker look like an image of another one.

        See :meth:`Shape.matches`.
        """
        kind = self.kinds[first]
        if kind != self.kinds[second]:
            return []
        if kind < 0:
            # It has no atoms.
            return [0.0]
        case = (
            int(order != self.is_flipped[first]),
            int(image_order != self.is_flipped[second]),
            is_reversed,
            is_mirrored,
        )
        if (kind, case) not in self._matches:
            self._matches[kind, case] = self._shapes[kind].matches(*case)
        return self._matches[kind, case]

    def joint_energies(
        self, n: int, orders: NDArray[np.int64], twists: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the energy of the joints of a linker in several states."""
        energies = np.zeros(len(twists))
        for order in np.unique(orders):
            chosen = orders == order
            energies[chosen] = self.rods[order][n].energies(twists[chosen])[0]
        return energies

    def overlaps(
        self,
        n: int,
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
        partners: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        """Return the overlap of one linker with all other atoms.

        Parameters
        ----------
        n : int
            The linker.
        orders, twists : numpy.ndarray of shape (k, n_linkers)
            A state of all linkers in each row.
        partners : numpy.ndarray of bool, shape (n_linkers,)
            Linkers whose overlap counts half, because it is counted again as
            theirs.

        Returns
        -------
        numpy.ndarray of shape (k,)
        """
        result = np.zeros(len(twists))
        for order in np.unique(orders[:, n]):
            contacts = self._contacts_of(n, order)
            if contacts is None:
                continue
            own, rows, shifts, owners, limits = contacts
            weights = np.where((owners >= 0) & partners[owners], 0.5, 1.0)
            self.n_distances += limits.size * int(
                np.count_nonzero(orders[:, n] == order)
            )
            turning = np.flatnonzero(owners >= 0)
            who = owners[turning]
            around = self._crowd.positions[rows] + shifts - self._centers[n]
            chosen = np.flatnonzero(orders[:, n] == order)
            n_parts = 1 + limits.size * len(chosen) // MAX_AT_ONCE
            for states in np.array_split(chosen, n_parts):
                here = self._place(own, n, order, twists[states, n, None])
                here -= self._centers[n]
                there = np.repeat(around[None], len(states), axis=0)
                there[:, turning] = (
                    self._place(
                        rows[turning],
                        who,
                        orders[states[:, None], who],
                        twists[states[:, None], who],
                    )
                    + shifts[turning]
                    - self._centers[n]
                )
                # Many times faster than the distances one by one.
                squares = here @ (-2 * there.swapaxes(1, 2))
                squares += np.einsum("kij,kij->ki", here, here)[:, :, None]
                squares += np.einsum("kij,kij->ki", there, there)[:, None]
                k, first, second = np.nonzero(squares < limits)
                distances = np.sqrt(np.maximum(squares[k, first, second], 0.0))
                gaps = 1 - distances / np.sqrt(limits[first, second])
                result[states] += np.bincount(
                    k, weights[second] * gaps**2, len(states)
                )
        return result

    def _place(
        self,
        rows: NDArray[np.int64],
        linkers: int | NDArray[np.int64],
        orders: int | NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return where atoms of linkers are in several states.

        Returns
        -------
        numpy.ndarray of shape (k, m, 3)
        """
        along = self._along[orders, rows]
        across = self._across[orders, rows] * np.exp(1j * twists)
        parts = np.empty((*across.shape, 3))
        parts[..., 0], parts[..., 1:] = along, across[..., None].view(float)
        frames = self.frames[linkers]
        turned = np.einsum("...i,...ij->...j", parts, frames)
        return np.asarray(self._centers[linkers] + turned)

    def _contacts_of(self, n: int, order: int) -> _Contacts | None:
        """Return the atoms that may touch a linker, and at what distance."""
        if (n, order) in self._contacts:
            return self._contacts[n, order]
        around = self._surroundings[order][n]
        atoms = self._crowd.rows.get(self.slots[n])
        if around is None or atoms is None:
            self._contacts[n, order] = None
            return None
        own = np.arange(atoms.start, atoms.stop)
        rows, shifts = around.rows, around.shifts
        owners, radii = self._owners[rows], self._radii
        # Every atom of a linker moves on a circle about the axis.
        middles = (
            self._centers[n] + self._along[order, own, None] * self.frames[n, 0]
        )
        limits = radii[own, None] + radii[rows]
        near = np.full(limits.shape, False)
        for other in (0, 1):
            points = self._crowd.positions[rows] + shifts
            turning = owners >= 0
            who = owners[turning]
            points[turning] = (
                self._centers[who]
                + self._along[other, rows[turning], None] * self.frames[who, 0]
                + shifts[turning]
            )
            reach = np.where(turning, np.abs(self._across[other, rows]), 0.0)
            reach = np.abs(self._across[order, own])[:, None] + reach + limits
            steps = middles[:, None] - points
            near |= np.einsum("ijk,ijk->ij", steps, steps) < reach**2
        near[tuple(around.bonded)] = False
        near[self._is_loose[own]] = False
        near[:, self._is_loose[rows]] = False
        used = near.any(axis=0)
        contacts = _Contacts(
            own,
            rows[used],
            shifts[used],
            owners[used],
            np.where(near, limits**2, -1.0)[:, used],
        )
        self._contacts[n, order] = contacts
        return contacts
