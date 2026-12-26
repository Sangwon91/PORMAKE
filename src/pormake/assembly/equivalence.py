"""Turn linkers alike that the symmetry of a net makes equivalent.

The joints and the atoms close by say which twist suits a linker, see
:mod:`pormake.assembly.twist`. Often many twists suit it, above all between single
atoms, which have no plane to align with. If each linker then took one on its
own, those that the net does not tell apart would come out different, and the
result would be less regular than any crystal of these blocks.

This module starts from the operations that map the net and the placed nodes
onto themselves. Under a group of them, the twist of one linker determines
those of all its images, so only one angle for each set of equivalent linkers
is left to choose. A linker is seldom as symmetric as its place: a flat ring
cannot lie on a fourfold axis. Then the operations that would map the linker
onto another position of itself have to go, and what remains are the
subgroups, which are tried one after the other from the largest to smaller
ones. In this way 2-methylimidazolate in the net of sodalite (Im-3m) ends up
in the arrangement of ZIF-8 (I-43m).

Where even the subgroups leave linkers of several sets that the net does not
tell apart, these still get the same surroundings if possible: each lies like
an image of the others, although no operation maps the whole structure so.

A linker with two different ends has a direction as well. The images of one
linker decide that of the others in the same way.
"""

import itertools
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from .choice import nearly
from .contacts import CLASH_FRACTION
from .edge_ends import Blocks, EdgeEnds, Permutations, filled
from .joint_symmetry import _is_closed
from .methyl import find_methyls
from .net_symmetry import NetSymmetry, symmetry_of
from .twist import (
    CLASH_WEIGHT,
    SAME_ENERGY,
    STRAIGHT_LINKER_RADIUS,
    Groups,
    _find_surroundings,
    _gather,
    _mount,
)

# Two blocks lie alike if their atoms differ by less than this (angstrom, root
# mean square), and no atom by more than the second value.
SAME_SHAPE = 0.2
SAME_ATOM = 0.5
# Radius (angstrom) of a methyl group as one sphere. With 2.0, hydrogen atoms
# overlap in the windows of ZIF-8, where three groups meet, however they turn.
METHYL_RADIUS = CLASH_FRACTION * 2.1
# Twists closer than this (radians) are the same position of a linker.
SAME_TWIST = np.radians(8.0)
# Linkers whose twists differ by less than this (radians) from those of images
# are alike without any change.
ALREADY_ALIKE = np.radians(2.0)
# Steps (degrees) of the search for the twist of a set of linkers.
SCAN_STEP = 5
# Atoms may overlap more by this fraction for linkers to be alike. Around a
# single atom some overlap cannot be avoided, and a part of it says nothing.
MAX_EXCESS = 0.2
# How many twists are tried for linkers of different sets, in how many of the
# groups with the same number of sets, and how often each twist is chosen again
# with regard to the others.
MAX_COMMON_TWISTS = 8
MAX_ALIKE = 3
MAX_SWEEPS = 4
# The search ends when so many distances were calculated, which takes about two
# seconds. It has seen the largest groups by then.
MAX_DISTANCES = 30_000_000


def _apart(first: ArrayLike, second: ArrayLike) -> NDArray[np.float64]:
    """Return the absolute difference of angles (radians)."""
    turns: NDArray[np.float64] = np.asarray(first) - second + np.pi
    return np.abs(turns % (2 * np.pi) - np.pi)


def _nearly(energy: float, n: int) -> float:
    """Return up to which energy others of n linkers are the same.

    Different arrangements can be equally good for reasons of symmetry. Then
    rounding, which differs between computers, must not choose one of them.
    """
    return n * nearly(energy / n)


def _first_lowest(energies: ArrayLike, n: int) -> int:
    """Return the index of the first energy that is as low as any other."""
    energies = np.asarray(energies)
    return int(np.argmax(energies <= _nearly(energies.min(), n)))


def _distinct(angles: Iterable[float]) -> list[float]:
    """Return angles without those that are the same position.

    They are sorted, and rounding does not make 0 the last instead of the
    first one.
    """
    kept: list[float] = []
    for angle in sorted(angles, key=lambda a: (np.degrees(a) + 1) % 360):
        if all(_apart(angle, other) > SAME_TWIST for other in kept):
            kept.append(float(angle))
    return kept


@dataclass(frozen=True, slots=True)
class _Shape:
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

    def equals(self, other: "_Shape") -> bool:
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

        def point(
            along: NDArray[np.float64], across: NDArray[np.complex128]
        ) -> NDArray[np.float64]:
            # Atoms of different elements are never close.
            return np.column_stack(
                [along, across.real, across.imag, 10.0 * numbers]
            )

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
        found = []
        for partner in np.flatnonzero(partners):
            angle = np.angle(across[first] / target[partner])
            for _ in range(2):
                turned = across * np.exp(-1j * angle)
                distances, nearest = tree.query(point(along, turned))
                angle += np.angle(np.sum(turned * target[nearest].conj()))
            if (
                distances.max() < SAME_ATOM
                and np.sqrt(np.mean(distances**2)) < SAME_SHAPE
                and len(np.unique(nearest)) == len(nearest)
            ):
                found.append(angle)
        return _distinct(found)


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
            [_mount(edge, cell, bbs, groups, orders) for edge in edges]
            for orders in (permutations, swapped)
        ]
        self.is_straight = np.array([r.is_straight for r in self.rods[0]])
        self.can_swap = np.array([slot not in fixed for slot in self.slots])
        self.frames = np.array([rod.frame for rod in self.rods[0]])
        self._centers = np.array([rod.center for rod in self.rods[0]])
        self._crowd = _gather(self.rods[0], [0.0] * self.n, bbs)
        self._surroundings = [
            _find_surroundings(rods, self._crowd, cell, with_own_images=True)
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

        self._shapes: list[_Shape] = []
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
                _Shape(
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

    def _kind_of(self, shape: _Shape) -> tuple[int, bool]:
        """Return a number that equal linkers share, and whether it is flipped."""
        flipped = _Shape(shape.numbers, shape.along[::-1], shape.across[::-1])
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

        See :meth:`_Shape.matches`.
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
            energies[chosen] = self.rods[order][n].energy(twists[chosen])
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
            for k in np.flatnonzero(orders[:, n] == order):
                here = self._place(own, n, order, twists[k, n])
                there = self._crowd.positions[rows] + shifts
                turning = owners >= 0
                who = owners[turning]
                there[turning] = shifts[turning] + self._place(
                    rows[turning], who, orders[k, who], twists[k, who]
                )
                here = here - self._centers[n]
                there = there - self._centers[n]
                # Many times faster than the distances one by one.
                squares = here @ (-2 * there.T)
                squares += np.einsum("ij,ij->i", here, here)[:, None]
                squares += np.einsum("ij,ij->i", there, there)
                first, second = np.nonzero(squares < limits)
                distances = np.sqrt(np.maximum(squares[first, second], 0.0))
                gaps = 1 - distances / np.sqrt(limits[first, second])
                result[k] += weights[second] @ gaps**2
        return result

    def _place(
        self,
        rows: NDArray[np.int64],
        linkers: int | NDArray[np.int64],
        orders: int | NDArray[np.int64],
        twists: float | NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return where atoms of linkers are in some state."""
        along = self._along[orders, rows]
        across = self._across[orders, rows] * np.exp(1j * twists)
        parts = np.stack([along, across.real, across.imag], axis=-1)
        frames = self.frames[linkers]
        turned: NDArray[np.float64] = (
            parts @ frames
            if frames.ndim == 2
            else np.einsum("ij,ijk->ik", parts, frames)
        )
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


class _States(NamedTuple):
    """Several states of a linker.

    Attributes
    ----------
    orders : numpy.ndarray of int, shape (k,)
        The order of its ends, 0 or 1.
    twists : numpy.ndarray of shape (k,)
    """

    orders: NDArray[np.int64]
    twists: NDArray[np.float64]


class _SetImages(NamedTuple):
    """The states of the linkers of a set that follow from that of the first.

    If its twist is ``t``, that of member ``i`` is ``senses[i] * t + shifts[i]``.

    Attributes
    ----------
    orders : numpy.ndarray of int, shape (m,)
    senses, shifts : numpy.ndarray of shape (m,)
    """

    orders: NDArray[np.int64]
    senses: NDArray[np.float64]
    shifts: NDArray[np.float64]


class _Step(NamedTuple):
    """The state that an operation gives the image of a linker.

    Attributes
    ----------
    order : int
        The order of its ends.
    sense, shift : int, float
        If the twist of the linker is ``t``, that of the image is
        ``sense * t + shift``.
    """

    order: int
    sense: int
    shift: float


class _Link(NamedTuple):
    """One way in which the state of a linker gives that of another one.

    Attributes
    ----------
    order : int
        The order of the ends of the first one.
    new, sense, shift
        The :class:`_Step` to the other one.
    """

    order: int
    new: int
    sense: int
    shift: float


@dataclass(frozen=True, slots=True)
class _Set:
    """Linkers that a group maps onto each other.

    Attributes
    ----------
    members : numpy.ndarray of int, shape (m,)
        The linkers. The state of the first one determines those of all.
    images : dict of int to _SetImages
        What the states of all are, for each order of the ends of the first.
    states : _States
        Those that the first one can have.
    is_free : bool
        Whether these are samples of a continuous range.
    """

    members: NDArray[np.int64]
    images: dict[int, _SetImages]
    states: _States
    is_free: bool

    @property
    def key(self) -> tuple[object, ...]:
        """What distinguishes the set from others."""
        orders, senses, shifts = self.images[0]
        # The offset keeps regular angles away from where rounding could go
        # either way.
        shifts = np.round(np.degrees(shifts) / 10 + 0.2).astype(int) % 36
        return (
            self.members.tobytes(),
            orders.tobytes(),
            senses.tobytes(),
            shifts.tobytes(),
            len(self.states.twists),
        )

    def apply(
        self,
        order: int,
        twist: float,
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> None:
        """Write the states of all members into arrays."""
        image_orders, senses, shifts = self.images[order]
        orders[..., self.members] = image_orders
        twists[..., self.members] = np.multiply.outer(twist, senses) + shifts


@dataclass(frozen=True, slots=True)
class Arrangement:
    """States of all linkers, and how regular they are.

    Attributes
    ----------
    orders, twists : numpy.ndarray of shape (n_linkers,)
        The state of every linker.
    energy : float
        Strain of the joints and overlap of atoms.
    n_kinds : int
        Number of linkers that differ in more than their place.
    n_sets : int
        Number of sets of linkers that the group does not map onto each other.
    n_operations : int
        Size of the group.
    n_given : int
        Number of linkers that differed before.
    """

    orders: NDArray[np.int64]
    twists: NDArray[np.float64]
    energy: float
    n_kinds: int
    n_sets: int
    n_operations: int
    n_given: int = 0

    @property
    def rank(self) -> tuple[int, int, bool]:
        """The most regular arrangements have the lowest value."""
        return (
            self.n_kinds,
            self.n_sets,
            # Without need, linkers keep the direction they were given.
            bool(self.orders.any()),
        )


class _Images:
    """What the operations of a net do to its linkers.

    Parameters
    ----------
    linkers : Linkers
        The linkers.
    images : numpy.ndarray of int, shape (g, n_linkers)
        The linker onto which each operation maps each of them.
    turns : numpy.ndarray of shape (g, 3, 3)
        The operations for Cartesian vectors as rows.
    """

    def __init__(
        self,
        linkers: Linkers,
        images: NDArray[np.int64],
        turns: NDArray[np.float64],
    ) -> None:
        """Compare the frames of the linkers with those of their images."""
        self.linkers, self.images = linkers, images
        frames = linkers.frames
        # Along and across the edge of the image.
        parts = np.einsum(
            "nab,gbc,gndc->gnad", frames, turns, frames[images], optimize=True
        )
        self._is_reversed = parts[:, :, 0, 0] < 0
        self._is_mirrored = np.linalg.det(parts[:, :, 1:, 1:]) < 0
        self._angles = np.arctan2(parts[:, :, 1, 2], parts[:, :, 1, 1])
        self._steps: dict[tuple[int, int, int], list[_Step]] = {}

    def step(self, g: int, n: int, order: int) -> list[_Step]:
        """Return the states that an operation gives the image of a linker.

        Returns
        -------
        list of _Step
        """
        key = int(g), int(n), int(order)
        if key not in self._steps:
            linkers, image = self.linkers, self.images[g, n]
            how = bool(self._is_reversed[g, n]), bool(self._is_mirrored[g, n])
            sense = -1 if how[1] else 1
            self._steps[key] = [
                _Step(new, sense, self._angles[g, n] + angle)
                for new in (
                    (order, 1 - order) if linkers.can_swap[image] else (order,)
                )
                for angle in linkers.matches(n, image, order, new, *how)
            ]
        return self._steps[key]

    def are_followed(
        self, members: NDArray[np.int64], twists: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        """Return which operations map each linker onto another as it is.

        Parameters
        ----------
        members : numpy.ndarray of int, shape (m,)
            The operations. They map linkers only onto others of their kind.
        twists : numpy.ndarray of shape (n_linkers,)
            The twists. All linkers have the given order of ends.

        Returns
        -------
        numpy.ndarray of bool, shape (m,)
        """
        images = self.images[members]
        is_reversed = self._is_reversed[members]
        is_mirrored = self._is_mirrored[members]
        # What is left has to be a turn that the linker does not show.
        left = (
            twists[images]
            - np.where(is_mirrored, -1, 1) * twists
            - self._angles[members]
        )
        follows = np.full(left.shape, False)
        for n in range(self.linkers.n):
            # Images of the same kind differ in the way they were given only.
            cases = (
                4 * self.linkers.is_flipped[images[:, n]]
                + 2 * is_reversed[:, n]
                + is_mirrored[:, n]
            )
            for case in np.unique(cases):
                rows = np.flatnonzero(cases == case)
                same = self.linkers.matches(
                    n, images[rows[0], n], 0, 0, bool(case & 2), bool(case & 1)
                )
                if not same:
                    continue
                apart = _apart(left[rows, n, np.newaxis], same).min(axis=1)
                follows[rows, n] = self.linkers.is_straight[n] | (
                    apart <= ALREADY_ALIKE
                )
        return follows.all(axis=1)

    def n_sets(self, members: NDArray[np.int64]) -> int:
        """Return how many sets of linkers a group has."""
        return len(np.unique(self.images[members].min(axis=0)))

    def sets(self, members: NDArray[np.int64]) -> list[_Set] | None:
        """Return the sets of linkers of a group.

        It is None if some linker cannot be mapped as the group demands.
        """
        images = self.images[members]
        firsts = np.unique(images.min(axis=0))
        found = []
        for n in firsts:
            choices = {}
            for order in (0, 1) if self.linkers.can_swap[n] else (0,):
                choice = self._one_set(members, images[:, n], n, order)
                if choice is None:
                    # Both orders are alike in this respect.
                    return None
                choices[order] = choice
            grid = np.radians(np.arange(0, 360, SCAN_STEP))
            is_free = choices[0][1] is None
            samples = {
                order: grid if twists is None else np.array(twists)
                for order, (_, twists) in choices.items()
            }
            if self.linkers.is_straight[n]:
                samples = {o: np.zeros(1) for o in samples}
                is_free = False
            found.append(
                _Set(
                    np.unique(images[:, n]),
                    {order: image for order, (image, _) in choices.items()},
                    _States(
                        np.concatenate(
                            [np.full(len(t), o) for o, t in samples.items()]
                        ),
                        np.concatenate(list(samples.values())),
                    ),
                    is_free,
                )
            )
        return found

    def _one_set(
        self,
        members: NDArray[np.int64],
        targets: NDArray[np.int64],
        n: int,
        order: int,
    ) -> tuple[_SetImages, list[float] | None] | None:
        """Return the images of a linker, and the twists it can have."""
        twists = None
        for g in members[targets == n]:
            # The linker has to look the same afterwards.
            states = [s for s in self.step(g, n, order) if s.order == order]
            if self.linkers.is_straight[n] and states:
                continue
            if any(s > 0 and _apart(c, 0) < SAME_TWIST for _, s, c in states):
                continue
            fitting = [
                shift / 2 + half
                for _, sense, shift in states
                if sense < 0
                for half in (0, np.pi)
            ]
            if twists is not None:
                fitting = [
                    t
                    for t in twists
                    if any(_apart(t, other) < SAME_TWIST for other in fitting)
                ]
            twists = _distinct(fitting)
            if not twists:
                return None
        found, first = np.unique(targets, return_index=True)
        image = _SetImages(
            np.zeros(len(found), int),
            np.ones(len(found)),
            np.zeros(len(found)),
        )
        for i, (target, g) in enumerate(
            zip(found, members[first], strict=True)
        ):
            state = _Step(order, 1, 0.0)
            if target != n:
                states = self.step(g, n, order)
                if not states:
                    return None
                state = states[0]
            for values, value in zip(image, state, strict=True):
                values[i] = value
        return image, twists


class _Search:
    """Choose the states of the linkers for a given group.

    Parameters
    ----------
    images : _Images
        What the operations do to the linkers.
    full : numpy.ndarray of int
        The operations of the largest group.
    given : numpy.ndarray of shape (n_linkers,)
        Good twists for the linkers one by one.
    """

    def __init__(
        self,
        images: _Images,
        full: NDArray[np.int64],
        given: NDArray[np.float64],
    ) -> None:
        """Number the linkers that the net does not tell apart."""
        self.images, self.linkers, self.full = images, images.linkers, full
        self.given = given
        self.classes = images.images[full].min(axis=0)
        self.n_classes = len(np.unique(self.classes))

    def cost(
        self, one: _Set, orders: NDArray[np.int64], twists: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return what the state of a set costs, for each row of states."""
        n = one.members[0]
        partners = np.full(self.linkers.n, False)
        partners[one.members] = True
        return len(one.members) * (
            self.linkers.joint_energies(n, orders[:, n], twists[:, n])
            + CLASH_WEIGHT * self.linkers.overlaps(n, orders, twists, partners)
        )

    def energy(
        self,
        sets: list[_Set],
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the energy of each row of states."""
        everyone = np.full(self.linkers.n, True)
        total = np.zeros(len(orders))
        for one in sets:
            n = one.members[0]
            total += len(one.members) * (
                self.linkers.joint_energies(n, orders[:, n], twists[:, n])
                + CLASH_WEIGHT
                * self.linkers.overlaps(n, orders, twists, everyone)
            )
        return total

    def energy_of(self, twists: NDArray[np.float64]) -> float:
        """Return the energy if no linker depends on another one."""
        linkers = self.linkers
        orders = np.zeros((1, linkers.n), dtype=int)
        everyone = np.full(linkers.n, True)
        total = sum(
            (
                linkers.joint_energies(n, orders[:, n], twists[None, n])
                + CLASH_WEIGHT
                * linkers.overlaps(n, orders, twists[None], everyone)
            )[0]
            for n in range(linkers.n)
        )
        return float(total)

    def _choose(
        self,
        one: _Set,
        states: _States,
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> bool:
        """Give a set the best of some states. Return whether it changed."""
        tried_orders = np.tile(orders, (len(states.twists), 1))
        tried_twists = np.tile(twists, (len(states.twists), 1))
        for k, (order, twist) in enumerate(zip(*states, strict=True)):
            one.apply(order, twist, tried_orders[k], tried_twists[k])
        costs = self.cost(one, tried_orders, tried_twists)
        best = _first_lowest(costs, len(one.members))
        n = one.members[0]
        changed = (
            orders[n] != states.orders[best]
            or _apart(twists[n], states.twists[best]) > 1e-3
        )
        orders[:], twists[:] = tried_orders[best], tried_twists[best]
        return bool(changed)

    def lowest_energy(self) -> float:
        """Return a limit below which no arrangement can be."""
        linkers = self.linkers
        grid = np.radians(np.arange(0, 360, SCAN_STEP))
        total = 0.0
        for n in range(linkers.n):
            twists = np.append(self.given[n], grid)
            total += min(
                linkers.joint_energies(n, np.full(len(twists), k), twists).min()
                for k in ((0, 1) if linkers.can_swap[n] else (0,))
            )
        return total

    def count_given_kinds(self) -> int:
        """Return how many kinds of linkers there are with the given twists."""
        images = self.images.images[self.full]
        kept = images[self.images.are_followed(self.full, self.given)]
        return len(np.unique(kept.min(axis=0)))

    def arrange(self, sets: list[_Set], n_operations: int) -> Arrangement:
        """Return the best arrangement of sets that do not depend on others."""
        linkers = self.linkers
        orders, twists = np.zeros(linkers.n, dtype=int), np.zeros(linkers.n)
        turning: list[tuple[_Set, _States]] = []
        for one in sets:
            n, states = one.members[0], one.states
            if one.is_free:
                # The best twist for the joints is known more exactly.
                states = _States(
                    np.append(0, states.orders),
                    np.append(self.given[n], states.twists),
                )
            best = _first_lowest(linkers.joint_energies(n, *states), 1)
            one.apply(states.orders[best], states.twists[best], orders, twists)
            if len(states.twists) > 1:
                turning.append((one, states))
        for _ in range(MAX_SWEEPS):
            changed = False
            for one, states in turning:
                before = orders[one.members[0]], twists[one.members[0]]
                self._choose(one, states, orders, twists)
                if one.is_free:
                    self._refine(one, orders, twists)
                n = one.members[0]
                changed |= before[0] != orders[n] or bool(
                    _apart(before[1], twists[n]) > 1e-3
                )
            if (
                not changed
                or len(turning) == 1
                or linkers.n_distances > MAX_DISTANCES
            ):
                break
        (energy,) = self.energy(sets, orders[None], twists[None])
        return Arrangement(
            orders, twists, energy, len(sets), len(sets), n_operations
        )

    def _refine(
        self, one: _Set, orders: NDArray[np.int64], twists: NDArray[np.float64]
    ) -> None:
        """Improve the twist of a set in steps of one degree."""
        n = one.members[0]
        fine = np.radians(np.arange(1 - SCAN_STEP, SCAN_STEP))
        fine = fine[np.argsort(np.abs(fine), kind="stable")]
        states = _States(np.full(len(fine), orders[n]), twists[n] + fine)
        self._choose(one, states, orders, twists)

    def arrange_alike(
        self, sets: list[_Set], arrangement: Arrangement
    ) -> Arrangement | None:
        """Give linkers of different sets the same surroundings.

        Each set takes a state that an operation of the whole net would give
        it, whether or not the others follow.
        """
        orders, twists = arrangement.orders.copy(), arrangement.twists.copy()
        for name in np.unique(self.classes):
            alike = [s for s in sets if self.classes[s.members[0]] == name]
            if len(alike) == 1 or self.linkers.is_still[name]:
                continue
            if not self._share_twist(name, sets, alike, orders, twists):
                return None
        (energy,) = self.energy(sets, orders[None], twists[None])
        return Arrangement(
            orders,
            twists,
            energy,
            self.n_classes,
            len(sets),
            arrangement.n_operations,
        )

    def _share_twist(
        self,
        name: int,
        sets: list[_Set],
        alike: list[_Set],
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> bool:
        """Find the best common state of sets that the net maps to each other.

        Returns whether there is any.
        """
        links = [self._links_to(name, one) for one in alike]
        if not all(links):
            return False
        candidates = _common_states(alike, links, orders, twists)
        best: (
            tuple[float, tuple[NDArray[np.int64], NDArray[np.float64]]] | None
        ) = None
        for candidate in candidates[:MAX_COMMON_TWISTS]:
            new, turned = orders.copy(), twists.copy()
            if not self._follow(name, alike, links, candidate, new, turned):
                continue
            (energy,) = self.energy(sets, new[None], turned[None])
            if best is None or _nearly(energy, len(orders)) < best[0]:
                best = energy, (new, turned)
        if best is None:
            return False
        orders[:], twists[:] = best[1]
        return True

    def _links_to(self, name: int, one: _Set) -> list[_Link]:
        """Return how the state of a linker gives that of a set.

        Returns
        -------
        list of _Link
            One for every way in which the net maps linker ``name`` to the first
            one of the set.
        """
        images = self.images
        n = one.members[0]
        found: dict[tuple[int, int, int, int], _Link] = {}
        for g in self.full[images.images[self.full, name] == n]:
            for order in one.images:
                for new, sense, shift in images.step(g, name, order):
                    if new in one.images:
                        key = (
                            order,
                            new,
                            sense,
                            round(np.degrees(shift) / 8 + 0.2) % 45,
                        )
                        found.setdefault(key, _Link(order, new, sense, shift))
        return list(found.values())

    def _follow(
        self,
        name: int,
        alike: list[_Set],
        links: list[list[_Link]],
        candidate: tuple[int, float],
        orders: NDArray[np.int64],
        twists: NDArray[np.float64],
    ) -> bool:
        """Give sets the states that follow from a state of one linker.

        ``orders`` and ``twists`` are changed. Returns whether every set may
        have such a state.
        """
        order, twist = candidate
        for _ in range(2):
            for one, options in zip(alike, links, strict=True):
                fitting = [o for o in options if o.order == order]
                if not one.is_free and not self.linkers.is_straight[name]:
                    fitting = [
                        o
                        for o in fitting
                        if np.any(
                            (one.states.orders == o.new)
                            & (
                                _apart(
                                    one.states.twists,
                                    o.sense * twist + o.shift,
                                )
                                < SAME_TWIST
                            )
                        )
                    ]
                if not fitting:
                    return False
                self._choose(
                    one,
                    _States(
                        np.array([o.new for o in fitting]),
                        np.array([o.sense * twist + o.shift for o in fitting]),
                    ),
                    orders,
                    twists,
                )
        return True


def _common_states(
    alike: list[_Set],
    links: list[list[_Link]],
    orders: NDArray[np.int64],
    twists: NDArray[np.float64],
) -> list[tuple[int, float]]:
    """Return the states of one linker that give some set the state it has.

    What suits one of the sets may suit all. ``links`` holds for every set what
    :meth:`_Search._links_to` returns.
    """
    candidates: list[tuple[int, float]] = []
    for one, options in zip(alike, links, strict=True):
        n = one.members[0]
        order, _, sense, shift = next(
            (o for o in options if o.new == orders[n]), options[0]
        )
        candidate = order, sense * (twists[n] - shift)
        if not any(
            order == other and _apart(candidate[1], twist) < SAME_TWIST
            for other, twist in candidates
        ):
            candidates.append(candidate)
    return candidates


def max_energy(energy: float, n: int) -> float:
    """Return the energy that regular linkers may have instead of another."""
    return energy * (1 + MAX_EXCESS) + SAME_ENERGY * n


def typed_by_blocks(topology: Topology, bbs: Blocks) -> Topology:
    """Return a net whose slots have the same type if their blocks may be equal.

    Which slots are equivalent is up to the source of a net. One that lists
    every node by itself gives each its own type, and hardly any operation is
    left. What the operations have to keep are the blocks. Whether two of the
    same atoms have the same shape is looked at later, when it is known how
    they lie: linkers of one kind can be listed from either end.

    Parameters
    ----------
    topology : Topology
        The net before scaling. It is not modified.
    bbs : list of BuildingBlock or None
        Blocks by slot.

    Returns
    -------
    Topology
        The same net with other types.
    """
    net = topology.copy()
    tags = np.empty(net.n_slots, dtype=int)
    for slots, sign in ((net.node_indices, 1), (net.edge_indices, -1)):
        types: dict[bytes | None, int] = {}
        for slot in slots:
            number = types.setdefault(_composition(bbs[slot]), len(types))
            # Those of edges are negative.
            tags[slot] = number if sign > 0 else -1 - number
    net.atoms.set_tags(tags)
    net.calculate_properties()
    return net


def _composition(bb: BuildingBlock | None) -> bytes | None:
    """Return what equal blocks have in common. Hydrogen does not count."""
    if bb is None:
        return None
    numbers = bb.atoms.numbers
    heavy: NDArray[np.int64] = numbers[numbers != 1]
    return np.sort(heavy).tobytes()


def arrange_linkers(
    topology: Topology,
    linkers: Linkers,
    bbs: Blocks,
    twists: NDArray[np.float64],
) -> Arrangement | None:
    """Arrange the linkers of a structure as regularly as their shape allows.

    Parameters
    ----------
    topology : Topology
        The net before scaling, see :func:`typed_by_blocks`.
    linkers : Linkers
        The linkers in the structure.
    bbs : list of BuildingBlock or None
        Blocks by slot. Those of the nodes are placed.
    twists : numpy.ndarray of shape (n_linkers,)
        Good twists for the linkers one by one.

    Returns
    -------
    Arrangement or None
        None if no linker can turn, if the nodes have no symmetry, if atoms
        overlap much more in every regular arrangement than with ``twists``, or
        if none is better than these.
    """
    if linkers.is_still.all():
        return None
    symmetry = symmetry_of(topology)
    if not symmetry.is_small:
        return None
    full, targets = _find_operations(topology, linkers, bbs, symmetry)
    if len(full) == 1 or not _is_closed(symmetry.group, full):
        return None

    images = _Images(linkers, targets, symmetry.turns)
    search = _Search(images, full, twists)
    if search.n_classes == linkers.n:
        return None
    given = search.energy_of(twists)
    n_given = search.count_given_kinds()
    tolerance = SAME_ENERGY * linkers.n
    if (
        n_given == search.n_classes
        and given <= search.lowest_energy() + tolerance
    ):
        return None
    best = _search_groups(search, symmetry.groups(full, linkers.slots), given)
    if (
        best is not None
        and n_given <= best.n_kinds
        and given <= best.energy + tolerance
    ):
        return None
    return best and replace(best, n_given=n_given)


def _find_operations(
    topology: Topology, linkers: Linkers, bbs: Blocks, symmetry: NetSymmetry
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return the operations of the net that the blocks have as well.

    Returns
    -------
    full : numpy.ndarray of int
        Their numbers.
    targets : numpy.ndarray of int, shape (n_operations, n_linkers)
        The linker that every operation of the net brings each one to, or -1 for
        an empty edge.
    """
    keeps = _keep_nodes(
        topology.node_indices,
        bbs,
        symmetry.images,
        symmetry.turns,
        symmetry.group.n_t,
    )
    # Edges can be empty, and edges of one type can have different linkers.
    numbers = np.full(topology.n_slots, -1)
    numbers[linkers.slots] = np.arange(linkers.n)
    targets = numbers[symmetry.images[:, linkers.slots]]
    keeps &= (targets >= 0).all(axis=1)
    keeps &= (linkers.kinds[targets] == linkers.kinds).all(axis=1)
    return np.flatnonzero(keeps), targets


def _search_groups(
    search: _Search, groups: Iterable[NDArray[np.int64]], least: float
) -> Arrangement | None:
    """Return the most regular arrangement that any group of operations gives.

    Parameters
    ----------
    search : _Search
        The linkers and how the net maps them.
    groups : iterable
        Operations of every group, as
        :meth:`~pormake.assembly.net_symmetry.NetSymmetry.groups` yields them.
    least : float
        Lowest energy that is known.

    Returns
    -------
    Arrangement or None
        None if all have too much energy.
    """
    linkers = search.linkers
    found: list[Arrangement] = []
    tried: set[tuple[tuple[object, ...], ...]] = set()
    best = None
    for _, level in itertools.groupby(groups, key=search.images.n_sets):
        tested = _arrange_in_groups(search, level, tried)
        found += [arrangement for arrangement, _ in tested]
        least = min([least, *(arrangement.energy for arrangement, _ in tested)])
        found += _make_alike(search, tested)
        best = _most_regular(found, max_energy(least, linkers.n))
        # Smaller groups only make more linkers differ.
        is_done = best is not None and best.n_kinds == search.n_classes
        if is_done or linkers.n_distances > MAX_DISTANCES:
            break
    return best


def _arrange_in_groups(
    search: _Search,
    groups: Iterable[NDArray[np.int64]],
    tried: set[tuple[tuple[object, ...], ...]],
) -> list[tuple[Arrangement, list[_Set]]]:
    """Return an arrangement, and the sets of linkers in it, for each group.

    ``tried`` holds the keys of the sets that were arranged before. Those are
    left out, and new ones are added.
    """
    found = []
    for members in groups:
        if search.linkers.n_distances > MAX_DISTANCES:
            break
        sets = search.images.sets(members)
        if sets is None:
            continue
        key = tuple(one.key for one in sets)
        if key in tried:
            continue
        tried.add(key)
        found.append((search.arrange(sets, len(members)), sets))
    return found


def _make_alike(
    search: _Search, tested: list[tuple[Arrangement, list[_Set]]]
) -> list[Arrangement]:
    """Return the best arrangements with all linkers of a type made alike."""
    remaining, found = list(tested), []
    for _ in range(min(MAX_ALIKE, len(remaining))):
        energies = [arrangement.energy for arrangement, _ in remaining]
        arrangement, sets = remaining.pop(
            _first_lowest(energies, search.linkers.n)
        )
        if (
            len(sets) > search.n_classes
            and search.linkers.n_distances <= MAX_DISTANCES
        ):
            alike = search.arrange_alike(sets, arrangement)
            if alike is not None:
                found.append(alike)
    return found


def _most_regular(
    arrangements: list[Arrangement], limit: float
) -> Arrangement | None:
    """Return the most regular arrangement up to an energy, or None.

    Those in which all linkers differ are not regular at all. If the linkers
    are alike in several of them, more operations are no reason to take a
    worse one.
    """
    good = [
        a
        for a in arrangements
        if a.energy <= _nearly(limit, len(a.twists))
        and a.n_kinds < len(a.twists)
    ]
    if not good:
        return None
    first = min(a.rank for a in good)
    good = [a for a in good if a.rank == first]
    n = len(good[0].twists)
    limit = _nearly(min(a.energy for a in good) + SAME_ENERGY * n, n)
    good = [a for a in good if a.energy <= limit]
    most = max(a.n_operations for a in good)
    good = [a for a in good if a.n_operations == most]
    return good[_first_lowest([a.energy for a in good], n)]


def _keep_nodes(
    nodes: NDArray[np.int64],
    bbs: Blocks,
    images: NDArray[np.integer],
    turns: NDArray[np.float64],
    n_translations: int,
) -> NDArray[np.bool_]:
    """Return which operations map the placed nodes onto each other.

    Operations that differ by a translation follow each other and turn blocks
    in the same way.
    """
    bodies: list[NDArray[np.float64]] = []
    kinds: list[int] = []
    for slot in nodes:
        block = filled(bbs, slot)
        numbers = block.atoms.numbers
        chosen = numbers > 1 if (numbers > 1).any() else numbers > 0
        # Atoms of different elements are never close.
        body = np.column_stack(
            [
                block.atoms.positions[chosen] - block.centroid,
                10.0 * numbers[chosen],
            ]
        )
        same = (
            kind
            for kind, other in enumerate(bodies)
            if body.shape == other.shape
            and np.allclose(body, other, rtol=0, atol=1e-4)
        )
        kinds.append(next(same, len(bodies)))
        if kinds[-1] == len(bodies):
            bodies.append(body)
    if not sum(map(len, bodies)):
        return np.full(len(turns), True)
    kind_of = np.full(images.shape[1], -1)
    kind_of[nodes] = kinds
    trees = [cKDTree(body) for body in bodies]

    # Each block with each place it is brought to, and how it is turned.
    n, n_turns = len(bodies), len(turns) // n_translations
    first, turn, second = np.broadcast_arrays(
        np.array(kinds),
        (np.arange(len(turns)) // n_translations)[:, np.newaxis],
        kind_of[images[:, nodes]],
    )
    cases = np.ravel_multi_index((first, turn, second), (n, n_turns, n))
    squares = np.zeros(n * n_turns * n)
    for case in np.unique(cases):
        one, turned, other = np.unravel_index(case, (n, n_turns, n))
        body = bodies[one].copy()
        body[:, :3] = body[:, :3] @ turns[turned * n_translations]
        if len(body) != len(bodies[other]):
            squares[case] = np.inf
        elif len(body):
            distances, _ = trees[other].query(
                body, distance_upper_bound=SAME_ATOM
            )
            squares[case] = np.sum(distances**2)
    n_atoms = sum(len(bodies[kind]) for kind in kinds)
    return squares[cases].sum(axis=1) < SAME_SHAPE**2 * n_atoms
