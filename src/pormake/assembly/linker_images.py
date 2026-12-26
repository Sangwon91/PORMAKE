"""What the operations of a net do to the linkers on its edges.

Under a group of operations, the state of one linker determines those of all its
images. So the linkers fall into sets, each with one state to choose.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .linker_states import SAME_TWIST, Linkers, angle_between, distinct_angles

# Linkers whose twists differ by less than this (radians) from those of images
# are alike without any change.
ALREADY_ALIKE = np.radians(2.0)

# Steps (degrees) of the search for the twist of a set of linkers.
SCAN_STEP = 5


class LinkerStates(NamedTuple):
    """Several states of a linker.

    Attributes
    ----------
    orders : numpy.ndarray of int, shape (k,)
        The order of its ends, 0 or 1.
    twists : numpy.ndarray of shape (k,)
    """

    orders: NDArray[np.int64]
    twists: NDArray[np.float64]


class SetImages(NamedTuple):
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


class Step(NamedTuple):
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


@dataclass(frozen=True, slots=True)
class LinkerSet:
    """Linkers that a group maps onto each other.

    Attributes
    ----------
    members : numpy.ndarray of int, shape (m,)
        The linkers. The state of the first one determines those of all.
    images : dict of int to SetImages
        What the states of all are, for each order of the ends of the first.
    states : LinkerStates
        Those that the first one can have.
    is_free : bool
        Whether these are samples of a continuous range.
    """

    members: NDArray[np.int64]
    images: dict[int, SetImages]
    states: LinkerStates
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


class LinkerImages:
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
        self._steps: dict[tuple[int, int, int], list[Step]] = {}

    def step(self, g: int, n: int, order: int) -> list[Step]:
        """Return the states that an operation gives the image of a linker.

        Returns
        -------
        list of Step
        """
        key = int(g), int(n), int(order)
        if key not in self._steps:
            linkers, image = self.linkers, self.images[g, n]
            how = bool(self._is_reversed[g, n]), bool(self._is_mirrored[g, n])
            sense = -1 if how[1] else 1
            self._steps[key] = [
                Step(new, sense, self._angles[g, n] + angle)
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
                apart = angle_between(left[rows, n, np.newaxis], same).min(
                    axis=1
                )
                follows[rows, n] = self.linkers.is_straight[n] | (
                    apart <= ALREADY_ALIKE
                )
        return follows.all(axis=1)

    def n_sets(self, members: NDArray[np.int64]) -> int:
        """Return how many sets of linkers a group has."""
        return len(np.unique(self.images[members].min(axis=0)))

    def sets(self, members: NDArray[np.int64]) -> list[LinkerSet] | None:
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
                LinkerSet(
                    np.unique(images[:, n]),
                    {order: image for order, (image, _) in choices.items()},
                    LinkerStates(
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
    ) -> tuple[SetImages, list[float] | None] | None:
        """Return the images of a linker, and the twists it can have."""
        twists = None
        for g in members[targets == n]:
            # The linker has to look the same afterwards.
            states = [s for s in self.step(g, n, order) if s.order == order]
            if self.linkers.is_straight[n] and states:
                continue
            if any(
                s > 0 and angle_between(c, 0) < SAME_TWIST for _, s, c in states
            ):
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
                    if any(
                        angle_between(t, other) < SAME_TWIST
                        for other in fitting
                    )
                ]
            twists = distinct_angles(fitting)
            if not twists:
                return None
        found, first = np.unique(targets, return_index=True)
        image = SetImages(
            np.zeros(len(found), int),
            np.ones(len(found)),
            np.zeros(len(found)),
        )
        for i, (target, g) in enumerate(
            zip(found, members[first], strict=True)
        ):
            state = Step(order, 1, 0.0)
            if target != n:
                states = self.step(g, n, order)
                if not states:
                    return None
                state = states[0]
            for values, value in zip(image, state, strict=True):
                values[i] = value
        return image, twists
