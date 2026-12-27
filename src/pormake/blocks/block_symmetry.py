"""Find the point group that a building block nearly has, and make it exact.

A block that was cut from a crystal is known to some hundredths of an angstrom.
A paddle wheel is then no exact square: nothing in it is mirrored exactly, and
a framework made of it cannot have the symmetry of its net, wherever the block
is put.

An operation maps every atom onto one of the same element with the same bonds,
and every connection point onto a connection point. All that do so within a
tolerance are found, and the atoms are averaged over them. Only a set that is
closed counts, since the products of operations that hold are operations, too.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

# How far (angstrom) an atom may move by default. Turning the rings of a biphenyl
# group into one plane moves its hydrogen atoms by this much if they were 5 degrees
# apart, which is what crystals leave open.
MAX_SHIFT = 0.1
# No larger limit is accepted. Atoms could fall onto each other: connection points
# may be only 0.6 angstrom away from their atom.
LARGEST_LIMIT = 0.5
# Atoms are on one line if none is farther (angstrom) from it, however large the
# limit is. Otherwise a small flat block would count as a line.
OFF_LINE = 0.1

# Two atoms and the center give a first guess of an operation. They should be
# at least this fraction of the size of the block away from it, and not on one
# line with it: the sine of the angle between them has to exceed the second value.
MIN_REACH = 0.4
MIN_SINE = 0.3

# How often a guess is improved with all atoms.
N_REFINEMENTS = 4

# The atoms are averaged until they move by less than this (angstrom).
CONVERGED = 1e-12
MAX_ROUNDS = 200

# Two turns are the same if their matrices differ by less than this.
_SAME_TURN = 1e-6


@dataclass(frozen=True, slots=True)
class PointGroup:
    """The symmetry operations of a block, and its exactly symmetric positions.

    Attributes
    ----------
    symbol : str
        Schoenflies symbol of the point group, such as ``"D4h"``.
    turns : numpy.ndarray of shape (g, 3, 3)
        The operations, applied as ``vectors @ turn``.
    images : numpy.ndarray of int, shape (g, n)
        The atom onto which each operation maps each atom.
    positions : numpy.ndarray of shape (n, 3)
        The atomic positions, averaged over the operations. Their centroid is
        unchanged.
    shifts : numpy.ndarray of shape (n,)
        Distance (angstrom) of each atom from its original position.
    """

    symbol: str
    turns: NDArray[np.float64]
    images: NDArray[np.int64]
    positions: NDArray[np.float64]
    shifts: NDArray[np.float64]

    @property
    def order(self) -> int:
        """Number of operations."""
        return len(self.turns)

    @property
    def largest_shift(self) -> float:
        """How far (angstrom) the farthest atom moved."""
        return float(self.shifts.max())


def find_point_group(
    numbers: NDArray[np.int64],
    positions: NDArray[np.float64],
    bonds: NDArray[np.int64],
    max_shift: float = MAX_SHIFT,
) -> PointGroup:
    """Find the point group that atoms have within a tolerance.

    All operations that hold within the tolerance are taken. Until they form a
    group that moves no atom too far, the one that is most off is given up. With
    a tolerance above 0.1 angstrom, other choices can leave a larger group.

    Parameters
    ----------
    numbers : numpy.ndarray of int, shape (n,)
        Atomic numbers, 0 for connection points.
    positions : numpy.ndarray of shape (n, 3)
        Where the atoms are.
    bonds : numpy.ndarray of int, shape (m, 2)
        Bonded pairs of atoms.
    max_shift : float, optional
        How far (angstrom) an atom may move when the group is made exact, 0.5 at
        most.

    Returns
    -------
    PointGroup
        It is that of the identity alone if nothing else holds. Atoms on one
        line have infinitely many operations, of which only those are listed that
        exchange atoms.

    Raises
    ------
    ValueError
        If ``max_shift`` is negative or above 0.5.
    """
    if not 0 <= max_shift <= LARGEST_LIMIT:
        raise ValueError(
            "atoms can be moved by 0 to 0.5 angstrom to make a block "
            f"symmetric, not by {max_shift}"
        )
    center = positions.mean(axis=0)
    atoms = positions - center
    kinds = _kinds(numbers, bonds)
    is_bonded = np.zeros((len(numbers),) * 2, dtype=bool)
    is_bonded[tuple(np.reshape(bonds, (-1, 2)).T)] = True
    is_bonded |= is_bonded.T
    line = _line_through(atoms, min(max_shift, OFF_LINE))
    if line is None:
        found = _operations(atoms, kinds, is_bonded, 2 * max_shift)
        average = _average
    else:
        found = _reversals(atoms @ line, kinds, is_bonded, 2 * max_shift)

        def average(
            atoms: NDArray[np.float64],
            images: NDArray[np.int64],
            hands: NDArray[np.int64],
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            """Put the atoms on the line first."""
            return _average_on_line(atoms, line, images, hands)

    # The more an operation is off, the sooner it is given up.
    for limit in np.unique([off for *_, off in found])[::-1]:
        images = np.array([image for image, _, off in found if off <= limit])
        hands = np.array([hand for _, hand, off in found if off <= limit])
        if not _is_closed(images, hands):
            continue
        turns, averaged = average(atoms, images, hands)
        shifts = np.linalg.norm(averaged - atoms, axis=1)
        if shifts.max() <= max_shift and _count_different(turns) == len(turns):
            break
    else:
        turns, averaged = np.eye(3)[None], atoms
        images, shifts = np.arange(len(atoms))[None], np.zeros(len(atoms))
    symbol = name_of(turns)
    if line is not None and shifts.max() <= max_shift:
        symbol = "Dinfh" if len(turns) > 1 else "Cinfv"
    return PointGroup(symbol, turns, images, averaged + center, shifts)


def _kinds(
    numbers: NDArray[np.int64], bonds: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Return numbers that equal atoms with equal surroundings share."""
    neighbors: list[list[int]] = [[] for _ in numbers]
    for i, j in np.reshape(bonds, (-1, 2)).tolist():
        neighbors[i].append(j)
        neighbors[j].append(i)
    kinds = np.asarray(numbers).tolist()
    while True:
        seen = [
            (kinds[i], tuple(sorted(kinds[j] for j in near)))
            for i, near in enumerate(neighbors)
        ]
        number = {kind: k for k, kind in enumerate(sorted(set(seen)))}
        if len(number) == len(set(kinds)):
            return np.array(kinds)
        kinds = [number[kind] for kind in seen]


def _line_through(
    atoms: NDArray[np.float64], max_shift: float
) -> NDArray[np.float64] | None:
    """Return the direction of the line on which all atoms are, or None."""
    _, sizes, axes = np.linalg.svd(atoms, full_matrices=True)
    line: NDArray[np.float64] = axes[0]
    if sizes[0] == 0:
        return line
    off = atoms - np.outer(atoms @ line, line)
    return line if np.linalg.norm(off, axis=1).max() <= max_shift else None


def _operations(
    atoms: NDArray[np.float64],
    kinds: NDArray[np.int64],
    is_bonded: NDArray[np.bool_],
    limit: float,
) -> list[tuple[NDArray[np.int64], int, float]]:
    """Return the operations that move no atom farther than a limit off.

    Returns
    -------
    list of (numpy.ndarray, int, float)
        The image of every atom, -1 for operations that change the hand and 1
        for the others, and how far the worst atom is from its image.
    """
    first, second = _corners(atoms, kinds)
    tree = cKDTree(_labelled(atoms, kinds))
    lengths = np.linalg.norm(atoms, axis=1)
    apart = np.linalg.norm(atoms[first] - atoms[second])
    ends = np.flatnonzero(
        (kinds == kinds[first]) & (abs(lengths - lengths[first]) <= limit)
    )
    others = np.flatnonzero(
        (kinds == kinds[second]) & (abs(lengths - lengths[second]) <= limit)
    )
    found: dict[tuple[bytes, int], tuple[NDArray[np.int64], int, float]] = {}
    pair = atoms[[first, second]]
    for one in ends:
        for other in others:
            distance = np.linalg.norm(atoms[one] - atoms[other])
            if one == other or abs(distance - apart) > 2 * limit:
                continue
            for hand in (1, -1):
                turn = _turn_onto(pair, atoms[[one, other]], hand)
                _, image = tree.query(_labelled(atoms @ turn, kinds))
                for _ in range(N_REFINEMENTS - 1):
                    turn = _turn_onto(atoms, atoms[image], hand)
                    _, image = tree.query(_labelled(atoms @ turn, kinds))
                turn = _turn_onto(atoms, atoms[image], hand)
                key = image.tobytes(), hand
                if key in found or not _is_image(image, kinds, is_bonded):
                    continue
                off = np.linalg.norm(atoms @ turn - atoms[image], axis=1).max()
                if off <= limit:
                    found[key] = image, hand, float(off)
    return [*found.values()]


def _reversals(
    places: NDArray[np.float64],
    kinds: NDArray[np.int64],
    is_bonded: NDArray[np.bool_],
    limit: float,
) -> list[tuple[NDArray[np.int64], int, float]]:
    """Return the same for atoms on a line, given their places on it."""
    n = len(places)
    found = [(np.arange(n), 1, 0.0)]
    order = np.argsort(places, kind="stable")
    image = np.empty(n, dtype=int)
    image[order] = order[::-1]
    off = float(np.abs(places + places[image]).max())
    if n > 1 and off <= limit and _is_image(image, kinds, is_bonded):
        found.append((image, -1, off))
    return found


def _is_image(
    image: NDArray[np.int64],
    kinds: NDArray[np.int64],
    is_bonded: NDArray[np.bool_],
) -> bool:
    """Return whether atoms and bonds are the same after an exchange."""
    return (
        len(np.unique(image)) == len(image)
        and np.array_equal(kinds[image], kinds)
        and np.array_equal(is_bonded[np.ix_(image, image)], is_bonded)
    )


def _corners(
    atoms: NDArray[np.float64], kinds: NDArray[np.int64]
) -> tuple[int, int]:
    """Return two atoms that few others can take the place of."""
    lengths = np.linalg.norm(atoms, axis=1)
    _, numbers, counts = np.unique(
        kinds, return_inverse=True, return_counts=True
    )
    n_equal = counts[numbers]
    far = lengths >= MIN_REACH * lengths.max()
    first = _first_smallest(np.where(far, n_equal, np.inf))
    sines = np.linalg.norm(np.cross(atoms, atoms[first]), axis=1)
    sines /= np.maximum(lengths * lengths[first], 1e-12)
    suited = far & (sines >= MIN_SINE)
    if not suited.any():
        # A long block has atoms beside its axis, but none far from its center.
        suited = sines * lengths >= 0.5 * (sines * lengths).max()
    return first, _first_smallest(np.where(suited, n_equal, np.inf))


def _first_smallest(values: NDArray[np.float64]) -> int:
    """Return the index of the first of the smallest numbers."""
    return int(np.argmin(values))


def _labelled(
    atoms: NDArray[np.float64], kinds: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Return points in space that are far apart for atoms of other kinds."""
    return np.column_stack([atoms, 1e3 * kinds.astype(float)])


def _turn_onto(
    points: NDArray[np.float64],
    target: NDArray[np.float64],
    hand: int | np.integer,
) -> NDArray[np.float64]:
    """Return the best turn, with a reflection if ``hand`` is -1."""
    left, _, right = np.linalg.svd(points.T @ target)
    left[:, 2] *= hand * np.sign(np.linalg.det(left @ right))
    return left @ right


def _is_closed(images: NDArray[np.int64], hands: NDArray[np.int64]) -> bool:
    """Return whether the products of all operations are among them."""
    known = {
        (image.tobytes(), hand)
        for image, hand in zip(images, hands.tolist(), strict=True)
    }
    return all(
        (other[image].tobytes(), hand * other_hand) in known
        for image, hand in zip(images, hands.tolist(), strict=True)
        for other, other_hand in zip(images, hands.tolist(), strict=True)
    )


def _average(
    atoms: NDArray[np.float64],
    images: NDArray[np.int64],
    hands: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return atoms that a group maps onto each other exactly, and its turns."""
    n_rounds = 0
    while True:
        turns = np.array(
            [
                _turn_onto(atoms, atoms[image], hand)
                for image, hand in zip(images, hands, strict=True)
            ]
        )
        total = np.zeros_like(atoms)
        for image, turn in zip(images, turns, strict=True):
            total[image] += atoms @ turn
        averaged = total / len(images)
        step = np.abs(averaged - atoms).max()
        atoms = averaged
        n_rounds += 1
        if step < CONVERGED or n_rounds == MAX_ROUNDS:
            return turns, atoms


def _average_on_line(
    atoms: NDArray[np.float64],
    line: NDArray[np.float64],
    images: NDArray[np.int64],
    hands: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the same for atoms on a line."""
    places = atoms @ line
    total = np.zeros_like(places)
    for image, hand in zip(images, hands, strict=True):
        total[image] += hand * places
    turns = np.array([hand * np.eye(3) for hand in hands])
    return turns, np.outer(total / len(images), line)


def _count_different(turns: NDArray[np.float64]) -> int:
    """Return how many turns there are if equal ones count once."""
    apart = np.abs(turns[:, None] - turns[None]).max(axis=(2, 3))
    return int(
        np.sum(np.argmax(apart < _SAME_TURN, axis=1) == range(len(turns)))
    )


def name_of(turns: NDArray[np.float64]) -> str:
    """Return the Schoenflies symbol of a finite group of turns.

    Parameters
    ----------
    turns : numpy.ndarray of shape (g, 3, 3)
        All operations of the group, as orthogonal matrices.
    """
    hands = np.linalg.det(turns)
    traces = np.trace(turns, axis1=1, axis2=2)
    proper = hands > 0
    n = int(proper.sum())
    angles = np.arccos(np.clip((traces[proper] - 1) / 2, -1, 1))
    angles = angles[angles > 1e-3]
    highest = int(np.rint(2 * np.pi / angles.min())) if angles.size else 1
    is_achiral = n < len(turns)
    n_mirrors = int(np.sum(~proper & (np.abs(traces - 1) < 1e-3)))
    if n == highest:
        if not is_achiral:
            return f"C{n}"
        if n == 1:
            return "Cs" if n_mirrors else "Ci"
        kind = {0: f"S{2 * n}", 1: f"C{n}h"}
        return kind.get(n_mirrors, f"C{n}v")
    if n == 2 * highest:
        if not is_achiral:
            return f"D{highest}"
        return f"D{highest}" + ("h" if n_mirrors == highest + 1 else "d")
    letter = {12: "T", 24: "O", 60: "I"}[n]
    if not is_achiral:
        return letter
    return letter + ("d" if n == 12 and n_mirrors == 6 else "h")
