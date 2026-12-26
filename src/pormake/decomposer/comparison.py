"""Compare two periodic structures atom by atom.

One structure is stretched and turned so that its lattice falls on that of the other
one, and shifted so that the atoms are as close as possible. Every atom then gets its
own partner of the same element. What remains is the displacement of each atom, and
how much the cell had to be stretched.
"""

import itertools
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import spglib
from ase.data import chemical_symbols, covalent_radii
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..assembly.contacts import touching_pairs
from .bonding import BOND_SCALE
from .graph import Cell, lattice_basis, reduce_cell

# Atoms farther apart (angstrom) are not partners.
MAX_DISPLACEMENT = 3.0

# Lengths and volumes of corresponding cells may differ by this share.
MAX_STRAIN = 0.12

# A methyl group that is turned by 60 degrees, the farthest from its three places, moves
# its hydrogen atoms by 1.03 to 1.05 (angstrom).
_TURNED_METHYL = 1.2

# Partners are looked for within these distances (angstrom), one after the other. A
# short one keeps groups of atoms apart that have nothing to do with each other.
_REACHES = (0.75, 1.5, MAX_DISPLACEMENT)
# Most atoms whose partners depend on each other.
_MAX_ENTANGLED = 3000

# Atoms may be this far (angstrom) from where a symmetry operation puts them. Coordinates
# of crystals have about three decimals.
_SYMMETRY_ERROR = 0.05

# A structure that fits as well as this (angstrom) need not be improved.
_GOOD_ENOUGH = 0.05
# Atoms of a first guess may be this far (angstrom) from their partners.
_COARSE = 1.8
# The cells may be fractions of each other with these denominators.
_DENOMINATORS = (1, 2, 3, 4, 6)
_MAX_ROUNDING = 0.08
# Limits of the search: translations that are tried, those kept for every cell vector,
# relations between the two lattices, shifts, relations with a shift that suit the
# rarest kind of atom, and atoms in all those that are tried in full.
_MAX_POOL = 60
_MAX_RELATIONS = 400
_MAX_SHIFTS = 20000
_MAX_TRIALS = 3000
_MAX_FULL_TRIALS = 200
_MAX_PAIRED_ATOMS = 60000
_MAX_VECTORS = 3000
# Atoms whose offset is tried as that of all others, if the partners are known.
_MAX_FIRST_GUESSES = 50

# Element of an atom, and the kinds of its neighbors.
type _Kind = tuple[int, tuple[_Kind, ...]]


@dataclass(frozen=True, eq=False)
class Periodic:
    """Atoms that repeat in two or three directions.

    Attributes
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers.
    positions : numpy.ndarray of shape (n, 3)
        Cartesian coordinates.
    lattice : numpy.ndarray of shape (k, 3)
        Lattice vectors.
    """

    numbers: NDArray[np.int64]
    positions: NDArray[np.float64]
    lattice: NDArray[np.float64]

    @property
    def cell(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (3, 3): The lattice, with empty space."""
        if len(self.lattice) == 3:
            return self.lattice
        height = np.ptp(self.positions @ self.frame[2]) + 4 * MAX_DISPLACEMENT
        return np.vstack([self.lattice, height * self.frame[2]])

    @property
    def frame(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (3, 3): Lattice and unit normal vector."""
        return _frame(self.lattice)

    def repeated(
        self, whole: NDArray[np.int64]
    ) -> tuple["Periodic", NDArray[np.int64]]:
        """Return the same structure in a larger cell.

        Parameters
        ----------
        whole : numpy.ndarray of int, shape (k, k)
            Its lattice vectors in units of the present ones.

        Returns
        -------
        structure : Periodic
            All atoms of the first copy, then those of the next one.
        steps : numpy.ndarray of int, shape (m, k)
            The cell of every copy.
        """
        steps = _points_in_cell(whole)
        shifts = steps @ self.lattice
        return Periodic(
            np.tile(self.numbers, len(shifts)),
            (self.positions + shifts[:, np.newaxis]).reshape(-1, 3),
            whole @ self.lattice,
        ), steps


@dataclass(frozen=True, eq=False)
class Comparison:
    """How a rebuilt framework differs from the crystal.

    The atoms of the crystal are listed once for every cell in ``steps``.

    Attributes
    ----------
    offsets : numpy.ndarray of shape (m, n, 3)
        From every atom of the crystal, in its order, to its partner after the
        cells were laid on top of each other (angstrom).
    partners : numpy.ndarray of int, shape (m, n)
        For every atom of the crystal its partner in the rebuilt framework.
    is_heavy : numpy.ndarray of bool, shape (n,)
        Whether an atom of the crystal is not hydrogen.
    strains : numpy.ndarray of shape (3,)
        Relative change of length along the principal directions, from the
        crystal to the rebuilt framework.
    steps : numpy.ndarray of int, shape (m, k)
        Cells of the crystal that were compared. More than one if the cell of
        the rebuilt framework is not a part of that of the crystal.
    supercell : numpy.ndarray of int, shape (k, k)
        The cell they make up.
    is_mirrored : bool
        Whether the mirror image of the rebuilt framework was compared.
    positions : numpy.ndarray of shape (m * n, 3)
        The atoms of the rebuilt framework, in its order, after it was laid on
        the crystal.
    """

    offsets: NDArray[np.float64]
    partners: NDArray[np.int64]
    is_heavy: NDArray[np.bool_]
    strains: NDArray[np.float64]
    steps: NDArray[np.int64]
    supercell: NDArray[np.int64]
    is_mirrored: bool
    positions: NDArray[np.float64]

    @property
    def displacements(self) -> NDArray[np.float64]:
        """numpy.ndarray of shape (n,): Largest distance for every atom."""
        largest: NDArray[np.float64] = np.linalg.norm(
            self.offsets, axis=-1
        ).max(axis=0)
        return largest

    @property
    def max_displacement(self) -> float:
        """float: Largest displacement (angstrom)."""
        return float(self.displacements.max())

    @property
    def max_heavy_displacement(self) -> float:
        """float: Largest displacement of an atom other than hydrogen."""
        return float(self.displacements[self.is_heavy].max(initial=0.0))

    @property
    def rms_displacement(self) -> float:
        """float: Root mean square displacement (angstrom)."""
        return float(np.sqrt(np.mean(np.sum(self.offsets**2, axis=-1))))

    @property
    def cell_change(self) -> float:
        """float: Largest relative change of a length in the crystal."""
        return float(np.abs(self.strains).max())

    def offsets_at(
        self, atoms: Sequence[int], cells: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """Return the offsets of some copies of the atoms.

        Parameters
        ----------
        atoms : sequence of int
            Atoms of the crystal.
        cells : numpy.ndarray of int, shape (len(atoms), k)
            Cell of each, in units of the lattice of the crystal.

        Returns
        -------
        numpy.ndarray of shape (len(atoms), 3)
        """
        basis = lattice_basis(_padded(self.supercell))
        copy = {
            reduce_cell(step, basis): m
            for m, step in enumerate(_padded(self.steps))
        }
        wanted = [copy[reduce_cell(cell, basis)] for cell in _padded(cells)]
        return self.offsets[wanted, atoms]


@dataclass
class Effort:
    """How long to search, and whether that was enough.

    Attributes
    ----------
    deadline : float
        Time at which to stop, on the clock of :func:`time.monotonic`.
    is_cut : bool
        Whether a search ended before everything was tried.
    """

    deadline: float = np.inf
    is_cut: bool = False

    @property
    def is_over(self) -> bool:
        """bool: Whether the time is over."""
        return time.monotonic() > self.deadline


def _padded(vectors: ArrayLike) -> list[Cell]:
    """Return integer vectors with three components as tuples."""
    rows = np.asarray(vectors, dtype=int)
    missing = 3 - rows.shape[1]
    return [
        (a, b, c) for a, b, c in np.pad(rows, ((0, 0), (0, missing))).tolist()
    ]


def composition_difference(
    rebuilt: NDArray[np.int64], crystal: NDArray[np.int64]
) -> str:
    """Say how the compositions differ, per atom of the crystal.

    Parameters
    ----------
    rebuilt, crystal : numpy.ndarray of int
        Atomic numbers.

    Returns
    -------
    str
        Empty if both consist of the same elements in the same ratio.
    """
    ours, theirs = Counter(rebuilt.tolist()), Counter(crystal.tolist())
    shares = {
        n: (ours[n] / len(rebuilt), theirs[n] / len(crystal))
        for n in {*ours, *theirs}
    }
    if all(abs(a - b) < 1e-6 for a, b in shares.values()):
        return ""
    return ", ".join(
        f"{chemical_symbols[n]}: {100 * a:.1f} % instead of {100 * b:.1f} %"
        for n, (a, b) in sorted(shares.items())
        if abs(a - b) >= 1e-6
    )


def equals_mirror_image(structure: Periodic) -> bool:
    """Return whether a structure can be laid on its own mirror image.

    Parameters
    ----------
    structure : Periodic
        Atoms that repeat in two or three directions.

    Returns
    -------
    bool
        Whether a symmetry operation that mirrors maps it onto itself. Hydrogen
        does not count, whose places are often disordered. Without such an
        operation the structure is chiral.
    """
    is_heavy = structure.numbers != 1
    fractional = structure.positions[is_heavy] @ np.linalg.inv(structure.cell)
    cell = (structure.cell, fractional, structure.numbers[is_heavy])
    # Its types name sequences only, but it makes arrays of them.
    found = spglib.get_symmetry(cell, symprec=_SYMMETRY_ERROR)  # type: ignore[arg-type]
    return found is not None and bool(
        (np.linalg.det(found["rotations"]) < 0).any()
    )


def compare(
    rebuilt: Periodic,
    crystal: Periodic,
    partners: NDArray[np.int64] | None = None,
    groups: Sequence[NDArray[np.int64]] | None = None,
    within: float | None = None,
    effort: Effort | None = None,
    *,
    may_mirror: bool = True,
) -> Comparison | None:
    """Lay a rebuilt framework on the crystal and measure the difference.

    Parameters
    ----------
    rebuilt, crystal : Periodic
        The two structures. They repeat in equally many directions.
    partners : numpy.ndarray of int, optional
        For every atom of the rebuilt framework an atom of the crystal, if both
        have the same lattice vectors in the same order. This gives the
        relation of the cells. Without it, the relation is searched for.
    groups : list of numpy.ndarray of int, optional
        Atoms of the crystal that can stand for each other, together with
        ``partners``. A symmetric unit may lie on itself in several ways, and
        the closest partner within the group counts.
    within : float, optional
        Give up early on relations by which atoms are farther than this
        (angstrom) from their partners.
    effort : Effort, optional
        When to stop the search. It is told if not everything was tried, which
        can also be because of the limits in this module.
    may_mirror : bool, optional
        Whether the search also lays the mirror image of the rebuilt framework on
        the crystal.

    Returns
    -------
    Comparison or None
        ``None`` if no partners are given and there is no way to give each atom
        one of its element within 3 Å.
    """
    k = len(crystal.lattice)
    if partners is not None:
        matrix = np.linalg.inv(rebuilt.frame) @ crystal.frame
        offsets = crystal.positions[partners] - rebuilt.positions @ matrix
        whole = np.eye(k, dtype=int)
        shift = _common_shift(offsets, _short_basis(crystal.lattice))
        known = np.argsort(partners), groups or []
        return _pair(rebuilt, crystal, matrix, shift, whole, whole, known)

    best = None
    effort = effort or Effort()
    # The shift of a trial comes from a single atom, which can be off as well.
    coarse, reaches = _COARSE, list(_REACHES)
    if within is not None:
        coarse = min(_COARSE, 2 * within)
        reaches = [max(2 * within, _TURNED_METHYL)]
    for trial in _relations(rebuilt, crystal, coarse, effort, may_mirror):
        result = _pair(rebuilt, crystal, *trial, reaches=reaches)
        if result is not None and (
            best is None or result.rms_displacement < best.rms_displacement
        ):
            best = result
            if best.max_displacement < _GOOD_ENOUGH:
                break
    return best


def _common_shift(
    offsets: NDArray[np.float64], lattice: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the vector that all offsets have in common.

    They are equal to it up to lattice vectors and small displacements.
    """
    inverse = np.linalg.pinv(lattice)

    def rest(trial: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return what remains of the offsets without a common one."""
        gaps = offsets - trial
        return gaps - np.rint(gaps @ inverse) @ lattice

    best = min(
        offsets[:: max(len(offsets) // _MAX_FIRST_GUESSES, 1)],
        key=lambda trial: np.linalg.norm(rest(trial), axis=1).mean(),
    )
    shift: NDArray[np.float64] = best + np.median(rest(best), axis=0)
    return shift


def _pair(
    rebuilt: Periodic,
    crystal: Periodic,
    matrix: NDArray[np.float64],
    shift: NDArray[np.float64],
    ours: NDArray[np.int64],
    theirs: NDArray[np.int64],
    known: tuple[NDArray[np.int64], Sequence[NDArray[np.int64]]] | None = None,
    reaches: Sequence[float] = (),
) -> Comparison | None:
    """Find the partners of all atoms for a relation of the cells.

    Parameters
    ----------
    rebuilt, crystal : Periodic
        The two structures.
    matrix, shift : numpy.ndarray
        ``positions @ matrix + shift`` lays the rebuilt framework on the crystal.
    ours, theirs : numpy.ndarray of int, shape (k, k)
        A cell that both have in common, in units of the lattice of the rebuilt
        framework and of the crystal.
    known : tuple, optional
        The partner of every atom of the crystal, and the groups of atoms that
        may exchange them.
    reaches : sequence of float
        Without ``known``, the distances (angstrom) within which partners are
        looked for, one after the other.
    """
    rebuilt, _ = rebuilt.repeated(ours)
    n_atoms = len(crystal.numbers)
    is_heavy = crystal.numbers != 1
    crystal, steps = crystal.repeated(theirs)
    n = len(crystal.numbers)
    if len(rebuilt.numbers) != n:
        return None
    cell, moved = crystal.cell, rebuilt.positions @ matrix + shift
    for attempt in range(4):
        if known is not None:
            lattice = _short_basis(crystal.lattice)
            partners, offsets = _match_groups(
                crystal.positions, moved, lattice, *known
            )
        else:
            found = _match(crystal, rebuilt.numbers, moved, cell, reaches)
            if found is None:
                return None
            partners, offsets = found
        drift = offsets.mean(axis=0)
        if np.linalg.norm(drift) < 1e-3 or attempt == 3:
            break
        moved = moved - drift
    offsets -= drift
    # The part of the relation that is no rotation, seen from the crystal.
    stretch = np.linalg.svd(matrix, compute_uv=False)
    shape = len(steps), n_atoms
    return Comparison(
        offsets.reshape(*shape, 3),
        partners.reshape(shape),
        is_heavy,
        np.sort(1.0 / stretch - 1.0),
        steps,
        np.asarray(theirs),
        bool(np.linalg.det(matrix) < 0),
        moved - drift,
    )


def _match_groups(
    positions: NDArray[np.float64],
    moved: NDArray[np.float64],
    lattice: NDArray[np.float64],
    partners: NDArray[np.int64],
    groups: Sequence[NDArray[np.int64]],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Let the atoms of each group exchange their partners.

    Returns
    -------
    tuple
        The partners and the vectors to them.
    """
    inverse = np.linalg.pinv(lattice)
    partners = partners.copy()
    for group in groups:
        theirs = partners[group]
        gaps = moved[theirs] - positions[group, np.newaxis]
        gaps -= np.rint(gaps @ inverse) @ lattice
        _, order = linear_sum_assignment(np.sum(gaps**2, axis=-1))
        partners[group] = theirs[order]
    offsets = moved[partners] - positions
    return partners, offsets - np.rint(offsets @ inverse) @ lattice


def _match(
    crystal: Periodic,
    numbers: NDArray[np.int64],
    moved: NDArray[np.float64],
    cell: NDArray[np.float64],
    reaches: Sequence[float],
) -> tuple[NDArray[np.int64], NDArray[np.float64]] | None:
    """Give each atom of the crystal its own partner of the same element.

    Returns
    -------
    tuple or None
        The partners and the vectors to them. ``None`` if some atom gets none.
    """
    for reach in reaches:
        first, second, distances, images = _nearest_pairs(
            crystal, numbers, moved, cell, reach
        )
        chosen = _assign(len(numbers), first, second, distances**2)
        if chosen is not None:
            partners = second[chosen]
            return partners, (
                moved[partners] + images[chosen] @ cell - crystal.positions
            )
    return None


def _assign(
    n: int,
    first: NDArray[np.int64],
    second: NDArray[np.int64],
    costs: NDArray[np.float64],
) -> NDArray[np.int64] | None:
    """Choose pairs so that everything is in one of them, at the lowest cost.

    Parameters
    ----------
    n : int
        Number of things on both sides.
    first, second, costs : numpy.ndarray
        The possible pairs, sorted by ``first``.

    Returns
    -------
    numpy.ndarray of int, shape (n,) or None
        The pair of everything on the first side. ``None`` if there is no way,
        or if too many choices depend on each other.
    """
    if len(np.unique(first)) < n or len(np.unique(second)) < n:
        return None
    links = coo_matrix(
        (np.ones(len(first)), (first, n + second)), (2 * n, 2 * n)
    )
    n_groups, groups = connected_components(links, directed=False)
    sizes = np.bincount(groups[:n], minlength=n_groups)
    if (sizes != np.bincount(groups[n:], minlength=n_groups)).any():
        return None
    if sizes.max() > _MAX_ENTANGLED:
        return None
    chosen = np.empty(n, dtype=int)
    group_of_pair = groups[first]
    order = np.argsort(group_of_pair, kind="stable")
    borders = np.searchsorted(group_of_pair[order], np.arange(n_groups + 1))
    for low, high in itertools.pairwise(borders.tolist()):
        pairs = order[low:high]
        if len(pairs) == 1:
            chosen[first[pairs]] = pairs
            continue
        rows, i = np.unique(first[pairs], return_inverse=True)
        columns, j = np.unique(second[pairs], return_inverse=True)
        table = np.full((len(rows), len(columns)), np.inf)
        table[i, j] = costs[pairs]
        try:
            _, partners = linear_sum_assignment(table)
        except ValueError:
            return None
        where = np.empty(table.shape, dtype=int)
        where[i, j] = pairs
        chosen[rows] = where[np.arange(len(rows)), partners]
    return chosen


def _nearest_pairs(
    crystal: Periodic,
    numbers: NDArray[np.int64],
    moved: NDArray[np.float64],
    cell: NDArray[np.float64],
    reach: float,
) -> tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]
]:
    """Return all pairs of equal atoms near each other, sorted and once each.

    Returns
    -------
    first, second : numpy.ndarray of int
        Atom of the crystal and of the rebuilt framework.
    distances : numpy.ndarray
        Between the nearest images.
    images : numpy.ndarray of int, shape (m, 3)
        Cell of the second atom.
    """
    n = len(crystal.numbers)
    all_numbers = np.append(crystal.numbers, numbers)
    first, second, distances, images = touching_pairs(
        np.vstack([crystal.positions, moved]),
        cell,
        np.full(2 * n, reach / 2),
    )
    wanted = (
        (first < n)
        & (second >= n)
        & (all_numbers[first] == all_numbers[second])
    )
    first, second = first[wanted], second[wanted] - n
    distances, images = distances[wanted], images[wanted]
    # Of several images of a pair only the nearest one counts.
    order = np.lexsort([distances, second, first])
    first, second = first[order], second[order]
    is_new = np.ones(len(first), dtype=bool)
    is_new[1:] = (np.diff(first) != 0) | (np.diff(second) != 0)
    order = order[is_new]
    return first[is_new], second[is_new], distances[order], images[order]


def _points_in_cell(whole: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return the lattice points inside a cell given by integer vectors."""
    whole = np.asarray(whole, dtype=int)
    k = len(whole)
    corners = np.array(list(itertools.product((0, 1), repeat=k))) @ whole
    low, high = corners.min(axis=0), corners.max(axis=0)
    ranges = [range(a, b + 1) for a, b in zip(low, high, strict=True)]
    points = np.array(list(itertools.product(*ranges)))
    fractional = points @ np.linalg.inv(whole)
    is_inside = ((fractional > -1e-6) & (fractional < 1 - 1e-6)).all(axis=1)
    inside: NDArray[np.int64] = points[is_inside]
    return inside


def _frame(lattice: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return lattice vectors, completed by a unit normal for a layer."""
    if len(lattice) == 3:
        return lattice
    normal = np.cross(*lattice)
    return np.vstack([lattice, normal / np.linalg.norm(normal)])


def _relations(
    rebuilt: Periodic,
    crystal: Periodic,
    coarse: float,
    effort: Effort,
    may_mirror: bool,
) -> Iterator[
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.int64],
        NDArray[np.int64],
    ]
]:
    """Yield likely relations between two structures, the best ones first.

    The rarest atoms must lie closer than ``coarse`` to others of their kind.

    Yields
    ------
    tuple
        ``matrix``, ``shift``, ``ours`` and ``theirs`` as in :func:`_pair`.
    """
    landmarks = _landmarks(rebuilt, crystal)
    if landmarks is None:
        return
    ours, theirs = landmarks
    short = _short_basis(rebuilt.lattice)
    # The short basis in units of the original lattice vectors.
    change = np.rint(short @ np.linalg.pinv(rebuilt.lattice)).astype(int)
    inverse = np.linalg.pinv(crystal.lattice)

    trials: list[
        tuple[
            float,
            NDArray[np.float64],
            NDArray[np.float64],
            tuple[NDArray[np.int64], NDArray[np.int64]],
        ]
    ] = []
    n_shifts = 0
    for vectors in _similar_bases(
        short, theirs, crystal.lattice, coarse, effort
    ):
        common = _common_cell(crystal.lattice @ np.linalg.pinv(vectors))
        if common is None:
            continue
        in_ours, in_theirs = common
        # Make the relation exact, the vectors were read from single atoms.
        vectors = np.linalg.inv(in_ours) @ in_theirs @ crystal.lattice
        target = _frame(vectors)
        signs = (1.0,) if len(vectors) == 3 else (1.0, -1.0)
        for sign in signs:
            if len(vectors) == 2:
                target = np.vstack([vectors, sign * _frame(vectors)[2]])
            matrix = np.linalg.inv(_frame(short)) @ target
            if not may_mirror and np.linalg.det(matrix) < 0:
                continue
            moved = ours @ matrix
            for point in theirs:
                shift = point - moved[0]
                misfit = _misfit(
                    moved + shift, theirs, crystal.lattice, inverse, coarse
                )
                if misfit is not None:
                    trials.append((misfit, matrix, shift, common))
            n_shifts += len(theirs)
        if (
            len(trials) > _MAX_TRIALS
            or n_shifts > _MAX_SHIFTS
            or effort.is_over
        ):
            effort.is_cut = True
            break
    trials.sort(key=lambda trial: round(trial[0], 6))
    n_left = _MAX_PAIRED_ATOMS
    for k, (_, matrix, shift, (in_ours, in_theirs)) in enumerate(trials):
        if k == _MAX_FULL_TRIALS or n_left < 0 or effort.is_over:
            effort.is_cut = True
            return
        yield matrix, shift, in_ours @ change, in_theirs
        n_left -= len(crystal.numbers) * round(abs(np.linalg.det(in_theirs)))


def _misfit(
    ours: NDArray[np.float64],
    theirs: NDArray[np.float64],
    lattice: NDArray[np.float64],
    inverse: NDArray[np.float64],
    coarse: float,
) -> float | None:
    """Return the sum of the squared distances to the nearest other atoms.

    ``None`` if one of them is larger than ``coarse``. ``inverse`` is that of the
    ``lattice``.
    """
    misfit = 0.0
    # A few atoms are enough to discard most of the shifts.
    for some in (ours[:4], ours[4:]):
        if not len(some):
            continue
        gaps = some[:, np.newaxis] - theirs
        gaps -= np.rint(gaps @ inverse) @ lattice
        nearest = np.sum(gaps**2, axis=-1).min(axis=1)
        if nearest.max() > coarse**2:
            return None
        misfit += float(nearest.sum())
    return misfit


def _landmarks(
    rebuilt: Periodic, crystal: Periodic
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return the positions of the rarest kind of atom in both structures.

    Atoms are of one kind if they have the same element and the same bonds up to
    the next but one atom. If the two structures differ in that, only the element
    counts.

    Returns
    -------
    tuple of numpy.ndarray or None
        ``None`` if the structures consist of different elements.
    """
    for shells in (2, 0):
        ours, theirs = (_kinds(x, shells) for x in (rebuilt, crystal))
        counts, others = Counter(theirs), Counter(ours)
        # As many per atom in both.
        if all(
            counts[kind] * len(ours) == others[kind] * len(theirs)
            for kind in {*counts, *others}
        ):
            rare = min(
                counts, key=lambda kind: (kind[0] == 1, counts[kind], kind)
            )
            return (
                rebuilt.positions[[kind == rare for kind in ours]],
                crystal.positions[[kind == rare for kind in theirs]],
            )
    return None


def _kinds(structure: Periodic, shells: int) -> list[_Kind]:
    """Return for every atom its element and those of its surroundings.

    Kinds are compared in full, because hashes and their order are others where
    Python has 32 bits, as in a browser.
    """
    numbers = structure.numbers.tolist()
    kinds: list[_Kind] = [(n, ()) for n in numbers]
    if not shells:
        return kinds
    first, second, *_ = touching_pairs(
        structure.positions,
        structure.cell,
        BOND_SCALE * covalent_radii[structure.numbers],
    )
    around: list[list[int]] = [[] for _ in numbers]
    for i, j in zip(first.tolist(), second.tolist(), strict=True):
        around[i].append(j)
    for _ in range(shells):
        kinds = [
            (n, tuple(sorted(kinds[j] for j in around[i])))
            for i, n in enumerate(numbers)
        ]
    return kinds


def _common_cell(
    ratio: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.int64]] | None:
    """Return a cell of whole cells of both structures.

    Parameters
    ----------
    ratio : numpy.ndarray of shape (k, k)
        Lattice vectors of the crystal in units of those rebuilt.

    Returns
    -------
    (numpy.ndarray of int, numpy.ndarray of int) or None
        The vectors of that cell in units of the rebuilt lattice and in units
        of the lattice of the crystal.
    """
    k = len(ratio)
    for q in _DENOMINATORS:
        whole = np.rint(q * ratio).astype(int)
        if np.abs(q * ratio - whole).max() > _MAX_ROUNDING:
            continue
        if abs(np.linalg.det(whole)) < 0.5:
            return None
        combinations = np.array(list(itertools.product(range(q), repeat=k)))
        fitting = combinations[((combinations @ whole) % q == 0).all(axis=1)]
        basis = lattice_basis(
            _padded(np.vstack([fitting, q * np.eye(k, dtype=int)]))
        )
        theirs = np.array(basis)[:, :k]
        return theirs @ whole // q, theirs
    return None


def _short_basis(lattice: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a basis of short lattice vectors."""
    basis: NDArray[np.float64] = np.array(lattice, dtype=float)
    k = len(basis)
    while True:
        order = np.argsort(np.linalg.norm(basis, axis=1), kind="stable")
        basis = basis[order]
        for i, j in itertools.combinations(range(k - 1, -1, -1), 2):
            step = np.rint(basis[i] @ basis[j] / (basis[j] @ basis[j]))
            shorter = basis[i] - step * basis[j]
            if shorter @ shorter < basis[i] @ basis[i] * (1 - 1e-9):
                basis[i] = shorter
                break
        else:
            return basis


def _similar_bases(
    basis: NDArray[np.float64],
    points: NDArray[np.float64],
    lattice: NDArray[np.float64],
    coarse: float,
    effort: Effort,
) -> Iterator[NDArray[np.float64]]:
    """Yield translations of the crystal that are similar to some vectors.

    The crystal may deviate a little from a structure with a smaller cell, so
    every vector counts that brings all given points close to others.
    """
    k = len(basis)
    lengths = np.linalg.norm(basis, axis=1)
    reach = lengths.max() * (1 + MAX_STRAIN)
    inverse = np.linalg.pinv(lattice)
    between = points - points[0]
    between -= np.rint(between @ inverse) @ lattice
    # One cell more, because these differences may be half a cell long.
    ranges = [
        range(-n - 1, n + 2)
        for n in np.ceil(reach * np.linalg.norm(inverse, axis=0)).astype(int)
    ]
    steps = np.array(list(itertools.product(*ranges))) @ lattice
    if k == 2:
        # Translations lie in the layer.
        between = between - np.outer(
            between @ _frame(lattice)[2], _frame(lattice)[2]
        )
    vectors = (between + steps[:, np.newaxis]).reshape(-1, 3)
    norms = np.linalg.norm(vectors, axis=1)
    fits = np.any(
        np.abs(norms[:, np.newaxis] / lengths - 1) < MAX_STRAIN, axis=1
    )
    vectors = vectors[fits]
    vectors = vectors[np.argsort(norms[fits].round(3), kind="stable")]
    effort.is_cut |= len(vectors) > _MAX_VECTORS
    close = []
    for vector in vectors[:_MAX_VECTORS]:
        for some in (points[:4], points[4:]):
            if not len(some):
                continue
            gaps = (some + vector)[:, np.newaxis] - points
            gaps -= np.rint(gaps @ inverse) @ lattice
            if np.sum(gaps**2, axis=-1).min(axis=1).max() > coarse**2:
                break
        else:
            close.append(vector)
    if not close:
        return
    good = np.array(close)
    norms = np.linalg.norm(good, axis=1)
    pools = []
    for length in lengths:
        strain = np.abs(norms / length - 1)
        closest = np.argsort(strain.round(4), kind="stable")
        closest = closest[strain[closest] < MAX_STRAIN]
        effort.is_cut |= len(closest) > _MAX_POOL
        pools.append(good[closest[:_MAX_POOL]])
    metric = basis @ basis.T
    cosines = metric / np.outer(lengths, lengths)
    volume = np.sqrt(np.linalg.det(metric))

    found = [[vector] for vector in pools[0]]
    for i in range(1, k):
        found = [
            [*chosen, vector]
            for chosen in found
            for vector in pools[i]
            if all(
                abs(_cosine(other, vector) - cosines[j, i]) < MAX_STRAIN
                for j, other in enumerate(chosen)
            )
        ]
    ranked: list[tuple[float, int, NDArray[np.float64]]] = []
    for chosen in found:
        vectors = np.array(chosen)
        ours = vectors @ vectors.T
        ratio = np.sqrt(max(np.linalg.det(ours), 0.0)) / volume
        if abs(ratio - 1) < 3 * MAX_STRAIN:
            misfit = float(np.abs(ours - metric).max())
            ranked.append((round(misfit, 3), len(ranked), vectors))
    ranked.sort(key=lambda entry: entry[:2])
    effort.is_cut |= len(ranked) > _MAX_RELATIONS
    for _, _, vectors in ranked[:_MAX_RELATIONS]:
        yield vectors


def _cosine(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Return the cosine of the angle between two vectors."""
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))
