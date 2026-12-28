"""Align building blocks onto topology slots by rotation and matching.

This module supplies the geometric matching layer of the PORMAKE
pipeline. A topology slot exposes a ``LocalStructure`` (a set of
normalized direction vectors pointing toward the slot's neighbors); a
building block exposes its own ``LocalStructure`` built from the
directions of its connection-point ("X") atoms. To place a building
block in a slot we must decide (a) which connection point maps to which
neighbor direction (a permutation) and (b) the rigid rotation that best
overlays them. Both are solved here so that the assembled framework has
chemically sensible, low-strain geometry.

The two module-level functions solve the sub-problems independently --
optimal assignment via the Hungarian algorithm and optimal rotation via
the Kabsch algorithm -- and the :class:`Locator` class combines them by
brute-forcing trial orientations (Euler-angle grid) to escape the local
optima that a single permutation guess can fall into.
"""

import functools
import itertools
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import scipy
from numpy.typing import ArrayLike, NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import check_block
from ..platform.input_checks import check_type
from ..platform.local_structure import LocalStructure
from ..platform.log import logger
from .fits import superimpose

if TYPE_CHECKING:
    from scipy.spatial.transform import Rotation

# A fit this good ends the search.
_PERFECT_RMSD = 1e-4
# A fit has to be this much better to take the place of one found before. The
# first of equal fits wins, not the one with less noise.
_RMSD_NOISE = 1e-6
# How many distances calculate_rmsds holds at a time, about 50 MB.
_MAX_DISTANCES = 2_000_000


def find_best_permutation(
    p: NDArray[np.float64], q: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Find the assignment of ``q`` points onto ``p`` points.

    Solves the linear assignment problem (Hungarian algorithm) on the
    pairwise distance matrix so that each point in ``q`` is matched to a
    distinct point in ``p`` with minimal total distance. This decides
    which connection point of a building block serves which neighbor
    direction of the target slot before a rotation is fitted.

    Parameters
    ----------
    p : numpy.ndarray
        Target points, shape ``(n, 3)`` (e.g. slot neighbor directions).
    q : numpy.ndarray
        Points to be matched against ``p``, shape ``(n, 3)`` (e.g. the
        building block's connection-point directions).

    Returns
    -------
    numpy.ndarray
        Permutation index array of length ``n`` such that ``q[perm]`` is
        aligned, element-wise, with ``p``.
    """
    dist = p[:, np.newaxis] - q[np.newaxis, :]
    # Rounding errors must not decide between equal distances.
    dist = np.linalg.norm(dist, axis=-1).round(6)

    _, perm = scipy.optimize.linear_sum_assignment(dist)

    order: NDArray[np.int64] = perm
    return order


def find_best_orientation(
    p: NDArray[np.float64], q: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float]:
    """Find the rotation that best overlays ``q`` onto ``p``.

    This is the rigid rotation that minimizes the squared distance between
    the already-paired point sets (Kabsch algorithm). Two points leave the
    turn about their axis open; they are rotated as little as possible.

    Parameters
    ----------
    p : numpy.ndarray
        Target points, shape ``(n, 3)``; assumed already permuted to
        correspond element-wise with ``q``.
    q : numpy.ndarray
        Points to be rotated onto ``p``, shape ``(n, 3)``.

    Returns
    -------
    U : numpy.ndarray
        ``(3, 3)`` rotation matrix, to be applied as ``positions @ U``
        (right-multiplication of row vectors).
    rmsd : float
        Per-point RMSD of the aligned configuration.
    """
    U, rmsd = superimpose(p, q)
    return U, float(rmsd)


@functools.lru_cache(maxsize=16)
def _trial_rotations(n_slices: int) -> "list[Rotation]":
    """Return the rotations of an Euler-angle grid, in search order.

    Every angle takes ``n_slices`` evenly spaced values. The order matters:
    among orientations that fit equally well the first one found wins.
    """
    alpha = np.linspace(0, 360, n_slices)
    beta = np.linspace(0, 180, n_slices)
    gamma = np.linspace(0, 360, n_slices)
    return [
        scipy.spatial.transform.Rotation.from_euler(
            "zxz", (-a, -b, -g), degrees=True
        )
        for a, b, g in itertools.product(alpha, beta, gamma)
    ]


def _n_slices(n_points: int, max_n_slices: int) -> int:
    """Return the slices per angle. Few points need few trial orientations."""
    # Written so that not a number is refused as well.
    if not max_n_slices >= 1:
        raise ValueError(
            "The search for the best fit needs at least one value for every "
            f"angle, not {max_n_slices}"
        )
    reduction = {2: max_n_slices - 1, 3: 2, 4: 1}
    return max(1, max_n_slices - reduction.get(n_points, 0))


@functools.lru_cache(maxsize=16)
def _trial_matrices(n_slices: int) -> NDArray[np.float64]:
    """Return the same rotations as matrices to multiply rows with."""
    return np.array([turn.as_matrix().T for turn in _trial_rotations(n_slices)])


class _TrialFit(NamedTuple):
    """A permutation of points, and the rotation and the RMSD that go with it."""

    rotation: NDArray[np.float64]
    permutation: NDArray[np.int64]
    rmsd: float


def _trial_fits(
    p: NDArray[np.float64], q: NDArray[np.float64], n_slices: int
) -> Iterator[_TrialFit]:
    """Yield the fits of ``q`` onto ``p`` that the trial orientations lead to."""
    seen = set()
    for rotation in _trial_rotations(n_slices):
        # The trial orientation only serves to find a permutation, so a
        # permutation that came up before cannot improve the fit.
        permutation = find_best_permutation(p, rotation.apply(q))
        key = permutation.tobytes()
        if key not in seen:
            seen.add(key)
            U, rmsd = find_best_orientation(p, q[permutation])
            yield _TrialFit(U, permutation, rmsd)


def _best_rmsds(
    targets: NDArray[np.float64],
    points: NDArray[np.float64],
    rotations: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the RMSD that :meth:`Locator.locate` finds, for many pairs.

    Parameters
    ----------
    targets, points : numpy.ndarray of shape (n_pairs, n, 3)
        Directions of the slots, and of the connection points of the blocks.
    rotations : numpy.ndarray of shape (n_rotations, 3, 3)
        Trial orientations, applied from the right.

    Returns
    -------
    numpy.ndarray of shape (n_pairs,)
        RMSDs of the best fits.
    """
    n_pairs, n, _ = points.shape
    turned = points[:, np.newaxis] @ rotations
    offsets = targets[:, np.newaxis, :, np.newaxis] - turned[:, :, np.newaxis]
    # Like find_best_permutation, for all pairs and rotations at once.
    distances = np.linalg.norm(offsets, axis=-1).round(6).reshape(-1, n, n)
    matches = distances.argmin(axis=2)
    nearest = distances.min(axis=2, keepdims=True)
    # If every direction has one nearest point, and no two have the same, this
    # is the best assignment and there is no other one.
    is_clear = np.count_nonzero(distances == nearest, axis=(1, 2)) == n
    is_clear &= np.all(np.sort(matches, axis=1) == np.arange(n), axis=1)
    for index in np.flatnonzero(~is_clear):
        _, matches[index] = scipy.optimize.linear_sum_assignment(
            distances[index]
        )

    # Every permutation of a pair counts once, in the order of the search.
    pairs = np.repeat(np.arange(n_pairs), len(rotations))
    keys = np.column_stack([pairs, matches]).astype(np.int32)
    keys = np.ascontiguousarray(keys).view(f"V{4 * (n + 1)}").ravel()
    _, first = np.unique(keys, return_index=True)
    first.sort()
    pairs, matches = pairs[first], matches[first]
    _, rmsds = superimpose(
        targets[pairs], points[pairs[:, np.newaxis], matches]
    )
    starts = np.searchsorted(pairs, np.arange(n_pairs))
    ranks = np.arange(len(pairs)) - starts[pairs]
    table = np.full((ranks.max() + 1, n_pairs), np.inf)
    table[ranks, pairs] = rmsds
    best: NDArray[np.float64] = table[0]
    for row in table[1:]:
        is_better = (row < best - _RMSD_NOISE) & (best >= _PERFECT_RMSD)
        best = np.where(is_better, row, best)
    return best


def _directions_of(bb: BuildingBlock) -> NDArray[np.float64]:
    """Return the directions of the connection points of a building block."""
    check_block(bb)
    return bb.local_structure().positions


def _positions_of(target: LocalStructure) -> NDArray[np.float64]:
    """Return the directions to the neighbors of a slot."""
    check_type(
        target,
        LocalStructure,
        "a local structure, such as topology.local_structure(0)",
    )
    return target.positions


def _check_size(directions: NDArray[np.float64], bb: BuildingBlock) -> None:
    """Raise an error if a block has too few or too many connection points."""
    if bb.n_connection_points != len(directions):
        raise ValueError(
            f"{bb.name} has {bb.n_connection_points} connection points, but "
            f"the slot has {len(directions)} neighbors"
        )


def _rotate(bb: BuildingBlock, U: NDArray[np.float64]) -> BuildingBlock:
    """Return a copy of a building block rotated about its centroid."""
    bb = bb.copy()
    centroid = bb.centroid
    bb.atoms.set_positions(np.dot(bb.atoms.positions - centroid, U) + centroid)
    return bb


class Locator:
    """Orient a building block to a target slot's local structure.

    A topology slot only fixes the *directions* toward its neighbors;
    the building block must be rotated so that its connection points
    point along those directions. Because the correct point-to-direction
    pairing is not known in advance, this class scans a grid of trial
    orientations over Euler angles, solving the assignment problem at
    each trial and keeping the rotation/permutation pair with the lowest
    RMSD. The Euler scan makes the result robust against the local
    minima that arise when an arbitrary initial permutation is fitted
    directly. The matched building block, its winning permutation, and
    the RMSD are returned for use by :class:`~pormake.assembly.builder.Builder`
    and :class:`~pormake.assembly.scaler.Scaler`.
    """

    def locate(
        self, target: LocalStructure, bb: BuildingBlock, max_n_slices: int = 4
    ) -> tuple[BuildingBlock, NDArray[np.int64], float]:
        """Orient ``bb`` onto ``target`` and find the best permutation.

        Scans a coarse Euler-angle grid (whose density adapts to the
        number of connection points and to ``max_n_slices``); at each
        trial orientation it solves for the best connection-point
        permutation, fits the optimal rotation for that permutation, and
        retains the lowest-RMSD result. Only orientation is applied
        here -- translation onto the final cell position happens later
        in the build, after the topology is scaled.

        Parameters
        ----------
        target : LocalStructure
            The slot's local structure (neighbor direction vectors) the
            building block should be aligned to.
        bb : BuildingBlock
            The building block to orient. It is copied before rotation,
            so the input is left unchanged.
        max_n_slices : int, optional
            Controls the Euler-angle grid resolution. The effective
            number of slices per angle is reduced for slots with few
            connection points (2, 3, or 4) and equals ``max_n_slices``
            otherwise. It is at least 1. Larger values trade speed for
            accuracy.

        Returns
        -------
        bb : BuildingBlock
            A rotated copy of the input building block.
        min_perm : numpy.ndarray
            The connection-point permutation that achieved the best fit.
        rmsd_val : float
            Per-point RMSD of the returned orientation.
        """
        # p: target points, q: to be rotated points.
        p_coord = _positions_of(target)
        q_coord = _directions_of(bb)
        _check_size(p_coord, bb)

        n_slices = _n_slices(len(p_coord), max_n_slices)
        logger.debug("n_slices: %d", n_slices)

        fits = _trial_fits(p_coord, q_coord, n_slices)
        best = next(fits)
        while best.rmsd >= _PERFECT_RMSD:
            fit = next(fits, None)
            if fit is None:
                break
            if fit.rmsd < best.rmsd - _RMSD_NOISE:
                best = fit

        return _rotate(bb, best.rotation), best.permutation, best.rmsd

    def locate_with_permutation(
        self, target: LocalStructure, bb: BuildingBlock, permutation: ArrayLike
    ) -> tuple[BuildingBlock, float]:
        """Orient ``bb`` onto ``target`` using a known permutation.

        Skips the expensive Euler-angle search of :meth:`locate` by
        reusing a connection-point permutation that was determined
        earlier (e.g. the one returned by :meth:`locate`, or the trivial
        edge permutation). Only the optimal rotation for that fixed
        permutation is fitted. This is used during the relocation step
        after the topology cell has been scaled, where the pairing is
        already settled and only the new geometry needs re-fitting.

        Parameters
        ----------
        target : LocalStructure
            The slot's local structure to align the building block to.
        bb : BuildingBlock
            The building block to orient; copied before rotation.
        permutation : array_like
            Connection-point permutation mapping ``bb`` points onto the
            target directions.

        Returns
        -------
        bb : BuildingBlock
            A rotated copy of the input building block.
        rmsd_val : float
            Per-point RMSD of the returned orientation.
        """
        p_coord, q_coord = _positions_of(target), _directions_of(bb)
        _check_size(p_coord, bb)
        permutation = np.asarray(permutation)
        if not np.array_equal(
            np.sort(permutation, axis=None), np.arange(len(q_coord))
        ):
            raise ValueError(
                f"permutation must have each of the numbers 0 to "
                f"{len(q_coord) - 1} once, not {permutation.tolist()}"
            )
        q_coord = q_coord[permutation]
        U, rmsd_val = find_best_orientation(p_coord, q_coord)
        return _rotate(bb, U), rmsd_val

    def calculate_rmsd(
        self, target: LocalStructure, bb: BuildingBlock, max_n_slices: int = 6
    ) -> float:
        """Return only the best-fit RMSD of ``bb`` against ``target``.

        Convenience wrapper around :meth:`locate` that discards the
        rotated building block and permutation, keeping just the RMSD.
        The builder uses it to establish the minimum achievable RMSD for
        a given (node type, building block) pair so it can detect when a
        placement is sub-optimal and warrants a higher-accuracy or
        chiral retry.

        Parameters
        ----------
        target : LocalStructure
            The slot's local structure to evaluate the fit against.
        bb : BuildingBlock
            The building block being tested.
        max_n_slices : int, optional
            Euler-angle grid resolution passed through to
            :meth:`locate`; defaults to a finer grid than ``locate`` so
            the reference minimum is reliable.

        Returns
        -------
        float
            Per-point RMSD of the best orientation found.
        """
        _, _, rmsd_val = self.locate(target, bb, max_n_slices)
        return rmsd_val

    def calculate_rmsds(
        self,
        targets: LocalStructure | Sequence[LocalStructure],
        bbs: Sequence[BuildingBlock],
        max_n_slices: int = 6,
    ) -> NDArray[np.float64]:
        """Return the best-fit RMSDs of many blocks against many targets.

        The numbers are those of :meth:`calculate_rmsd`, apart from rounding
        in the last digits, but they are computed together, which is several
        times faster. Use it to rank the blocks of a database.

        Parameters
        ----------
        targets : LocalStructure or sequence of LocalStructure
            One local structure, or several.
        bbs : sequence of BuildingBlock
            The building blocks to compare them with.
        max_n_slices : int, optional
            As for :meth:`calculate_rmsd`.

        Returns
        -------
        numpy.ndarray
            RMSDs, shape ``(len(bbs),)`` for one target and
            ``(len(targets), len(bbs))`` for several. They are ``nan`` where a
            block does not have as many connection points as the target has
            directions.

        Examples
        --------
        >>> import numpy as np
        >>> import pormake as pm
        >>> database = pm.Database()
        >>> blocks = [database.get_bb(name) for name in ("N10", "N16", "N409")]
        >>> node = database.get_topo("pcu").local_structure(0)
        >>> rmsds = pm.Locator().calculate_rmsds(node, blocks)
        >>> blocks[np.nanargmin(rmsds)]
        BuildingBlock: N16, # of connection points: 6
        """
        match targets:
            case LocalStructure():
                rmsds: NDArray[np.float64] = self.calculate_rmsds(
                    [targets], bbs, max_n_slices
                )[0]
                return rmsds
            case Sequence():
                pass
        targets, bbs = list(targets), list(bbs)
        slots = [_positions_of(target) for target in targets]
        blocks = [_directions_of(bb) for bb in bbs]
        rmsds = np.full((len(slots), len(blocks)), np.nan)
        # A subclass may orient blocks in another way.
        is_changed = any(
            getattr(type(self), name) is not getattr(Locator, name)
            for name in ("locate", "calculate_rmsd")
        )
        for n in {len(slot) for slot in slots}:
            rows = [i for i, slot in enumerate(slots) if len(slot) == n]
            columns = [j for j, block in enumerate(blocks) if len(block) == n]
            pairs = np.array([*itertools.product(rows, columns)], dtype=int)
            if is_changed:
                for i, j in pairs:
                    rmsds[i, j] = self.calculate_rmsd(
                        targets[i], bbs[j], max_n_slices
                    )
                continue
            rotations = _trial_matrices(_n_slices(n, max_n_slices))
            size = max(1, _MAX_DISTANCES // (len(rotations) * n * n))
            for start in range(0, len(pairs), size):
                i, j = pairs[start : start + size].T
                rmsds[i, j] = _best_rmsds(
                    np.array([slots[k] for k in i]),
                    np.array([blocks[k] for k in j]),
                    rotations,
                )
        return rmsds
