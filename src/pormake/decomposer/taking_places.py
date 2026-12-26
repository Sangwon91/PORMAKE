"""Put a new block where a unit of a crystal was.

The connection points of the unit say where those of the new block go. That often leaves a
choice: an octahedral cluster can be turned in 24 ways, and a linker with two ends freely
about the line between them. The unit has answered this, too. Its bonds left in certain
directions, and its planar groups lay in certain planes, so the new block is turned like it
as far as it can.
"""

import numpy as np
from numpy.typing import NDArray

from ..assembly.fits import good_fits, mirror_gain
from ..assembly.twist import (
    BEND_WEIGHT,
    axis_frame,
    connection_normals,
)
from ..blocks.building_block import BuildingBlock
from ..rods_sheets.block_net import outward
from .matching import fit

# Steps (degrees) in which a linker is turned about the line between its ends.
_STEP = 3


def take_place(
    new: BuildingBlock, old: BuildingBlock
) -> tuple[BuildingBlock, NDArray[np.int64], NDArray[np.float64]]:
    """Turn a block like the one whose place it takes.

    Parameters
    ----------
    new : BuildingBlock
        The block to put there. It has as many connection points as the other one.
    old : BuildingBlock
        The unit at its place in the crystal.

    Returns
    -------
    block : BuildingBlock
        The new block, or its mirror image if that fits better and is allowed.
    points : numpy.ndarray of int
        Its connection point for every one of the old block.
    turn : numpy.ndarray of shape (3, 3)
        The rotation, for row vectors.
    """
    targets = old.connection_points - old.connection_points.mean(axis=0)
    own = new.connection_points - new.connection_points.mean(axis=0)
    if len(own) == 2:
        choices = [(new, np.array(order)) for order in ((0, 1), (1, 0))]
        turns = _about(targets[1] - targets[0])
    else:
        image = new.make_chiral_building_block()
        choices = [
            (image if found.mirrored else new, found.permutation)
            for found in good_fits(targets, own, mirror_gain(new))
        ]
        turns = np.eye(3)[np.newaxis]
    ways, normals = outward(old), connection_normals(old)
    best = None
    least = np.inf
    for block, points in choices:
        ends = block.connection_points[points]
        rotation = fit(ends, targets)[0] @ turns
        misfit = _misfit(
            outward(block)[points] @ rotation,
            connection_normals(block)[points] @ rotation,
            ways,
            normals,
        )
        k = int(np.argmin(misfit.round(6)))
        # Of equally good ones, the first is taken.
        if misfit[k] < least - 1e-6:
            least, best = misfit[k], (block, points, rotation[k])
    assert best is not None
    return best


def _misfit(
    ways: NDArray[np.float64],
    normals: NDArray[np.float64],
    old_ways: NDArray[np.float64],
    old_normals: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return how differently the bonds and planes of two blocks lie.

    Bends and twists of the joints would count as much.

    Parameters
    ----------
    ways, normals : numpy.ndarray of shape (k, n, 3)
        Directions of the bonds, and normals of the planar groups, of a block that is
        turned in ``k`` ways. A group that is not planar has a normal of zeros.
    old_ways, old_normals : numpy.ndarray of shape (n, 3)
        The same of the other block.
    """
    bends = np.sum((ways - old_ways) ** 2, axis=(1, 2))
    cosines = np.einsum("kni,ni->kn", normals, old_normals)
    planar = normals.any(axis=2) & old_normals.any(axis=1)
    twists = np.sum(planar * (1 - cosines**2), axis=1)
    misfit: NDArray[np.float64] = BEND_WEIGHT * bends + 2 * twists
    return misfit


def _about(axis: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the rotations about an axis, the one that changes nothing first."""
    frame = axis_frame(axis)
    angles = np.radians(np.arange(0, 360, _STEP))
    cosine, sine = np.cos(angles), np.sin(angles)
    turns = np.zeros((len(angles), 3, 3))
    turns[:, 0, 0] = 1.0
    turns[:, 1, 1] = turns[:, 2, 2] = cosine
    turns[:, 1, 2], turns[:, 2, 1] = sine, -sine
    rotations: NDArray[np.float64] = frame.T @ turns @ frame
    return rotations
