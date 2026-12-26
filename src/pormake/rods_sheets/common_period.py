"""Give rods or sheets a common period.

Two rods that run side by side repeat together only if some number of periods of one is
as long as some number of periods of the other.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from ..blocks.periodic_block import PeriodicBlock
from .block_net import MAX_STRAIN, PeriodicBuildError

# Periods of a block that may be joined to reach one common to all blocks.
MAX_REPEATS = 4


def with_common_period(
    blocks: Mapping[int, PeriodicBlock],
) -> tuple[dict[int, PeriodicBlock], dict[int, float]]:
    """Repeat and stretch blocks until all have the same lattice.

    Parameters
    ----------
    blocks : dict
        Periodic block of every node slot.

    Returns
    -------
    blocks : dict
        The adapted blocks.
    strains : dict
        Largest relative change of a period of each.
    """
    lattices = np.array([block.lattice for block in blocks.values()])
    names = [block.name for block in blocks.values()]
    lengths = np.linalg.norm(lattices, axis=2)
    repeats = np.column_stack(
        [_common_multiple(column, names) for column in lengths.T]
    )
    targets = np.mean(lengths * repeats, axis=0)
    common = np.diag(targets)
    if len(targets) == 1:
        common = np.array([[0.0, 0.0, targets[0]]])
    else:
        cosines = np.sum(lattices[:, 0] * lattices[:, 1], axis=1) / np.prod(
            lengths, axis=1
        )
        angles = np.degrees(np.arccos(cosines))
        if np.ptp(angles) > np.degrees(MAX_STRAIN):
            raise PeriodicBuildError(
                "the sheets have different cell angles: "
                + ", ".join(
                    f"{name} {angle:.1f} degrees"
                    for name, angle in zip(names, angles, strict=True)
                )
            )
        angle = np.radians(np.mean(angles))
        common = np.array(
            [
                [targets[0], 0.0, 0.0],
                [
                    targets[1] * np.cos(angle),
                    targets[1] * np.sin(angle),
                    0.0,
                ],
            ]
        )
        common[np.abs(common) < 1e-9] = 0.0

    adapted = {
        i: block.fitted(count.tolist(), common)
        for (i, block), count in zip(blocks.items(), repeats, strict=True)
    }
    strains = {
        i: float(np.abs(targets / length - 1.0).max())
        for i, length in zip(blocks, lengths * repeats, strict=True)
    }
    return adapted, strains


def _common_multiple(
    lengths: NDArray[np.float64], names: list[str]
) -> NDArray[np.int64]:
    """Return small multiples of some periods that agree with each other."""
    best = None
    for first in range(1, MAX_REPEATS + 1):
        ratios = np.rint(first * lengths[0] / lengths)
        repeats: NDArray[np.int64] = ratios.astype(int)
        if repeats.min() < 1 or repeats.max() > MAX_REPEATS:
            continue
        multiples = repeats * lengths
        strain = np.abs(multiples.mean() / multiples - 1.0).max()
        if strain <= MAX_STRAIN:
            return repeats
        if best is None or strain < best[0]:
            best = (strain, repeats)
    periods = dict.fromkeys(
        f"{name} ({length:.3f} angstrom)"
        for name, length in zip(names, lengths, strict=True)
    )
    message = "no common period for " + ", ".join(periods)
    if best is not None:
        message += (
            f": {best[1].tolist()} periods come closest, but need a strain of "
            f"{100 * best[0]:.1f}%, the limit is {100 * MAX_STRAIN:.0f}%"
        )
    raise PeriodicBuildError(message)
