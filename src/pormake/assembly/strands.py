"""Tell whether strands of a structure were pulled through each other.

Atoms have no size in some steps of settling, so that linkers can get past
each other. Nets that interpenetrate must not do so. All bonds would be the
same afterwards, but the nets would be linked in another way, which makes
another material.
"""

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from .contacts import touching_batches
from .moving_vectors import Arrangement
from .rigid_blocks import RigidBlocks

# In how many steps the way from one arrangement to the other is looked at.
WAY_STEPS = 32

# Independent limits on work held at once, never on the search itself.
MAX_IMAGES = 16_384
MAX_PAIRS = 524_288
MAX_PASSAGES = 8_192

# Strands closer to one plane than this (angstrom) are on neither side of each
# other. Many are in one plane by symmetry.
SAME_PLANE = 1e-6

# By symmetry, strands can also meet just at their ends, where rounding errors
# would tell whether they do. So all ends are moved by up to this (angstrom), the
# same way in both arrangements.
END_OFFSET = 1e-3


def is_relinked(model: RigidBlocks, arrangement: Arrangement) -> bool:
    """Return whether strands passed each other on the way to an arrangement.

    A strand leads from the middle of a block to one of its joints. All of
    them are moved straight from the first arrangement to the new one, in
    the axes of the cell. If none passes through another one, nothing can be
    linked differently. A strand that crosses another one of the same block or
    of a block joined to it only bends the chain that both belong to.

    Parameters
    ----------
    model : RigidBlocks
        The joined blocks where they were at first.
    arrangement : Arrangement
        Where they are now.

    Returns
    -------
    bool
    """
    cell = model.placed.cell
    beside = _offsets(model)
    start, stop = (
        _strands(model, a) @ cell + beside for a in (model.placed, arrangement)
    )
    ways = np.concatenate([start, stop], axis=1)
    owners = np.append(model.first[:, 0], model.second[:, 0])
    chained = _keys(_chained(model))
    for first, second, images in _near_pairs(ways, cell):
        pairs = np.column_stack([owners[first], owners[second], images])
        apart = np.flatnonzero(~np.isin(_keys(pairs), chained))
        for lo in range(0, len(apart), MAX_PASSAGES):
            take = apart[lo : lo + MAX_PASSAGES]
            if _crossed(
                start, stop, first[take], second[take], images[take] @ cell
            ):
                return True
    return False


def _crossed(
    start: NDArray[np.float64],
    stop: NDArray[np.float64],
    first: NDArray[np.int64],
    second: NDArray[np.int64],
    translations: NDArray[np.float64],
) -> bool:
    """Count signed passages over the whole path of each pair and image."""
    indices = np.stack([first, second])
    before, after = start[indices], stop[indices]
    passages = np.zeros(len(first), dtype=int)
    heights = np.zeros(len(first))
    last = np.zeros((2, len(first), 2, 3))
    for t in np.linspace(0, 1, WAY_STEPS + 1):
        now = (1 - t) * before + t * after
        now[1] += translations[:, None]
        height = _heights(*now)
        clear = np.abs(height) > SAME_PLANE
        changed = np.flatnonzero(clear & (height * heights < 0))
        old, new = heights[changed], height[changed]
        share = (old / (old - new))[:, None, None]
        between = (1 - share) * last[:, changed] + share * now[:, changed]
        meet = _meet(*between)
        passages[changed[meet]] += np.sign(new[meet]).astype(int)
        heights[clear], last[:, clear] = height[clear], now[:, clear]
    return bool(passages.any())


def _strands(
    model: RigidBlocks, arrangement: Arrangement
) -> NDArray[np.float64]:
    """Return the fractional ends of the strands on both sides of all joints.

    Returns
    -------
    numpy.ndarray of shape (2 m, 2, 3)
        The middle of the block and that of the joint.
    """
    centers, rotations, cell = arrangement
    bodies, vectors = model.atoms.bodies, model.atoms.vectors
    middles = np.zeros((model.n, 3))
    np.add.at(middles, bodies, vectors)
    middles /= np.maximum(np.bincount(bodies, minlength=model.n), 1)[:, None]
    middles = centers + np.einsum("ni,nij->nj", middles, rotations)
    first, second = (
        centers[side[:, 0]]
        + np.array([model.points[b][p] @ rotations[b] for b, p in side])
        for side in (model.first, model.second)
    )
    shifts = model.images @ cell
    joints = (first + second + shifts) / 2
    starts = middles[np.append(model.first[:, 0], model.second[:, 0])]
    stops = np.vstack([joints, joints - shifts])
    ends: NDArray[np.float64] = np.stack(
        [starts, stops], axis=1
    ) @ np.linalg.inv(cell)
    return ends


def _offsets(model: RigidBlocks) -> NDArray[np.float64]:
    """Return where the ends of the strands are moved to, off any symmetry.

    Strands that share a block or a joint keep a common end there.

    Returns
    -------
    numpy.ndarray of shape (2 m, 2, 3)
    """
    m = len(model.first)
    numbers = np.arange(3 * (model.n + m), dtype=float).reshape(-1, 3)
    offsets = END_OFFSET * np.cos(numbers**2)
    blocks = np.append(model.first[:, 0], model.second[:, 0])
    joints = model.n + np.tile(np.arange(m), 2)
    return offsets[np.stack([blocks, joints], axis=1)]


def _near_pairs(
    ways: NDArray[np.float64], cell: NDArray[np.float64]
) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]]:
    """Yield the strands that can meet, from the ends of their ways."""
    middles = ways.mean(axis=1)
    radii = np.linalg.norm(ways - middles[:, None], axis=2).max(axis=1)
    for first, second, _, images in touching_batches(
        middles, cell, radii, max_images=MAX_IMAGES, max_pairs=MAX_PAIRS
    ):
        # Every pair is listed in both directions. Keep one.
        order = images @ np.array([1 << 20, 1 << 10, 1], dtype=np.int64)
        keep = (first < second) | ((first == second) & (order > 0))
        if keep.any():
            yield first[keep], second[keep], images[keep]


def _chained(model: RigidBlocks) -> NDArray[np.int64]:
    """List the pairs of blocks that are the same or joined to each other."""
    joints = np.column_stack(
        [model.first[:, 0], model.second[:, 0], model.images]
    )
    back = np.column_stack([joints[:, 1::-1], -joints[:, 2:]])
    same = np.zeros((model.n, 5), dtype=int)
    same[:, :2] = np.arange(model.n)[:, None]
    return np.vstack([joints, back, same])


def _keys(pairs: NDArray[np.int64]) -> NDArray[np.void]:
    """Treat two block numbers and three shifts as one 40-byte key.

    Each batch can span different images. Comparing the five integers
    directly also avoids overflow for large shifts in a skew cell.
    """
    return np.ascontiguousarray(pairs, dtype=np.int64).view("V40").ravel()


def _heights(
    one: NDArray[np.float64], other: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return how far apart pairs of strands are across both of them.

    The sign tells the side. Parallel strands have none, which gives 0.
    """
    u, v = one[:, 1] - one[:, 0], other[:, 1] - other[:, 0]
    sizes = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    apart = other[:, 0] - one[:, 0]
    volumes = np.einsum("mi,mi->m", np.cross(u, v), apart)
    heights: NDArray[np.float64] = volumes / np.maximum(sizes, SAME_PLANE)
    return heights


def _meet(
    one: NDArray[np.float64], other: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Return whether strands in the same plane cross each other."""
    u, v = one[:, 1] - one[:, 0], other[:, 1] - other[:, 0]
    apart, normal = other[:, 0] - one[:, 0], np.cross(u, v)
    size = np.einsum("mi,mi->m", normal, normal)
    crossed: NDArray[np.bool_] = size > 0
    for side in (v, u):
        place = np.einsum("mi,mi->m", np.cross(apart, side), normal)
        crossed &= (place > 0) & (place < size)
    return crossed
