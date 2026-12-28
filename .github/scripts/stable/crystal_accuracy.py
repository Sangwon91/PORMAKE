"""Check the three comparisons of verify from their returned structures."""

from collections import Counter
from itertools import product
from math import lcm

import numpy as np
import spglib
from crystal_checks import Difference, require
from pymatgen.core import Lattice
from pymatgen.optimization.neighbors import find_points_in_spheres
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

BUILDS = ("own net", "ideal net", "ideal net, blocks settled")


def _frame(rows):
    """Keep the thickness of a layer when stretching its plane."""
    if len(rows) == 3:
        return rows
    normal = np.cross(*rows)
    return np.vstack((rows, normal / np.linalg.norm(normal)))


def _transforms(built, target):
    """Try the given bases, then equivalent bases, preserving handedness."""
    a, b = _frame(built), _frame(target)
    direct = np.linalg.solve(a, b)
    if np.linalg.det(direct) > 0:
        yield direct
    if len(built) == 2:
        for row in product(range(-2, 3), repeat=4):
            matrix = np.reshape(row, (2, 2))
            if abs(round(np.linalg.det(matrix))) == 1:
                yield np.linalg.solve(a, _frame(matrix @ target))
        return
    # Reduce first so a long, skew vector does not blow up the search.
    small = spglib.niggli_reduce(a)
    other = spglib.niggli_reduce(b)
    for aligned, _, change in Lattice(other).find_all_mappings(
        Lattice(small), ltol=0.3, atol=20, skip_rotation_matrix=True
    ):
        if abs(round(np.linalg.det(change))) == 1:
            transform = np.linalg.solve(small, aligned.matrix)
            if np.linalg.det(transform) > 0:
                yield transform


def _offsets(target, moved, numbers, elements, box, pbc):
    """Give every atom one distinct image of its own element, or give up."""
    i, j, images, distance = find_points_in_spheres(
        np.ascontiguousarray(moved), np.ascontiguousarray(target), 3.0, pbc, box
    )
    keep = (numbers[i] == elements[j]) & (
        (numbers[i] == 1) | (distance < 1.001)
    )
    i, j, images, distance = i[keep], j[keep], images[keep], distance[keep]
    n = len(target)
    if len(np.unique(i)) != n or len(np.unique(j)) != n:
        return None
    # In a thin cell even the same pair can appear more than once.
    order = np.argsort(distance)
    _, first = np.unique(i[order] * n + j[order], return_index=True)
    k = order[first]
    cost = csr_matrix((distance[k] ** 2 + 1e-12, (i[k], j[k])), shape=(n, n))
    try:
        _, partners = min_weight_full_bipartite_matching(cost)
    except ValueError:  # No full matching in this trial of the origin.
        return None
    keys = i[k] * n + j[k]
    chosen = k[np.searchsorted(keys, np.arange(n) * n + partners)]
    return moved[partners] + images[chosen] @ box - target


def _bases(copies, rank):
    """Enumerate sublattices of the required index in Hermite normal form."""
    for a in range(1, copies + 1):
        if copies % a:
            continue
        for b in range(1, copies // a + 1) if rank == 3 else [copies // a]:
            if copies % (a * b):
                continue
            c = copies // (a * b)
            for x in range(a):
                if rank == 2:
                    yield np.array([[a, 0], [x, b]])
                    continue
                for y, z in product(range(a), range(b)):
                    yield np.array([[a, 0, 0], [x, b, 0], [y, z, c]])


def _repeat(cell, positions, numbers, size):
    """Expand the motif in every cell containing size atoms."""
    copies = size // len(numbers)
    if copies == 1:
        yield cell, positions, numbers
        return
    for basis in _bases(copies, len(cell)):
        steps = product(*(range(n) for n in basis.diagonal()))
        points = np.vstack([positions + step @ cell for step in steps])
        yield basis @ cell, points, np.tile(numbers, copies)


def _distances(target, moved, numbers, elements, box, pbc):
    """Try the centroid used by verify, then the heavy atoms alone.

    A hydrogen without a nearby partner must not rule out a match.
    """
    heavy = numbers != 1
    delta = _offsets(target, moved, numbers, elements, box, pbc)
    if delta is not None:
        delta -= delta.mean(axis=0)
        yield float(np.linalg.norm(delta[heavy], axis=1).max())
    if not heavy.all():
        keep = elements != 1
        delta = _offsets(
            target[heavy], moved[keep], numbers[heavy], elements[keep], box, pbc
        )
        if delta is not None:
            delta -= delta.mean(axis=0)
            yield float(np.linalg.norm(delta, axis=1).max())


def _compare(reference, proof):
    """Try origins from a rare heavy element in a common cell.

    A shift from any correctly paired heavy atom is within 0.5 Å of the
    right origin, so every other heavy partner is within 1 Å on that try.
    Check the 12% limit on lengths in the handbook along principal axes,
    even when both bases are given in the same order.
    """
    lattice, target, numbers = reference
    cell, points, elements = proof
    n = len(lattice)
    box = _frame(lattice).copy()
    if n == 2:
        box[2] *= 100
    pbc = np.array([1, 1, n == 3], dtype=np.int64)
    rare = min(
        Counter(numbers[numbers != 1]).items(), key=lambda item: item[1]
    )[0]
    start = np.flatnonzero(elements == rare)[0]
    for transform in _transforms(cell, lattice):
        stretch = 1 / np.linalg.svd(transform, compute_uv=False)
        if np.max(abs(stretch - 1)) > 0.12 + 1e-9:
            continue
        moved = points @ transform
        for anchor in target[numbers == rare]:
            shifted = moved + (anchor - moved[start])
            yield from _distances(target, shifted, numbers, elements, box, pbc)


def maximum(net, built, claimed):
    """Measure the largest nonhydrogen displacement in Å independently."""
    network = net.network
    atoms = net.crystal.atoms
    entries = network.part.piece.cells
    indices = list(entries)
    numbers = atoms.numbers[indices]
    elements = built.atoms.numbers
    size = lcm(len(numbers), len(elements))
    before, after = Counter(numbers), Counter(elements)
    require(
        size
        and all(
            before[k] * len(elements) == after[k] * len(numbers)
            for k in before.keys() | after.keys()
        ),
        "different proof composition",
    )
    n = network.rank
    require(n in (2, 3), "cannot align a chain")
    cell = atoms.cell.array
    lattice = (network.basis @ cell)[:n]
    target = atoms.positions[indices] + np.array(list(entries.values())) @ cell
    best = np.inf
    for reference in _repeat(lattice, target, numbers, size):
        for proof in _repeat(
            built.atoms.cell.array[:n], built.atoms.positions, elements, size
        ):
            for distance in _compare(reference, proof):
                best = min(best, distance)
                if abs(distance - claimed) < 1e-5 and distance <= 0.5 + 1e-9:
                    return distance
    return best


def accuracy(parts, result):
    """Credit one method only if it succeeds on every framework."""
    proof = parts.verify()
    common = set(BUILDS)
    for net, checks in zip(parts.frameworks, proof.checks, strict=True):
        successes = set()
        for check in checks:
            if check.kind not in BUILDS:
                if check.reason:
                    result.warnings.append(f"{check.kind}: {check.reason}")
                continue
            if check.reason:
                continue
            claimed = check.max_heavy_displacement
            require(
                np.isfinite(claimed) and claimed >= 0, "invalid displacement"
            )
            # Not the mirror image, and not a cell of another shape.
            if check.is_reproduced:
                measured = maximum(net, check.framework, claimed)
                result.distances.append(
                    (
                        check.kind,
                        float(claimed),
                        measured if np.isfinite(measured) else None,
                    )
                )
                if measured > 0.5 + 1e-9 or abs(claimed - measured) > 1e-4:
                    raise Difference(
                        f"{check.kind} reports {claimed:g} Å, "
                        f"independent maximum {measured:g} Å"
                    )
                successes.add(check.kind)
        common &= successes
    result.accurate = bool(common and proof.checks)
