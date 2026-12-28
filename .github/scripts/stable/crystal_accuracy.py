"""Check the three comparisons of verify from their returned structures."""

from collections import Counter
from itertools import product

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


def maximum(net, built, claimed):
    """Measure the largest nonhydrogen displacement in Å independently.

    A shift from any correctly paired heavy atom is within 0.5 Å of the
    right origin, so every other heavy partner is within 1 Å on that try.
    Use all atoms to put the centroids together, including hydrogen, as
    verify does. Neither its atom assignment nor its transform is needed.
    """
    network = net.network
    atoms = net.crystal.atoms
    entries = network.part.piece.cells
    indices = list(entries)
    numbers = atoms.numbers[indices]
    elements = built.atoms.numbers
    require(
        Counter(numbers) == Counter(elements), "different proof composition"
    )
    n = network.rank
    require(n in (2, 3), "cannot align a chain")
    cell = atoms.cell.array
    lattice = (network.basis @ cell)[:n]
    target = atoms.positions[indices] + np.array(list(entries.values())) @ cell
    box = _frame(lattice).copy()
    if n == 2:
        box[2] *= 100
    pbc = np.array([1, 1, n == 3], dtype=np.int64)
    rare = min(
        Counter(numbers[numbers != 1]).items(), key=lambda item: item[1]
    )[0]
    start = np.flatnonzero(elements == rare)[0]
    best = np.inf
    for transform in _transforms(built.atoms.cell.array[:n], lattice):
        moved = built.atoms.positions @ transform
        for anchor in target[numbers == rare]:
            shifted = moved + (anchor - moved[start])
            delta = _offsets(target, shifted, numbers, elements, box, pbc)
            if delta is None:
                continue
            delta -= delta.mean(axis=0)
            distance = float(np.linalg.norm(delta[numbers != 1], axis=1).max())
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
            if check.reason or check.is_mirrored:
                continue
            claimed = check.max_heavy_displacement
            require(
                np.isfinite(claimed) and claimed >= 0, "invalid displacement"
            )
            if claimed <= 0.5:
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
