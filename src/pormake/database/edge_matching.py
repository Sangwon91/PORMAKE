"""Check edge by edge whether two graphs are the same.

This is the proof for what :mod:`~pormake.database.graph_isomorphism` finds. It knows
nothing about how that was found.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..nets.periodic_graph import (
    PeriodicGraph,
    coordinates,
    lattice_basis,
    reduce_modulo,
)

# An edge: its two ends, and the cell of the second one relative to the first.
type _Edge = tuple[int, int, tuple[int, ...]]


@dataclass(frozen=True, eq=False)
class Isomorphism:
    """A one-to-one correspondence between the vertices of two graphs.

    In row ``k``, vertex ``first[k]`` in the cell ``first_cells[k]`` of the
    first graph corresponds to vertex ``second[k]`` in the cell
    ``second_cells[k]`` of the second. All others follow from the rows by
    translation: moving by a row of ``first_periods`` in the first graph
    corresponds to moving by the same row of ``second_periods`` in the second.

    Attributes
    ----------
    first, second : numpy.ndarray of int, shape (n,)
        Vertices.
    first_cells, second_cells : numpy.ndarray of int, shape (n, 3)
        Their cells.
    first_periods, second_periods : numpy.ndarray of int, shape (r, 3)
        Bases of the translations that both graphs have in common, in units of
        the cell of either graph.
    """

    first: NDArray[np.int64]
    first_cells: NDArray[np.int64]
    second: NDArray[np.int64]
    second_cells: NDArray[np.int64]
    first_periods: NDArray[np.int64]
    second_periods: NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class EdgeMatching:
    """Which edges correspond to each other in an isomorphism.

    In row ``k``, edge ``first[k]`` whose first end lies in the cell
    ``first_cells[k]`` corresponds to edge ``second[k]`` whose first end lies
    in the cell ``second_cells[k]``. If ``flipped[k]``, the first end of one
    corresponds to the second end of the other. The rows repeat like those of
    the vertices.
    """

    first: NDArray[np.int64]
    first_cells: NDArray[np.int64]
    second: NDArray[np.int64]
    second_cells: NDArray[np.int64]
    flipped: NDArray[np.bool_]


def match_edges(
    first: PeriodicGraph, second: PeriodicGraph, isomorphism: Isomorphism
) -> EdgeMatching:
    """Check an isomorphism and find out which edges correspond.

    This uses nothing but the edges of both graphs. If it returns, then
    different vertices have different images, every edge has an edge as its
    image, and vertices have as many edges as their images. As the second
    graph is connected, nothing of it is left over.

    Parameters
    ----------
    first, second : PeriodicGraph
        The graphs, both connected.
    isomorphism : Isomorphism
        What to check.

    Returns
    -------
    EdgeMatching
        One row for each edge of the first graph and each of the cells that
        ``isomorphism`` distinguishes.

    Raises
    ------
    ValueError
        If it is not an isomorphism.
    """
    map_ = isomorphism
    if len(lattice_basis(map_.second_periods)) < len(map_.first_periods):
        raise ValueError("two translations have the same image")
    for vertices, cells, periods in [
        (map_.first, map_.first_cells, map_.first_periods),
        (map_.second, map_.second_cells, map_.second_periods),
    ]:
        if len(_numbered(vertices, cells, periods)) < len(vertices):
            raise ValueError("two vertices have the same image")
    degrees = [
        np.bincount(graph.ends.ravel(), minlength=graph.n_vertices)
        for graph in (first, second)
    ]
    if (degrees[0][map_.first] != degrees[1][map_.second]).any():
        raise ValueError("a vertex and its image have different edges")

    edges, tails, heads, moves = edge_rows(first, map_)
    near_cells = map_.second_cells[tails]
    far_cells = map_.second_cells[heads] + moves @ map_.second_periods

    # An edge can be read from either end, so it is looked up the way that
    # comes first in sorted order.
    known: dict[_Edge, list[tuple[int, bool]]] = {}
    for edge, key in enumerate(
        zip(
            *second.ends.T.tolist(),
            map(tuple, second.images.tolist()),
            strict=True,
        )
    ):
        key, reverse = _sorted_ends(*key)
        known.setdefault(key, []).append((edge, reverse))
    periods = lattice_basis(map_.second_periods)
    near, far = (
        list(map(tuple, reduce_modulo(cells, periods)[0].tolist()))
        for cells in (near_cells, far_cells)
    )
    used: Counter[tuple[_Edge, tuple[int, ...]]] = Counter()
    matched = np.empty(len(edges), dtype=int)
    flipped = np.empty(len(edges), dtype=bool)
    for k, ends in enumerate(
        zip(
            map_.second[tails].tolist(),
            map_.second[heads].tolist(),
            map(tuple, (far_cells - near_cells).tolist()),
            strict=True,
        )
    ):
        key, reverse = _sorted_ends(*ends)
        place = (key, far[k] if reverse else near[k])
        parallel = known.get(key, [])
        if used[place] == len(parallel):
            raise ValueError("an edge has no image")
        matched[k], other_way = parallel[used[place]]
        flipped[k] = reverse != other_way
        used[place] += 1
    return EdgeMatching(
        first=edges,
        first_cells=map_.first_cells[tails],
        second=matched,
        second_cells=np.where(flipped[:, np.newaxis], far_cells, near_cells),
        flipped=flipped,
    )


def edge_rows(
    graph: PeriodicGraph, isomorphism: Isomorphism
) -> tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]
]:
    """List the edges of the first graph between the rows of an isomorphism.

    Parameters
    ----------
    graph : PeriodicGraph
        The first graph.
    isomorphism : Isomorphism
        Its rows.

    Returns
    -------
    edges : numpy.ndarray of int, shape (k,)
        Every edge, once for each row that holds its first end.
    tails, heads : numpy.ndarray of int, shape (k,)
        Rows of its first and second end.
    moves : numpy.ndarray of int, shape (k, r)
        By how many periods the second end has to be moved from its row.

    Raises
    ------
    ValueError
        If no row holds the second end of an edge.
    """
    map_ = isomorphism
    rows = _numbered(map_.first, map_.first_cells, map_.first_periods)
    by_vertex = np.argsort(map_.first, kind="stable")
    starts = np.searchsorted(map_.first[by_vertex], graph.ends[:, 0])
    counts = np.bincount(map_.first, minlength=graph.n_vertices)
    counts = counts[graph.ends[:, 0]]
    edges = np.repeat(np.arange(graph.n_edges), counts)
    offsets = np.arange(len(edges)) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    tails = by_vertex[starts[edges] + offsets]
    far_cells = map_.first_cells[tails] + graph.images[edges]
    residues = reduce_modulo(far_cells, lattice_basis(map_.first_periods))[0]
    try:
        heads = np.array(
            [
                rows[key]
                for key in zip(
                    graph.ends[edges, 1].tolist(),
                    map(tuple, residues.tolist()),
                    strict=True,
                )
            ],
            dtype=int,
        )
    except KeyError:
        raise ValueError("a vertex has no image") from None
    moves = coordinates(far_cells - map_.first_cells[heads], map_.first_periods)
    return edges, tails, heads, moves


def _numbered(
    vertices: NDArray[np.int64],
    cells: NDArray[np.int64],
    periods: NDArray[np.int64],
) -> dict[tuple[int, tuple[int, ...]], int]:
    """Number vertices, those that differ by a period being the same."""
    residues = reduce_modulo(cells, lattice_basis(periods))[0]
    keys = zip(vertices.tolist(), map(tuple, residues.tolist()), strict=True)
    return {key: k for k, key in enumerate(keys)}


def _sorted_ends(
    start: int, stop: int, step: tuple[int, ...]
) -> tuple[_Edge, bool]:
    """Read an edge the way that sorts first; tell if that is backwards."""
    forward = (start, stop, step)
    backward = (stop, start, tuple(-x for x in step))
    return min(forward, backward), backward < forward
