"""Find the edges that the source of a net leaves out.

A Systre file without edges means that every node is joined to its nearest
neighbors, see :func:`join_nearest`. Other sources that list no edges, or edge
midpoints only, leave a choice. :func:`infer_edges` searches for the shortest
edges that reproduce the coordination number of every vertex and, where the
source publishes them, the coordination sequences and the number of
interpenetrating nets. Sequences are blind to interpenetration, so neither
alone is enough: without both, a result only counts if no different net comes
close to it.

Even both together do not see how nets or threads are entangled, or which of
several equivalent embeddings of the same net the source shows. There, the
result rests on the shorter edges.
"""

import dataclasses
import heapq
import itertools
import operator
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..platform.log import logger
from .expanded_net import (
    ExpandedNet,
    coordination_sequences,
    count_copies,
    find_mismatch,
)
from .net import AmbiguousNetError, NetDescription, NetEdge, NetNode
from .unit_cell import (
    SAME_POINT,
    EdgeOrbit,
    Symmetry,
    Vertices,
    assemble,
    edge_orbit,
    given_orbit,
    known_lattice,
    net_error,
    snap,
)

# Unit cells around a point, in every direction, in which neighbors are sought.
_REACH = 2

# Bounds of the search for edges that a source leaves out.
_MAX_NEIGHBORS = 200
_MAX_OPTIONS = 12
_MAX_OPTIONS_BY_DISTANCE = 60
_MAX_PICKS = 20_000
_MAX_STEPS = 100_000
_MAX_CHOICES = 100

# How much longer the longest edge of a rival net must be before the net with
# the shortest edges is accepted, if its source does not tell both the
# coordination sequences and the number of copies.
_RIVAL_MARGIN = 1.2

# Allowance for rounding when lengths are compared.
_LENGTH_TOLERANCE = 1.02

# In the units of the net. Equal lengths can differ after converting cell
# angles to vectors. The first image in the search then fixes the edge slots.
_SAME_LENGTH = 1e-10

# Largest deviation from 1 of the length of an edge that has unit length.
_UNIT_TOLERANCE = 2e-3

# A pair of vertices: its length, their indices and their unit cells.
_Pair = tuple[float, NDArray[np.int64], NDArray[np.int64]]


@dataclass(frozen=True, slots=True, eq=False)
class _Option:
    """An edge orbit that the source may have meant.

    ``degrees`` holds the number of its edges at one vertex of each type.
    """

    length: float
    orbit: EdgeOrbit
    degrees: NDArray[np.int64]

    @property
    def cost(self) -> float:
        """Measure how unlikely the edge is: the longer, the less likely.

        RCSR scales nets to unit edges where their symmetry allows it. An
        edge of length 1 is therefore meant even if a shorter one has the
        same center.
        """
        if abs(self.length - 1.0) < _UNIT_TOLERANCE:
            return 0.0
        return self.length**2


def join_nearest(
    net: NetDescription, symmetry: Symmetry, vertices: Vertices
) -> ExpandedNet:
    """Join every vertex to its nearest neighbors, as Systre does.

    A vertex takes as many as its coordination number says. It is an error,
    in Systre as well, if others that count it among their nearest neighbors
    give it more edges than that.
    """
    first_of_type = np.unique(vertices.types, return_index=True)[1]
    pairs = [
        pair
        for node, vertex in zip(net.nodes, first_of_type, strict=True)
        for pair in _nearest_pairs(net, node, vertex, vertices)
    ]
    # The edges are numbered from the shortest to the longest.
    ordered = sorted(pairs, key=lambda pair: pair[0])
    orbits = [
        edge_orbit(symmetry, vertices, index, image)
        for _, index, image in _neighbors_in_order(ordered)
    ]
    if not orbits:
        raise net_error(net, "none of its nodes has a neighbor")
    expanded = assemble(net, symmetry, vertices, orbits)
    if reason := find_mismatch(net, expanded):
        raise net_error(
            net,
            f"{reason}, if every node is joined to its nearest neighbors; "
            "list the edges",
        )
    # Most edges were found from both ends, and are only numbered once.
    numbers = np.unique(expanded.edge_types, return_inverse=True)[1]
    return dataclasses.replace(expanded, edge_types=numbers)


def _nearest_pairs(
    net: NetDescription,
    node: NetNode,
    vertex: int | np.integer,
    vertices: Vertices,
) -> list[_Pair]:
    """Return the pairs of a vertex and its nearest neighbors.

    Systre leaves it to chance which of several neighbors at the same
    distance is taken. Here, that is an error.
    """
    cell = known_lattice(net)
    # Layers and rods have no neighbors across the spacing between them.
    axes = {3: [0, 1, 2], 2: [0, 1], 1: [2]}[net.periodicity]
    spacing = [axis for axis in range(3) if axis not in axes]
    number = node.coordination_number
    pairs = [
        pair
        for pair in _pairs_from(vertex, vertices, cell)
        if not pair[2][1, spacing].any()
    ][: number + 1]
    # Beyond this distance, neighbors may be missing.
    height = 1 / np.linalg.norm(np.linalg.inv(cell)[:, axes], axis=0).max()
    if len(pairs) <= number or pairs[-1][0] > (_REACH + 0.5) * height:
        raise net_error(
            net,
            f"its cell is too oblique to tell the {number} nearest neighbors "
            f"of node {node.label}; list the edges",
        )
    last, following = [0.0, *(length for length, _, _ in pairs)][-2:]
    if following < _LENGTH_TOLERANCE * last:
        raise net_error(
            net,
            f"neighbors {number} and {number + 1} of node {node.label} are "
            f"{last:.4g} and {following:.4g} away, so it is not clear which "
            "are the nearest ones; list the edges",
        )
    if following < _RIVAL_MARGIN * last:
        logger.info(
            "Net %s lists no edges, so its nodes are joined to their nearest "
            "neighbors. Another neighbor of node %s is only %.2f times as far "
            "away as the farthest of these.",
            net.name,
            node.label,
            following / last,
        )
    return pairs[:number]


def infer_edges(
    net: NetDescription, symmetry: Symmetry, vertices: Vertices
) -> ExpandedNet:
    """Find the edges of a net whose source does not say what they join.

    A listed edge center is trusted first. Where it bisects no pair of
    vertices, or where the centers lead to no consistent net, the source has
    a misprint. The edge is then replaced by the shortest one that completes
    the net, but only if coordination sequences agree with the result.
    """
    options = [
        _options_of_edge(net, edge, symmetry, vertices) for edge in net.edges
    ]
    misprinted = [k for k, row in enumerate(options) if not row]
    every = list(range(len(options)))

    if misprinted and not _has_sequences(net):
        center = net.edges[misprinted[0]].center
        raise net_error(
            net, f"no two nodes lie opposite each other at {center}"
        )
    if options and not misprinted:
        result, reason = _first_consistent(
            net, symmetry, vertices, _choices_through_centers(net, options)
        )
        if result is not None:
            if _has_sequences(net):
                return _with_doubts(net, symmetry, vertices, options, result)
            return result
        if not _has_sequences(net):
            raise net_error(net, reason)

    by_distance = _options_by_distance(net, symmetry, vertices, np.inf)
    # Doubt each of the other centers in turn before giving up on all.
    reasons = []
    for doubt in [], *([k] for k in every if options[k]), every:
        suspects = sorted({*misprinted, *doubt})
        result, reason = _first_consistent(
            net,
            symmetry,
            vertices,
            _choices_by_distance(net, options, suspects, by_distance),
        )
        if result is not None:
            _log_replaced(net, suspects)
            return result
        reasons.append(reason)
    raise net_error(net, reasons[-1])


def _with_doubts(
    net: NetDescription,
    symmetry: Symmetry,
    vertices: Vertices,
    options: list[list[_Option]],
    result: ExpandedNet,
) -> ExpandedNet:
    """Return the net that the listed centers give, unless one is wrong.

    A misprinted center may bisect two distant vertices by accident and still
    give a consistent net. If it bisects no pair at half the distance or less,
    whereas other centers do, it is replaced, provided that shorter edges give
    a consistent net.

    That is only safe if the source tells enough to recognize the net. If it
    does not, any center is doubted, but none is replaced: a net with clearly
    shorter edges is an error if it has another number of copies, and else
    only logged.
    """
    settled = _is_settled(net)
    longest = result.edge_lengths.max()
    limit = longest * (_LENGTH_TOLERANCE / 2 if settled else 1 / _RIVAL_MARGIN)
    every = range(len(options))
    far = [
        k for k in every if min(option.length for option in options[k]) > limit
    ]
    if len(far) == len(options) or (settled and not far):
        return result
    by_distance = _options_by_distance(net, symmetry, vertices, limit)
    for suspects in [far] if far else [[k] for k in every]:
        rival, _ = _first_consistent(
            net,
            symmetry,
            vertices,
            _choices_by_distance(net, options, suspects, by_distance),
            limit,
        )
        if rival is None:
            continue
        if settled:
            _log_replaced(net, suspects)
            return rival
        if error := _difference(net, result, rival):
            raise error
        logger.warning(
            "Net %s: the edge center %s may be misprinted. It gives edges of "
            "length %.4g, while none is longer than %.4g in another net with "
            "the same coordination sequences.",
            net.name,
            net.edges[suspects[0]].center,
            longest,
            rival.edge_lengths.max(),
        )
        break
    return result


def _log_replaced(net: NetDescription, suspects: list[int]) -> None:
    """Tell which edge centers of a source were not used, if any."""
    if suspects:
        logger.info(
            "Net %s: replaced the edges centered at %s, which do not "
            "agree with the published coordination sequences",
            net.name,
            [net.edges[k].center for k in suspects],
        )


def _has_sequences(net: NetDescription) -> bool:
    """Tell whether every node comes with its coordination sequence."""
    return all(node.coordination_sequence for node in net.nodes)


def _is_settled(net: NetDescription) -> bool:
    """Tell whether the source says enough to recognize the net.

    Sequences alone do not: they are the same for one net and for several
    copies of it that interpenetrate.
    """
    return _has_sequences(net) and net.copies is not None


def _first_consistent(
    net: NetDescription,
    symmetry: Symmetry,
    vertices: Vertices,
    choices: Iterator[list[_Option]],
    limit: float = np.inf,
) -> tuple[ExpandedNet | None, str]:
    """Return the first choice of edges that passes verification.

    Choices with an edge as long as ``limit`` or longer do not count.

    Unless the source tells both the coordination sequences and the number
    of copies, all choices with edges of similar length must give the same
    net, and the one whose longest edge is shortest is returned. If there is
    no result, the second value tells what is wrong with the first choice.

    Raises
    ------
    NetConnectivityError
        If the choices give different nets.
    """
    reason = ""
    result = None
    shortest = np.inf
    for options in itertools.islice(choices, _MAX_CHOICES):
        longest = max(option.length for option in options)
        if longest >= min(limit, _RIVAL_MARGIN * shortest):
            continue
        orbits = [option.orbit for option in options]
        expanded = assemble(net, symmetry, vertices, orbits)
        if mismatch := find_mismatch(net, expanded):
            reason = reason or mismatch
            continue
        if _is_settled(net):
            return expanded, ""
        if result and (error := _difference(net, result, expanded)):
            raise error
        if longest * _LENGTH_TOLERANCE < shortest:
            result, shortest = expanded, longest
    return result, reason or (
        "found no edges that give every node its coordination number"
    )


def _difference(
    net: NetDescription, first: ExpandedNet, second: ExpandedNet
) -> AmbiguousNetError | None:
    """Return an error if two nets that fit a description differ."""
    copies = tuple(sorted([count_copies(first), count_copies(second)]))
    shells = (
        sorted(coordination_sequences(expanded, 6).tolist())
        for expanded in (first, second)
    )
    if copies[0] != copies[1]:
        fewer, more = copies
        reason = (
            f"they fit {fewer} or {more} interpenetrating nets; "
            f"choose with copies={fewer} or copies={more}"
        )
    elif operator.ne(*shells):
        copies = ()
        reason = "they fit nets with different coordination sequences"
    else:
        return None
    message = net_error(net, f"its edges are ambiguous: {reason}")
    return AmbiguousNetError(str(message), copies)


def _options_of_edge(
    net: NetDescription,
    edge: NetEdge,
    symmetry: Symmetry,
    vertices: Vertices,
) -> list[_Option]:
    """Return what a listed edge may join, most likely first.

    An edge center on a special position is the midpoint of several vertex
    pairs, and equivalent edges may cross there, so the shortest pair is
    not always the right one.
    """
    if edge.endpoints is not None:
        orbit = given_orbit(net, edge.endpoints, symmetry, vertices)
        return [_Option(0.0, orbit, _degrees(vertices, orbit))]
    center = snap(np.array(edge.center), symmetry)
    pairs = _pairs_through(center, vertices, known_lattice(net))
    options = _options(net, symmetry, vertices, pairs)
    likely = itertools.islice(options, _MAX_OPTIONS)
    return sorted(likely, key=lambda option: option.cost)


def _options_by_distance(
    net: NetDescription,
    symmetry: Symmetry,
    vertices: Vertices,
    longest: float,
) -> list[_Option]:
    """Return the shortest possible edges up to a length."""
    cell = known_lattice(net)
    first_of_type = np.unique(vertices.types, return_index=True)[1]
    pairs = heapq.merge(
        *(_pairs_from(vertex, vertices, cell) for vertex in first_of_type),
        key=lambda pair: pair[0],
    )
    short = itertools.takewhile(lambda pair: pair[0] <= longest, pairs)
    options = _options(net, symmetry, vertices, _neighbors_in_order(short))
    return list(itertools.islice(options, _MAX_OPTIONS_BY_DISTANCE))


def _choices_through_centers(
    net: NetDescription, options: list[list[_Option]]
) -> Iterator[list[_Option]]:
    """Yield ways to pick one option per edge that complete every vertex."""
    target = np.array([node.coordination_number for node in net.nodes])
    for picked in _cheapest_picks(options):
        degrees = np.sum([option.degrees for option in picked], axis=0)
        if (degrees == target).all():
            yield [*picked]


def _choices_by_distance(
    net: NetDescription,
    options: list[list[_Option]],
    suspects: list[int],
    by_distance: list[_Option],
) -> Iterator[list[_Option]]:
    """Yield ways to replace the suspect edges that complete every vertex.

    If the source lists no edges, any number of them is tried. A misprinted
    center does not tell which edge it stands for, so if several are
    replaced, the order among them is by length, not that of the source.
    """
    target = np.array([node.coordination_number for node in net.nodes])
    degrees = np.array([option.degrees for option in by_distance]).reshape(
        -1, len(target)
    )
    trusted = [k for k in range(len(options)) if k not in suspects]
    steps = _limited_steps(net)
    picks = _cheapest_picks([options[k] for k in trusted])
    for picked in itertools.islice(picks, _MAX_CHOICES):
        missing = target - sum(option.degrees for option in picked)
        if (missing < 0).any():
            continue
        for subset in _exact_subsets(
            degrees, missing, len(suspects) or None, steps
        ):
            chosen = dict(zip(trusted, picked, strict=True))
            slots = suspects or range(len(subset))
            chosen.update(
                (slot, by_distance[k])
                for slot, k in zip(slots, subset, strict=True)
            )
            yield [chosen[k] for k in sorted(chosen)]


def _options(
    net: NetDescription,
    symmetry: Symmetry,
    vertices: Vertices,
    pairs: Iterable[_Pair],
) -> Iterator[_Option]:
    """Yield the distinct edge orbits that some vertex pairs generate.

    Orbits that alone exceed a coordination number are left out.
    """
    target = np.array([node.coordination_number for node in net.nodes])
    seen: set[tuple[int, ...]] = set()
    for length, index, image in pairs:
        i, j = index
        offset = image[1] - image[0]
        if (i, j, *offset) in seen:
            continue
        orbit = edge_orbit(symmetry, vertices, index, image)
        ends, images = orbit.ends.tolist(), orbit.images
        seen.update(
            (a, b, *image)
            for (a, b), image in zip(ends, images.tolist(), strict=True)
        )
        seen.update(
            (b, a, *image)
            for (a, b), image in zip(ends, (-images).tolist(), strict=True)
        )
        degrees = _degrees(vertices, orbit)
        if (degrees <= target).all():
            yield _Option(length, orbit, degrees)


def _degrees(vertices: Vertices, orbit: EdgeOrbit) -> NDArray[np.int64]:
    """Count the edges of an orbit at one vertex of each type."""
    ends = np.bincount(
        vertices.types[orbit.ends.ravel()], minlength=vertices.types[-1] + 1
    )
    return ends // np.bincount(vertices.types)


def _cheapest_picks(
    options: list[list[_Option]],
) -> Iterator[tuple[_Option, ...]]:
    """Pick one option from every row, by increasing total cost.

    The options of a row must be sorted by cost.
    """
    queue = [(0.0, (0,) * len(options))]
    for _ in range(_MAX_PICKS):
        if not queue:
            return
        cost, choice = heapq.heappop(queue)
        yield tuple(row[c] for row, c in zip(options, choice, strict=True))
        # Raising only the last non-zero position or a later one reaches
        # every choice exactly once.
        last = max((k for k, c in enumerate(choice) if c), default=0)
        for k in range(last, len(options)):
            row, c = options[k], choice[k]
            if c + 1 < len(row):
                raised = (*choice[:k], c + 1, *choice[k + 1 :])
                step = row[c + 1].cost - row[c].cost
                heapq.heappush(queue, (cost + step, raised))


def _limited_steps(net: NetDescription) -> Iterator[int]:
    """Yield numbers until a search, which may grow exponentially, must end.

    Raises
    ------
    NetConnectivityError
        At the end. What was found until then may have a rival.
    """
    yield from range(_MAX_STEPS)
    raise net_error(net, "there are too many ways to join its nodes")


def _exact_subsets(
    degrees: NDArray[np.int64],
    target: NDArray[np.int64],
    size: int | None,
    steps: Iterator[int],
) -> Iterator[list[int]]:
    """Yield the sets of rows that sum to ``target``.

    Sets whose last row comes earlier are yielded first. ``size`` limits the
    number of rows in a set, if given. Every step of the search takes one
    item from ``steps``.
    """
    for last in range(len(degrees)):
        left = target - degrees[last]
        if (left < 0).any():
            continue
        # What the rows from k up to the last can still contribute.
        rest = np.zeros((last + 1, len(target)), dtype=int)
        rest[:-1] = np.cumsum(degrees[:last][::-1], axis=0)[::-1]
        stack: list[tuple[int, NDArray[np.int64], list[int]]] = [(0, left, [])]
        while stack:
            next(steps)
            k, missing, chosen = stack.pop()
            if not missing.any():
                if size is None or len(chosen) + 1 == size:
                    yield [*chosen, last]
                continue
            if (missing > rest[k]).any() or len(chosen) + 1 == size:
                continue
            stack.append((k + 1, missing, chosen))
            left = missing - degrees[k]
            if (left >= 0).all():
                stack.append((k + 1, left, [*chosen, k]))


def _pairs_through(
    center: NDArray[np.float64], vertices: Vertices, cell: NDArray[np.float64]
) -> Iterator[_Pair]:
    """Yield the vertex pairs that a point bisects, closest pairs first.

    There are none if a vertex lies at the point itself, because an edge does
    not pass through a third vertex.
    """
    index, image, distance = _surroundings(center, vertices, cell)
    points = vertices.positions[index] + image
    # Mirroring a point doubles the rounding error of the center.
    other, other_image, found = vertices.locate(
        2 * center - points, tolerance=2 * SAME_POINT
    )
    same = (index == other) & (image == other_image).all(axis=1)
    if (found & same).any():
        return
    for k in np.flatnonzero(found):
        yield (
            2 * float(distance[k]),
            np.array([index[k], other[k]]),
            np.stack([image[k], other_image[k]]),
        )


def _pairs_from(
    vertex: int | np.integer, vertices: Vertices, cell: NDArray[np.float64]
) -> Iterator[_Pair]:
    """Yield the pairs of a vertex and any other, closest pairs first."""
    index, image, distance = _surroundings(
        vertices.positions[vertex], vertices, cell
    )
    # The first entry is the vertex itself.
    for k in range(1, len(index)):
        yield (
            float(distance[k]),
            np.array([vertex, index[k]]),
            np.stack([np.zeros(3, dtype=int), image[k]]),
        )


def _neighbors_in_order(pairs: Iterable[_Pair]) -> Iterator[_Pair]:
    """Break ties in a stream of neighbors sorted by increasing length.

    The first edge of a symmetry orbit sets the slots and their directions.
    Keep vertex order, then the order of translations in _surroundings.
    This leaves the numbering of edges given by their centers alone.
    """

    def key(pair: _Pair) -> tuple[int, ...]:
        """The two vertices and the image in meshgrid order."""
        _, vertices, images = pair
        x, y, z = images[1].tolist()
        return (*vertices.tolist(), y, x, z)

    group: list[_Pair] = []
    for pair in pairs:
        if group and pair[0] > group[0][0] + _SAME_LENGTH:
            yield from sorted(group, key=key)
            group.clear()
        group.append(pair)
    yield from sorted(group, key=key)


def _surroundings(
    center: NDArray[np.float64], vertices: Vertices, cell: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Return the vertices around a point, their cells and distances."""
    reach = np.arange(-_REACH, _REACH + 1)
    shifts = np.stack(np.meshgrid(reach, reach, reach), axis=-1).reshape(-1, 3)
    images = np.rint(center - vertices.positions)[:, np.newaxis] + shifts
    vectors = vertices.positions[:, np.newaxis] + images - center
    distances = np.linalg.norm(vectors @ cell, axis=-1).ravel()
    # Sorting only what can be kept is much faster than sorting everything.
    kept = min(_MAX_NEIGHBORS, len(distances)) - 1
    near = np.flatnonzero(distances <= np.partition(distances, kept)[kept])
    order = near[np.argsort(distances[near], kind="stable")][:_MAX_NEIGHBORS]
    return (
        order // len(shifts),
        images.reshape(-1, 3)[order].astype(int),
        distances[order],
    )
