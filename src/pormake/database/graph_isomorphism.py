"""Decide whether two connected periodic graphs are the same.

Two graphs are the same if their vertices correspond one to one such that
edges correspond to edges. The unit cells may differ in every respect: shape,
size, origin, and numbering.

Method
------
Put every vertex at the center of its neighbors. A connected periodic graph
has exactly one such *equilibrium placement*, up to an affine map (Delgado-
Friedrichs and O'Keeffe, Acta Cryst. A59 (2003) 351-360), and it does not
depend on the chosen cell. An isomorphism takes neighbors to neighbors, hence
one placement to the other: it acts on coordinates as an affine map, which is
known as soon as the images of one vertex and of a few edges in independent
directions are known. There are finitely many choices for them:

1. Pick a vertex of the first graph, and edges that lead from it in
   independent directions. Try every vertex and every edge of the second
   graph as their images (:func:`_affine_maps`).
2. Follow the edges from there. The affine map tells which edge corresponds to
   which (:mod:`~pormake.database.graph_walk`).

The placement is rational. All arithmetic is done modulo a large prime, which
is exact: whatever is equal stays equal. In return, two different numbers might
look equal, with a chance of one to two billion each. That could only make the
search try more, never miss anything.

Vertices may collide, that is, get the same place. Then several edges of a
vertex may point the same way, and step 2 tries every assignment. Colliding
vertices are also the reason why the common translations of both cells may not
be enough to describe an isomorphism; see :func:`_extend`.

What comes out
--------------
An isomorphism is a finite list of integers, and :func:`~pormake.database.edge_matching.match_edges` checks it
edge by edge without any of the above. This is the proof that two graphs are
the same. That they are not the same is proven by the search having tried
everything, or by an invariant that differs. Where the search would take too
long, :class:`SearchLimitError` says that nothing is known.
"""

from collections import Counter
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from ..nets.periodic_graph import (
    Component,
    adjugate,
    determinant,
    lattice_basis,
)
from .edge_matching import Isomorphism
from .equilibrium import (
    LatticeNet,
    PlacedNet,
    SearchLimitError,
    multiply,
    place_nets,
)
from .graph_walk import (
    MAX_VERTICES,
    Place,
    Search,
    Supercell,
    UndecidedError,
    Vertex,
    spread,
)

# Largest denominator of an affine map between two lattices. The cells of known
# nets are at most a few times larger than necessary.
_MAX_DENOMINATOR = 1000

# Bound of the search. A step follows one edge and takes about a microsecond.
_MAX_STEPS = 20_000_000

# By how much the common translations are thinned out before giving up. Three
# threads that change places along the way need three times the distance.
_MULTIPLES = range(1, 13)


def isomorphisms(
    first: Component, second: Component, max_steps: int = _MAX_STEPS
) -> Iterator[Isomorphism]:
    """Find the ways in which two connected graphs are the same.

    Parameters
    ----------
    first, second : Component
        The graphs, which must repeat in at least one direction.
    max_steps : int, optional
        How many edges the search may follow before it is stopped.

    Yields
    ------
    Isomorphism
        One for every affine map between the graphs, two of which count as
        the same if they differ by a lattice vector of the second graph. If
        vertices collide, one for each that some vertex may be mapped to.
        Nothing if the graphs are not isomorphic.

    Raises
    ------
    ValueError
        If a graph is finite.
    SearchLimitError
        If no isomorphism was found within the limits, but there may be one.
        After the first one, the search just ends.
    """
    if not first.periodicity or not second.periodicity:
        raise ValueError("a graph that does not repeat has no lattice")
    nets = LatticeNet(first), LatticeNet(second)
    if not _may_be_equal(*nets):
        return
    if max(net.n for net in nets) > MAX_VERTICES:
        raise SearchLimitError(
            f"a graph with more than {MAX_VERTICES} vertices per cell"
        )
    a, b = place_nets(*nets)
    if not _have_equal_colors(a, b):
        return
    # The vertex with the fewest possible images.
    color = min(set(b.colors), key=b.colors.count)
    search = Search(a, b, a.colors.index(color), max_steps)
    found = False
    doubt: Exception | None = None
    try:
        for target in range(b.net.n):
            if b.colors[target] != color:
                continue
            for change in _affine_maps(search, target):
                try:
                    result = _extend(search, target, change, not found)
                except UndecidedError as error:
                    doubt = error
                    continue
                if result is not None:
                    found = True
                    yield result
    except SearchLimitError as error:
        doubt = error
    if doubt and not found:
        raise SearchLimitError(str(doubt))


def _may_be_equal(a: LatticeNet, b: LatticeNet) -> bool:
    """Compare the number of directions and the edges per vertex."""
    return (
        a.steps.shape[1] == b.steps.shape[1]
        and int(a.counts.sum()) * b.n == int(b.counts.sum()) * a.n
    )


def _have_equal_colors(a: PlacedNet, b: PlacedNet) -> bool:
    """Compare how often each color occurs per vertex."""
    first, second = Counter(a.colors), Counter(b.colors)
    return first.keys() == second.keys() and all(
        first[color] * b.net.n == second[color] * a.net.n for color in first
    )


def _affine_maps(search: Search, target: int) -> Iterator[NDArray[np.int64]]:
    """Find the linear maps that may belong to an isomorphism.

    Parameters
    ----------
    search : Search
        The nets and the vertex of the first one to start from.
    target : int
        Its image in the second.

    Yields
    ------
    numpy.ndarray of shape (r, r)
        Matrix by which vectors of the first net, as rows, have to be
        multiplied. No matrix comes twice.
    """
    a, b, frame = search.a, search.b, search.frame
    seen = set()

    def images(nodes: list[int], basis: list[int]) -> Iterator[list[int]]:
        """Complete the images of the rays from the first few."""
        k = len(nodes) - 1
        if k == len(frame):
            yield basis
            return
        ray = frame[k]
        start = nodes[ray.start + 1]
        for h in range(b.net.first[start], b.net.first[start + 1]):
            search.spend(1)
            if (
                a.kinds[ray.half_edge] == b.kinds[h]
                and b.products(h, basis) == ray.products
            ):
                yield from images(
                    [*nodes, b.heads[h]],
                    [*basis, h] if ray.independent else basis,
                )

    for basis in images([target], []):
        change = multiply(search.from_basis, b.vectors[basis], b.prime)
        key = change.tobytes()
        if key not in seen:
            seen.add(key)
            yield change


def _extend(
    search: Search, target: int, change: NDArray[np.int64], thorough: bool
) -> Isomorphism | None:
    """Find an isomorphism with a given affine map.

    If no vertices collide, there is at most one, and it maps the translations
    that the cells of both graphs have in common onto each other. Colliding
    vertices can spoil that. A ladder whose rails swap places from one cell to
    the next is the same graph as a ladder with separate rails, but only every
    second translation of one is a translation of the other. So, larger
    distances are tried as well.

    Parameters
    ----------
    search : Search
        The nets and the vertex of the first one to start from.
    target : int
        Its image in the second.
    change : numpy.ndarray of shape (r, r)
        Linear part of the affine map.
    thorough : bool
        Whether larger distances than before may be tried.

    Returns
    -------
    Isomorphism or None
        ``None`` if there is none; unless ``thorough``, there might be one
        that needs a larger distance.

    Raises
    ------
    UndecidedError
        If ``thorough`` and neither of them can be shown.
    """
    a, b = search.a.net, search.b.net
    fractions = _fractions(change, search.a.prime)
    if fractions is None:
        return None
    numerators, denominator = fractions
    if abs(determinant(numerators)) * b.n != denominator ** len(change) * a.n:
        return None  # The densities of the vertices would not match.
    products = multiply(search.a.vectors, change, search.a.prime)
    vectors = [tuple(vector) for vector in products.tolist()]
    common = _common_translations(numerators, denominator)
    for multiple in _MULTIPLES:
        if multiple > search.multiple and not thorough:
            return None
        supercell = search.supercell(common * multiple)
        periods = supercell.basis @ numerators // denominator
        images, certain = spread(search, target, vectors, supercell, periods)
        if images:
            search.multiple = max(multiple, search.multiple)
            return _isomorphism(search, supercell, periods, images)
        if certain:
            return None
        if (
            thorough
            and multiple == 1
            and not spread(search, target, vectors)[0]
        ):
            return None
    raise UndecidedError("colliding vertices")


def _fractions(
    matrix: NDArray[np.int64], prime: int
) -> tuple[NDArray[np.int64], int] | None:
    """Find the small common denominator that residues stand for.

    Two fractions with small numerators and denominators are never equal
    modulo the prime, so there is at most one answer.
    """
    largest = (prime - 1) // (2 * _MAX_DENOMINATOR)
    denominators = np.arange(1, _MAX_DENOMINATOR + 1)
    numerators = denominators[:, np.newaxis] * matrix.ravel() % prime
    numerators = np.where(
        numerators > prime // 2, numerators - prime, numerators
    )
    small = (np.abs(numerators) <= largest).all(axis=1)
    if not small.any():
        return None
    k = int(small.argmax())
    return numerators[k].reshape(matrix.shape), k + 1


def _common_translations(
    numerators: NDArray[np.int64], denominator: int
) -> NDArray[np.int64]:
    """Find the integer vectors that a rational matrix maps to such vectors.

    They are the dual lattice of the one that the unit vectors and the columns
    of the matrix generate.

    Returns
    -------
    numpy.ndarray of int, shape (r, r)
        Triangular basis.
    """
    units = denominator * np.eye(len(numerators), dtype=int)
    dual = lattice_basis(np.vstack([units, numerators.T]))
    inverse = adjugate(dual).T
    return lattice_basis(denominator * inverse // determinant(dual))


def _isomorphism(
    search: Search,
    supercell: Supercell,
    periods: NDArray[np.int64],
    images: dict[Vertex, Place],
) -> Isomorphism:
    """Express the result of the search in the cells of both graphs."""
    a, b = search.a.net.component, search.b.net.component
    ordered = [images[k] for k in range(len(supercell.vertices))]
    second = np.array([vertex for vertex, _ in ordered])
    cells = np.array([cell for _, cell in ordered])
    return Isomorphism(
        first=supercell.vertices,
        first_cells=(a.cells[supercell.vertices] + supercell.cells @ a.lattice),
        second=second,
        second_cells=b.cells[second] + cells @ b.lattice,
        first_periods=supercell.basis @ a.lattice,
        second_periods=periods @ b.lattice,
    )
