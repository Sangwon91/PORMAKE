"""Follow the edges of two nets at the same time, from one vertex and its image.

An affine map tells which edge corresponds to which. Where vertices collide, several can,
and all choices are tried within the limits of the search. This is the second step of
:mod:`~pormake.database.graph_isomorphism`.
"""

import dataclasses
import operator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from ..nets.periodic_graph import reduce_modulo
from .equilibrium import (
    LatticeNet,
    PlacedNet,
    SearchLimitError,
    invert,
    invert_number,
)

# Bound of the search. The equations for this many vertices take 200 MB and half a
# minute.
MAX_VERTICES = 5000

# If translations are not assumed to be preserved, the surroundings of a vertex
# are compared up to four times as many vertices as there are, or this many.
_LEAST_SURROUNDINGS = 500


# A vertex of a net, and the cell in which it is.
type Place = tuple[int, tuple[int, ...]]

# A vertex of a supercell: its number, or also the cell in which it is.
type Vertex = int | Place

# A vertex and a half-edge that leaves it.
type _Edge = tuple[Vertex, int]


class UndecidedError(Exception):
    """One affine map could neither be extended nor ruled out."""


@dataclass(frozen=True, slots=True)
class _Ray:
    """One step of a walk that visits independent directions.

    Attributes
    ----------
    start : int
        The step at whose end this one starts, or -1 for the root.
    half_edge : int
        The half-edge it follows.
    independent : bool
        Whether its direction is a new one.
    products : list of int
        Scalar products with the independent rays before it.
    """

    start: int
    half_edge: int
    independent: bool
    products: list[int]


def _frame(a: PlacedNet, root: int) -> list[_Ray]:
    """Find the shortest walks from a vertex that span all directions."""
    net, prime = a.net, a.prime
    zero = (0,) * net.steps.shape[1]
    seen = {(root, zero)}
    places = [(root, zero)]
    rays: list[_Ray] = []
    basis: list[int] = []
    echelon: list[tuple[int, list[int]]] = []
    for start, (vertex, cell) in enumerate(places, start=-1):
        for h in range(net.first[vertex], net.first[vertex + 1]):
            place = (a.heads[h], _sum(cell, a.steps[h]))
            row = _reduced(a.vectors[h].tolist(), echelon, prime)
            if row is None and place in seen:
                continue
            seen.add(place)
            places.append(place)
            rays.append(_Ray(start, h, row is not None, a.products(h, basis)))
            if row is not None:
                echelon.append(row)
                basis.append(h)
            if len(basis) == len(zero):
                return _pruned(rays)
    raise AssertionError("a connected graph spans its own lattice")


def _reduced(
    vector: list[int], echelon: list[tuple[int, list[int]]], prime: int
) -> tuple[int, list[int]] | None:
    """Return what is new in a vector and where, or None if nothing is."""
    pivot: int | None
    for pivot, row in echelon:
        factor = vector[pivot]
        vector = [
            (x - factor * y) % prime for x, y in zip(vector, row, strict=True)
        ]
    pivot = next((k for k, x in enumerate(vector) if x), None)
    if pivot is None:
        return None
    inverse = invert_number(vector[pivot], prime)
    return pivot, [x * inverse % prime for x in vector]


def _pruned(rays: list[_Ray]) -> list[_Ray]:
    """Drop the steps that lead to no independent direction."""
    needed = set()
    for k in reversed(range(len(rays))):
        if rays[k].independent or k in needed:
            needed |= {k, rays[k].start}
    numbers = {-1: -1}
    kept: list[_Ray] = []
    for k in sorted(needed - {-1}):
        numbers[k] = len(kept)
        kept.append(dataclasses.replace(rays[k], start=numbers[rays[k].start]))
    return kept


@dataclass(frozen=True, eq=False)
class Supercell:
    """A net in a larger cell, which is spanned by some of its translations.

    Attributes
    ----------
    basis : numpy.ndarray of shape (r, r)
        The translations.
    vertices, cells : numpy.ndarray of shape (n,), (n, r)
        Which vertex of the net each vertex is, and in which cell.
    first : list of int
        As in ``LatticeNet``.
    half_edges, heads : list of int
        The half-edge of the net that each half-edge is an image of, and where
        it leads.
    shifts : numpy.ndarray of shape (2m, r)
        By how many vectors of the basis it leaves the cell.
    """

    basis: NDArray[np.int64]
    vertices: NDArray[np.int64]
    cells: NDArray[np.int64]
    first: list[int]
    half_edges: list[int]
    heads: list[int]
    shifts: NDArray[np.int64]


def _supercell(net: LatticeNet, basis: NDArray[np.int64]) -> Supercell:
    """Describe a net in the cell with the given triangular basis."""
    shape = tuple(basis.diagonal())
    cells = np.indices(shape).reshape(len(shape), -1).T
    size = len(cells)
    if net.n * size > MAX_VERTICES:
        raise UndecidedError(
            f"a cell with more than {MAX_VERTICES} vertices would be needed"
        )
    # Vertex i in cell number c becomes vertex i * size + c.
    half_edges = np.repeat(np.arange(len(net.tails)), size)
    starts = np.tile(np.arange(size), len(net.tails))
    rest, shifts = reduce_modulo(cells[starts] + net.steps[half_edges], basis)
    heads = net.heads[half_edges] * size + np.ravel_multi_index(rest.T, shape)
    tails = net.tails[half_edges] * size + starts
    order = np.argsort(tails, kind="stable")
    n = net.n * size
    return Supercell(
        basis=basis,
        vertices=np.repeat(np.arange(net.n), size),
        cells=np.tile(cells, (net.n, 1)),
        first=np.searchsorted(tails[order], np.arange(n + 1)).tolist(),
        half_edges=half_edges[order].tolist(),
        heads=heads[order].tolist(),
        shifts=shifts[order],
    )


class Search:
    """What the steps of one search share, and how long it may go on."""

    def __init__(
        self, a: PlacedNet, b: PlacedNet, root: int, max_steps: int
    ) -> None:
        """Prepare the search for images of ``root``."""
        self.a = a
        self.b = b
        self.root = root
        self.frame = _frame(a, root)
        self.steps_left = max_steps
        # By how much the common translations had to be thinned out so far.
        self.multiple = 1
        basis = [ray.half_edge for ray in self.frame if ray.independent]
        self.from_basis = invert(a.vectors[basis], a.prime)
        # Vertex -> vector -> the half-edges of b that lead along it.
        self.leading: list[dict[tuple[int, ...], list[int]]] = [
            {} for _ in range(b.net.n)
        ]
        for h, (tail, vector) in enumerate(
            zip(b.net.tails.tolist(), b.vectors.tolist(), strict=True)
        ):
            self.leading[tail].setdefault(tuple(vector), []).append(h)
        # Half-edge of a -> all that start from the same vertex and lead along
        # the same vector.
        self.twins: list[list[int]] = []
        groups: dict[tuple[int, ...], list[int]] = {}
        for h, (tail, vector) in enumerate(
            zip(a.net.tails.tolist(), a.vectors.tolist(), strict=True)
        ):
            group = groups.setdefault((tail, *vector), [])
            group.append(h)
            self.twins.append(group)
        self._supercells: dict[bytes, Supercell] = {}
        self._surroundings: set[tuple[int, tuple[int, ...]]] | None = None

    def spend(self, steps: int) -> None:
        """Count some steps, and stop the search if they were too many."""
        self.steps_left -= steps
        if self.steps_left < 0:
            raise SearchLimitError("too many possibilities")

    def supercell(self, basis: NDArray[np.int64]) -> Supercell:
        """Return the first net in a larger cell."""
        key = basis.tobytes()
        if key not in self._supercells:
            self._supercells[key] = _supercell(self.a.net, basis)
        return self._supercells[key]

    def surroundings(self) -> set[tuple[int, tuple[int, ...]]]:
        """Return the vertices around the root, as numbers and cells."""
        if self._surroundings is None:
            net = self.a.net
            steps = list(map(tuple, net.steps.tolist()))
            heads = net.heads.tolist()
            order = [(self.root, (0,) * net.steps.shape[1])]
            found = set(order)
            limit = 4 * net.n + _LEAST_SURROUNDINGS
            for vertex, cell in order:
                for h in range(net.first[vertex], net.first[vertex + 1]):
                    other = (heads[h], _sum(cell, steps[h]))
                    if other not in found and len(order) < limit:
                        found.add(other)
                        order.append(other)
            self._surroundings = found
        return self._surroundings


def spread(
    search: Search,
    target: int,
    vectors: list[tuple[int, ...]],
    supercell: Supercell | None = None,
    periods: NDArray[np.int64] | None = None,
) -> tuple[dict[Vertex, Place], bool]:
    """Follow the edges of both nets from one vertex and its image.

    Parameters
    ----------
    search : Search
        The nets and the vertex of the first one to start from.
    target : int
        Its image in the second net.
    vectors : list of tuple of int
        What the affine map makes of the vector along each half-edge.
    supercell : Supercell, optional
        The first net in a cell whose translations the isomorphism is assumed
        to preserve. Without it, there is no such assumption, but only the
        surroundings of the first vertex are compared.
    periods : numpy.ndarray of int, shape (r, r)
        Images of the basis of that cell.

    Returns
    -------
    images : dict
        Vertex and cell in the second net for each vertex of the supercell;
        empty if there is no isomorphism.
    certain : bool
        Whether a failure does not depend on the assumption about the
        translations.
    """
    return _Walk(search, vectors, supercell, periods).follow_from(target)


class _Choice(NamedTuple):
    """Where a walk could have gone on, and how much was known then."""

    edge: _Edge
    others: list[int]
    n_done: int
    n_seen: int
    n_waiting: int
    n_images: int
    n_chosen: int


class _Walk:
    """A walk along the edges of both nets at the same time.

    A vertex is its number in the supercell or, if there is no assumption about
    translations, that and its cell. See :func:`spread` for the parameters.

    A half-edge with several possible images has to wait until everything that
    follows from the last choice is known. So a wrong choice is noticed early,
    however the colliding vertices are joined.
    """

    def __init__(
        self,
        search: Search,
        vectors: list[tuple[int, ...]],
        supercell: Supercell | None,
        periods: NDArray[np.int64] | None,
    ) -> None:
        self.search = search
        self.vectors = vectors
        self.origin = (0,) * len(vectors[0])
        # Without a supercell, only these vertices are compared.
        self.region = search.surroundings() if supercell is None else None
        if supercell is None:
            supercell = search.supercell(np.eye(len(vectors[0]), dtype=int))
        self.supercell = supercell
        self.steps = list(map(tuple, supercell.shifts.tolist()))
        self.shifts = self.steps
        if periods is not None:
            shifts = supercell.shifts @ periods
            self.shifts = list(map(tuple, shifts.tolist()))

        self.images: dict[Vertex, Place] = {}
        self.chosen: dict[_Edge, int] = {}
        self.certain = True
        # Half-edges to follow, those that wait, and how many of them are done.
        self.agenda: list[_Edge] = []
        self.waiting: list[_Edge] = []
        self.n_seen = self.n_done = 0
        self.choices: list[_Choice] = []

    def follow_from(self, target: int) -> tuple[dict[Vertex, Place], bool]:
        """Find the images of all vertices, given that of the first one.

        Returns
        -------
        images : dict
        certain : bool
            See :func:`spread`.
        """
        root = self.search.root * (
            len(self.supercell.vertices) // self.search.a.net.n
        )
        start = root if self.region is None else (root, self.origin)
        self._enter(start, (target, self.origin))
        while True:
            self.search.spend(1)
            if self.n_seen < len(self.agenda):
                edge = self.agenda[self.n_seen]
                self.n_seen += 1
                options = self._possible_images(*edge)
                if len(options) > 1:
                    self.waiting.append(edge)
                    continue
            elif self.n_done < len(self.waiting):
                edge = self.waiting[self.n_done]
                self.n_done += 1
                options = self._possible_images(*edge)
            else:
                return self.images, True
            if not options:
                if not self.choices:
                    return {}, self.certain
                edge, options = self._go_back()
            if len(options) > 1:
                self._remember(edge, options[1:])
            self._choose(*edge, options[0])

    def _enter(self, vertex: Vertex, image: Place) -> None:
        """Set the image of a vertex and plan to follow its edges."""
        self.images[vertex] = image
        if self.region is None or vertex in self.region:
            number = vertex[0] if isinstance(vertex, tuple) else vertex
            first = self.supercell.first
            edges = range(first[number], first[number + 1])
            self.agenda.extend((vertex, h) for h in edges)

    def _head_of(
        self, vertex: Vertex, h: int
    ) -> tuple[Vertex, tuple[int, ...]]:
        """Return where a half-edge leads and by how much its cell differs."""
        head = self.supercell.heads[h]
        if isinstance(vertex, tuple):
            return (head, _sum(vertex[1], self.steps[h])), self.origin
        return head, self.shifts[h]

    def _possible_images(self, vertex: Vertex, h: int) -> list[int]:
        """List the half-edges of b that one of a may be mapped to."""
        search, b = self.search, self.search.b
        half_edge = self.supercell.half_edges[h]
        kind = search.a.kinds[half_edge]
        image, cell = self.images[vertex]
        taken = [
            self.chosen.get((vertex, twin)) for twin in search.twins[half_edge]
        ]
        options = [
            g
            for g in search.leading[image].get(self.vectors[half_edge], ())
            if b.kinds[g] == kind and g not in taken
        ]
        head, shift = self._head_of(vertex, h)
        if head not in self.images:
            return options
        other, other_cell = self.images[head]
        place = (other, _sum(other_cell, shift))
        fitting = [
            g for g in options if (b.heads[g], _sum(cell, b.steps[g])) == place
        ]
        # Without translations, there might be another way.
        if self.region is None and fitting != options:
            self.certain = False
        return fitting

    def _choose(self, vertex: Vertex, h: int, g: int) -> None:
        """Map a half-edge of a to one of b, and so the vertex at its end."""
        self.chosen[vertex, self.supercell.half_edges[h]] = g
        head, shift = self._head_of(vertex, h)
        if head not in self.images:
            b = self.search.b
            place = _difference(_sum(self.images[vertex][1], b.steps[g]), shift)
            self._enter(head, (b.heads[g], place))

    def _remember(self, edge: _Edge, others: list[int]) -> None:
        """Note what else could be chosen here, and what is known so far."""
        self.choices.append(
            _Choice(
                edge,
                others,
                self.n_done,
                self.n_seen,
                len(self.waiting),
                len(self.images),
                len(self.chosen),
            )
        )

    def _go_back(self) -> tuple[_Edge, list[int]]:
        """Forget what followed from the last choice; return what is left."""
        last = self.choices.pop()
        self.n_done, self.n_seen = last.n_done, last.n_seen
        del self.agenda[last.n_seen :], self.waiting[last.n_waiting :]
        while len(self.images) > last.n_images:
            self.images.popitem()  # the last one
        while len(self.chosen) > last.n_chosen:
            self.chosen.popitem()
        return last.edge, last.others


def _sum(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    """Add two cells."""
    return tuple(map(operator.add, x, y))


def _difference(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    """Subtract two cells."""
    return tuple(map(operator.sub, x, y))
