"""Periodic graphs of atoms and bonds.

A crystal repeats without end, so its atoms and bonds are described by one unit
cell in which every bond carries its image: bond ``(i, j, image)`` leads from
atom ``i`` to the copy of atom ``j`` that lies ``image`` cells away. Two atoms
may be bonded through several images, and an atom may be bonded to its own copy.

Everything here is exact arithmetic on integers. Nothing knows about chemistry
or distances.
"""

import itertools
from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

# A unit cell, counted along the three lattice vectors.
type Cell = tuple[int, int, int]
# A bond: two atoms, and the cell of the second one relative to the first.
type Bond = tuple[int, int, Cell]
# A copy of a vertex or of a set of vertices, and the cell in which it lies.
type Copy = tuple[int, Cell]
# A neighbor, its cell, and the number of the bond that leads to it.
type Neighbor = tuple[int, Cell, int]

HOME = (0, 0, 0)


def add(a: Cell, b: Cell) -> Cell:
    """Return the sum of two cells."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def subtract(a: Cell, b: Cell) -> Cell:
    """Return the difference of two cells."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def lattice_basis(vectors: Iterable[Cell]) -> tuple[Cell, ...]:
    """Return the echelon basis of the lattice that some cells generate.

    Parameters
    ----------
    vectors : iterable of (int, int, int)
        Translations, in any number and possibly dependent.

    Returns
    -------
    tuple of (int, int, int)
        Up to three vectors. The first nonzero entry of each is positive and
        lies to the right of that of the vector before it, and the entries
        above it are reduced. Equal lattices have equal bases.
    """
    rows = [list(v) for v in {tuple(v) for v in vectors} if any(v)]
    basis: list[list[int]] = []
    for axis in range(3):
        active = [row for row in rows if row[axis]]
        rows = [row for row in rows if not row[axis]]
        while len(active) > 1:
            active.sort(key=lambda row: abs(row[axis]))
            pivot = active[0]
            rest: list[list[int]] = []
            for row in active[1:]:
                factor = row[axis] // pivot[axis]
                row = [a - factor * b for a, b in zip(row, pivot, strict=True)]
                (rest if row[axis] else rows).append(row)
            active = [pivot, *rest]
        if active:
            pivot = active[0]
            if pivot[axis] < 0:
                pivot = [-a for a in pivot]
            for k, row in enumerate(basis):
                factor = row[axis] // pivot[axis]
                basis[k] = [
                    a - factor * b for a, b in zip(row, pivot, strict=True)
                ]
            basis.append(pivot)
        rows = [row for row in rows if any(row)]
    return tuple((a, b, c) for a, b, c in basis)


def reduce_cell(cell: Cell, basis: Sequence[Cell]) -> Cell:
    """Return the representative of a cell modulo a lattice.

    Parameters
    ----------
    cell : (int, int, int)
        Any cell.
    basis : tuple of (int, int, int)
        Result of :func:`lattice_basis`.

    Returns
    -------
    (int, int, int)
        The same for all cells that differ by a vector of the lattice.
    """
    for row in basis:
        axis = next(k for k in range(3) if row[k])
        factor = cell[axis] // row[axis]
        if factor:
            cell = (
                cell[0] - factor * row[0],
                cell[1] - factor * row[1],
                cell[2] - factor * row[2],
            )
    return cell


def copies_per_cell(basis: Sequence[Cell]) -> int:
    """Return how many translated copies of a piece one unit cell holds.

    Parameters
    ----------
    basis : tuple of (int, int, int)
        Lattice of the piece.

    Returns
    -------
    int
        Lattice points in the span of the basis per point of its lattice.
    """
    if not basis:
        return 1
    if len(basis) == 1:
        return int(np.gcd.reduce(basis[0]))
    if len(basis) == 2:
        first, second = basis
        return int(np.gcd.reduce(np.cross(first, second)))
    return abs(basis[0][0] * basis[1][1] * basis[2][2])


def unimodular_basis(
    rows: Sequence[Cell] | NDArray[np.int64],
) -> NDArray[np.int64] | None:
    """Complete some lattice vectors to a basis of all cells.

    Parameters
    ----------
    rows : sequence of (int, int, int)
        One or two independent vectors.

    Returns
    -------
    numpy.ndarray of int, shape (3, 3), or None
        A basis whose first vectors span the same lattice as the given ones.
        ``None`` if there is none, because a fraction of the given vectors
        would have to be one of them.
    """
    left = np.array(rows, dtype=int)
    basis = np.eye(3, dtype=int)
    # Column operations make ``left`` triangular, and left @ basis stays.
    for i in range(len(left)):
        while True:
            rest = [j for j in range(i, 3) if left[i, j]]
            pivot = min(rest, key=lambda j: abs(left[i, j]))
            others = [j for j in rest if j != pivot]
            if not others:
                break
            for j in others:
                factor = left[i, j] // left[i, pivot]
                left[:, j] -= factor * left[:, pivot]
                basis[pivot] += factor * basis[j]
        left[:, [i, pivot]] = left[:, [pivot, i]]
        basis[[i, pivot]] = basis[[pivot, i]]
        if abs(left[i, i]) != 1:
            return None
    return basis


@dataclass(frozen=True, eq=False)
class Piece:
    """A connected part of a periodic graph.

    Attributes
    ----------
    cells : dict
        For every vertex, the cell of the copy that belongs to this piece.
        Vertices are in the order in which a walk reaches them.
    lattice : tuple of (int, int, int)
        Basis of the translations that map the piece onto itself: none for a
        molecule, one for a rod, two for a layer, three for a framework.
    """

    cells: dict[int, Cell]
    lattice: tuple[Cell, ...]

    @property
    def rank(self) -> int:
        """int: Number of directions in which the piece repeats."""
        return len(self.lattice)

    def __len__(self) -> int:
        return len(self.cells)


class BondGraph:
    """Vertices joined by bonds that carry their image.

    Parameters
    ----------
    n_vertices : int
        Number of vertices in the unit cell.
    ends : array_like of int, shape (m, 2)
        The two vertices of every bond.
    images : array_like of int, shape (m, 3)
        Cell of the second vertex relative to the first.

    Attributes
    ----------
    bonds : list of (int, int, tuple)
        Every bond as ``(i, j, image)``. Its position is its number.
    neighbors : list of list of (int, tuple, int)
        For every vertex, the neighbor, its cell, and the number of the bond.
        A bond to the own image is listed twice, once per direction.
    """

    def __init__(
        self, n_vertices: int, ends: ArrayLike, images: ArrayLike
    ) -> None:
        """Collect the neighbors of every vertex."""
        self.n_vertices = int(n_vertices)
        ends = np.asarray(ends, dtype=int).reshape(-1, 2)
        images = np.asarray(images, dtype=int).reshape(-1, 3)
        self.bonds: list[Bond] = [
            (i, j, tuple(image))
            for (i, j), image in zip(
                ends.tolist(), images.tolist(), strict=True
            )
        ]
        self.neighbors: list[list[Neighbor]] = [
            [] for _ in range(self.n_vertices)
        ]
        for number, (i, j, image) in enumerate(self.bonds):
            self.neighbors[i].append((j, image, number))
            self.neighbors[j].append((i, subtract(HOME, image), number))

    @cached_property
    def whole(self) -> list[Piece]:
        """list of Piece: The connected parts of the graph."""
        return self.pieces()

    def with_bonds(self, bonds: Iterable[Bond]) -> "BondGraph":
        """Return a graph with more bonds, numbered after those of this one.

        Parameters
        ----------
        bonds : iterable of (int, int, (int, int, int))
            Ends and images.

        Returns
        -------
        BondGraph
        """
        bonds = [*self.bonds, *bonds]
        return BondGraph(
            self.n_vertices,
            np.array([b[:2] for b in bonds], dtype=int),
            np.array([b[2] for b in bonds], dtype=int),
        )

    def pieces(
        self,
        vertices: Collection[int] | None = None,
        cut: Collection[int] = (),
    ) -> list[Piece]:
        """Return the connected parts of a part of the graph.

        Parameters
        ----------
        vertices : collection of int, optional
            Vertices to look at, all by default. Others are ignored together
            with their bonds.
        cut : collection of int, optional
            Numbers of bonds to ignore.

        Returns
        -------
        list of Piece
            In the order of their lowest vertices.
        """
        allowed = None if vertices is None else set(vertices)
        starts = range(self.n_vertices) if allowed is None else sorted(allowed)
        seen: set[int] = set()
        pieces = []
        for start in starts:
            if start in seen:
                continue
            cells: dict[int, Cell] = {start: HOME}
            loops = set()
            queue = deque([start])
            while queue:
                i = queue.popleft()
                here = cells[i]
                for j, image, bond in self.neighbors[i]:
                    if bond in cut or (
                        allowed is not None and j not in allowed
                    ):
                        continue
                    cell = add(here, image)
                    known = cells.get(j)
                    if known is None:
                        cells[j] = cell
                        queue.append(j)
                    elif known != cell:
                        loops.add(subtract(cell, known))
            seen.update(cells)
            pieces.append(Piece(cells, lattice_basis(loops)))
        return pieces

    def bridges(self, piece: Piece) -> set[int]:
        """Return the bonds without which a finite piece falls apart.

        Parameters
        ----------
        piece : Piece
            A piece that does not repeat.

        Returns
        -------
        set of int
            Numbers of the bonds, which are those that lie on no ring.
        """
        start = next(iter(piece.cells))
        # When a depth-first walk reaches a vertex, and the earliest vertex
        # that a ring leads back to from there or later.
        order, low = {start: 0}, {start: 0}
        result: set[int] = set()
        stack: list[tuple[int, int | None, Iterator[Neighbor]]] = [
            (start, None, iter(self.neighbors[start]))
        ]
        while stack:
            i, entered, rest = stack[-1]
            for j, _, bond in rest:
                if bond == entered or j not in piece.cells:
                    continue
                if j in order:
                    low[i] = min(low[i], order[j])
                else:
                    order[j] = low[j] = len(order)
                    stack.append((j, bond, iter(self.neighbors[j])))
                    break
            else:
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    low[parent] = min(low[parent], low[i])
                    if entered is not None and low[i] > order[parent]:
                        result.add(entered)
        return result

    def shortest_path(
        self,
        start: int,
        goal: Copy,
        limit: int,
        skip_bond: int | None = None,
        allowed: Callable[[int], bool] | None = None,
    ) -> list[Copy] | None:
        """Return the shortest walk between two copies of vertices.

        Parameters
        ----------
        start : int
            Vertex in the home cell.
        goal : (int, (int, int, int))
            Vertex and cell to reach.
        limit : int
            Longest walk to look for, in bonds.
        skip_bond : int, optional
            Number of a bond that must not be used in any cell.
        allowed : callable, optional
            Tells for a vertex whether the walk may pass through it. The two
            ends are always allowed.

        Returns
        -------
        list of (int, tuple) or None
            The vertices with their cells, both ends included, or ``None`` if
            there is no walk within the limit.
        """
        first = (start, HOME)
        if first == goal:
            return [first]
        before: dict[Copy, Copy | None] = {first: None}
        shell = [first]
        for _ in range(limit):
            reached = []
            for here in shell:
                i, cell = here
                for j, image, bond in self.neighbors[i]:
                    if bond == skip_bond:
                        continue
                    there = (j, add(cell, image))
                    if there in before:
                        continue
                    if there != goal and allowed is not None and not allowed(j):
                        continue
                    before[there] = here
                    if there == goal:
                        walk = [there]
                        while (back := before[walk[-1]]) is not None:
                            walk.append(back)
                        return walk[::-1]
                    reached.append(there)
            shell = reached
        return None

    def ring_bonds(self, vertices: Collection[int], limit: int) -> set[int]:
        """Return the bonds that lie on a closed ring of limited size.

        A path through the crystal that ends at another copy of its first
        atom is not a ring.

        Parameters
        ----------
        vertices : collection of int
            Vertices the rings may pass through.
        limit : int
            Largest number of vertices in a ring.

        Returns
        -------
        set of int
            Numbers of the bonds.
        """
        inside = set(vertices)
        found: set[int] = set()
        seen = set()
        for i in sorted(inside):
            for j, image, bond in self.neighbors[i]:
                if j not in inside or bond in seen:
                    continue
                seen.add(bond)
                if bond in found:
                    continue
                walk = self.shortest_path(
                    i, (j, image), limit - 1, bond, inside.__contains__
                )
                if walk is None:
                    continue
                found.add(bond)
                for (a, here), (b, there) in itertools.pairwise(walk):
                    step = subtract(there, here)
                    found.update(
                        number
                        for k, cell, number in self.neighbors[a]
                        if k == b and cell == step
                    )
        return found


class Clusters:
    """Sets of vertices that are held together, with their relative cells.

    A union-find structure in which every member knows the cell in which it
    lies relative to the first member of its set. Joining a set to a copy of
    itself makes it repeat.

    Parameters
    ----------
    n : int
        Number of vertices. Each starts as a set of its own.
    """

    def __init__(self, n: int) -> None:
        """Start with single vertices."""
        self._parent = list(range(n))
        self._cell: list[Cell] = [HOME] * n
        self._size = [1] * n
        self._lattice: list[tuple[Cell, ...]] = [()] * n

    def find(self, i: int) -> Copy:
        """Return the root of the set of ``i`` and the cell of ``i`` in it."""
        path = []
        while self._parent[i] != i:
            path.append(i)
            i = self._parent[i]
        cell = HOME
        for k in reversed(path):
            cell = add(cell, self._cell[k])
            self._parent[k], self._cell[k] = i, cell
        return i, cell

    def lattice(self, i: int) -> tuple[Cell, ...]:
        """Return the basis of the translations of the set of ``i``."""
        return self._lattice[self.find(i)[0]]

    def instance(self, i: int, cell: Cell = HOME) -> Copy:
        """Name the copy of a set that vertex ``i`` in ``cell`` belongs to.

        Returns
        -------
        (int, tuple)
            Root of the set and the cell of this copy. Two vertices belong to
            the same copy if and only if the results are equal.
        """
        root, inner = self.find(i)
        return root, reduce_cell(subtract(cell, inner), self._lattice[root])

    def join(self, i: int, j: int, image: Cell) -> bool:
        """Hold vertex ``i`` and the copy of ``j`` in ``image`` together.

        Returns
        -------
        bool
            Whether this changed anything.
        """
        (a, cell_a), (b, cell_b) = self.find(i), self.find(j)
        # Cell of the root of j relative to that of the root of i.
        shift = subtract(add(cell_a, image), cell_b)
        if a == b:
            if reduce_cell(shift, self._lattice[a]) == HOME:
                return False
            self._lattice[a] = lattice_basis([*self._lattice[a], shift])
            return True
        if self._size[a] < self._size[b]:
            a, b, shift = b, a, subtract(HOME, shift)
        self._parent[b], self._cell[b] = a, shift
        self._size[a] += self._size[b]
        self._lattice[a] = lattice_basis([*self._lattice[a], *self._lattice[b]])
        return True
