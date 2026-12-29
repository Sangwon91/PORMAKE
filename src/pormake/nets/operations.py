"""Groups of symmetry operations, and how they move the slots of a net.

:mod:`~pormake.nets.subgroups` uses them to lower the symmetry of a net, and the
assembly to turn equivalent blocks alike. The groups are finite, because operations
that differ by a lattice vector of the cell count as one.
"""

import itertools
import math
from collections.abc import Iterable, Iterator
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING, NamedTuple, TypedDict

import numpy as np
from ase.geometry import minkowski_reduce
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from .topology import Topology

# Largest mismatch, in units of the mean edge length, between a node and the
# image of another node. Published coordinates have four or five decimals.
_TOLERANCE = 2e-2
# Two operations are equally good if their errors (angstrom) differ by less.
_SAME_ERROR = 1e-6
# The vectors from a node to those of the cells around it, in cells.
_STEPS = np.array(list(itertools.product((1, 0, -1), repeat=3)))


class OperationArrays(TypedDict):
    """The arrays of :class:`Operations` by their names."""

    rotations: NDArray[np.int64]
    offsets: NDArray[np.float64]
    translations: NDArray[np.float64]


class Operations(NamedTuple):
    """A space group modulo the lattice of the unit cell.

    In fractional coordinates of the cell the operations are
    ``x -> rotations[p] @ x + offsets[p] + translations[t]`` for all ``p``
    and ``t``. The first rotation is the identity with offset zero, and the
    first translation is zero.
    """

    rotations: NDArray[np.int64]
    offsets: NDArray[np.float64]
    translations: NDArray[np.float64]

    @property
    def n_t(self) -> int:
        """Return the number of translations."""
        return len(self.translations)

    def arrays(self) -> OperationArrays:
        """Return the arrays by their names."""
        return {
            "rotations": self.rotations,
            "offsets": self.offsets,
            "translations": self.translations,
        }


IDENTITY = Operations(
    np.eye(3, dtype=int)[None], np.zeros((1, 3)), np.zeros((1, 3))
)


class NetSlots:
    """The slots of a topology in the form needed to test an operation.

    Nodes are matched by position. Edges are matched by the nodes they join
    and the lattice translation between them, never by their midpoint,
    because midpoints of different edges coincide in some nets.
    """

    def __init__(self, topology: "Topology") -> None:
        """Extract node positions and edges from ``topology``."""
        self.cell: NDArray[np.float64] = topology.atoms.cell.array
        self.n_slots = topology.n_slots
        self.nodes = np.asarray(topology.node_indices)
        self.edges = np.asarray(topology.edge_indices)
        tags: NDArray[np.int64] = topology.atoms.get_tags()
        self.node_types = tags[self.nodes]

        to_fractional = np.linalg.inv(self.cell)
        positions = topology.atoms.get_positions()[self.nodes]
        self.x: NDArray[np.float64] = positions @ to_fractional
        self.tree = cKDTree(wrap_into_cell(self.x), boxsize=1.0)

        node_number = np.empty(self.n_slots, dtype=int)
        node_number[self.nodes] = np.arange(len(self.nodes))
        ends, steps = [], []
        for e in self.edges:
            a, b = topology.neighbor_list[e]
            ends.append((a.index, b.index))
            steps.append(b.distance_vector - a.distance_vector)
        vectors = np.array(steps)
        i, j = node_number[np.array(ends)].T
        cells = vectors @ to_fractional - self.x[j] + self.x[i]
        self.edge_ends = i, j
        self.edge_cells = np.rint(cells).astype(int)
        self.edge_tags = tags[self.edges]
        rows = self._edge_rows(i, j, self.edge_cells)
        self.edge_order = np.lexsort(rows)
        self.sorted_edges = rows[:, self.edge_order]

        self.tolerance = float(
            _TOLERANCE * np.linalg.norm(vectors, axis=1).mean()
        )
        # The search in fractional coordinates only has to include all nodes
        # within the tolerance; the Cartesian distance is checked after.
        self.fractional_tolerance = self.tolerance * np.linalg.norm(
            to_fractional, 2
        )

    def _edge_rows(
        self,
        i: NDArray[np.int64],
        j: NDArray[np.int64],
        cells: NDArray[np.int64],
    ) -> NDArray[np.int64]:
        """Describe undirected edges by comparable integer columns."""
        weight = 1 << 20
        direction = cells @ np.array(
            [weight * weight, weight, 1], dtype=np.int64
        )
        flip = (i > j) | ((i == j) & (direction < 0))
        return np.vstack(
            [
                self.edge_tags,
                np.where(flip, j, i),
                np.where(flip, i, j),
                np.where(flip[:, None], -cells, cells).T,
            ]
        )

    def _match_nodes(
        self, x: NDArray[np.float64]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]] | None:
        """Find the nodes at fractional positions ``x``.

        Returns the node numbers and the difference vectors ``x - x_node``
        rounded to whole cells, or None if some position has no node.
        """
        distance, image = self.tree.query(
            wrap_into_cell(x), distance_upper_bound=self.fractional_tolerance
        )
        if not np.isfinite(distance).all():
            return None
        difference = x - self.x[image]
        cells = np.rint(difference)
        error = (difference - cells) @ self.cell
        if np.linalg.norm(error, axis=-1).max() > self.tolerance:
            return None
        return image, cells.astype(int)

    def permutation(
        self, rotation: NDArray[np.int64], offset: NDArray[np.float64]
    ) -> NDArray[np.int32] | None:
        """Return the slot that every slot is mapped to.

        Returns
        -------
        numpy.ndarray or None
            None if the operation is not a symmetry of the typed net.
        """
        match = self._match_nodes(self.x @ rotation.T + offset)
        if match is None:
            return None
        image, cells = match
        if (self.node_types[image] != self.node_types).any() or len(
            np.unique(image)
        ) != len(image):
            return None

        i, j = self.edge_ends
        moved = self.edge_cells @ rotation.T + cells[j] - cells[i]
        rows = self._edge_rows(image[i], image[j], moved)
        order = np.lexsort(rows)
        if (rows[:, order] != self.sorted_edges).any():
            return None

        permutation = np.empty(self.n_slots, dtype=np.int32)
        permutation[self.nodes] = self.nodes[image]
        permutation[self.edges[order]] = self.edges[self.edge_order]
        return permutation

    def candidate_offsets(
        self,
        rotation: NDArray[np.int64],
        anchor: int | np.integer,
        targets: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """Return offsets that may complete ``rotation`` to a symmetry.

        The offsets map node ``anchor`` onto one of ``targets``; those that
        already fail for the first few nodes are dropped.
        """
        offsets = self.x[targets] - rotation @ self.x[anchor]
        probe = self.x[:8] @ rotation.T
        distance, _ = self.tree.query(
            wrap_into_cell(probe + offsets[:, None]),
            distance_upper_bound=self.fractional_tolerance,
        )
        near: NDArray[np.float64] = offsets[np.isfinite(distance).all(axis=1)]
        return near

    def refine_offset(
        self, rotation: NDArray[np.int64], offset: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float]:
        """Average the offset over all nodes to cancel rounding errors.

        Returns
        -------
        offset : numpy.ndarray of shape (3,)
        error : float
            The largest error (angstrom) of the operation: how far a node is
            from the image of another one, or by how much it changes the length
            of a vector between cells.
        """
        x = self.x @ rotation.T + offset
        match = self._match_nodes(x)
        # The operation has already been found to be a symmetry.
        assert match is not None
        image, cells = match
        errors = x - self.x[image] - cells
        mean: NDArray[np.float64] = errors.mean(axis=0)
        distances = np.linalg.norm((errors - mean) @ self.cell, axis=1)
        before = np.linalg.norm(_STEPS @ self.cell, axis=1)
        after = np.linalg.norm(_STEPS @ rotation.T @ self.cell, axis=1)
        return offset - mean, max(
            float(distances.max()), float(np.abs(after - before).max())
        )

    def symmetry(self) -> Operations:
        """Find all operations that keep the cell and the typed net.

        In a cell that is nearly, but not quite, more symmetric than it is, some
        operations can be within the tolerance and their products beyond it.
        Drop the least accurate translations until all sums are present, then
        the least accurate rotations until all products are present.
        """
        types, counts = np.unique(self.node_types, return_counts=True)
        rarest = types[np.argmin(counts)]
        targets = np.flatnonzero(self.node_types == rarest)
        anchor = targets[0]

        identity = np.eye(3, dtype=int)
        shifts, target_images, shift_errors = [], [], []
        target_slots = self.nodes[targets]
        for offset in self.candidate_offsets(identity, anchor, targets):
            permutation = self.permutation(identity, offset)
            if permutation is not None:
                shift, error = self.refine_offset(identity, offset)
                if error > self.tolerance:
                    continue
                shift_errors.append(error)
                shifts.append(wrap_into_cell(shift))
                target_images.append(permutation[target_slots])
        translations = np.array(shifts)
        images = np.array(target_images)
        mismatch = np.array(shift_errors)
        while not _translations_are_closed(translations, len(self.nodes)):
            keep = _more_accurate(mismatch)
            translations = translations[keep]
            images = images[keep]
            mismatch = mismatch[keep]

        # Offsets that differ by a translation of the net are redundant.
        orbit = images.min(axis=0)
        targets = targets[np.unique(orbit, return_index=True)[1]]

        rotations, offsets, errors = [identity], [np.zeros(3)], [0.0]
        for rotation in lattice_rotations(self.cell, self.tolerance):
            if (rotation == identity).all():
                continue
            for offset in self.candidate_offsets(rotation, anchor, targets):
                if self.permutation(rotation, offset) is not None:
                    offset, error = self.refine_offset(rotation, offset)
                    # The average can move one node too far. A large error
                    # can also come from the cell alone, so check the nodes.
                    if (
                        error > self.tolerance
                        and self.permutation(rotation, offset) is None
                    ):
                        continue
                    rotations.append(rotation)
                    offsets.append(offset)
                    errors.append(error)
                    break
        return _best_group(
            Operations(np.array(rotations), np.array(offsets), translations),
            np.array(errors),
            len(self.nodes),
        )


def _more_accurate(errors: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Drop all tied worst fits together, always keeping the identity first."""
    keep = errors < errors.max() - _SAME_ERROR
    keep[0] = True
    return keep


def _translations_are_closed(shifts: NDArray[np.float64], nodes: int) -> bool:
    """Check that the sum of any two shifts (rows of length three) is present.

    A refined shift averages the displacements of a permutation of the
    nodes. Their positions cancel, leaving whole cells divided by the
    number of nodes. The number of shifts need not divide it yet.
    """
    if len(shifts) == 1:
        return True
    steps = np.rint(shifts * nodes).astype(np.int64) % nodes
    known = {tuple(row) for row in steps.tolist()}
    return len(known) == len(steps) and all(
        tuple(row) in known
        for shift in steps[1:]
        for row in ((steps + shift) % nodes).tolist()
    )


def _best_group(
    operations: Operations, errors: NDArray[np.float64], nodes: int
) -> Operations:
    """Leave out the operations with the largest errors until a group is left.

    The first operation has to be the identity, without an error. It is a group
    with the translations alone.
    """
    while not _is_group(operations, nodes):
        is_better = _more_accurate(errors)
        errors = errors[is_better]
        operations = Operations(
            operations.rotations[is_better],
            operations.offsets[is_better],
            operations.translations,
        )
    return operations


def _is_group(operations: Operations, nodes: int) -> bool:
    """Return whether every product of two operations is among them."""
    group = NetGroup(operations, None, ((), ()))
    try:
        _ = group.rotated
        # An offset left by two rotations is also a sum of whole cells
        # divided by the node count. Rounding straight to the translation
        # lattice could hide a missing half or third of a cell.
        steps = np.rint(group.product_shifts * nodes).astype(np.int64)
        return np.array_equal(
            steps % nodes, group.t[group.excess] * (nodes // group.modulus)
        )
    except KeyError:
        return False


def lattice_rotations(
    cell: NDArray[np.float64], tolerance: float
) -> NDArray[np.int64]:
    """Return all rotations and reflections that keep a lattice.

    Parameters
    ----------
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    tolerance : float
        How far a sum or difference of two lattice vectors may be from the
        length that it should have.

    Returns
    -------
    numpy.ndarray of int, shape (n, 3, 3)
        Matrices for fractional positions as columns, in a fixed order.
    """
    reduced, to_basis = minkowski_reduce(cell)
    basis: NDArray[np.float64] = np.asarray(reduced)
    # The images of the shortest basis have no larger coefficients than 1.
    vectors = _STEPS @ basis

    def has_length_of(
        vectors: NDArray[np.float64], wanted: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        lengths = np.linalg.norm(vectors, axis=-1)
        return np.abs(lengths - np.linalg.norm(wanted)) <= tolerance

    images = [np.flatnonzero(has_length_of(vectors, b)) for b in basis]
    triples = np.stack(np.meshgrid(*images, indexing="ij"), axis=-1)
    triples = triples.reshape(-1, 3)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for sign in (1, -1):
            fits = has_length_of(
                vectors[triples[:, i]] + sign * vectors[triples[:, j]],
                basis[i] + sign * basis[j],
            )
            triples = triples[fits]
    matrices = _STEPS[triples]
    matrices = matrices[np.abs(np.rint(np.linalg.det(matrices))) == 1]
    rotations = np.linalg.inv(to_basis) @ matrices @ to_basis
    rotations = np.rint(np.swapaxes(rotations, 1, 2)).astype(int)
    return np.unique(rotations, axis=0)[::-1]


def wrap_into_cell(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map fractional coordinates into the half-open interval [0, 1)."""
    x = x - np.floor(x)
    # A tiny negative number is rounded up to exactly 1.
    return np.where(x >= 1.0, 0.0, x)


class NotASymmetry(ValueError):
    """The operations do not map the net onto itself."""


class NetGroup:
    """The group of a net with its action on the slots.

    Element ``p * n_t + t`` is rotation ``p`` with offset ``p`` followed by
    translation ``t``.
    """

    def __init__(
        self,
        operations: Operations,
        net: NetSlots | None,
        permutations: tuple[ArrayLike, ArrayLike] | None = None,
    ) -> None:
        """Tabulate products and check that ``net`` has the symmetry.

        The check is left out if the images of the slots under the rotations
        and under the translations are known.
        """
        self.operations = operations
        self.n_p = len(operations.rotations)
        self.n_t = operations.n_t
        self.order = self.n_p * self.n_t

        if permutations is None:
            # Only who knows the images may leave out the net.
            assert net is not None
            identity = np.eye(3, dtype=int)
            permutations = (
                _permutations(net, zip(*operations[:2], strict=True)),
                _permutations(
                    net, ((identity, t) for t in operations.translations)
                ),
            )
        self._rotation_permutations: ArrayLike = permutations[0]
        self._translation_permutations: ArrayLike = permutations[1]

        # By Lagrange's theorem n_t times any translation is a whole number of
        # cells, so translations are exact integers modulo ``modulus``.
        t = np.rint(operations.translations * self.n_t).astype(int) % self.n_t
        divisor = math.gcd(self.n_t, *t.ravel().tolist())
        self.modulus = self.n_t // divisor
        self.t = t // divisor
        self._t_index = {tuple(v): i for i, v in enumerate(self.t.tolist())}

    @cached_property
    def slot_permutations(self) -> NDArray[np.integer]:
        """Return the image of every slot (column) under every element."""
        translate = np.array(self._translation_permutations)
        rotate = np.array(self._rotation_permutations)
        return translate[:, rotate].swapaxes(0, 1).reshape(self.order, -1)

    @cached_property
    def product(self) -> NDArray[np.int64]:
        """Return the multiplication table of the point group."""
        rotations = self.operations.rotations
        index = {r.tobytes(): i for i, r in enumerate(rotations)}
        products = rotations[:, None] @ rotations[None]
        return np.array([[index[r.tobytes()] for r in row] for row in products])

    @cached_property
    def product_shifts(self) -> NDArray[np.float64]:
        """Return the residual cell shifts of rotation pairs, shape (n_p, n_p, 3)."""
        rotations, offsets = self.operations.rotations, self.operations.offsets
        combined = np.einsum("pij,qj->pqi", rotations, offsets)
        combined += offsets[:, None] - offsets[self.product]
        return combined

    @cached_property
    def excess(self) -> NDArray[np.int64]:
        """Return the translation left over in each product.

        Rotation ``p`` after rotation ``q``, both with their offsets, is
        rotation ``product[p, q]`` with its offset followed by translation
        ``excess[p, q]``.
        """
        return self.translation_index(
            np.rint(self.product_shifts * self.modulus).astype(int)
        )

    @cached_property
    def rotated(self) -> NDArray[np.int64]:
        """Return ``rotated[p, t]``, translation ``t`` turned by ``p``."""
        return self.translation_index(
            np.einsum("pij,tj->pti", self.operations.rotations, self.t)
        )

    def translation_index(
        self, vectors: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """Look up translations given in units of ``1 / modulus``."""
        vectors = vectors % self.modulus
        flat = [
            self._t_index[tuple(v)] for v in vectors.reshape(-1, 3).tolist()
        ]
        return np.array(flat).reshape(vectors.shape[:-1])

    def subset(self, members: NDArray[np.int64]) -> Operations:
        """Return the operations of a subgroup given by its elements."""
        p, t = np.divmod(members, self.n_t)
        ops = self.operations
        translations = ops.translations[t[p == 0]]
        rotations, first = np.unique(p, return_index=True)
        return Operations(
            ops.rotations[rotations],
            ops.offsets[rotations] + ops.translations[t[first]],
            translations,
        )

    def subgroup(self, members: NDArray[np.int64]) -> "NetGroup":
        """Return the subgroup of some elements."""
        p = members // self.n_t
        _, first = np.unique(p, return_index=True)
        images = self.slot_permutations
        return NetGroup(
            self.subset(members),
            None,
            (images[members[first]], images[members[p == 0]]),
        )


def _permutations(
    net: NetSlots,
    operations: Iterable[tuple[NDArray[np.int64], NDArray[np.float64]]],
) -> list[NDArray[np.int32]]:
    """Return the image of every slot under some operations.

    Raises
    ------
    NotASymmetry
        If one of them does not map the net onto itself.
    """
    found = []
    for rotation, offset in operations:
        permutation = net.permutation(rotation, offset)
        if permutation is None:
            raise NotASymmetry
        found.append(permutation)
    return found


def primitive_basis(translations: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a basis (rows) of the lattice of translations and whole cells."""
    n = len(translations)
    rows = np.rint(np.vstack([np.eye(3), translations]) * n).astype(int)
    basis = []
    # Euclid's algorithm on each column leaves one row that is nonzero in it.
    for column in range(3):
        while np.count_nonzero(rows[:, column]) > 1:
            size = np.abs(rows[:, column])
            pivot = rows[np.argmin(np.where(size > 0, size, size.max() + 1))]
            keep = pivot.copy()
            rows = rows - np.outer(rows[:, column] // pivot[column], pivot)
            rows = np.vstack([keep, np.unique(rows, axis=0)])
        basis.append(rows[rows[:, column] != 0][0])
        rows = rows[rows[:, column] == 0]
    primitive: NDArray[np.float64] = np.array(basis) / n
    return primitive


def subgroups_of(
    group: NetGroup,
) -> Iterator[tuple[str, NDArray[np.int64], int]]:
    """Yield every maximal subgroup up to conjugacy.

    Yields
    ------
    kind : str
        ``"t"`` or ``"k"``.
    members : numpy.ndarray
        Sorted elements of the subgroup.
    n_conjugates : int
        Size of the conjugacy class.
    """
    translations = np.arange(group.n_t)
    for rotations, n_conjugates in _maximal_point_subgroups(group.product):
        members = np.array(rotations)[:, None] * group.n_t + translations
        yield "t", members.ravel(), n_conjugates

    for prime, characters in _maximal_sublattices(group):
        for shifts, n_conjugates in _complements(group, prime, characters):
            # Element (p, t) belongs to the subgroup if t lies in the coset of
            # the sublattice that is shifted by ``shifts[p]``.
            inside = (characters.T[None] == shifts[:, None]).all(axis=2)
            yield "k", np.flatnonzero(inside), n_conjugates


def _maximal_point_subgroups(
    product: NDArray[np.int64],
) -> list[tuple[tuple[int, ...], int]]:
    """Return the maximal subgroups of a small group and their class sizes.

    Parameters
    ----------
    product : numpy.ndarray
        Multiplication table; element 0 is the identity.

    Returns
    -------
    list of (tuple of int, int)
        One representative per conjugacy class and the size of the class.
    """
    # Groups of nets that are looked at one after the other often have the same
    # table.
    return _maximal_subgroups_of_table(product.astype(np.int8).tobytes())


@lru_cache(maxsize=256)
def _maximal_subgroups_of_table(
    table: bytes,
) -> list[tuple[tuple[int, ...], int]]:
    """Find what :func:`_maximal_point_subgroups` returns."""
    entries = np.frombuffer(table, dtype=np.int8)
    n = math.isqrt(len(entries))
    product = entries.reshape(n, n)

    def generate(elements: NDArray[np.int64]) -> tuple[int, ...]:
        while True:
            is_reached = np.zeros(n, dtype=bool)
            is_reached[product[elements[:, None], elements]] = True
            closed = np.flatnonzero(is_reached)
            if len(closed) == len(elements):
                return tuple(closed.tolist())
            elements = closed

    cyclic = {generate(np.array([0, g])) for g in range(n)}
    subgroups, new = set(cyclic), set(cyclic)
    while new:
        # Distinct unions are far fewer than pairs of subgroups.
        unions = {
            tuple(sorted({*a, *b})) for a in new for b in cyclic
        } - subgroups
        new = {generate(np.array(u)) for u in unions} - subgroups
        subgroups |= new

    proper = [frozenset(s) for s in subgroups if len(s) < n]
    maximal = [s for s in proper if not any(s < other for other in proper)]

    inverse = np.argmin(product, axis=1)
    classes = {}
    for s in maximal:
        conjugates = {
            tuple(sorted(product[product[g, list(s)], inverse[g]].tolist()))
            for g in range(n)
        }
        classes[min(conjugates)] = len(conjugates)
    return sorted(classes.items())


def _maximal_sublattices(
    group: NetGroup,
) -> Iterator[tuple[int, NDArray[np.int64]]]:
    """Yield the maximal sublattices that the point group keeps.

    A sublattice of index ``p**d`` is the common kernel of ``d`` characters,
    i.e. homomorphisms from the translations to the integers modulo ``p``. It
    is invariant if the point group maps the span of its characters onto
    itself, and maximal if that span has no smaller invariant part.

    Yields
    ------
    prime : int
        The prime ``p``.
    characters : numpy.ndarray
        ``d`` independent characters (rows) evaluated for every translation.
    """
    translations = group.operations.translations
    to_primitive = np.linalg.inv(primitive_basis(translations))
    coordinates = np.rint(translations @ to_primitive).astype(int)
    cell = np.rint(to_primitive).astype(int)

    for prime in _prime_factors(group.modulus):
        # Any three values for the primitive vectors define a character, if
        # it vanishes for the vectors of the unit cell.
        values = _null_space(*_row_reduce(cell, prime), prime)
        factors = itertools.product(range(prime), repeat=len(values))
        all_characters = np.unique(
            np.array(list(factors)) @ values @ coordinates.T % prime, axis=0
        )
        spans: dict[bytes, NDArray[np.int64]] = {}
        for character in all_characters[all_characters.any(axis=1)]:
            span, _ = _row_reduce(character[group.rotated], prime)
            spans[span.tobytes()] = span
        minimal: list[NDArray[np.int64]] = []
        for span in sorted(spans.values(), key=len):
            if not any(
                len(_row_reduce(np.vstack([span, small]), prime)[0])
                == len(span)
                for small in minimal
            ):
                minimal.append(span)
        for span in minimal:
            yield prime, span


def _complements(
    group: NetGroup, prime: int, characters: NDArray[np.int64]
) -> list[tuple[NDArray[np.int64], int]]:
    """Return the subgroups with all rotations and a given sublattice.

    Such a subgroup combines each rotation ``p`` with one coset ``v[p]`` of
    the sublattice. It is closed under products if and only if
    ``v[pq] = v[p] + p v[q] + excess[p, q]``, which is linear in ``v``.
    Two solutions are conjugate if and only if they differ by a shift of the
    origin by a translation ``u``, i.e. by ``v[p] = u - p u``.

    Returns
    -------
    list of (numpy.ndarray, int)
        ``v`` as an array of shape (rotations, characters) for one
        representative per conjugacy class, and the size of the class.
    """
    n_p, d = group.n_p, len(characters)
    # The characters are in reduced form, so translation ``pivots[i]`` has the
    # i-th unit vector as its coordinates.
    first = np.argmax(characters != 0, axis=1)
    action = characters[:, group.rotated[:, first]].swapaxes(0, 1)
    excess = np.moveaxis(characters[:, group.excess], 0, -1)

    unit = np.eye(d, dtype=int)
    equations = []
    # Closure under multiplication by generators implies closure.
    for q in _generators(group.product):
        block = np.zeros((n_p, d, n_p * d + 1), dtype=int)
        for p in range(n_p):
            pq = group.product[p, q]
            block[p, :, d * pq : d * pq + d] += unit
            block[p, :, d * p : d * p + d] -= unit
            block[p, :, d * q : d * q + d] -= action[p]
            block[p, :, -1] = excess[p, q]
        equations.append(block.reshape(-1, n_p * d + 1))
    if not equations:
        return [(np.zeros((n_p, d), dtype=int), 1)]

    reduced, pivots = _row_reduce(np.vstack(equations), prime)
    if pivots[-1] == n_p * d:
        return []  # No solution: the group does not split over the lattice.

    particular = np.zeros(n_p * d, dtype=int)
    particular[pivots] = reduced[:, -1]
    kernel = _null_space(reduced[:, :-1], pivots, prime)

    origin_shifts = (unit - action).transpose(2, 0, 1).reshape(d, -1)
    shifts, _ = _row_reduce(origin_shifts, prime)
    n_conjugates = prime ** len(shifts)

    # Directions of the solution space that no origin shift can reach.
    distinct, span = [], shifts
    for solution in kernel:
        larger, _ = _row_reduce(np.vstack([span, solution]), prime)
        if len(larger) > len(span):
            distinct.append(solution)
            span = larger
    result = []
    for factors in itertools.product(range(prime), repeat=len(distinct)):
        v = particular.copy()
        for factor, solution in zip(factors, distinct, strict=True):
            v += factor * solution
        result.append(((v % prime).reshape(n_p, d), n_conjugates))
    return result


def _generators(product: NDArray[np.int64]) -> list[int]:
    """Return a small set of elements that generates the whole group."""
    generators, generated = [], np.array([0])
    for g in range(len(product)):
        if g in generated:
            continue
        generators.append(g)
        generated = np.append(generated, g)
        while True:
            closed = np.unique(product[np.ix_(generated, generated)])
            if len(closed) == len(generated):
                break
            generated = closed
    return generators


def _prime_factors(n: int) -> list[int]:
    """Return the distinct prime factors of ``n``."""
    return [
        p
        for p in range(2, n + 1)
        if n % p == 0 and all(p % q for q in range(2, p))
    ]


def _row_reduce(
    matrix: NDArray[np.int64], prime: int
) -> tuple[NDArray[np.int64], list[int]]:
    """Bring a matrix to reduced row echelon form modulo a prime.

    Returns
    -------
    reduced : numpy.ndarray
        The nonzero rows, a canonical basis of the row space.
    pivots : list of int
        Column of the leading 1 of each row.
    """
    matrix = np.unique(matrix % prime, axis=0)
    pivots: list[int] = []
    for column in range(matrix.shape[1]):
        row = len(pivots)
        if row == len(matrix):
            break
        candidates = np.flatnonzero(matrix[row:, column])
        if len(candidates) == 0:
            continue
        pivot = row + candidates[0]
        matrix[[row, pivot]] = matrix[[pivot, row]]
        matrix[row] = matrix[row] * pow(int(matrix[row, column]), -1, prime)
        factors = matrix[:, column].copy()
        factors[row] = 0
        matrix = (matrix - np.outer(factors, matrix[row])) % prime
        pivots.append(column)
    return matrix[: len(pivots)], pivots


def _null_space(
    reduced: NDArray[np.int64], pivots: list[int], prime: int
) -> NDArray[np.int64]:
    """Return a basis (rows) of the vectors that a reduced matrix maps to 0."""
    n = reduced.shape[1]
    free = [c for c in range(n) if c not in set(pivots)]
    basis = np.zeros((len(free), n), dtype=int)
    basis[np.arange(len(free)), free] = 1
    basis[:, pivots] = -reduced[:, free].T % prime
    return basis
