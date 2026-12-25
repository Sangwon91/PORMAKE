"""Lower the symmetry of a net so that more blocks can be chosen freely.

A net has one node type (or edge type) per set of slots that its space
group maps onto each other, and a building block is assigned per type. In
``pcu`` every node is equivalent, so every node gets the same block, although
MOF-5 needs its nodes to alternate between two orientations. Removing some
symmetry operations makes slots that were equivalent independent, and each
independent set becomes a type of its own.

This module removes operations one *maximal subgroup* at a time, i.e. by the
smallest possible steps, as in the group-subgroup tables of International
Tables A1. Repeating the step gives a ladder that ends in P1, where every
slot is its own type:

>>> net = database.get_topology("pcu") * 2  # Pm-3m, 8 nodes per cell
>>> for r in maximal_subgroups(net):
...     print(r)
Fm-3m (k, index 2): 2 node types, 1 edge type
...
>>> checkerboard = lower_symmetry(net, maximal_subgroups(net)[0])
>>> builder.build_by_type(checkerboard, {0: block_a, 1: block_b})

Only patterns that repeat with the unit cell of the topology can be described,
so take a supercell first (``net * 2``) to let neighbouring cells differ.

A subgroup does not always split a set of slots: ``P432`` maps the nodes and
edges of ``pcu`` onto each other just as ``Pm-3m`` does. Such a step is listed
because further steps start from it, but it changes no type; see
:attr:`SymmetryReduction.splits`.

Edges split too. Where edges of different symmetry join the same two node
types, name them by their symmetry class instead, a negative number: that of
edge slot ``i`` is ``topology.node_types[i]``.

>>> layered = lower_symmetry(net, reduction)  # e.g. pcu to P4/mmm
>>> builder.build_by_type(layered, {0: node_block}, {-2: linker})

``topology.describe(symmetry_edge_type=True)`` lists the classes.

Notes
-----
The symmetry group is handled modulo the lattice of the unit cell, which makes
it finite: ``n_p`` point operations times ``n_t`` translations (centring
translations, and the lost primitive translations in a supercell). By
Hermann's theorem a maximal subgroup keeps either

* all translations (*translationengleiche*, ``t``) and loses point operations:
  these are the maximal subgroups of the point group, found by exhaustive
  search (at most 48 elements); or
* all point operations (*klassengleiche*, ``k``) and loses translations: the
  translations kept form a maximal sublattice invariant under the point group,
  and the subgroups with that sublattice are the solutions of a linear system
  over the integers modulo a prime.

Both searches are complete, so :func:`maximal_subgroups` returns *every*
maximal subgroup that contains the lattice of the cell, one representative per
conjugacy class.
"""

import itertools
import math
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import NamedTuple

import numpy as np
from ase.geometry import minkowski_reduce
from scipy.spatial import cKDTree

# Largest mismatch, in units of the mean edge length, between a node and the
# image of another node. Published coordinates have four or five decimals.
_TOLERANCE = 2e-2

# Key in ``atoms.info`` under which a lowered net stores its symmetry group.
_INFO_KEY = "symmetry_operations"


@dataclass(frozen=True)
class SymmetryReduction:
    """One step down in symmetry, from a net to a maximal subgroup.

    Attributes
    ----------
    space_group : str
        Symbol of the subgroup in its standard setting, e.g. ``"P4/mmm"``.
    space_group_number : int
        Number of the subgroup in International Tables.
    index : int
        How many times fewer operations the subgroup has.
    kind : str
        ``"t"`` if the translations are kept, ``"k"`` if the point
        operations are kept.
    n_conjugates : int
        Number of subgroups equivalent to this one by symmetry of the net
        (e.g. 3 for the choice of a tetragonal axis in a cubic net). They
        give the same pattern in another orientation, so only one is listed.
    node_types : tuple of int
        New type of every node slot, in the order of
        ``topology.node_indices``.
    edge_types : tuple of int
        New symmetry class (negative) of every edge slot, in the order of
        ``topology.edge_indices``.
    splits : bool
        Whether the step creates any new node or edge type.
    operations : dict of str to numpy.ndarray
        The subgroup itself, relative to the cell of the topology. Kept for
        :func:`lower_symmetry`.
    """

    space_group: str
    space_group_number: int
    index: int
    kind: str
    n_conjugates: int
    node_types: tuple[int, ...]
    edge_types: tuple[int, ...]
    splits: bool
    operations: dict[str, np.ndarray] = field(repr=False, compare=False)

    def __str__(self):
        """Return a one-line summary, e.g. to list the options."""
        n = len(set(self.node_types))
        e = len(set(self.edge_types))
        return (
            f"{self.space_group} ({self.kind}, index {self.index}): "
            f"{n} node type{'s' * (n != 1)}, {e} edge type{'s' * (e != 1)}"
        )


def maximal_subgroups(topology):
    """List the smallest possible steps down in symmetry.

    Starts from the group stored by :func:`lower_symmetry` or, for a net that
    was never lowered, from all symmetry operations that keep the cell, the
    connectivity and the slot types.

    Parameters
    ----------
    topology : Topology
        Net to lower. Take a supercell first to allow longer repeats. If the
        supercell is less symmetric than the net (``pcu * (2, 1, 1)`` is
        tetragonal), the operations it breaks are already lost, and each
        step contains the splitting this causes.

    Returns
    -------
    list of SymmetryReduction
        One entry per conjugacy class of maximal subgroups; steps that split
        slots come first, then by increasing index. Empty if no symmetry
        is left.
    """
    net = _Net(topology)
    group = _current_group(topology, net)

    reductions = []
    for kind, members, n_conjugates in _maximal_subgroups(group):
        operations = group.subset(members)
        node_types, edge_types = _split_types(topology, group, members)
        name, number = _space_group(topology.atoms.cell.array, operations)
        n_old = len(set(topology.atoms.get_tags()))
        n_new = len(set(node_types)) + len(set(edge_types))
        reductions.append(
            SymmetryReduction(
                space_group=name,
                space_group_number=number,
                index=group.order // len(members),
                kind=kind,
                n_conjugates=n_conjugates,
                node_types=node_types,
                edge_types=edge_types,
                splits=n_new > n_old,
                operations=operations._asdict(),
            )
        )

    reductions.sort(
        key=lambda r: (not r.splits, r.index, -r.space_group_number)
    )
    return reductions


def lower_symmetry(topology, reduction):
    """Return the net with the slot types of a lower symmetry.

    Slots, their order, positions and neighbours stay as they are; only the
    types and the space-group symbol change. The result remembers its
    symmetry group (in ``atoms.info``), so the function can be applied again
    to a reduction of the result.

    Parameters
    ----------
    topology : Topology
        The net that was given to :func:`maximal_subgroups`. Not modified.
    reduction : SymmetryReduction
        One of the steps returned for it.

    Returns
    -------
    Topology
        The lowered net.

    Raises
    ------
    ValueError
        If the reduction was computed for a different net.
    """
    tags = np.empty(topology.n_slots, dtype=int)
    n_types = (len(reduction.node_types), len(reduction.edge_types))
    if n_types != (topology.n_nodes, topology.n_edges):
        raise ValueError(
            f"The reduction to {reduction.space_group} belongs to a net with "
            f"{n_types[0]} nodes and {n_types[1]} edges, but {topology.name} "
            f"has {topology.n_nodes} and {topology.n_edges}."
        )
    tags[topology.node_indices] = reduction.node_types
    tags[topology.edge_indices] = reduction.edge_types

    old_type_of = dict(zip(tags, topology.atoms.get_tags(), strict=True))
    if any(
        old_type_of[new] != old
        for new, old in zip(tags, topology.atoms.get_tags(), strict=True)
    ):
        raise ValueError(
            f"The reduction to {reduction.space_group} merges slots that have "
            f"different types in {topology.name}. Use a reduction computed "
            "for this very topology."
        )
    # The same types can belong to several groups, so they do not tell all.
    if not _is_subgroup(
        _Operations(**reduction.operations),
        _current_group(topology, _Net(topology)).operations,
    ):
        raise ValueError(
            f"{reduction.space_group} is not a subgroup of "
            f"{topology.spacegroup}, the current symmetry of {topology.name}. "
            "Use a reduction computed for this very topology."
        )
    return _with_types(
        topology, tags, reduction.space_group, reduction.operations
    )


def to_p1(topology):
    """Return the net without symmetry, where every slot is its own type.

    Parameters
    ----------
    topology : Topology
        Any net. Not modified.

    Returns
    -------
    Topology
        The same net in P1. Nodes are numbered 0, 1, ... and edges -1,
        -2, ..., grouped by their former types.
    """
    slots = np.arange(topology.n_slots)
    node_types, edge_types = _refine_types(topology, slots)
    tags = np.empty(topology.n_slots, dtype=int)
    tags[topology.node_indices] = node_types
    tags[topology.edge_indices] = edge_types
    return _with_types(topology, tags, "P1", _IDENTITY._asdict())


def _with_types(topology, tags, space_group, operations):
    """Copy a net and give the copy new tags and a new symmetry group."""
    lowered = topology.copy()
    lowered.atoms.set_tags(tags)
    lowered.atoms.info["spacegroup"] = space_group
    # ``atoms.info`` is the one place that Topology.copy, pickling and
    # supercells all carry along. The cell tells later whether the operations
    # still refer to the current axes.
    lowered.atoms.info[_INFO_KEY] = {
        "cell": lowered.atoms.cell.array.copy(),
        "n_slots": lowered.n_slots,
        **{name: value.copy() for name, value in operations.items()},
    }
    lowered.spacegroup = space_group
    lowered.calculate_properties()
    return lowered


def _split_types(topology, group, members):
    """Return the types that a subgroup gives to nodes and to edges."""
    # The images of a slot under a group are its orbit, so the smallest image
    # is a label shared by exactly the equivalent slots.
    return _refine_types(topology, group.slot_permutations[members].min(axis=0))


def _refine_types(topology, labels):
    """Number the classes of slots that share both old type and label.

    Classes are numbered in the order of the old types and then of their
    first slot, so types keep their order when they split.
    """
    tags = topology.atoms.get_tags()

    def number(slots, old_types):
        first = {}
        for slot, old in zip(slots, old_types, strict=True):
            first.setdefault((old, labels[slot]), slot)
        order = sorted(first, key=lambda key: (key[0], first[key]))
        rank = {key: i for i, key in enumerate(order)}
        return [
            rank[old, labels[slot]]
            for slot, old in zip(slots, old_types, strict=True)
        ]

    nodes, edges = topology.node_indices, topology.edge_indices
    node_types = tuple(number(nodes, tags[nodes]))
    edge_types = tuple(-1 - i for i in number(edges, -tags[edges]))
    return node_types, edge_types


def _space_group(cell, operations):
    """Return the symbol and number of the group with these operations.

    The type is derived from the operations themselves. Analysing the typed
    net instead would report a supergroup whenever slots happen to be more
    symmetric than the subgroup.
    """
    # Nothing else needs spglib, which does not exist for web browsers (Pyodide).
    import spglib

    # One operation per rotation is left in the primitive cell. In a supercell
    # with many translations spglib can fail to reduce them itself.
    basis = _primitive_basis(operations.translations)
    to_primitive = np.linalg.inv(basis.T)
    found = spglib.get_spacegroup_type_from_symmetry(
        np.rint(to_primitive @ operations.rotations @ basis.T).astype(int),
        operations.offsets @ to_primitive.T,
        lattice=basis @ cell,
        symprec=_TOLERANCE,
    )
    if found is None:
        raise RuntimeError("spglib does not recognise the symmetry group.")
    # The net databases write P63/mmc where spglib writes P6_3/mmc.
    return found.international_short.replace("_", ""), found.number


def _primitive_basis(translations):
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
    return np.array(basis) / n


# --- Symmetry operations acting on the slots of a net -----------------------


class _Operations(NamedTuple):
    """A space group modulo the lattice of the unit cell.

    In fractional coordinates of the cell the operations are
    ``x -> rotations[p] @ x + offsets[p] + translations[t]`` for all ``p``
    and ``t``. The first rotation is the identity with offset zero, and the
    first translation is zero.
    """

    rotations: np.ndarray
    offsets: np.ndarray
    translations: np.ndarray

    @property
    def n_t(self):
        """Return the number of translations."""
        return len(self.translations)


def _is_subgroup(operations, group):
    """Return whether a group contains all operations of another."""
    index = {r.tobytes(): i for i, r in enumerate(group.rotations)}
    found = [index.get(r.tobytes()) for r in operations.rotations]
    if None in found:
        return False
    shifts = np.vstack(
        [operations.offsets - group.offsets[found], operations.translations]
    )
    differences = shifts[:, None] - group.translations
    differences -= np.rint(differences)
    # Both come from the same positions, so only rounding errors differ.
    return bool((np.abs(differences).max(axis=2).min(axis=1) < 1e-6).all())


_IDENTITY = _Operations(
    np.eye(3, dtype=int)[None], np.zeros((1, 3)), np.zeros((1, 3))
)


class _Net:
    """The slots of a topology in the form needed to test an operation.

    Nodes are matched by position. Edges are matched by the nodes they join
    and the lattice translation between them, never by their midpoint,
    because midpoints of different edges coincide in some nets.
    """

    def __init__(self, topology):
        """Extract node positions and edges from ``topology``."""
        self.cell = topology.atoms.cell.array
        self.n_slots = topology.n_slots
        self.nodes = np.asarray(topology.node_indices)
        self.edges = np.asarray(topology.edge_indices)
        tags = topology.atoms.get_tags()
        self.node_types = tags[self.nodes]

        to_fractional = np.linalg.inv(self.cell)
        positions = topology.atoms.get_positions()[self.nodes]
        self.x = positions @ to_fractional
        self.tree = cKDTree(_wrap(self.x), boxsize=1.0)

        node_number = np.empty(self.n_slots, dtype=int)
        node_number[self.nodes] = np.arange(len(self.nodes))
        ends, vectors = [], []
        for e in self.edges:
            a, b = topology.neighbor_list[e]
            ends.append((a.index, b.index))
            vectors.append(b.distance_vector - a.distance_vector)
        vectors = np.array(vectors)
        i, j = node_number[np.array(ends)].T
        cells = vectors @ to_fractional - self.x[j] + self.x[i]
        self.edge_ends = i, j
        self.edge_cells = np.rint(cells).astype(int)
        self.edge_tags = tags[self.edges]
        rows = self._edge_rows(i, j, self.edge_cells)
        self.edge_order = np.lexsort(rows)
        self.sorted_edges = rows[:, self.edge_order]

        self.tolerance = _TOLERANCE * np.linalg.norm(vectors, axis=1).mean()
        # The search in fractional coordinates only has to include all nodes
        # within the tolerance; the Cartesian distance is checked after.
        self.fractional_tolerance = self.tolerance * np.linalg.norm(
            to_fractional, 2
        )

    def _edge_rows(self, i, j, cells):
        """Describe undirected edges by comparable integer columns."""
        weight = 1 << 20
        direction = cells @ np.array([weight * weight, weight, 1])
        flip = (i > j) | ((i == j) & (direction < 0))
        return np.vstack(
            [
                self.edge_tags,
                np.where(flip, j, i),
                np.where(flip, i, j),
                np.where(flip[:, None], -cells, cells).T,
            ]
        )

    def _match_nodes(self, x):
        """Find the nodes at fractional positions ``x``.

        Returns the node numbers and the difference vectors ``x - x_node``
        rounded to whole cells, or None if some position has no node.
        """
        distance, image = self.tree.query(
            _wrap(x), distance_upper_bound=self.fractional_tolerance
        )
        if not np.isfinite(distance).all():
            return None
        difference = x - self.x[image]
        cells = np.rint(difference)
        error = (difference - cells) @ self.cell
        if np.linalg.norm(error, axis=-1).max() > self.tolerance:
            return None
        return image, cells.astype(int)

    def permutation(self, rotation, offset):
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

    def candidate_offsets(self, rotation, anchor, targets):
        """Return offsets that may complete ``rotation`` to a symmetry.

        The offsets map node ``anchor`` onto one of ``targets``; those that
        already fail for the first few nodes are dropped.
        """
        offsets = self.x[targets] - rotation @ self.x[anchor]
        probe = self.x[:8] @ rotation.T
        distance, _ = self.tree.query(
            _wrap(probe + offsets[:, None]),
            distance_upper_bound=self.fractional_tolerance,
        )
        return offsets[np.isfinite(distance).all(axis=1)]

    def refine_offset(self, rotation, offset):
        """Average the offset over all nodes to cancel rounding errors."""
        x = self.x @ rotation.T + offset
        image, cells = self._match_nodes(x)
        return offset - (x - self.x[image] - cells).mean(axis=0)

    def symmetry(self):
        """Find all operations that keep the cell and the typed net."""
        types, counts = np.unique(self.node_types, return_counts=True)
        rarest = types[np.argmin(counts)]
        targets = np.flatnonzero(self.node_types == rarest)
        anchor = targets[0]

        identity = np.eye(3, dtype=int)
        translations, permutations = [], []
        for offset in self.candidate_offsets(identity, anchor, targets):
            permutation = self.permutation(identity, offset)
            if permutation is not None:
                translations.append(_wrap(self.refine_offset(identity, offset)))
                permutations.append(permutation)
        translations = np.array(translations)

        # Offsets that differ by a translation of the net are redundant.
        orbit = np.array(permutations)[:, self.nodes[targets]].min(axis=0)
        targets = targets[np.unique(orbit, return_index=True)[1]]

        rotations, offsets = [identity], [np.zeros(3)]
        for rotation in _lattice_rotations(self.cell, self.tolerance):
            if (rotation == identity).all():
                continue
            for offset in self.candidate_offsets(rotation, anchor, targets):
                if self.permutation(rotation, offset) is not None:
                    rotations.append(rotation)
                    offsets.append(self.refine_offset(rotation, offset))
                    break
        return _Operations(np.array(rotations), np.array(offsets), translations)


def _lattice_rotations(cell, tolerance):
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
    basis, to_basis = minkowski_reduce(cell)
    # The images of the shortest basis have no larger coefficients than 1.
    steps = np.array(list(itertools.product((1, 0, -1), repeat=3)))
    vectors = steps @ basis

    def has_length_of(vectors, wanted):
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
    images = steps[triples]
    images = images[np.abs(np.rint(np.linalg.det(images))) == 1]
    rotations = np.linalg.inv(to_basis) @ images @ to_basis
    rotations = np.rint(np.swapaxes(rotations, 1, 2)).astype(int)
    return np.unique(rotations, axis=0)[::-1]


def _wrap(x):
    """Map fractional coordinates into the half-open interval [0, 1)."""
    x = x - np.floor(x)
    # A tiny negative number is rounded up to exactly 1.
    return np.where(x >= 1.0, 0.0, x)


def _current_group(topology, net):
    """Return the stored group of a lowered net, or else find the group."""
    stored = topology.atoms.info.get(_INFO_KEY)
    if stored is not None:
        operations = _for_current_cell(stored, net)
        if operations is not None:
            try:
                return _Group(operations, net)
            except _NotASymmetry:
                # The types or positions were edited after lowering.
                pass
    return _Group(net.symmetry(), net)


def _for_current_cell(stored, net):
    """Express stored operations in the cell of ``net``.

    Returns None unless that is the cell they were stored for or a supercell
    of it along the same axes. Operations that do not keep the
    supercell are left out; the translations that it no longer contains are
    added.
    """
    operations = _Operations(
        stored["rotations"], stored["offsets"], stored["translations"]
    )
    multiple = net.cell @ np.linalg.inv(stored["cell"])
    m = np.rint(np.diag(multiple))
    if not np.allclose(multiple, np.diag(m), atol=1e-6):
        return None  # The axes were changed, e.g. scaled to building blocks.
    if (m < 1).any() or stored["n_slots"] * m.prod() != net.n_slots:
        return None  # Scaled by a whole number, but not repeated.

    rotations = operations.rotations * m / m[:, None]
    keep = (rotations == np.rint(rotations)).all(axis=(1, 2))
    lost = np.array(list(itertools.product(*(range(int(k)) for k in m))))
    translations = (operations.translations + lost[:, None]).reshape(-1, 3)
    return _Operations(
        rotations[keep].astype(int),
        operations.offsets[keep] / m,
        translations / m,
    )


# --- Finite group arithmetic ------------------------------------------------


class _NotASymmetry(ValueError):
    """The operations do not map the net onto itself."""


class _Group:
    """The group of a net with its action on the slots.

    Element ``p * n_t + t`` is rotation ``p`` with offset ``p`` followed by
    translation ``t``.
    """

    def __init__(self, operations, net, permutations=None):
        """Tabulate products and check that ``net`` has the symmetry.

        The check is left out if the images of the slots under the rotations
        and under the translations are known.
        """
        self.operations = operations
        self.n_p = len(operations.rotations)
        self.n_t = operations.n_t
        self.order = self.n_p * self.n_t

        if permutations is None:
            identity = np.eye(3, dtype=int)
            permutations = (
                [
                    net.permutation(r, o)
                    for r, o in zip(
                        operations.rotations, operations.offsets, strict=True
                    )
                ],
                [net.permutation(identity, t) for t in operations.translations],
            )
            if any(p is None for p in itertools.chain(*permutations)):
                raise _NotASymmetry
        self._rotation_permutations, self._translation_permutations = (
            permutations
        )

        # By Lagrange's theorem n_t times any translation is a whole number of
        # cells, so translations are exact integers modulo ``modulus``.
        t = np.rint(operations.translations * self.n_t).astype(int) % self.n_t
        divisor = math.gcd(self.n_t, *t.ravel().tolist())
        self.modulus = self.n_t // divisor
        self.t = t // divisor
        self._t_index = {tuple(v): i for i, v in enumerate(self.t.tolist())}

    @cached_property
    def slot_permutations(self):
        """Return the image of every slot (column) under every element."""
        translate = np.array(self._translation_permutations)
        rotate = np.array(self._rotation_permutations)
        return translate[:, rotate].swapaxes(0, 1).reshape(self.order, -1)

    @cached_property
    def product(self):
        """Return the multiplication table of the point group."""
        rotations = self.operations.rotations
        index = {r.tobytes(): i for i, r in enumerate(rotations)}
        products = rotations[:, None] @ rotations[None]
        return np.array([[index[r.tobytes()] for r in row] for row in products])

    @cached_property
    def excess(self):
        """Return the translation left over in each product.

        Rotation ``p`` after rotation ``q``, both with their offsets, is
        rotation ``product[p, q]`` with its offset followed by translation
        ``excess[p, q]``.
        """
        rotations, offsets = self.operations.rotations, self.operations.offsets
        combined = np.einsum("pij,qj->pqi", rotations, offsets)
        combined += offsets[:, None] - offsets[self.product]
        return self.translation_index(
            np.rint(combined * self.modulus).astype(int)
        )

    @cached_property
    def rotated(self):
        """Return ``rotated[p, t]``, translation ``t`` turned by ``p``."""
        return self.translation_index(
            np.einsum("pij,tj->pti", self.operations.rotations, self.t)
        )

    def translation_index(self, vectors):
        """Look up translations given in units of ``1 / modulus``."""
        vectors = vectors % self.modulus
        flat = [
            self._t_index[tuple(v)] for v in vectors.reshape(-1, 3).tolist()
        ]
        return np.array(flat).reshape(vectors.shape[:-1])

    def subset(self, members):
        """Return the operations of a subgroup given by its elements."""
        p, t = np.divmod(members, self.n_t)
        ops = self.operations
        translations = ops.translations[t[p == 0]]
        rotations, first = np.unique(p, return_index=True)
        return _Operations(
            ops.rotations[rotations],
            ops.offsets[rotations] + ops.translations[t[first]],
            translations,
        )

    def subgroup(self, members):
        """Return the subgroup of some elements."""
        p = members // self.n_t
        _, first = np.unique(p, return_index=True)
        images = self.slot_permutations
        return _Group(
            self.subset(members),
            None,
            (images[members[first]], images[members[p == 0]]),
        )


def _maximal_subgroups(group):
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


def _maximal_point_subgroups(product):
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
def _maximal_subgroups_of_table(table):
    """Find what :func:`_maximal_point_subgroups` returns."""
    product = np.frombuffer(table, dtype=np.int8)
    n = math.isqrt(len(product))
    product = product.reshape(n, n)

    def generate(elements):
        while True:
            closed = np.zeros(n, dtype=bool)
            closed[product[elements[:, None], elements]] = True
            closed = np.flatnonzero(closed)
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


def _maximal_sublattices(group):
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
    to_primitive = np.linalg.inv(_primitive_basis(translations))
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
        spans = {}
        for character in all_characters[all_characters.any(axis=1)]:
            span, _ = _row_reduce(character[group.rotated], prime)
            spans[span.tobytes()] = span
        spans = sorted(spans.values(), key=len)
        minimal = []
        for span in spans:
            if not any(
                len(_row_reduce(np.vstack([span, small]), prime)[0])
                == len(span)
                for small in minimal
            ):
                minimal.append(span)
        for span in minimal:
            yield prime, span


def _complements(group, prime, characters):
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
    pivots = np.argmax(characters != 0, axis=1)
    action = characters[:, group.rotated[:, pivots]].swapaxes(0, 1)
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


def _generators(product):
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


def _prime_factors(n):
    """Return the distinct prime factors of ``n``."""
    return [
        p
        for p in range(2, n + 1)
        if n % p == 0 and all(p % q for q in range(2, p))
    ]


def _row_reduce(matrix, prime):
    """Bring a matrix to reduced row echelon form modulo a prime.

    Returns
    -------
    reduced : numpy.ndarray
        The nonzero rows, a canonical basis of the row space.
    pivots : list of int
        Column of the leading 1 of each row.
    """
    matrix = np.unique(matrix % prime, axis=0)
    pivots = []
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


def _null_space(reduced, pivots, prime):
    """Return a basis (rows) of the vectors that a reduced matrix maps to 0."""
    n = reduced.shape[1]
    free = [c for c in range(n) if c not in set(pivots)]
    basis = np.zeros((len(free), n), dtype=int)
    basis[np.arange(len(free)), free] = 1
    basis[:, pivots] = -reduced[:, free].T % prime
    return basis
