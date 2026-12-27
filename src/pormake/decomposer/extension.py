"""The net of the points of extension.

Frameworks with rods are usually named by the places at which their ligands leave the
clusters and rods, and not by the clusters themselves. These **points of
extension** are

* the carbon atom of a carboxylate, the phosphorus atom of a phosphonate, and in
  general the seat or the middle of the donors by which one group holds one cluster,
* a whole group that holds several clusters by one donor each, such as an imidazolate,
* a single donor like that of pyridine, but not if it only completes the chelate ring of
  a group with more donors (the phenolate of MOF-74).

Ligands join their points, and where they branch there is a vertex, too. The points of
one cluster or rod are joined like the corners of a polyhedron: two of them are
neighbors unless a third one lies between them. This keeps every cluster in one piece,
gives an octahedron for MOF-5 and a cuboctahedron for UiO-66, and a helix, a ladder or
a row of tetrahedra for rods.

The metal atoms are no vertices, so there are no blocks that belong to such a net.
"""

import itertools
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import override

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from ..database import Database
from ..database.net_identity import NetIdentity, identify
from ..nets.periodic_graph import PeriodicGraph
from ..platform.ase_values import cell_of
from .crystal import Crystal
from .cutting import find_cuts
from .errors import DecompositionError
from .framework_net import NamedNet
from .graph import (
    HOME,
    Bond,
    Cell,
    Clusters,
    Copy,
    Piece,
    add,
    copies_per_cell,
    subtract,
)
from .ligands import Fragment, Framework
from .network import complete_basis

# A third point lies between two others if it is closer to both than they are to each
# other, and if the way over it is less than this many times as long. The rods and
# clusters whose nets are in print need 1.60 to 1.68.
_DETOUR = 1.64

# Points closer than this are the same one (angstrom).
_SAME_PLACE = 1e-3

# Points of a cluster and its images that are compared at once.
_MAX_POINTS = 2000


@dataclass(eq=False)
class ExtensionNet(NamedNet):
    """The net of the points of extension of one framework.

    Attributes
    ----------
    graph : PeriodicGraph or None
        Vertices and edges, at most one edge between two vertices.
    cell : numpy.ndarray of shape (3, 3)
        Cell of the framework.
    positions : numpy.ndarray of shape (n, 3)
        Fractional coordinates of the vertices.
    atoms : list of tuple of int
        Indices of the donor atoms at every point of extension, and of the atoms
        of every branch point.
    is_point : list of bool
        Whether a vertex is a point of extension (``True``) or a branch point
        (``False``).
    rank : int
        Number of directions in which the framework repeats.
    copies : int
        Number of separate copies of this framework that the lattice
        translations of the crystal generate.
    database : Database
        Known nets.
    """

    graph: PeriodicGraph | None
    cell: NDArray[np.float64]
    positions: NDArray[np.float64]
    atoms: list[tuple[int, ...]]
    is_point: list[bool]
    rank: int
    copies: int
    database: Database = field(repr=False)

    @cached_property
    @override
    def problem(self) -> str:
        """str: Why there is no net; empty if there is one."""
        if self.graph is None:
            return "its points of extension do not form a net"
        return ""

    @property
    @override
    def periodicity(self) -> int:
        """int: Number of directions in which the net repeats."""
        return self.rank

    @cached_property
    @override
    def identity(self) -> NetIdentity | None:
        """NetIdentity or None: Which known net this is."""
        if self.graph is None:
            return None
        return identify(self.graph, self.database)

    @cached_property
    @override
    def coordination(self) -> dict[tuple[str, int], int]:
        """dict: Number of vertices per cell, by kind and coordination number.

        The keys are ``(kind, coordination number)``, where the kind is
        ``"point"`` or ``"branch"``.
        """
        if self.graph is None:
            return {}
        degrees = Counter(np.asarray(self.graph.ends).ravel().tolist())
        return dict(
            sorted(
                Counter(
                    ("point" if is_point else "branch", degrees[v])
                    for v, is_point in enumerate(self.is_point)
                ).items()
            )
        )

    @override
    def __repr__(self) -> str:
        """Return the name of the net and its size."""
        return f"ExtensionNet: {self.describe()}, {len(self.atoms)} vertices"


def find_extension_net(crystal: Crystal, database: Database) -> ExtensionNet:
    """Return the net of the points of extension of the first framework.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    database : Database
        Known nets.

    Returns
    -------
    ExtensionNet

    Raises
    ------
    DecompositionError
        If there are no metal atoms, or no separate clusters.
    """
    graph, numbers = crystal.graph, crystal.atoms.numbers.tolist()
    cuts = find_cuts(graph, numbers, "blocks")
    clusters = Clusters(graph.n_vertices)
    for number, bond in enumerate(graph.bonds):
        if number not in cuts.bonds:
            clusters.join(*bond)
    for tie in cuts.ties:
        clusters.join(*tie)
    piece = next(piece for piece in graph.whole if piece.rank)
    return _Sketch(crystal, numbers, piece, clusters).finish(database)


@dataclass(eq=False)
class _End:
    """Donors of one ligand on one cluster.

    Attributes
    ----------
    group : int
        Root of the donor group that the cells refer to.
    donors : dict
        For every donor its cell.
    cluster : (int, tuple)
        The copy of the cluster.
    groups : set of (int, tuple)
        All copies of groups that the donors belong to.
    """

    group: int
    donors: dict[int, Cell]
    cluster: Copy
    groups: set[Copy]


class _Sketch(Framework):
    """Points and branch points of a framework while they are collected."""

    def __init__(
        self,
        crystal: Crystal,
        numbers: Sequence[int],
        piece: Piece,
        clusters: Clusters,
    ) -> None:
        super().__init__(crystal.graph, numbers, piece)
        if not self.metals:
            raise DecompositionError(
                f"the framework {self.formula(piece.cells)} has no metal atoms, "
                "and so no points of extension"
            )
        self.crystal = crystal
        self.clusters = clusters
        # Every vertex has an atom whose copy in the home cell it belongs to.
        self.origins: list[int] = []
        self.places: list[NDArray[np.float64]] = []
        self.atoms: list[tuple[int, ...]] = []
        self.is_point: list[bool] = []
        self.edges: set[Bond] = set()
        # For every cluster its points with their cells.
        self.corners: defaultdict[int, set[Copy]] = defaultdict(set)
        for ligand in self.ligands:
            if self.has_carbon(ligand):
                self._add_ligand(ligand)
        for root, corners in self.corners.items():
            self._join_corners(root, sorted(corners))

    # Vertices and edges.

    def _place(self, atoms: Mapping[int, Cell]) -> NDArray[np.float64]:
        """Return the mean position of atoms in some cells."""
        positions = self.crystal.atoms.positions
        cell = self.crystal.atoms.cell.array
        places = [positions[i] + np.array(at) @ cell for i, at in atoms.items()]
        middle: NDArray[np.float64] = np.mean(places, axis=0)
        return middle

    def _add_vertex(
        self,
        origin: int,
        atoms: Mapping[int, Cell],
        is_point: bool,
        place: NDArray[np.float64] | None = None,
    ) -> int:
        """Add a vertex and return its number."""
        self.origins.append(origin)
        self.places.append(self._place(atoms) if place is None else place)
        self.atoms.append(tuple(atoms))
        self.is_point.append(is_point)
        return len(self.origins) - 1

    def _add_edge(self, u: int, v: int, image: Cell) -> None:
        """Add an edge unless it is there."""
        if u == v and image == HOME:
            return
        back = subtract(HOME, image)
        self.edges.add(min((u, v, image), (v, u, back)))

    # Ligands.

    def _add_ligand(self, ligand: Piece) -> None:
        """Add the points of a ligand, its branch points and their edges."""
        holds = tuple(
            hold
            for hold in self.holds(ligand)
            if self.is_shared(hold.metal, hold.cell, ligand)
        )
        copies = {self.clusters.instance(m, c) for _, m, c, _ in holds}
        if len(copies) < 2:
            return
        fragment = Fragment(ligand, holds, False)
        groups, held, _ = self.donor_groups(fragment, with_rings=False)
        skeleton = self.skeleton(ligand, groups, held)
        ends = self._ends(fragment, groups)
        vertices = self._add_groups(ligand, groups, skeleton, ends)
        for end in ends:
            v = self._add_vertex(
                end.group, end.donors, True, self._place_of_end(end, ligand)
            )
            self._add_corner(v, end.cluster)
            for group, cell in end.groups:
                self._add_edge(v, vertices[group], cell)
        for group, bonds in skeleton.items():
            for bond, _ in bonds:
                i, j, image = self.graph.bonds[bond]
                (a, here), (b, there) = groups.find(i), groups.find(j)
                if group == a and b in vertices:
                    step = subtract(add(here, image), there)
                    self._add_edge(vertices[a], vertices[b], step)

    def _add_groups(
        self,
        ligand: Piece,
        groups: Clusters,
        skeleton: Iterable[int],
        ends: list[_End],
    ) -> dict[int, int]:
        """Add a vertex for every group of a ligand.

        It is a branch point, but for a group that holds several clusters by one
        donor each. This is a point as a whole, and its ends are taken from
        ``ends``.

        Returns
        -------
        dict
            The number of the vertex by the root of the group.
        """
        members: defaultdict[int, dict[int, Cell]] = defaultdict(dict)
        for i in ligand.cells:
            root, cell = groups.find(i)
            members[root][i] = cell
        by_group = defaultdict(list)
        for end in ends:
            for group, _ in end.groups:
                by_group[group].append(end)

        vertices = {}
        for group in {*skeleton, *by_group}:
            here = by_group.get(group, [])
            single = [end for end in here if len(end.donors) == 1]
            if len(single) > 1 and len(single) == len(here):
                donors = {i: at for e in here for i, at in e.donors.items()}
                vertices[group] = self._add_vertex(group, donors, True)
                for end in here:
                    self._add_corner(vertices[group], end.cluster)
                    ends.remove(end)
            else:
                vertices[group] = self._add_vertex(group, members[group], False)
        return vertices

    def _add_corner(self, v: int, cluster: Copy) -> None:
        """Remember that a cluster has a vertex as its corner."""
        root, cell = cluster
        self.corners[root].add((v, subtract(HOME, cell)))

    def _place_of_end(self, end: _End, ligand: Piece) -> NDArray[np.float64]:
        """Return the position of the common seat of the donors, or the middle."""
        seats: set[Copy] = set()
        for donor, cell in end.donors.items():
            seat = self.seat(donor, ligand)
            if seat is None:
                return self._place(end.donors)
            seats.add((seat[0], add(cell, seat[1])))
        if len(seats) == 1 and len(end.donors) > 1:
            return self._place(dict(seats))
        return self._place(end.donors)

    def _ends(self, fragment: Fragment, groups: Clusters) -> list[_End]:
        """Collect the donors that one group has on one cluster.

        Donors that close a chelate ring make up one end together. A single one
        that does so with an end of several donors is left out.
        """
        cells = fragment.piece.cells
        by_side: dict[tuple[int, Copy], _End] = {}
        side_of = {}
        for donor, metal, cell, _ in fragment.holds:
            root, inner = groups.find(donor)
            step = add(inner, subtract(cell, cells[donor]))
            cluster = self.clusters.instance(metal, step)
            key = root, cluster
            if key not in by_side:
                by_side[key] = _End(root, {}, cluster, {(root, HOME)})
            by_side[key].donors[donor] = inner
            side_of[donor, metal, step] = key

        needless = set()
        for walk in self.chelates(fragment):
            (a, here), (b, there) = walk[0], walk[-1]
            for one, two in self._common_metals(a, b, subtract(there, here)):
                (root_a, at_a), (root_b, at_b) = groups.find(a), groups.find(b)
                key_a = side_of.get((a, one[0], add(at_a, one[1])))
                key_b = side_of.get((b, two[0], add(at_b, two[1])))
                if key_a is None or key_b is None or key_a == key_b:
                    continue
                ends = [by_side[key_a], by_side[key_b]]
                sizes = [len(end.donors) for end in ends]
                if ends[0] is ends[1] or (min(sizes) > 1):
                    continue
                if max(sizes) > 1:
                    needless.add(id(ends[sizes.index(1)]))
                    continue
                first, second = ends
                # The cells of the two refer to different groups.
                seen_a = add(dict(first.groups)[root_a], at_a)
                seen_b = add(dict(second.groups)[root_b], at_b)
                shift = subtract(add(subtract(there, here), seen_a), seen_b)
                for donor, cell in second.donors.items():
                    first.donors[donor] = add(cell, shift)
                first.groups |= {
                    (group, add(cell, shift)) for group, cell in second.groups
                }
                for key, end in by_side.items():
                    if end is second:
                        by_side[key] = first
        unique = {id(end): end for end in by_side.values()}
        return [end for number, end in unique.items() if number not in needless]

    def _common_metals(
        self, a: int, b: int, step: Cell
    ) -> Iterator[tuple[Copy, Copy]]:
        """Yield the metal atoms that two donors share, seen from each one."""
        near = {
            (j, add(step, image)): image
            for j, image, _ in self.graph.neighbors[b]
            if j in self.cores
        }
        for j, image, _ in self.graph.neighbors[a]:
            if (j, image) in near:
                yield (j, image), (j, near[j, image])

    # Clusters.

    def _join_corners(self, root: int, corners: Sequence[Copy]) -> None:
        """Join the points around one cluster or rod like a polyhedron."""
        cell = self.crystal.atoms.cell.array
        places = np.array(
            [self.places[v] + np.array(at) @ cell for v, at in corners]
        )
        lattice = np.array(self.clusters.lattice(root)).reshape(-1, 3)
        for i, j, steps in join_nearest(places, lattice @ cell):
            (u, here), (v, there) = corners[i], corners[j]
            image = tuple((np.array(steps) @ lattice).astype(int).tolist())
            self._add_edge(u, v, subtract(add(there, image), here))

    # The result.

    def finish(self, database: Database) -> ExtensionNet:
        """Remove what is no vertex and return the net."""
        kept, edges = _contract(len(self.origins), self.edges)
        number = {v: k for k, v in enumerate(kept)}
        basis = complete_basis(self.piece.lattice)
        homes = [self.piece.cells[self.origins[v]] for v in kept]
        steps = [
            subtract(add(image, homes[number[u]]), homes[number[v]])
            for u, v, image in edges
        ]
        images = np.rint(
            np.array(steps).reshape(-1, 3) @ np.linalg.inv(basis)
        ).astype(int)
        ends = np.array(
            [(number[u], number[v]) for u, v, _ in edges], dtype=int
        ).reshape(-1, 2)
        crystal_cell = cell_of(self.crystal.atoms)
        cell = basis @ crystal_cell
        places = np.array(
            [
                self.places[v] + np.array(at) @ crystal_cell
                for v, at in zip(kept, homes, strict=True)
            ]
        ).reshape(-1, 3)
        graph = None
        if len(ends):
            graph = PeriodicGraph(len(kept), ends, images)
            graph = graph.without_parallel_edges()
        return ExtensionNet(
            graph=graph,
            cell=cell,
            positions=places @ np.linalg.inv(cell),
            atoms=[self.atoms[v] for v in kept],
            is_point=[self.is_point[v] for v in kept],
            rank=self.piece.rank,
            copies=copies_per_cell(self.piece.lattice),
            database=database,
        )


def join_nearest(
    places: NDArray[np.float64], periods: NDArray[np.float64]
) -> list[tuple[int, int, tuple[int, ...]]]:
    """Join points like the corners of a polyhedron or of a rod.

    Two points are joined unless a third one lies between them. The result is
    always connected.

    Parameters
    ----------
    places : numpy.ndarray of shape (n, 3)
        Points in the home cell.
    periods : numpy.ndarray of shape (k, 3)
        Translations that repeat the points, none for a cluster.

    Returns
    -------
    list of (int, int, tuple of int)
        Every pair once, with the number of steps along each period from the
        first to the second point.
    """
    n, k = len(places), len(periods)
    size = cdist(places, places).max(initial=0.0)
    reach = size + np.linalg.norm(periods, axis=1).max(initial=0.0)
    steps = np.zeros((1, k), dtype=int)
    if k:
        most = np.ceil(
            (reach + size) * np.linalg.norm(np.linalg.pinv(periods), axis=0)
        ).astype(int)
        steps = np.array(
            list(itertools.product(*(range(-m, m + 1) for m in most)))
        )
        length = np.linalg.norm(steps @ periods, axis=1)
        steps = steps[np.argsort(length, kind="stable")]
        steps = steps[: max(_MAX_POINTS // n, 1)]
    everything = (
        places[np.newaxis] + (steps @ periods)[:, np.newaxis]
    ).reshape(-1, 3)
    found = set()
    for i in range(n):
        away = np.linalg.norm(everything - places[i], axis=1)
        near = np.flatnonzero(away <= reach + _SAME_PLACE)
        away = away[near]
        # One row per second point, one column per third point.
        between = cdist(everything[near], everything[near])
        direct = away[:, np.newaxis]
        is_closer = np.maximum(away, between) < direct - _SAME_PLACE
        is_apart = is_closer & (away + between < _DETOUR * direct)
        is_next = ~is_apart.any(axis=1) & (away > _SAME_PLACE)
        for q in np.flatnonzero(is_next).tolist():
            step, j = divmod(int(near[q]), n)
            there = tuple(steps[step].tolist())
            back = tuple(-s for s in there)
            found.add(min((i, j, there), (j, i, back)))
    return sorted(found)


def _contract(n: int, edges: Iterable[Bond]) -> tuple[list[int], list[Bond]]:
    """Remove dead ends, and vertices on the way from one to another.

    Parameters
    ----------
    n : int
        Number of vertices.
    edges : iterable of (int, int, tuple)
        Ends and images.

    Returns
    -------
    kept : list of int
        The vertices with more than two neighbors.
    edges : list of (int, int, tuple)
        Every edge between them once.
    """
    around: list[set[Copy]] = [set() for _ in range(n)]
    for u, v, image in edges:
        around[u].add((v, image))
        around[v].add((u, subtract(HOME, image)))
    waiting = list(range(n))
    gone = set()
    while waiting:
        v = waiting.pop()
        ends = sorted(around[v])
        if v in gone or len(ends) > 2 or any(other == v for other, _ in ends):
            continue
        gone.add(v)
        for other, image in ends:
            around[other].remove((v, subtract(HOME, image)))
        if len(ends) == 2:
            (a, to_a), (b, to_b) = ends
            around[a].add((b, subtract(to_b, to_a)))
            around[b].add((a, subtract(to_a, to_b)))
        waiting += [other for other, _ in ends]
    kept = [v for v in range(n) if v not in gone]
    found = {
        min((u, v, image), (v, u, subtract(HOME, image)))
        for u in kept
        for v, image in around[u]
    }
    return kept, sorted(found)
