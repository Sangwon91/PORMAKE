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
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.spatial.distance import cdist

from ..net_identity import identify
from ..periodic_graph import PeriodicGraph
from .cutting import find_cuts
from .errors import DecompositionError
from .framework_net import NamedNet
from .graph import HOME, Clusters, add, copies_per_cell, subtract
from .ligands import Fragment, Framework
from .network import complete_basis

# A third point lies between two others if it is closer to both than they are to each
# other, and if the way over it is less than this many times as long. The rods and
# clusters whose nets are in print need 1.60 to 1.68.
_DETOUR = 1.64

POINTS_OF_EXTENSION = "points-of-extension"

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
        The donors at every point, and the atoms of every branch point.
    is_point : list of bool
        Whether a vertex is a point of extension or a branch point.
    periodicity : int
        Number of directions in which the net repeats.
    copies : int
        How many separate frameworks the lattice vectors of the crystal make of
        this one.
    problem : str
        Why there is no net, empty if there is one.
    database : Database
        Known nets.
    """

    graph: object
    cell: np.ndarray
    positions: np.ndarray
    atoms: list
    is_point: list
    periodicity: int
    copies: int
    problem: str
    database: object = field(repr=False)

    @cached_property
    def identity(self):
        """NetIdentity or None: Which known net this is."""
        if self.problem:
            return None
        return identify(
            self.graph,
            self.database,
            cell=self.cell,
            positions=self.positions,
        )

    @cached_property
    def coordination(self):
        """dict: Number of vertices per cell, by kind and by neighbors."""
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

    def __repr__(self):
        """Return the name of the net and its size."""
        return f"ExtensionNet: {self.describe()}, {len(self.atoms)} vertices"


def find_extension_net(crystal, database):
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
    donors: dict
    cluster: tuple
    groups: set


class _Sketch(Framework):
    """Points and branch points of a framework while they are collected."""

    def __init__(self, crystal, numbers, piece, clusters):
        super().__init__(crystal.graph, numbers, piece)
        if not self.metals:
            raise DecompositionError(
                f"the framework {self.formula(piece.cells)} has no metal atoms, "
                "and so no points of extension"
            )
        self.crystal = crystal
        self.clusters = clusters
        # Every vertex has an atom whose copy in the home cell it belongs to.
        self.origins, self.places, self.atoms = [], [], []
        self.is_point = []
        self.edges = set()
        # For every cluster its points with their cells.
        self.corners = defaultdict(set)
        for ligand in self.ligands:
            if self.has_carbon(ligand):
                self._add_ligand(ligand)
        for root, corners in self.corners.items():
            self._join_corners(root, sorted(corners))

    # Vertices and edges.

    def _place(self, atoms):
        """Return the mean position of atoms in some cells."""
        positions = self.crystal.atoms.positions
        cell = self.crystal.atoms.cell.array
        return np.mean(
            [positions[i] + np.array(at) @ cell for i, at in atoms.items()],
            axis=0,
        )

    def _add_vertex(self, origin, atoms, is_point, place=None):
        """Add a vertex and return its number."""
        self.origins.append(origin)
        self.places.append(self._place(atoms) if place is None else place)
        self.atoms.append(tuple(atoms))
        self.is_point.append(is_point)
        return len(self.origins) - 1

    def _add_edge(self, u, v, image):
        """Add an edge unless it is there."""
        if u == v and image == HOME:
            return
        back = subtract(HOME, image)
        self.edges.add(min((u, v, image), (v, u, back)))

    # Ligands.

    def _add_ligand(self, ligand):
        """Add the points of a ligand, its branch points and their edges."""
        holds = tuple(
            hold
            for hold in self.holds(ligand)
            if self.is_shared(hold[1], hold[2], ligand)
        )
        copies = {self.clusters.instance(m, c) for _, m, c, _ in holds}
        if len(copies) < 2:
            return
        fragment = Fragment(ligand, holds, False)
        groups, held, _ = self.donor_groups(fragment, with_rings=False)
        skeleton = self.skeleton(ligand, groups, held)
        members = defaultdict(dict)
        for i in ligand.cells:
            root, cell = groups.find(i)
            members[root][i] = cell
        ends = self._ends(fragment, groups)
        by_group = defaultdict(list)
        for end in ends:
            for group, _ in end.groups:
                by_group[group].append(end)

        vertices = {}
        for group in {*skeleton, *by_group}:
            here = by_group.get(group, [])
            single = [end for end in here if len(end.donors) == 1]
            if len(single) > 1 and len(single) == len(here):
                # One group between clusters is a point as a whole.
                donors = {i: at for e in here for i, at in e.donors.items()}
                vertices[group] = self._add_vertex(group, donors, True)
                for end in here:
                    self._add_corner(vertices[group], end.cluster)
                    ends.remove(end)
            else:
                vertices[group] = self._add_vertex(group, members[group], False)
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

    def _add_corner(self, v, cluster):
        """Remember that a cluster has a vertex as its corner."""
        root, cell = cluster
        self.corners[root].add((v, subtract(HOME, cell)))

    def _place_of_end(self, end, ligand):
        """Return the position of the common seat of the donors, or the middle."""
        seats = set()
        for donor, cell in end.donors.items():
            seat = self.seat(donor, ligand)
            seats.add(seat and (seat[0], add(cell, seat[1])))
        if len(seats) == 1 and None not in seats and len(end.donors) > 1:
            return self._place(dict(seats))
        return self._place(end.donors)

    def _ends(self, fragment, groups):
        """Collect the donors that one group has on one cluster.

        Donors that close a chelate ring make up one end together. A single one
        that does so with an end of several donors is left out.
        """
        cells = fragment.piece.cells
        by_side = {}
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
                keys = (
                    side_of.get((a, one[0], add(at_a, one[1]))),
                    side_of.get((b, two[0], add(at_b, two[1]))),
                )
                if None in keys or keys[0] == keys[1]:
                    continue
                ends = [by_side[key] for key in keys]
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
        return [end for key, end in unique.items() if key not in needless]

    def _common_metals(self, a, b, step):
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

    def _join_corners(self, root, corners):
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

    def finish(self, database):
        """Remove what is no vertex and return the net."""
        kept, edges = _contract(len(self.origins), self.edges)
        number = {v: k for k, v in enumerate(kept)}
        basis = complete_basis(self.piece.lattice)
        homes = [self.piece.cells[self.origins[v]] for v in kept]
        images = [
            subtract(add(image, homes[number[u]]), homes[number[v]])
            for u, v, image in edges
        ]
        images = np.rint(
            np.array(images).reshape(-1, 3) @ np.linalg.inv(basis)
        ).astype(int)
        ends = np.array(
            [(number[u], number[v]) for u, v, _ in edges], dtype=int
        ).reshape(-1, 2)
        crystal_cell = self.crystal.atoms.cell.array
        cell = basis @ crystal_cell
        places = np.array(
            [
                self.places[v] + np.array(at) @ crystal_cell
                for v, at in zip(kept, homes, strict=True)
            ]
        ).reshape(-1, 3)
        problem = ""
        if len(ends):
            graph = PeriodicGraph(len(kept), ends, images)
            graph = graph.without_parallel_edges()
        else:
            problem, graph = "its points of extension make no net", None
        return ExtensionNet(
            graph=graph,
            cell=cell,
            positions=places @ np.linalg.inv(cell),
            atoms=[self.atoms[v] for v in kept],
            is_point=[self.is_point[v] for v in kept],
            periodicity=self.piece.rank,
            copies=copies_per_cell(self.piece.lattice),
            problem=problem,
            database=database,
        )


def join_nearest(places, periods):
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


def _contract(n, edges):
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
    around = [set() for _ in range(n)]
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
