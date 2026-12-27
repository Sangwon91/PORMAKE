"""Decompose an existing MOF back into building blocks.

This experimental subpackage runs the build pipeline in reverse: given a
finished MOF crystal it identifies the metal nodes and organic linkers,
cuts the bonds between them, and emits capped fragments that can be reused
as PORMAKE building blocks. It is refactored from the legacy code used in
the PORMAKE paper and may not be stable.

It stays for existing scripts. :func:`pormake.decompose` also finds the net, accounts for
every atom, and proves its answer by building the crystal again.
"""

import collections
import copy
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import ase
import ase.io
import ase.visualize
import networkx as nx
import numpy as np
from ase.geometry import find_mic
from numpy.typing import NDArray

from ...blocks.metals import METAL_LIKE
from ...nets.neighbor_list import covalent_neighbor_list

# Pairs of atoms that are bonded.
type _Bonds = Iterable[tuple[int, int]]
# For every atom its neighbors, each with the cell it lies in.
type _Shifts = Mapping[int, list[tuple[int, NDArray[np.int64]]]]


def hash_atoms(atoms: ase.Atoms, complexity: int = 6) -> int:
    """Hash an ase.Atoms object into a near-unique integer fingerprint.

    The fingerprint is built from the covalent-bond adjacency matrix and
    the atomic numbers, making it invariant to atom ordering. It lets the
    decomposer group chemically identical fragments so that recurring
    building blocks are recognised as the same piece. Experimental and may
    not be stable.

    Parameters
    ----------
    atoms : ase.Atoms
        The atoms object to be hashed.
    complexity : int
        The number of times to apply the adjacency matrix to the feature matrix.

    Returns
    -------
    int
        The hashed integer.
    """
    numbers = np.array([a.number for a in atoms], dtype=np.int32)
    features = np.stack([numbers, numbers**2], axis=1)

    i, j, _ = covalent_neighbor_list(atoms)
    n = len(atoms)
    adjacency = np.eye(n, dtype=np.int32)
    adjacency[i, j] = 1

    for _ in range(complexity):
        features = adjacency @ features
    total = np.sum(np.mean(np.sqrt(features), axis=1))

    return int(np.around(total, decimals=2) * 100)


def estimate_atoms_dimension(atoms: ase.Atoms) -> int:
    """Estimate the periodic dimensionality (0-3) of an atoms object.

    Used to tell a finite molecular building block (0D) apart from a chain
    (1D), layer (2D), or framework (3D); the current PORMAKE only supports
    0D building blocks, so this guards fragment merging during
    decomposition. Experimental and may not be stable.

    Parameters
    ----------
    atoms : ase.Atoms
        The atoms object to be estimated.

    Returns
    -------
    int
        The estimated dimension.
    """
    first, second, _ = covalent_neighbor_list(atoms)
    graph = nx.Graph(zip(first, second, strict=True))
    original_dim = len(list(nx.connected_components(graph)))

    # Apply 2 x 2 x 2 expansion.
    first, second, _ = covalent_neighbor_list(atoms * 2)
    graph = nx.Graph(zip(first, second, strict=True))
    new_dim = len(list(nx.connected_components(graph)))

    ratio = new_dim // original_dim

    vmap = {
        8: 0,
        4: 1,
        2: 2,
        1: 3,
    }

    return vmap[ratio]


def remove_pbc_cuts(atoms: ase.Atoms, cut_bonds: _Bonds = ()) -> ase.Atoms:
    """Remove building block cuts due to periodic boundary conditions. After the
    removal, the atoms object is centered at the center of the unit cell.

    Parameters
    ----------
    atoms : ase.Atoms
        The atoms object to be processed.
    cut_bonds : iterable of tuple of int, optional
        Bonds that lead to a neighboring image of the same atoms and so do
        not hold them together.

    Returns
    -------
    ase.Atoms
        The processed atoms object.
    """
    first, second, vectors = covalent_neighbor_list(atoms)

    cut = {frozenset(bond) for bond in cut_bonds}
    nl: list[list[tuple[int, NDArray[np.float64]]]] = [[] for _ in atoms]
    for i, j, d in zip(first, second, vectors, strict=True):
        if frozenset((i, j)) not in cut:
            nl[i].append((j, d))

    visited = [False for _ in atoms]
    q: collections.deque[tuple[int, NDArray[np.float64]]] = collections.deque()

    # Center of the unit cell.
    abc_half = np.sum(atoms.get_cell(), axis=0) * 0.5

    positions = {}
    q.append((0, np.array([0.0, 0.0, 0.0])))
    while q:
        i, pos = q.pop()
        visited[i] = True
        positions[i] = pos
        for j, d in nl[i]:
            if not visited[j]:
                q.append((j, pos + d))
                visited[j] = True

    centroid = np.array([0.0, 0.0, 0.0])
    for v in positions.values():
        centroid += v
    centroid /= len(positions)

    return ase.Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=[
            positions[i] - centroid + abc_half for i in range(len(atoms))
        ],
        pbc=True,
        cell=atoms.get_cell(),
    )


class MOFDecomposer:
    """Decompose an existing MOF back into building blocks.

    This is the inverse of the PORMAKE assembly pipeline: instead of
    placing building blocks onto a topology to grow a framework, it
    reads an assembled MOF from a CIF and cuts it apart into the
    inorganic nodes and organic linkers it was built from. The metal
    coordination bonds are treated as the seams between fragments;
    severing them yields the individual building blocks, and the
    severed bonds (the *connecting bonds*) record where each fragment
    reconnected to its neighbours. Those break points are later capped
    with dummy ``X`` atoms so the extracted fragments carry the same
    connection-point convention as native PORMAKE building blocks.

    It is an experimental feature and may not be stable.

    Parameters
    ----------
    cif : str
        The path to the CIF file of the MOF.
    X_type : str
        The symbol used for the dummy connection-point atom appended at
        each break point. It is used to identify the connection sites.
        Default is ``'X'``.

    Attributes
    ----------
    atoms : ase.Atoms
        The MOF structure read from the CIF (mutated in place by
        ``cleanup``).
    name : str
        The CIF file stem, used to name the structure.
    bb_found : bool
        Whether building blocks and connecting bonds have been
        computed yet (drives lazy evaluation).
    X_type : str
        Symbol used for the connection-point dummy atoms.

    TODO:
        * Custom bond information (connectivity and bond types).
    """

    def __init__(self, cif: str | Path, X_type: str = "X") -> None:
        """Read the MOF from a CIF file."""
        atoms = ase.io.read(cif)
        # ASE returns one structure, unless a list of them is asked for.
        assert isinstance(atoms, ase.Atoms)
        self.atoms = atoms
        self.name = Path(cif).stem
        self.bb_found = False
        self.X_type = X_type
        # What is found when somebody asks for it first.
        self._building_block_atom_indices: list[set[int]] = []
        self._connecting_bonds: list[tuple[int, int]] = []
        self._building_blocks: list[ase.Atoms] | None = None

    def view(self, *args: Any, **kwargs: Any) -> None:
        """Open the MOF structure in an interactive ASE viewer.

        Convenience helper for visually inspecting the loaded
        structure, e.g. before or after ``cleanup``.

        Parameters
        ----------
        *args, **kwargs
            Forwarded verbatim to ``ase.visualize.view``.
        """
        ase.visualize.view(self.atoms, *args, **kwargs)

    def cleanup(self, remove_interpenetration: bool = True) -> None:
        """Remove interpenetration and isolated molecules from the MOF.

        A clean single framework is a precondition for reliable
        decomposition, so this prunes the structure down to the relevant
        connected component(s) before fragments are searched for.
        Experimental and may not be stable.

        Parameters
        ----------
        remove_interpenetration : bool
            If True, keep only the largest framework. If False, drop solvent
            and isolated molecules but keep equal-sized interpenetrating nets.
        """
        # Get bond except metals.
        first, second, _ = covalent_neighbor_list(self.atoms)

        # Build MOF graph.
        graph = nx.Graph(zip(first, second, strict=True))

        # Largest connected component is probably the MOF.
        ccs = sorted(nx.connected_components(graph), reverse=True, key=len)

        if len(ccs) < 2:
            # No interpenetration and no isolated molecules.
            indices = list(range(len(self.atoms)))
        elif remove_interpenetration:
            # If there are more than 1 connected components, use largest one.
            # But the second largest connected component may be not
            # interpenetration.
            indices = list(ccs[0])
        elif len(ccs[0]) == len(ccs[1]):
            indices = list(ccs[0] | ccs[1])
        else:
            indices = list(ccs[0])
        self.atoms = self.atoms[indices]

    @property
    def building_block_atom_indices(self) -> list[set[int]]:
        """Group the MOF's atoms into the fragments to be extracted.

        This is the core decomposition result: each set is one building
        block (a node or a linker), and ``make_building_block_atoms``
        turns each set into a capped fragment. Computed lazily on first
        access.

        Returns
        -------
        list[set]
            One set of atom indices per detected building block.
        """
        if not self.bb_found:
            self._find_building_block_atom_indices()
        return self._building_block_atom_indices

    @property
    def connecting_sites(self) -> list[int]:
        """Return the atom indices that lie on a connecting bond.

        These are the atoms at the seams between fragments, i.e. the
        endpoints of the connecting bonds. ``make_building_block_atoms``
        uses them to decide where to graft the dummy ``X`` connection
        points onto an extracted fragment.

        Returns
        -------
        list[int]
            Sorted, de-duplicated atom indices appearing in any
            connecting bond.
        """
        sites: list[int] = np.unique(np.array(self.connecting_bonds)).tolist()
        return sites

    @property
    def connecting_bonds(self) -> list[tuple[int, int]]:
        """Return the node-linker bonds that are cut to separate fragments.

        These are the seams of the MOF: severing them splits the structure
        into the individual building blocks, and their endpoints become the
        connection points (``X`` atoms) grafted onto each extracted
        fragment.

        Returns
        -------
        list[tuple[int, int]]
            Atom-index pairs, one per connecting bond.
        """

        if not self.bb_found:
            self._find_building_block_atom_indices()
        return self._connecting_bonds

    def extract_building_blocks(self) -> None:
        """Extract every building block and cache them for reuse.

        Materializes a capped fragment for each detected building block and
        stores the list on the ``building_blocks`` property.
        """
        self._building_blocks = self._make_all()

    def _make_all(self) -> list[ase.Atoms]:
        """Return a capped fragment for each detected building block."""
        n_bbs = len(self.building_block_atom_indices)
        return [self.make_building_block_atoms(i) for i in range(n_bbs)]

    @property
    def building_blocks(self) -> list[ase.Atoms]:
        """Return the extracted building blocks, computing them on demand.

        This is the decomposer's payoff: the capped fragments that PORMAKE
        could feed back into the forward build pipeline as reusable
        building blocks.

        Returns
        -------
        list[ase.Atoms]
            One capped fragment per building block.
        """
        if self._building_blocks is None:
            self._building_blocks = self._make_all()
        return self._building_blocks

    def make_building_block_atoms(self, i: int) -> ase.Atoms:
        """Assemble the ``i``-th building block as a capped fragment.

        Gathers the atoms of the requested fragment, undoes any
        periodic-boundary cuts so the fragment is contiguous, and then
        caps each connecting site with a dummy ``X`` atom placed
        halfway along the severed bond. The result mirrors the
        connection-point convention of native PORMAKE building blocks,
        so the extracted fragment can be reused as one.

        Parameters
        ----------
        i : int
            Index into ``building_block_atom_indices`` selecting which
            fragment to build.

        Returns
        -------
        ase.Atoms
            The contiguous fragment with ``X_type`` connection-point
            atoms appended at each break point.

        Raises
        ------
        AssertionError
            If ``i`` is out of range for the discovered fragments.
        """
        assert len(self.building_block_atom_indices) > i

        indices = list(self.building_block_atom_indices[i])
        atoms = self.atoms[indices]

        # Remove pbc cuts.
        number = {atom: n for n, atom in enumerate(indices)}
        atoms = remove_pbc_cuts(
            atoms,
            [
                (number[i], number[j])
                for i, j in self.connecting_bonds
                if i in number and j in number
            ],
        )

        # Put an X halfway along every bond that was cut.
        for bond in self.connecting_bonds:
            for inside, outside in (bond, bond[::-1]):
                if inside not in number:
                    continue
                vec, _ = find_mic(
                    self.atoms.positions[outside]
                    - self.atoms.positions[inside],
                    atoms.cell,
                )
                atoms.append(
                    ase.Atom(
                        self.X_type,
                        atoms.positions[number[inside]] + vec / 2,
                    )
                )

        # hash_value = hash_atoms(atoms)
        # dimension = estimate_atoms_dimension(atoms)

        return atoms

    def _find_building_block_atom_indices(self) -> None:  # noqa: C901
        """Partition the MOF atoms into building-block fragments.

        Core of the decomposition. Builds the covalent-bond graph,
        removes the metal-coordination edges to expose candidate
        fragments, then identifies the bridge bonds linking metal
        clusters to organic linkers as the *connecting bonds* that mark
        where fragments meet. Self-linking linkers that reconnect to a
        single parent are merged back in when doing so does not change
        the fragment's periodic dimension. On completion this caches
        ``_building_block_atom_indices`` and ``_connecting_bonds`` and
        sets ``bb_found``.

        It is an experimental feature and may not be stable.
        """
        # Get full bond information.
        first, second, vectors = covalent_neighbor_list(self.atoms)
        bond_list: list[list[int]] = [[] for _ in range(len(self.atoms))]

        # Build neighbor list as a list form.
        for i, j in zip(first, second, strict=True):
            bond_list[i].append(j)

        # Get indices of metal atoms.
        metal_indices = [
            i for i, a in enumerate(self.atoms.symbols) if a in METAL_LIKE
        ]

        # Mark liking atom indices.
        liking_atom_indices = []
        for i in range(len(self.atoms)):
            if set(bond_list[i]) & set(metal_indices):
                liking_atom_indices.append(i)

        # Build MOF graph.
        graph = nx.Graph(zip(first, second, strict=True))
        # Remove metal containing edges.
        metal_containing_edges = list(graph.edges(metal_indices))

        test_graph = graph.copy()
        test_graph.remove_edges_from(metal_containing_edges)
        first_level_bridges: list[tuple[int, int]] = []
        for cc in list(nx.connected_components(test_graph)):
            # Neglect single node components.
            if len(cc) == 1:
                continue

            # Construct graph of connected component.
            cc_graph = nx.subgraph(graph, cc).copy()

            # Get all bridges.
            bridges = list(nx.bridges(cc_graph))

            # Filter bridges.
            # Thie filter not filter out the self liking bridges.
            filtered_bridges = []
            for b in bridges:
                test_graph = cc_graph.copy()
                test_graph.remove_edge(*b)
                c1, c2 = list(nx.connected_components(test_graph))

                # Neglect no metal components.
                if (
                    not set(liking_atom_indices) & c1
                    or not set(liking_atom_indices) & c2
                    or (len(c1) == 1 and (c1 not in liking_atom_indices))
                    or (len(c2) == 1 and (c2 not in liking_atom_indices))
                ):
                    continue

                filtered_bridges.append(b)

            # Get first level bridges only.
            test_graph = cc_graph.copy()
            test_graph.remove_edges_from(filtered_bridges)
            test_ccs = list(nx.connected_components(test_graph))

            liking_ccs = []
            for test_cc in test_ccs:
                if set(liking_atom_indices) & test_cc:
                    liking_ccs.append(test_cc)

            found = set()
            for liking_cc in liking_ccs:
                for b in filtered_bridges:
                    if set(b) & liking_cc:
                        found.add(b)
            first_level_bridges += list(found)

        # Remove self liking ligands (like a ring).
        test_graph = graph.copy()
        # self.connecting_site_list = np.unique(first_level_bridges)
        test_graph.remove_edges_from(first_level_bridges)
        building_blocks = list(nx.connected_components(test_graph))
        # self._building_blocks = building_blocks

        # A fragment may be bonded to its own image in a neighboring cell.
        # Such a bond does not hold it together; it is cut like any other.
        shifts = self._bond_shifts(first, second, vectors)
        to_own_image = self._bonds_to_own_image(
            building_blocks, first_level_bridges, shifts
        )

        # Merge self connecting linkers that form a path of bb to the same bb.
        index_to_bb = {}
        for i, bb in enumerate(building_blocks):
            for j in bb:
                index_to_bb[j] = i

        merging_dict = collections.defaultdict(list)
        for i, bb in enumerate(building_blocks):
            species = set(self.atoms[list(bb)].symbols)
            if species & set(METAL_LIKE):
                continue
            # Get connection point.
            connection_indices = []
            for j in bb:
                for k in graph.adj[j]:
                    if index_to_bb[k] == i:
                        continue
                    connection_indices.append(k)
            linked_bb_indices = [index_to_bb[_] for _ in connection_indices]
            if len(set(linked_bb_indices)) == 1:
                parent_bb_index = linked_bb_indices[0]
                merging_dict[parent_bb_index].append(i)

        children_indices = []
        new_bb = copy.deepcopy(building_blocks)
        for k, v in merging_dict.items():
            # A linker that leads to another image of its parent stays.
            parent = building_blocks[k]
            directions = _count_directions(parent, shifts, to_own_image)
            for bb_index in v:
                merged = parent | building_blocks[bb_index]
                if (
                    _count_directions(merged, shifts, to_own_image)
                    == directions
                ):
                    new_bb[k] |= building_blocks[bb_index]
                    children_indices.append(bb_index)

        new_bb = [
            bb for i, bb in enumerate(new_bb) if i not in children_indices
        ]

        # Update building_block.
        building_blocks = new_bb

        # Remove improper first level bridges.
        index_to_bb = {}
        for i, bb in enumerate(building_blocks):
            for j in bb:
                index_to_bb[j] = i

        def is_valid(bridge: tuple[int, int]) -> bool:
            """Keep only bridges that still leave their fragment.

            After fragment merging some bridges become internal; reads the
            enclosing ``index_to_bb`` map to drop those.
            """
            i, j = bridge
            return index_to_bb[i] != index_to_bb[j] or bridge in to_own_image

        first_level_bridges = [b for b in first_level_bridges if is_valid(b)]

        self._connecting_bonds = first_level_bridges
        self._building_block_atom_indices = new_bb
        self.bb_found = True

    def _bond_shifts(
        self,
        first: NDArray[np.int64],
        second: NDArray[np.int64],
        vectors: NDArray[np.float64],
    ) -> _Shifts:
        """Return the cells that each bond crosses, by pair of atoms.

        Parameters
        ----------
        first, second, vectors : numpy.ndarray
            Neighbor list of the framework.

        Returns
        -------
        dict
            For every atom, ``(neighbor, shift)`` pairs, where ``shift`` is
            the cell of the neighbor as three integers.
        """
        positions = self.atoms.positions
        crossed = vectors - (positions[second] - positions[first])
        crossed = np.rint(self.atoms.cell.scaled_positions(crossed))
        shifts = collections.defaultdict(list)
        for i, j, shift in zip(
            first.tolist(), second.tolist(), crossed.astype(int), strict=True
        ):
            shifts[i].append((j, shift))
        return shifts

    @staticmethod
    def _bonds_to_own_image(
        fragments: list[set[int]], bonds: list[tuple[int, int]], shifts: _Shifts
    ) -> set[tuple[int, int]]:
        """Return those of ``bonds`` that join a fragment to its own image.

        Parameters
        ----------
        fragments : list of set of int
            Atoms of each fragment, separated by cutting ``bonds``.
        bonds : list of tuple of int
            The bonds that were cut.
        shifts : dict
            See :meth:`_bond_shifts`.

        Returns
        -------
        set of tuple of int
        """
        result = set()
        for fragment in fragments:
            inside = [b for b in bonds if b[0] in fragment and b[1] in fragment]
            if not inside:
                continue
            cells, loops = _walk(fragment, shifts, inside)
            rank = _rank(loops)
            for i, j in inside:
                offsets = [
                    cells[i] + shift - cells[j]
                    for k, shift in shifts[i]
                    if k == j
                ]
                if _rank(loops + offsets) > rank:
                    result.add((i, j))
        return result


def _walk(
    fragment: set[int], shifts: _Shifts, cut_bonds: _Bonds
) -> tuple[dict[int, NDArray[np.int64]], list[NDArray[np.int64]]]:
    """Unwrap a fragment along its bonds, except those that are cut.

    Returns
    -------
    cells : dict
        Cell in which each atom lies when the fragment is in one piece.
    loops : list of numpy.ndarray
        Translations that lead from an atom to its image along the bonds:
        none for a molecule.
    """
    cut = {frozenset(bond) for bond in cut_bonds}
    start = min(fragment)
    cells = {start: np.zeros(3, dtype=int)}
    loops = []
    stack = [start]
    while stack:
        i = stack.pop()
        for j, shift in shifts[i]:
            if j not in fragment or frozenset((i, j)) in cut:
                continue
            cell = cells[i] + shift
            if j not in cells:
                cells[j] = cell
                stack.append(j)
            elif (cell != cells[j]).any():
                loops.append(cell - cells[j])
    return cells, loops


def _rank(translations: list[NDArray[np.int64]]) -> int:
    """Return the number of independent directions among translations."""
    if not translations:
        return 0
    return int(np.linalg.matrix_rank(np.array(translations)))


def _count_directions(
    fragment: set[int], shifts: _Shifts, cut_bonds: _Bonds
) -> int:
    """Return in how many directions a fragment repeats without the cuts."""
    return _rank(_walk(fragment, shifts, cut_bonds)[1])
