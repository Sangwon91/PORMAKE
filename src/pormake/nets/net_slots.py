"""The slots of a net: their types, their neighbors, and their counts.

:class:`NetSlots` answers every question about slots that already exist.
:class:`~pormake.nets.topology.Topology` makes them from a description,
multiplies them and writes them.
"""

from typing import SupportsIndex

import ase
import numpy as np
from numpy.typing import NDArray

from ..platform.ase_values import cell_of
from ..platform.local_structure import (
    LocalStructure,
    Normalization,
    check_normalization,
)
from .neighbor_list import Neighbor, NeighborList
from .net import NetConnectivityError

_VECTOR_TOLERANCE = 1e-3


class NetSlots:
    """The nodes and edges of a net that building blocks can fill.

    :class:`~pormake.nets.topology.Topology` documents the attributes. Only
    ``atoms``, ``neighbor_list`` and ``local_structure_func`` are given;
    :meth:`update_properties` derives the others from them.
    """

    def __init__(
        self,
        atoms: ase.Atoms,
        neighbor_list: NeighborList,
        local_structure_func: Normalization | None,
    ) -> None:
        """Take over the slots and derive everything else."""
        self.atoms = atoms
        self.neighbor_list = neighbor_list
        self.local_structure_func = check_normalization(local_structure_func)
        self._validate()
        self.calculate_properties()

    def update_properties(self) -> None:
        """Validate the connectivity and refresh everything derived.

        Call this after changing ``atoms`` or ``neighbor_list``. The
        neighbor list is taken as it is: positions alone do not determine
        which nodes an edge joins, so it is never rebuilt from them.

        Raises
        ------
        NetConnectivityError
            If the neighbor list does not match ``atoms`` or a node lacks
            a connection to either end of an edge to its own image.
        """
        self._validate()
        self.calculate_properties()

    def _validate(self) -> None:
        """Read the names, and refuse neighbors that do not match ``atoms``."""
        self.name: str = self.atoms.info["name"]
        self.spacegroup: str = self.atoms.info["spacegroup"]
        if reason := self._connectivity_error():
            raise NetConnectivityError(f"net {self.name}: {reason}")

    def check_coordination_numbers(self) -> bool:
        """Verify each slot's neighbor count matches its expected CN.

        Returns
        -------
        bool
            ``True`` if every slot has as many neighbors as declared in
            ``atoms.info["cn"]``, ``False`` otherwise.
        """
        return [len(ns) for ns in self.neighbor_list] == list(
            self.atoms.info["cn"]
        )

    def check_edge_zerosum(self) -> bool:
        """Verify each edge-center sits midway between its two nodes.

        Returns
        -------
        bool
            ``True`` if every edge-center's two neighbor displacements
            cancel to within ``1e-3``, ``False`` otherwise.
        """
        sums = [
            n1.distance_vector + n2.distance_vector
            for n1, n2 in (
                self.neighbor_list[e]
                for e in np.flatnonzero(self.atoms.get_tags() < 0)
            )
        ]
        return bool((np.abs(sums) < _VECTOR_TOLERANCE).all())

    def check_validity(self) -> bool:
        """Check that the connectivity is self-consistent.

        Returns
        -------
        bool
            ``True`` if neighbor counts agree, edges are centered and a
            node lists both directions of each edge to its own image.
        """
        return self._connectivity_error() is None

    def _connectivity_error(self) -> str | None:
        """Return the first inconsistency in the neighbor list."""
        if not self.check_coordination_numbers():
            return "the neighbor list does not match the coordination numbers"
        if not self.check_edge_zerosum():
            return "the neighbor list does not match the edge midpoints"
        tags = self.atoms.get_tags()
        for edge in np.flatnonzero(tags < 0):
            first, second = self.neighbor_list[edge]
            for node in (first.index, second.index):
                if not 0 <= node < len(tags) or tags[node] < 0:
                    return f"edge {edge} needs a node at slot {node}"
            if first.index != second.index:
                continue
            vectors = [
                n.distance_vector
                for n in self.neighbor_list[first.index]
                if n.index == edge
            ]
            # The node may list the two images in either order. Each end
            # must have its own connection pointing back to the midpoint.
            if len(vectors) == 2:
                a, b = vectors
                u, v = first.distance_vector, second.distance_vector
                if a @ u > 0:
                    a, b = b, a
                if (
                    a @ u < 0 < b @ u
                    and b @ v < 0 < a @ v
                    and (np.abs(a + u) < _VECTOR_TOLERANCE).all()
                    and (np.abs(b + v) < _VECTOR_TOLERANCE).all()
                ):
                    continue
            return (
                f"node {first.index} must list edge {edge} twice, once in "
                "each direction, with displacements opposite to those "
                "at the edge center"
            )
        return None

    def calculate_properties(self) -> None:
        """Derive cached node/edge indices, types, and counts.

        From the validated ``ase.Atoms`` tags and ``NeighborList`` this
        precomputes the data the rest of the pipeline queries repeatedly:
        which slots are nodes vs. edges, each slot's node type, each
        edge's (sorted) pair of adjacent node-types, the number of unique
        node and edge types, and the coordination number of each unique
        node type. Called by ``update_properties`` after a valid
        connectivity is established.
        """
        # Build indices of nodes and edges.
        self._node_indices = np.argwhere(self.atoms.get_tags() >= 0).reshape(-1)
        self._edge_indices = np.argwhere(self.atoms.get_tags() < 0).reshape(-1)

        # Build node type.
        self._node_types: NDArray[np.int64] = self.atoms.get_tags()

        # Build edge type.
        edge_types: list[tuple[int, int] | tuple[np.int64, np.int64]] = [
            (-1, -1) for _ in range(self.n_slots)
        ]
        for i in self.edge_indices:
            n = self.neighbor_list[i]

            i0 = n[0].index
            i1 = n[1].index

            t0 = self.get_node_type(i0)
            t1 = self.get_node_type(i1)

            # Sort.
            if t0 > t1:
                t0, t1 = t1, t0

            edge_types[i] = (t0, t1)
        self._edge_types = np.array(edge_types)

        # Calculate the number of node and edge types.
        self._n_node_types: int = np.unique(
            self.node_types[self.node_indices]
        ).shape[0]
        self._n_edge_types: int = np.unique(
            self.edge_types[self.edge_indices], axis=0
        ).shape[0]

        # self.cn = np.array([len(n) for n in self.neighbor_list])
        # self.cn = self.cn[self.node_indices]
        self.cn: list[int] = self.atoms.info["cn"]
        unique_cn = []
        types = np.unique(self.node_types[self.node_indices])
        for t in types:
            i = np.argmax(self.node_types == t)
            unique_cn.append(self.cn[i])
        self.unique_cn = np.array(unique_cn)

    def local_structure(self, i: SupportsIndex) -> LocalStructure:
        """Return the normalized neighbor directions around slot ``i``.

        Gathers the displacement vectors from slot ``i`` to each of its
        neighbors and packages them as a ``LocalStructure`` -- the
        normalized set of directions that defines the slot's connection
        geometry. This is the geometric "currency" the ``Locator``
        matches against a building block's own ``LocalStructure`` (via
        RMSD minimization) to orient and place that block into slot ``i``.

        Parameters
        ----------
        i : int
            Slot index (node or edge-center) whose local geometry to
            extract.

        Returns
        -------
        LocalStructure
            Neighbor directions of slot ``i``, normalized with
            ``self.local_structure_func``, tagged with the neighbor slot
            indices.
        """
        indices = []
        positions = []
        for n in self.neighbor_list[i]:
            indices.append(n.index)
            positions.append(n.distance_vector)

        return LocalStructure(
            positions, indices, normalization_func=self.local_structure_func
        )

    def get_node_type(self, i: SupportsIndex) -> np.int64:
        """Return the node type of slot ``i``.

        Parameters
        ----------
        i : int
            Slot index.

        Returns
        -------
        numpy.int64
            The slot's integer tag/node type (``>= 0`` for nodes; for an
            edge-center this is its negative edge tag).
        """
        node_type: np.int64 = self._node_types[i]
        return node_type

    def get_edge_type(self, i: SupportsIndex) -> NDArray[np.int64]:
        """Return the (sorted) node-type pair an edge slot connects.

        Parameters
        ----------
        i : int
            Slot index. Meaningful for edge slots; node slots carry the
            placeholder ``(-1, -1)``.

        Returns
        -------
        numpy.ndarray
            The two adjacent node types as a sorted ``(t0, t1)`` pair,
            which is how edge types are identified and grouped.
        """
        edge_type: NDArray[np.int64] = self._edge_types[i]
        return edge_type

    @property
    def unique_local_structures(self) -> list[LocalStructure]:
        """Return one representative ``LocalStructure`` per node type.

        Picks the first slot of each unique node type and returns its
        local structure, giving the distinct connection geometries the
        net contains. The ``Locator`` only needs to solve the alignment
        problem once per node type, so this list (aligned with
        ``unique_node_types``) is the natural unit of work.

        Returns
        -------
        list of LocalStructure
            One local structure per unique node type, in ascending
            node-type order.
        """
        types = np.unique(self.node_types[self.node_indices])
        local_structures = []
        for t in types:
            i = np.argmax(self.node_types == t)
            local_structures.append(self.local_structure(i))
        return local_structures

    @property
    def unique_node_types(self) -> NDArray[np.int64]:
        """Return the distinct node types present in the net.

        Returns
        -------
        numpy.ndarray
            Sorted unique node-type tags; the set of vertex kinds that
            each need a building block assigned.
        """
        return np.unique(self.node_types[self.node_indices])

    @property
    def unique_edge_types(self) -> NDArray[np.int64]:
        """Return the distinct edge types present in the net.

        Returns
        -------
        numpy.ndarray
            Unique ``(t0, t1)`` node-type pairs over all edge slots; the
            set of edge kinds that may each take a (linker) building
            block.
        """
        return np.unique(self.edge_types[self.edge_indices], axis=0)

    @property
    def node_types(self) -> NDArray[np.int64]:
        """Return the per-slot node-type array.

        Returns
        -------
        numpy.ndarray
            The integer tag of every slot (length ``n_slots``); for edge
            slots this is the negative edge tag. Index with
            ``node_indices`` to restrict to true nodes.
        """
        return self._node_types

    @property
    def edge_types(self) -> NDArray[np.int64]:
        """Return the per-slot edge-type array.

        Returns
        -------
        numpy.ndarray
            For each slot, the sorted ``(t0, t1)`` pair of adjacent node
            types; node slots hold the placeholder ``(-1, -1)``. Index
            with ``edge_indices`` to restrict to true edges.
        """
        return self._edge_types

    @property
    def n_all_points(self) -> int:
        """Return the total number of slots in the net.

        Returns
        -------
        int
            Count of all atoms in ``self.atoms``, i.e. nodes plus
            edge-centers.
        """
        return len(self.atoms)

    @property
    def n_slots(self) -> int:
        """Return the number of fillable slots (alias of ``n_all_points``).

        Returns
        -------
        int
            Total node and edge-center slots a building block can occupy.
        """
        return self.n_all_points

    @property
    def node_indices(self) -> NDArray[np.int64]:
        """Return the slot indices that are nodes (vertices).

        Returns
        -------
        numpy.ndarray
            Indices into ``self.atoms`` of slots with tag ``>= 0``.
        """
        return self._node_indices

    @property
    def edge_indices(self) -> NDArray[np.int64]:
        """Return the slot indices that are edge-centers.

        Returns
        -------
        numpy.ndarray
            Indices into ``self.atoms`` of slots with tag ``< 0``.
        """
        return self._edge_indices

    @property
    def n_nodes(self) -> int:
        """Return the number of node (vertex) slots.

        Returns
        -------
        int
            Count of node slots in the net.
        """
        return len(self.node_indices)

    @property
    def n_edges(self) -> int:
        """Return the number of edge-center slots.

        Returns
        -------
        int
            Count of edge slots in the net.
        """
        return len(self.edge_indices)

    @property
    def n_node_types(self) -> int:
        """Return the number of distinct node types.

        Returns
        -------
        int
            How many unique vertex kinds the net contains; the number of
            independent building-block choices for nodes.
        """
        return self._n_node_types

    @property
    def n_edge_types(self) -> int:
        """Return the number of distinct edge types.

        Returns
        -------
        int
            How many unique edge kinds (node-type pairs) the net
            contains.
        """
        return self._n_edge_types

    def get_neighbor_indices(self, i: SupportsIndex) -> list[int]:
        """Return the slot indices adjacent to slot ``i``.

        Parameters
        ----------
        i : int
            Slot index whose neighbors to list.

        Returns
        -------
        list of int
            Indices of the slots bonded to slot ``i``, drawn from the
            ``NeighborList``.
        """
        return [n.index for n in self.neighbor_list[i]]

    def _ends_of(self, i: SupportsIndex) -> list[Neighbor]:
        """Return the two neighbors of an edge slot, and refuse a node.

        A node can have two neighbors as well, such as a sheet in a stack.
        """
        neighbors = self.neighbor_list[i]
        if self._node_types[i] >= 0:
            raise ValueError(
                f"slot {i} of {self.name} is a node, not an edge. "
                "`edge_indices` has the slots of the edges"
            )
        return neighbors

    def get_edge_length(self, i: SupportsIndex) -> float:
        """Return the through-space length of edge slot ``i``.

        Computes the distance between the edge-center's two node
        neighbors from their displacement vectors. ``Scaler`` uses such
        lengths when sizing the cell to fit the chosen building blocks.

        Parameters
        ----------
        i : int
            Edge slot index (an edge-center with exactly two neighbors).

        Returns
        -------
        float
            Euclidean distance between the edge's two adjacent nodes.

        Raises
        ------
        ValueError
            If the slot is a node.
        """
        n1, n2 = self._ends_of(i)
        diff = n1.distance_vector - n2.distance_vector
        return np.linalg.norm(diff)

    def get_edge_ends(
        self, i: SupportsIndex
    ) -> tuple[int, int, NDArray[np.int64]]:
        """Return the two nodes edge slot ``i`` joins and how.

        The vector along the edge, from the first node to the second, is
        ``positions[j] - positions[i] + image @ cell``.

        Parameters
        ----------
        i : int
            Edge slot index (an edge-center with exactly two neighbors).

        Returns
        -------
        first, second : int
            Slot indices of the nodes, in the order of the neighbor list.
            They are equal if the edge joins a node to its own image.
        image : numpy.ndarray of int, shape (3,)
            Lattice vector from the unit cell of the first node to the
            unit cell of the second.

        Raises
        ------
        ValueError
            If the slot is a node.
        """
        n1, n2 = self._ends_of(i)
        positions = self.atoms.positions
        image = self._images(
            n2.distance_vector - n1.distance_vector,
            positions[n2.index] - positions[n1.index],
        )
        return int(n1.index), int(n2.index), image

    def _images(
        self, vectors: NDArray[np.float64], displacements: NDArray[np.float64]
    ) -> NDArray[np.int64]:
        """Return the lattice vectors by which two sets of vectors differ.

        ``vectors`` run between two slots through whichever images are
        neighbors, ``displacements`` between the same slots in the cell.
        """
        shift = (vectors - displacements) @ np.linalg.inv(cell_of(self.atoms))
        return np.rint(shift).astype(int)
