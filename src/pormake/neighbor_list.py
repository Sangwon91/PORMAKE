"""Connectivity between topology nodes and edge centers.

:class:`Neighbor` is a single (index, distance-vector) record and
:class:`NeighborList` holds the full node-edge connectivity used
everywhere downstream: the
:class:`~pormake.topology.Topology` derives local structures and edge
types from it, and the :class:`~pormake.scaler.Scaler` rewrites it with
rescaled edge geometry after cell optimization.
"""


class Neighbor:
    """Hold a single topology connectivity record.

    A ``Neighbor`` is one entry in a slot's neighbor list: it pairs the
    integer index of an adjacent slot (a node or an edge-center in the
    underlying ``ase.Atoms``) with the displacement vector pointing from
    the owning slot toward that neighbor. Storing the displacement
    (rather than just the index) keeps periodic-boundary information
    intact, which is what lets ``Topology`` recover each slot's local
    geometry and lets the ``Locator`` align building blocks.

    Attributes
    ----------
    index : int
        Index, in the topology's ``ase.Atoms`` object, of the neighboring
        node or edge-center slot.
    distance_vector : numpy.ndarray
        Cartesian displacement from the owning slot to the neighbor; its
        direction defines part of the slot's local structure and its norm
        is the through-space distance.
    """

    def __init__(self, index, distance_vector):
        """Store the neighbor's slot index and displacement vector."""
        self.index = index
        self.distance_vector = distance_vector

    def __repr__(self):
        """Return a one-line ``index``/``distance vector`` summary."""
        return f"index: {self.index}, distance vector: {self.distance_vector}"


class NeighborList:
    """Hold the node-to-edge-center connectivity of a topology.

    The list is indexed by slot: ``neighbor_list[i]`` holds the
    ``Neighbor`` records of slot ``i``. Every edge-center has exactly two
    node neighbors at opposite displacements, and every node as many
    edge-center neighbors as its coordination number. A slot may appear
    more than once among the neighbors of another, reached through
    different unit cells.

    The connectivity is given, not searched for:
    :mod:`~pormake.connectivity` derives it from the symmetry of the net.

    Parameters
    ----------
    data : iterable of iterable of (int, numpy.ndarray)
        Per-slot connectivity, see :meth:`set_data`.
    """

    def __init__(self, data):
        """Store the per-slot ``(index, distance_vector)`` records."""
        self.set_data(data)

    def __getitem__(self, i):
        """Return the list of ``Neighbor`` records for slot ``i``.

        Parameters
        ----------
        i : int
            Slot index (a node or edge-center) in the topology.

        Returns
        -------
        list of Neighbor
            Connectivity records of slot ``i``.
        """
        return self._neighbor_list[i]

    def __iter__(self):
        """Iterate over slots, yielding each slot's ``Neighbor`` list.

        Returns
        -------
        iterator
            Iterator over the per-slot lists of ``Neighbor`` records, in
            slot-index order.
        """
        return iter(self._neighbor_list)

    def set_data(self, data):
        """Replace the connectivity with externally supplied records.

        Rebuilds the internal per-slot adjacency from raw
        ``(index, distance_vector)`` pairs. ``Scaler`` calls this after
        rescaling the topology cell so the neighbor list reflects the new,
        building-block-sized geometry while preserving which slots connect.

        Parameters
        ----------
        data : iterable of iterable of (int, numpy.ndarray)
            Per-slot connectivity. Each inner iterable holds
            ``(index, distance_vector)`` pairs that become ``Neighbor``
            records for that slot.
        """
        self._neighbor_list = [
            [Neighbor(index, vector) for index, vector in neighbors]
            for neighbors in data
        ]

    def __len__(self):
        """Return the number of slots."""
        return len(self._neighbor_list)

    def __repr__(self):
        """Return a multi-line per-slot listing of neighbor counts and records.

        Returns
        -------
        str
            One block per slot showing ``slot: count`` followed by each
            ``Neighbor`` record, for quick inspection of the connectivity.
        """
        output = ""
        for i, neighbor in enumerate(self):
            line = f"{i}: {len(neighbor)}\n"
            for n in neighbor:
                line += f"{n}\n"
            output += line
        return output
