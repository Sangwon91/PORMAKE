"""The abstract net that organizes a framework.

This module defines :class:`Topology`, the blueprint that says how many
building-block slots exist and how they connect, without any chemistry
attached yet. Built from a ``.cgd`` file or any other
:class:`~pormake.nets.net.NetDescription`, it classifies slots into node and edge
types (see :class:`~pormake.nets.net_slots.NetSlots`), exposes each slot's
local structure for the :class:`~pormake.assembly.locator.Locator`, and is rescaled by the
:class:`~pormake.assembly.scaler.Scaler` before the :class:`~pormake.assembly.builder.Builder`
populates it with real building blocks.
"""

import copy
import dataclasses
import functools
import itertools
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, override

import ase
import ase.visualize
import numpy as np
from ase.data import chemical_symbols
from numpy.typing import NDArray

from ..platform.ase_values import cell_of
from ..platform.cif import Bond, cif_path, write_cif
from ..platform.input_checks import check_stream, check_type
from ..platform.local_structure import Normalization
from .cgd import format_cgd, read_cgd_nets
from .connectivity import expand
from .neighbor_list import NeighborList
from .net import NetDescription, NetFormatError, plain_net
from .net_slots import NetSlots
from .unit_cell import wrap

if TYPE_CHECKING:
    from _typeshed import SupportsWrite


class Topology(NetSlots):
    """Represent an abstract periodic net that scaffolds a framework.

    A ``Topology`` is the blueprint stage of the PORMAKE pipeline: it is
    read from a ``.cgd`` file (or built from a ``NetDescription`` with
    :meth:`from_net`) and holds the positions, unit cell, and
    connectivity of a net. Geometry lives in an ``ase.Atoms`` object
    where carbon ("C") atoms are node (vertex) slots and oxygen ("O")
    atoms are edge-center slots; integer tags on each atom encode its
    type (tag ``>= 0`` for a node type, tag ``< 0`` for an edge).

    Downstream stages consume this object: the ``Scaler`` rescales its
    cell to fit chosen building blocks, the ``Locator`` aligns each
    ``BuildingBlock`` to the ``LocalStructure`` of the slot it occupies,
    and the ``Builder`` assembles the result into a ``Framework``. A
    "slot" is any node or edge position a building block can fill; an
    "edge type" is the sorted pair of node-types an edge connects.

    The order of slots is part of the interface: nodes by type, then
    edges by tag, each in the order in which the space group generates
    them. So is the order of the neighbors of a slot, which building-block
    permutations refer to: a node lists its edges by ascending slot index,
    an edge its two nodes in the direction the source gives, carried over
    to equivalent edges by the space group.

    Layers and rods are three-dimensional too. Layers repeat along the cell
    vectors ``a`` and ``b`` and rods along ``c``; the remaining cell vectors
    only keep neighboring images apart. No path of edges leads from a slot to
    its periodic image along those non-periodic vectors, though single edges may
    cross the cell boundary because layers and rods often lie on it.

    Parameters
    ----------
    cgd_file : str or pathlib.Path
        Path to the ``.cgd`` file describing the net to parse.
    local_structure_func : callable, optional
        Normalization function forwarded to each ``LocalStructure``
        produced for a slot; controls how raw neighbor directions are
        normalized before the ``Locator`` matches a building block. If
        ``None``, the ``LocalStructure`` default is used.
    copies : int, optional
        Number of separate, interpenetrating nets in the unit cell. Needed
        only for a source whose edges fit several numbers of nets, as some
        weavings in RCSR do; the error message then lists them. Otherwise it
        is checked against the edges.

    Attributes
    ----------
    atoms : ase.Atoms
        Net geometry: "C" atoms are node slots, "O" atoms are
        edge-centers, integer tags encode node/edge type, and
        ``atoms.info`` carries ``"name"``, ``"spacegroup"`` and ``"cn"``.
    net : NetDescription or None
        The description this topology was built from. It keeps describing
        one unit cell of the original net after replication or scaling.
        ``None`` for topologies pickled by version 0.2, which had none.
    name : str
        Net identifier read from the ``.cgd`` file.
    spacegroup : str
        Space-group label of the net.
    neighbor_list : NeighborList
        Node-to-edge-center connectivity used for validation and for
        building local structures.
    local_structure_func : callable or None
        Normalization function applied when constructing each slot's
        ``LocalStructure``.
    cn : list of int
        Per-slot coordination numbers (from ``atoms.info["cn"]``).
    unique_cn : numpy.ndarray
        One coordination number per unique node type, aligned with
        ``unique_node_types``.

    Raises
    ------
    NetFormatError
        If the file is malformed or does not hold exactly one net.
    NetConnectivityError
        If the edges in the file do not give the nodes their declared
        coordination numbers.
    """

    def __init__(
        self,
        cgd_file: str | Path,
        local_structure_func: Normalization | None = None,
        *,
        copies: int | None = None,
    ) -> None:
        """Read the only net in ``cgd_file`` and build its slots."""
        nets = read_cgd_nets(cgd_file)
        if len(nets) > 1:
            raise NetFormatError(
                f"{cgd_file} holds {len(nets)} nets; read it with "
                "pormake.nets.cgd.read_cgd_nets and pick one for Topology.from_net"
            )
        self.net: NetDescription | None = _with_copies(nets[0], copies)
        super().__init__(*_slots_of(self.net), local_structure_func)

    @classmethod
    def from_net(
        cls,
        net: NetDescription,
        local_structure_func: Normalization | None = None,
        *,
        copies: int | None = None,
    ) -> Self:
        """Build a topology from a net description.

        Parameters
        ----------
        net : NetDescription
            Net to build, from any source.
        local_structure_func : callable, optional
            See the class documentation.
        copies : int, optional
            See the class documentation.

        Returns
        -------
        Topology
            The topology of the net.

        Raises
        ------
        NetConnectivityError
            If the description is not consistent.
        """
        topology = cls.__new__(cls)
        check_type(
            net, NetDescription, "a net, such as read_cgd_nets() returns"
        )
        topology.net = _with_copies(net, copies)
        NetSlots.__init__(
            topology, *_slots_of(topology.net), local_structure_func
        )
        return topology

    @property
    def periodicity(self) -> int:
        """Return the number of repeating directions declared by the net source.

        A CGD file with ``GROUP P1`` describes a three-dimensional array even
        if each connected component is a chain. Add ``PERIODICITY 1`` to
        describe a rod with three coordinates per node.

        Returns
        -------
        int
            3 for nets, 2 for layers (repeating along the cell vectors
            ``a`` and ``b``), 1 for rods (repeating along ``c``).
        """
        # Version 0.2, whose topologies have no description, read nets only.
        return 3 if self.net is None else self.net.periodicity

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore a pickled topology, including those of version 0.2."""
        self.__dict__.update({"net": None, **state})

    def copy(self) -> Self:
        """Return a deep, independent copy of this topology.

        Returns
        -------
        Topology
            A fully detached duplicate (geometry, connectivity, and cached
            properties) safe to mutate without affecting the original;
            used, for example, by ``__mul__`` to build a supercell.
        """
        return copy.deepcopy(self)

    def view(
        self, show_edge_centers: bool = True, *args: Any, **kwargs: Any
    ) -> None:
        """Open an interactive ASE viewer of the net.

        Renders the abstract net for visual inspection. The unit cell is
        expanded so vertices and bonds are easy to see; when edge-centers
        are shown their "O" atoms are relabeled "F" purely so the viewer
        draws the node-edge bonds clearly. The geometry of ``self`` is not
        modified (a copy is displayed).

        Parameters
        ----------
        show_edge_centers : bool, optional
            If ``True`` (default), display edge-center slots (relabeled
            for bond visibility); if ``False``, remove them and show only
            nodes.
        *args, **kwargs
            Forwarded to ``ase.visualize.view``.
        """
        atoms = self.atoms.copy()

        if show_edge_centers:
            scale = 3
            # Replace symbol O to F for bond visualization.
            symbols = np.array(atoms.get_chemical_symbols())
            symbols[symbols == "O"] = "F"
            atoms.set_chemical_symbols(symbols)
        else:
            scale = 2
            del atoms[atoms.symbols == "O"]

        # Expand cell for the visualization.
        s = atoms.get_scaled_positions()
        atoms.set_cell(cell_of(atoms) * scale)
        atoms.set_positions(s @ atoms.cell)

        ase.visualize.view(atoms, *args, **kwargs)

    @override
    def __repr__(self) -> str:
        """Return a one-line summary naming the net, its CNs, and edge types.

        Returns
        -------
        str
            Text of the form ``Topology <name>, (cn, ...)-cn, num edge
            types: <n>`` summarizing the coordination numbers of the
            unique node types and the number of edge types.
        """
        msg = f"Topology {self.name}, ("
        for cn in self.unique_cn:
            msg += f"{cn},"
        msg = msg[:-1] + f")-cn, num edge types: {self.n_edge_types}"

        return msg

    def write_cif(
        self,
        filename: str | Path,
        with_edge_atoms: bool = False,
        scale: float = 1.0,
    ) -> None:
        """Write the abstract net to a CIF file for visualization.

        Serializes the net (in P1 symmetry) so it can be inspected in
        crystallography viewers. Slots of different types get different
        chemical symbols as long as there are enough elements, and
        connectivity is emitted as CIF bonds.

        Parameters
        ----------
        filename : str or pathlib.Path
            Output path; a ``.cif`` suffix is appended when absent.
        with_edge_atoms : bool, optional
            If ``True``, write both node and edge-center atoms; if
            ``False`` (default), write only nodes and connect them
            directly through the edge midpoints.
        scale : float, optional
            Multiplier applied to all lengths (default ``1.0``).

        Raises
        ------
        OSError
            If the file cannot be written.
        ValueError
            If ``scale`` is not positive, or an edge reaches five or more
            cells away, for which the format has no code.
        """
        if not 0 < scale < np.inf:
            raise ValueError(f"scale must be a positive number: {scale}")
        slots = (
            np.arange(self.n_slots) if with_edge_atoms else self.node_indices
        )
        # Nodes and edges alternate in a supercell.
        rows = {slot: row for row, slot in enumerate(slots.tolist())}
        connections = []
        for edge in self.edge_indices.tolist():
            n1, n2 = self.neighbor_list[edge]
            if with_edge_atoms:
                connections += [
                    (edge, n1.index, n1.distance_vector),
                    (edge, n2.index, n2.distance_vector),
                ]
            else:
                vector = n2.distance_vector - n1.distance_vector
                connections.append((n1.index, n2.index, vector))

        # Lattice vectors must refer to the positions in the file.
        cell = self.atoms.cell
        fractional = wrap(cell.scaled_positions(self.atoms.positions))
        positions = fractional @ cell
        bonds = [
            Bond(
                rows[i],
                rows[j],
                scale * float(np.linalg.norm(vector)),
                tuple(
                    self._images(vector, positions[j] - positions[i]).tolist()
                ),
            )
            for i, j, vector in connections
        ]

        write_cif(
            cif_path(filename),
            name=self.name,
            cell=scale * self.atoms.cell.array,
            symbols=[_symbol(tag) for tag in self.atoms.get_tags()[slots]],
            fractional=fractional[slots],
            bonds=bonds,
            comments=[f"Topology {self.name}"],
        )

    def write_cgd(self, filename: str | Path) -> None:
        """Write the net to a ``.cgd`` file, which ``Topology`` reads.

        All nodes and edges are listed, without symmetry. Reading the file
        restores the types and classes from a PORMAKE_TYPES comment and
        any linker counts per period from PORMAKE_LINKERS. Slot
        indices of a supercell change when written and read back, because all
        nodes are listed before all edges.

        Parameters
        ----------
        filename : str or pathlib.Path
            Output path; a ``.cgd`` suffix is appended when absent.

        Raises
        ------
        OSError
            If the file cannot be written.
        """
        numbers = {slot: k for k, slot in enumerate(self.node_indices)}
        edges = [self.get_edge_ends(e) for e in self.edge_indices]
        net = plain_net(
            self.name,
            self.atoms.cell.cellpar(),
            self.atoms.get_scaled_positions(wrap=False)[self.node_indices],
            np.array([[numbers[i], numbers[j]] for i, j, _ in edges]),
            np.array([image for *_, image in edges]),
            self.periodicity,
        )
        order = np.concatenate((self.node_indices, self.edge_indices))
        counts = self.atoms.arrays.get("pormake_linkers")
        net = dataclasses.replace(
            net,
            slot_types=tuple(self.node_types[order].tolist()),
            linker_counts=()
            if counts is None
            else tuple(counts[self.edge_indices].tolist()),
        )
        path = Path(filename)
        if path.suffix.lower() != ".cgd":
            path = path.with_name(path.name + ".cgd")
        path.write_text(format_cgd(net), encoding="utf-8", newline="\n")

    def __mul__(self, m: int | np.integer | Iterable[int]) -> Self:
        """Return a supercell of this net replicated along the cell axes.

        Useful for generating frameworks bigger than the primitive net.
        Every copy of a slot keeps its type and the order of its
        neighbors, so permutations stay valid for all copies. The
        original topology is left unchanged.

        Parameters
        ----------
        m : int or sequence of int
            Repetition along the cell vectors, in any form ``ase.Atoms``
            multiplication accepts (e.g. ``2`` or ``(2, 2, 1)``). For a layer
            or a rod, only the directions in which it repeats need a number:
            ``(2, 1)`` is the same as ``(2, 1, 1)`` for a layer. One number
            for all directions also stacks as many layers on each other.

        Raises
        ------
        ValueError
            If the numbers are too many or too few, or not positive.

        Returns
        -------
        Topology
            A new topology representing the requested supercell. Slot
            ``i`` of the unit cell at ``(a, b, c)`` has the index
            ``((a * m[1] + b) * m[2] + c) * n_slots + i``.
        """
        repeats = self._read_repeats(m)
        n = self.n_slots
        counts = [len(neighbors) for neighbors in self.neighbor_list]
        owners = np.repeat(np.arange(n), counts)
        neighbor_slots, vectors = zip(
            *(
                (record.index, record.distance_vector)
                for neighbors in self.neighbor_list
                for record in neighbors
            ),
            strict=True,
        )
        indices = np.array(neighbor_slots)
        positions = self.atoms.positions
        images = self._images(
            np.array(vectors), positions[indices] - positions[owners]
        )

        starts = np.cumsum([0, *counts])
        strides = np.array([repeats[1] * repeats[2], repeats[2], 1])
        records = []
        for block in np.ndindex(*repeats):
            cells = (block + images) % repeats @ strides
            neighbors = list(
                zip((cells * n + indices).tolist(), vectors, strict=True)
            )
            records += [
                neighbors[start:stop]
                for start, stop in itertools.pairwise(starts)
            ]

        supercell = self.copy()
        supercell.atoms = self.atoms * tuple(repeats.tolist())
        _lift_from_faces(supercell.atoms)
        supercell.atoms.info["cn"] = list(self.cn) * int(repeats.prod())
        supercell.neighbor_list = NeighborList(records)
        supercell.update_properties()
        return supercell

    def _read_repeats(
        self, m: int | np.integer | Iterable[int]
    ) -> NDArray[np.int64]:
        """Return the three numbers by which a net is multiplied."""
        repeats = _as_list(m)
        if len(repeats) == self.periodicity == 2:
            repeats = [*repeats, 1]
        elif len(repeats) == self.periodicity == 1:
            repeats = [1, 1, *repeats]
        if len(repeats) != 3 or any(n != int(n) or n < 1 for n in repeats):
            raise ValueError(
                f"{self.name} repeats in {self.periodicity} direction(s), so "
                f"it cannot be multiplied by {m!r}: give one positive whole "
                "number, or one for each direction"
            )
        return np.array(repeats, dtype=int)

    def __rmul__(self, m: int | np.integer | Iterable[int]) -> Self:
        """Return a supercell, supporting ``m * topology`` ordering.

        Parameters
        ----------
        m : int or sequence of int
            Repetition along the cell vectors; see ``__mul__``.

        Returns
        -------
        Topology
            The same supercell ``__mul__`` would produce.
        """
        return self * m

    def describe(
        self,
        symmetry_edge_type: bool = False,
        slot_info: bool = False,
        file: "SupportsWrite[str] | None" = None,
    ) -> None:
        """Print a human-readable summary of the net's structure.

        Writes a formatted report covering the net name and space group,
        slot/type counts, the slot indices grouped by node type and by
        edge type, and optionally a symmetry-based edge grouping and a
        per-slot listing. Intended as a quick, readable inventory of what
        the net offers when choosing building-block assignments.

        Parameters
        ----------
        symmetry_edge_type : bool, optional
            If ``True``, also print edges grouped by their symmetry-based
            (single negative-tag) type. Default ``False``.
        slot_info : bool, optional
            If ``True``, also print a line per slot with its type and
            adjacent slots. Default ``False``.
        file : file-like, optional
            Destination stream for the report. If ``None`` (default),
            ``sys.stdout``.

        Raises
        ------
        TypeError
            If ``file`` cannot be written to, such as the name of a file.
        """
        check_stream(file)

        def comma_numbers(nums: Iterable[int]) -> str:
            """Join numbers into a comma-separated string."""
            return ", ".join([str(n) for n in nums])

        # Alias for print function.
        p = functools.partial(print, file=file)

        def print_slots(indices: list[int]) -> None:
            """Print slot indices, ten on a line."""
            start = "  slot indices: "
            for i in range(0, len(indices), 10):
                p(f"{start}{comma_numbers(indices[i : i + 10])}")
                start = " " * len(start)

        p("=" * 79)
        p(f"Topology {self.name}")
        p(f"Spacegroup: {self.spacegroup}")
        p("-" * 79)

        p(
            f"# of slots: {self.n_slots} "
            f"({self.n_nodes} nodes, {self.n_edges} edges)"
        )
        p(f"# of node types: {self.n_node_types}")
        p(f"# of edge types: {self.n_edge_types}")
        p("")

        p("-" * 79)
        p("Node type information")
        p("-" * 79)
        for t, cn in zip(self.unique_node_types, self.unique_cn, strict=True):
            p(f"Node type: {t}, CN: {cn}")
            indices = np.argwhere(self.node_types == t).reshape(-1).tolist()
            print_slots(indices)
        p("")

        p("-" * 79)
        p("Edge type information (adjacent node types) ")
        p("-" * 79)
        for t in self.unique_edge_types:
            p(f"Edge type: ({t[0]}, {t[1]})")
            condition = self.edge_types == t
            condition = np.all(condition, axis=1)
            indices = np.argwhere(condition).reshape(-1).tolist()
            print_slots(indices)

        if symmetry_edge_type:
            p("")
            p("-" * 79)
            p("Edge type information (symmetry) ")
            p("-" * 79)
            for t in np.unique(-self.node_types[self.edge_indices]):
                t = -t
                p(f"Edge type: {t}")
                condition = self.node_types == t
                indices = np.argwhere(condition).reshape(-1).tolist()
                print_slots(indices)

        if slot_info:
            p("")
            p("-" * 79)
            p("Slot information")
            p("-" * 79)
            for i in range(self.n_slots):
                p(f"[Slot {i}]", end=" ")
                adjacent_slot_indices = comma_numbers(
                    [n.index for n in self.neighbor_list[i]]
                )
                if i in self.node_indices:
                    cn = self.cn[i]
                    p(
                        f"node type: {self.node_types[i]}, CN: {cn}, adjacent "
                        f"slot: {adjacent_slot_indices}"
                    )
                if i in self.edge_indices:
                    t0, t1 = self.edge_types[i]
                    p(
                        f"edge type: ({t0}, {t1}) or {self.node_types[i]}, "
                        f"adjacent slot: {adjacent_slot_indices}"
                    )

        p("=" * 79)


def _slots_of(net: NetDescription) -> tuple[ase.Atoms, NeighborList]:
    """Expand a net into its slots and their neighbors."""
    expanded = expand(net)
    ends = expanded.ends
    vectors = expanded.edge_vectors
    centers = expanded.positions[ends[:, 0]] + 0.5 * vectors
    n_nodes, n_edges = len(expanded.positions), len(ends)
    fractional = wrap(np.vstack([expanded.positions, centers]))

    atoms = ase.Atoms(
        symbols=["C"] * n_nodes + ["O"] * n_edges,
        scaled_positions=fractional,
        cell=expanded.cell,
        tags=np.concatenate([expanded.node_types, -1 - expanded.edge_types]),
        pbc=True,
        info={
            "spacegroup": net.space_group,
            "name": net.name,
            "cn": [
                *expanded.coordination_numbers.tolist(),
                *[2] * n_edges,
            ],
        },
    )

    if net.slot_types:
        _restore_types(net, atoms, ends)
    if net.linker_counts:
        if (
            net.periodicity == 3
            or len(net.linker_counts) != n_edges
            or any(
                type(n) is not int or not 1 <= n <= 2**31 - 1
                for n in net.linker_counts
            )
        ):
            raise NetFormatError(f"net {net.name}: invalid PORMAKE_LINKERS")
        atoms.new_array(
            "pormake_linkers",
            np.array([0] * n_nodes + list(net.linker_counts), dtype=np.int64),
        )
    _lift_from_faces(atoms)

    half = 0.5 * vectors @ expanded.cell
    records: list[list[tuple[int, NDArray[np.float64]]]] = [
        [] for _ in range(n_nodes + n_edges)
    ]
    for e, ((i, j), d) in enumerate(
        zip(ends.tolist(), half, strict=True), start=n_nodes
    ):
        records[e] = [(i, -d), (j, d)]
        records[i].append((e, d))
        records[j].append((e, -d))
    return atoms, NeighborList(records)


def _restore_types(
    net: NetDescription, atoms: ase.Atoms, ends: NDArray[np.int64]
) -> None:
    """A type has one degree, and a class has one pair of end types."""
    tags = net.slot_types
    n = len(atoms) - len(ends)
    if (
        len(tags) != len(atoms)
        or any(not 0 <= t < n for t in tags[:n])
        or any(not -len(ends) <= t < 0 for t in tags[n:])
    ):
        raise NetFormatError(f"net {net.name}: invalid PORMAKE_TYPES")
    degrees: dict[int, int] = {}
    for t, degree in zip(tags[:n], atoms.info["cn"][:n], strict=True):
        if degrees.setdefault(t, degree) != degree:
            raise NetFormatError(f"node type {t} has different degrees")
    pairs: dict[int, list[int]] = {}
    for t, (i, j) in zip(tags[n:], ends.tolist(), strict=True):
        pair = sorted([tags[i], tags[j]])
        if pairs.setdefault(t, pair) != pair:
            raise NetFormatError(f"edge class {t} has different end types")
    atoms.set_tags(tags)


def _with_copies(net: NetDescription, copies: int | None) -> NetDescription:
    """Return ``net`` with the number of copies, if one is given."""
    if copies is None:
        return net
    if isinstance(copies, bool) or copies != int(copies) or copies < 1:
        raise ValueError(f"copies must be a positive integer, not {copies!r}")
    return dataclasses.replace(net, copies=int(copies))


def check_topology(given: object) -> None:
    """Refuse what is no net, such as the name of one.

    Raises
    ------
    TypeError
        If it is something else than a :class:`Topology`.
    """
    check_type(
        given, Topology, 'a Topology, such as Database().get_topo("pcu")'
    )


def _as_list(
    m: int | np.integer | Iterable[int],
) -> list[int] | list[int | np.integer]:
    """Return one number for every direction, or the numbers that are given."""
    match m:
        case int() | np.integer():
            return [m] * 3
        case Iterable():
            pass
    # This refuses whatever holds no numbers.
    return list(m)


def _lift_from_faces(atoms: ase.Atoms) -> None:
    """Move slots that lie on a face of the cell to its inner side.

    ``ase`` keeps Cartesian coordinates, from which a fractional 0 may come
    back as -1e-17. Whoever wraps such a slot into the cell gets the one on
    the opposite face, which is not the one the neighbor list refers to.
    """
    fractional = atoms.cell.scaled_positions(atoms.positions)
    if (fractional < 0).any():
        atoms.positions += 1e-12 * (fractional < 1e-12) @ atoms.cell


def _symbol(tag: int | np.integer) -> str:
    """Map the tag of a slot to a chemical symbol.

    Node types count up from nitrogen and edge types down from carbon. Nets
    of low symmetry have more types than there are elements, so the
    sequence starts over at its end.
    """
    return chemical_symbols[(tag + 6) % (len(chemical_symbols) - 1) + 1]
