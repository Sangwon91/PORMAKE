"""One framework of a crystal with the net its units lie on."""

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import override

import numpy as np

from ..database import Database
from ..database.net_identity import (
    Correspondence,
    NetIdentity,
    identify,
    identify_as,
)
from ..nets.periodic_graph import PeriodicGraph
from ..nets.topology import Topology
from ..rods_sheets.periodic_builder import stack
from .blocks_by_type import (
    BlocksByType,
    choose_by_type,
    choose_for_stack,
    choose_on_crystal,
    units_on_net,
)
from .crystal import Crystal
from .errors import DecompositionError
from .network import Network, find_network
from .rebuild import (
    drawn_net,
    ideal_net,
    net_of_crystal,
    place_vertices,
    with_single_edges,
)
from .rods import RodNet, net_between_rods, place_rods, shrink
from .units import Unit, UnitCopy


class NamedNet(ABC):
    """What can be said about a net once it was compared with the known ones."""

    @cached_property
    @abstractmethod
    def identity(self) -> NetIdentity | None:
        """NetIdentity or None: Which known net this is."""

    @cached_property
    @abstractmethod
    def problem(self) -> str:
        """str: Why there is no net, empty if there is one."""

    @property
    @abstractmethod
    def periodicity(self) -> int:
        """int: Number of directions in which the net repeats."""

    @cached_property
    @abstractmethod
    def coordination(self) -> dict[tuple[str, int], int]:
        """dict: Number of vertices per cell, by what they are and by neighbors."""

    @cached_property
    def simplified_names(self) -> tuple[str, ...]:
        """tuple of str: Names if linkers between the same nodes were one."""
        return ()

    @property
    def names(self) -> tuple[str, ...]:
        """tuple of str: All names of the net, the most common one first."""
        return () if self.identity is None else tuple(self.identity.names)

    @property
    def name(self) -> str | None:
        """str or None: The most common name of the net."""
        return self.names[0] if self.names else None

    @property
    def certainty(self) -> str:
        """str: What the name, or that there is none, is worth."""
        if self.identity is None:
            return self.problem
        return str(self.identity.certainty)

    @property
    def notes(self) -> tuple[str, ...]:
        """tuple of str: What limits the search for the name."""
        return () if self.identity is None else tuple(self.identity.notes)

    def describe(self) -> str:
        """Return the net in a few words."""
        if self.name:
            text = f"{self.name} ({self.certainty})"
            if others := self.names[1:]:
                text += f", also called {', '.join(others)}"
            return text
        if self.identity is None:
            return f"none, {self.certainty}"
        kind = {3: "net", 2: "layer", 1: "chain"}.get(self.periodicity, "net")
        degrees = sorted({n for _, n in self.coordination})
        text = (
            f"a {kind} without a known name ({self.certainty}), "
            f"{','.join(map(str, degrees))}-connected"
        )
        if self.simplified_names:
            text += (
                f", which is {self.simplified_names[0]} if linkers that join "
                "the same two nodes count as one edge"
            )
        return text


@dataclass(eq=False)
class FrameworkNet(NamedNet):
    """One framework of a crystal: its units and how they are joined.

    Attributes
    ----------
    crystal : Crystal
        The crystal that contains the framework. With rods or sheets, this has a
        primitive cell and only the atoms of the frameworks.
    network : Network
        Vertices and edges.
    units : list of (Unit, Member)
        The unit of every fragment of the framework.
    copies : int
        Number of separate copies of this framework that the lattice
        translations of the crystal generate.
    database : Database
        Known nets.
    """

    crystal: Crystal
    network: Network
    units: list[UnitCopy]
    copies: int
    database: Database = field(repr=False)

    @property
    def has_rods(self) -> bool:
        """bool: Whether any units are rods or sheets."""
        return any(unit.is_periodic for unit, _ in self.units)

    @cached_property
    @override
    def problem(self) -> str:
        """str: Why the framework has no net; empty if it has one."""
        if not self.network.edges:
            return "it has no edges"
        if self.has_rods:
            try:
                self._shrunk  # noqa: B018
            except DecompositionError as error:
                return str(error)
        return ""

    @cached_property
    def _shrunk(self) -> RodNet:
        """The net between rods or sheets."""
        return shrink(self.network, self.units)

    @property
    def graph(self) -> PeriodicGraph | None:
        """PeriodicGraph or None: The net without coordinates, if any."""
        if self.problem:
            return None
        if self.has_rods:
            return place_rods(self.crystal, self._shrunk)[0]
        return self.network.graph

    @cached_property
    @override
    def identity(self) -> NetIdentity | None:
        """NetIdentity or None: Which known net this is.

        Stacked sheets are the net that :func:`pormake.stack` makes. Databases
        list chains only as parts of other nets, where they wind around each
        other as sheets cannot.
        """
        graph = self.graph
        if graph is None:
            return None
        if self.is_stack:
            return identify_as(graph, stack())
        return identify(graph, self.database)

    @cached_property
    def is_stack(self) -> bool:
        """bool: Whether the framework consists of sheets joined by linkers."""
        graph = self.graph
        return (
            graph is not None
            and all(
                len(self.units[f][0].shape.lattice) == 2
                for f in self.network.vertices
            )
            and identify_as(graph, stack()).name is not None
        )

    @cached_property
    def _correspondence(self) -> Correspondence | None:
        """Correspondence or None: How the units lie on the net called ``name``.

        A symmetric net can be laid on itself in many ways. This is the one that
        is closest to the crystal. To find it takes much longer than the name.
        """
        if self.name is None:
            return None
        cell, positions = place_vertices(self.crystal, self.network)
        identity = identify(
            self.network.graph, self.database, cell=cell, positions=positions
        )
        return identity.correspondences.get(self.name)

    @cached_property
    def topology(self) -> Topology:
        """Topology: The net in the geometry of the crystal.

        Raises
        ------
        DecompositionError
            If there is no net. The message gives the reason.
        """
        try:
            return self._own_choice.topology
        except DecompositionError:
            # A net can still be drawn when an edge cannot take its units.
            return self._geometry

    @cached_property
    def _linker_counts(self) -> tuple[int, ...]:
        """Return bundle sizes where swapping the bundles can change the formula."""
        if self.has_rods:
            vertices, edges = self._placed_units
            if (
                all(unit.is_periodic for unit in vertices)
                and None not in edges
                and len({unit.family for unit in edges if unit is not None}) > 1
            ):
                return tuple(map(len, self._shrunk.bundles))
        return ()

    @cached_property
    def _own_choice(self) -> BlocksByType:
        """Keep linker multiplicities in the slot array and its description."""
        topology = self._geometry
        choice = choose_on_crystal(topology, *self._placed_units)
        if self._linker_counts:
            counts = np.zeros(topology.n_slots, dtype=np.int64)
            counts[topology.edge_indices] = self._linker_counts
            topology.atoms.set_array("pormake_linkers", counts)
            assert topology.net is not None
            topology.net = replace(
                topology.net,
                slot_types=tuple(topology.node_types.tolist()),
                linker_counts=self._linker_counts,
            )
        return choice

    @cached_property
    def _geometry(self) -> Topology:
        if self.problem:
            raise DecompositionError(f"There is no net: {self.problem}.")
        name = self.crystal.name
        try:
            if self.has_rods:
                return net_between_rods(self.crystal, self._shrunk, name)
            return net_of_crystal(self.crystal, self._single, name)
        except ValueError as error:
            raise DecompositionError(f"There is no net: {error}.") from error

    @cached_property
    def ideal_topology(self) -> Topology:
        """Topology: The same slots as in :attr:`topology`, but regular.

        Its geometry is that of the known net that is named first. If no known
        net has a slot for every unit, the net is drawn from its connectivity
        alone; see :attr:`is_drawn`.

        Raises
        ------
        DecompositionError
            If there is no such net. The message gives the reason.
        """
        if self.has_rods:
            raise DecompositionError(
                "rods and sheets are built from the connections of a net "
                "alone, so the result is the same as on the net of the crystal"
            )
        if self._known_topology is not None:
            return self._known_topology
        try:
            return drawn_net(self._single, self.name or "unnamed")
        except ValueError as error:
            raise DecompositionError(str(error.args[0])) from error

    @property
    def is_drawn(self) -> bool:
        """bool: Whether :attr:`ideal_topology` is not a known net.

        This is so if the net has no known name, if several linkers join the
        same two nodes, where a known net has a single edge, or if the known net
        has two vertices at the same position. Every vertex is then at the
        centroid of its neighbors, as in many known nets.
        """
        return not self.has_rods and self._known_topology is None

    @cached_property
    def _known_topology(self) -> Topology | None:
        """The net in the geometry of the known one, None if that is impossible."""
        if (
            self.has_parallel_edges
            or self.name is None
            or self._correspondence is None
        ):
            return None
        try:
            known = self.database.get_topology(self.name)
        except (KeyError, ValueError) as error:
            raise DecompositionError(str(error.args[0])) from error
        try:
            return ideal_net(
                self.network, known, self._correspondence, self.name
            )
        except ValueError:
            return None

    @cached_property
    def _single(self) -> Network:
        return with_single_edges(self.network)

    @cached_property
    def _placed_units(self) -> tuple[list[Unit], list[Unit | None]]:
        """The units on the vertices and on the edges, in order."""
        if self.has_rods:
            vertices = self._shrunk.vertices
            bundles, ends = self._shrunk.bundles, self._shrunk.ends
        else:
            vertices = self._single.vertices
            bundles = [[edge] for edge in self._single.edges]
            ends = [edge.ends for edge in self._single.edges]
        return units_on_net(
            vertices,
            self.units,
            bundles,
            ends,
            with_rods=self.has_rods,
        )

    @property
    def units_by_slot(self) -> list[Unit | None]:
        """list of Unit or None: The unit on each slot of :attr:`topology`.

        It is ``None`` where two nodes are bonded without a linker. The blocks
        of these units form a list that :meth:`Builder.build` takes.

        Raises
        ------
        DecompositionError
            If an edge holds more than one linker. The message gives the reason.
        """
        vertices, edges = self._placed_units
        return [*vertices, *edges]

    @cached_property
    def blocks_by_type(self) -> BlocksByType:
        """BlocksByType: A net and the units assigned to its slot types.

        With them, :meth:`Builder.build_by_type` builds a framework of the same
        kind. It uses the partners recorded on the blocks to orient them.
        Copies of one unit can have different partners. Check
        :func:`~pormake.find_doubts` for changes of partner element or use
        :meth:`Decomposition.build` to preserve each bond of the crystal.

        Raises
        ------
        DecompositionError
            If the units cannot be placed on a net. The message gives the
            reason.
        """
        if not self.network.edges:
            raise DecompositionError("There is no net: it has no edges.")
        if not self.has_rods and self._single is not self.network:
            return self.blocks_on_crystal
        try:
            return self._known_choice()
        except DecompositionError:
            return self.blocks_on_crystal

    @cached_property
    def blocks_on_crystal(self) -> BlocksByType:
        """BlocksByType: The units in the geometry of the crystal.

        This choice keeps each conformation, even when a known net fits. It uses
        only the blocks and topology that :meth:`Decomposition.write` saves.
        """
        if not self.has_rods and any(
            len(edge.steps) > 1 for edge in self._single.edges
        ):
            return self._with_chains()
        return self._own_choice

    def _with_chains(self) -> BlocksByType:
        """Give consecutive linkers two neighbours each on a separate net.

        Keep the slots of the original topology, where the whole chain is
        one rigid block for the proof and for rebuilding the crystal.
        """
        part = self.network.part
        vertices = set(self._single.vertices)
        for edge in self._single.edges:
            if len(edge.steps) > 1:
                vertices.update(step.fragment for step in edge.steps)
        network = find_network(
            part, [f in vertices for f in range(len(part.fragments))]
        )
        placed = units_on_net(
            network.vertices,
            self.units,
            [[e] for e in network.edges],
            [e.ends for e in network.edges],
            with_rods=False,
        )
        try:
            topology = net_of_crystal(self.crystal, network, self.crystal.name)
        except ValueError as error:
            raise DecompositionError(str(error)) from error
        return choose_on_crystal(topology, *placed)

    def _known_choice(self) -> BlocksByType:
        """Use the regular net when one unit suffices for each type."""
        vertices, edges = self._placed_units
        if self._linker_counts:
            # A catalog type specifies the linker but not how many copies
            # connect two neighbors in each period of the crystal.
            return self.blocks_on_crystal
        if self.graph is not None and self.is_stack:
            return choose_for_stack(self.graph, vertices, edges)
        if self.name is None or self.identity is None:
            raise DecompositionError("The net has no known name.")
        correspondence = self.identity.correspondences.get(self.name)
        if correspondence is None:
            raise DecompositionError(
                "It is not known which unit belongs in which slot."
            )
        return choose_by_type(
            self.database.get_topology(self.name),
            correspondence,
            vertices,
            edges,
        )

    @property
    def has_parallel_edges(self) -> bool:
        """bool: Whether several linkers join the same two nodes."""
        if self.has_rods:
            return False
        graph = self.network.graph
        return graph.without_parallel_edges().n_edges < graph.n_edges

    @cached_property
    @override
    def simplified_names(self) -> tuple[str, ...]:
        """tuple of str: Names of the net with parallel linkers counted as one.

        Parallel linkers are several linkers between the same two nodes.
        """
        if not self.has_parallel_edges:
            return ()
        graph = self.network.graph.without_parallel_edges()
        return tuple(identify(graph, self.database).names)

    @property
    @override
    def periodicity(self) -> int:
        """int: Number of directions in which the net repeats."""
        blocks = max((len(unit.shape.lattice) for unit, _ in self.units))
        return self.network.rank - blocks

    @cached_property
    @override
    def coordination(self) -> dict[tuple[str, int], int]:
        """dict: Number of vertices per cell, by unit and coordination number.

        The keys are ``(unit name, coordination number)``.
        """
        ends = [edge.ends for edge in self.network.edges]
        vertices = self.network.vertices
        if self.has_rods and not self.problem:
            ends = self._shrunk.ends
            vertices = self._shrunk.vertices
        degrees = Counter(v for pair in ends for v in pair)
        found = Counter(
            (self.units[f][0].name, degrees[v]) for v, f in enumerate(vertices)
        )
        return dict(sorted(found.items()))

    @override
    def __repr__(self) -> str:
        """Return the name of the net and its size."""
        return (
            f"FrameworkNet: {self.describe()}, "
            f"{len(self.network.vertices)} vertices, "
            f"{len(self.network.edges)} edges"
        )
