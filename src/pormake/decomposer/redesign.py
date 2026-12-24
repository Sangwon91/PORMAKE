"""New materials from a crystal by exchanging its building units."""

from ..periodic_builder import PeriodicBuilder, PeriodicBuildError
from .errors import DecompositionError
from .rebuild import (
    build_in_geometry_of_crystal,
    build_on_ideal_net,
    fill_slots,
    with_single_edges,
)
from .rods import blocks_of_rods, net_between_rods, shrink


class Design:
    """A crystal in which some building units are exchanged for others.

    Parameters
    ----------
    decomposition : Decomposition
        The crystal it starts from.
    blocks : dict
        New blocks by the name of the unit.

    Attributes
    ----------
    decomposition : Decomposition
        The crystal it starts from.
    blocks : dict
        New blocks by the name of the unit.
    """

    def __init__(self, decomposition, blocks):
        """Remember what is exchanged."""
        self.decomposition = decomposition
        self.blocks = dict(blocks)

    def replace(self, blocks):
        """Exchange more units.

        Parameters
        ----------
        blocks : dict
            See :meth:`Decomposition.replace`.

        Returns
        -------
        Design
            A new object with all exchanges.

        Raises
        ------
        KeyError
            If a name is no unit of the crystal.
        ValueError
            If a new block has another number of connection points, or repeats
            in other directions than the unit.
        """
        chosen = dict(self.blocks)
        for name, block in blocks.items():
            unit = self.decomposition.unit(name)
            ours = getattr(block, "periodicity", 0)
            if ours != len(unit.shape.lattice):
                kinds = ("a finite unit", "a rod", "a sheet")
                raise ValueError(
                    f"{unit.name} is {kinds[len(unit.shape.lattice)]} and "
                    f"{block.name} is {kinds[ours]}"
                )
            if block.n_connection_points != unit.n_connection_points:
                raise ValueError(
                    f"{unit.name} has {unit.n_connection_points} connection "
                    f"points and {block.name} has {block.n_connection_points}"
                )
            chosen[unit.name] = block
        return Design(self.decomposition, chosen)

    def build(self, *, net="crystal", framework=0):
        """Build the structure.

        Parameters
        ----------
        net : {"crystal", "ideal"}, optional
            Whether to start from the net as it is in the crystal, with the
            blocks as they are oriented there, or from the regular geometry of
            the net it is named after.
        framework : int, optional
            Which one to build if the crystal has several separate frameworks.
            How they interpenetrate does not follow from the parts.

        Returns
        -------
        Framework
            The new structure, scaled to its blocks. It is not relaxed.

        Raises
        ------
        DecompositionError
            If the blocks cannot be joined, with the reason.
        """
        if net not in ("crystal", "ideal"):
            raise ValueError(f"net must be 'crystal' or 'ideal', not {net!r}")
        chosen = self.decomposition.frameworks[framework]
        crystal, network, units = chosen.crystal, chosen.network, chosen.units
        if chosen.has_rods:
            between = shrink(network)
            blocks = blocks_of_rods(between, units, self.blocks)
            topology = net_between_rods(crystal, between, crystal.name)
            try:
                return PeriodicBuilder().build(topology, blocks)
            except PeriodicBuildError as error:
                raise DecompositionError(str(error)) from error
        if network.rank < 2:
            raise DecompositionError(
                "PORMAKE builds layers and frameworks, and this is a chain"
            )
        if net == "crystal":
            slots = fill_slots(
                crystal, with_single_edges(network), units, self.blocks
            )
            return build_in_geometry_of_crystal(crystal, network, slots)
        name = chosen.name
        if name is None or name not in chosen.identity.correspondences:
            raise DecompositionError(
                "the net has no known name, so there is no ideal one"
            )
        return build_on_ideal_net(
            crystal,
            network,
            units,
            chosen.database.get_topology(name),
            chosen.identity.correspondences[name],
            self.blocks,
        )[0]

    def __repr__(self):
        """Return what is exchanged."""
        exchanged = ", ".join(
            f"{name} -> {block.name}" for name, block in self.blocks.items()
        )
        return f"Design: {self.decomposition.name}, {exchanged or 'unchanged'}"
