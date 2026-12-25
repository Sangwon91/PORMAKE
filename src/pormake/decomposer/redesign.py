"""New materials from a crystal by exchanging its building units."""

from ..rods_sheets.periodic_builder import PeriodicBuilder, PeriodicBuildError
from .errors import DecompositionError
from .rebuild import build_from_slots, fill_slots, with_single_edges
from .rods import blocks_of_rods, net_between_rods, shrink


def _check_exchange(unit, block):
    """Raise an error if a block cannot take the place of a unit."""
    ours, theirs = getattr(block, "periodicity", 0), len(unit.shape.lattice)
    if ours != theirs:
        kinds = ("a finite unit", "a rod", "a sheet")
        raise ValueError(
            f"{unit.name} is {kinds[theirs]} and {block.name} is {kinds[ours]}"
        )
    if block.n_connection_points != unit.n_connection_points:
        raise ValueError(
            f"{unit.name} has {unit.n_connection_points} connection points "
            f"and {block.name} has {block.n_connection_points}"
        )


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
            for unit in self.decomposition.find(name):
                _check_exchange(unit, block)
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
        ideal = net == "ideal"
        topology = chosen.ideal_topology if ideal else chosen.topology
        network = with_single_edges(network)
        slots = fill_slots(crystal, network, units, self.blocks)
        originals = None if ideal else fill_slots(crystal, network, units)
        return build_from_slots(topology, slots, originals)

    def __repr__(self):
        """Return what is exchanged."""
        exchanged = ", ".join(
            f"{name} -> {block.name}" for name, block in self.blocks.items()
        )
        return f"Design: {self.decomposition.name}, {exchanged or 'unchanged'}"
