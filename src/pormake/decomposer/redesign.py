"""New materials from a crystal by exchanging its building units."""

from collections.abc import Mapping
from typing import Protocol, TypedDict, override

from ..assembly.framework import Framework
from ..blocks.periodic_block import Block
from .any_directions import build_any
from .errors import DecompositionError
from .framework_net import FrameworkNet
from .options import STARTING_NETS, StartingNet
from .rebuild import build_from_slots, fill_slots, with_single_edges
from .units import Unit
from .whole_crystal import build_in_crystal, slots_of_nets


def _check_exchange(unit: Unit, block: Block) -> None:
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


class Decomposed(Protocol):
    """What a design has to know of a ``Decomposition``."""

    frameworks: list[FrameworkNet]

    @property
    def name(self) -> str:
        """str: Name of the crystal."""
        ...

    def find(self, name: str) -> list[Unit]:
        """Return the units with a name."""
        ...


class BuildOptions(TypedDict, total=False):
    """The options of :meth:`Design.build`."""

    net: StartingNet
    framework: int | None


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

    def __init__(
        self, decomposition: Decomposed, blocks: Mapping[str, Block]
    ) -> None:
        """Remember what is exchanged."""
        self.decomposition = decomposition
        self.blocks = dict(blocks)

    def replace(self, blocks: Mapping[str, Block]) -> "Design":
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

    def build(
        self, *, net: StartingNet = "crystal", framework: int | None = None
    ) -> Framework:
        """Build the structure.

        Parameters
        ----------
        net : {"crystal", "ideal"}, optional
            Whether to change the crystal, or to build on the regular geometry of
            the net that it is named after. In the crystal every unit that is not
            exchanged keeps its shape and its turn, and moves only as far as the
            new ones ask for. Without any exchange, the result is the crystal
            without what was in its pores.
        framework : int, optional
            Which one to build if the crystal has several separate frameworks, in
            the smallest cell that it has alone. By default, all are built where
            they are in the crystal. How they lie in each other does not follow
            from the parts, so on the regular net this is always one of them, the
            first by default.

        Returns
        -------
        Framework
            The new structure. It is not relaxed. With rods or sheets it has the
            primitive cell, also if the file has a centered one. Layers repeat
            along the first two vectors, chains along the last one. ``info["units"]``
            has the name of the unit whose place it is for every slot, or a tuple
            of names if there are several between two nodes, and ``None`` if there
            is none. ``info["mirrored"]`` lists the slots with mirror images of a
            unit or of the block that was chosen instead.

        Raises
        ------
        DecompositionError
            If the blocks cannot be joined, with the reason.
        """
        if net not in STARTING_NETS:
            raise ValueError(f"net must be 'crystal' or 'ideal', not {net!r}")
        frameworks = self.decomposition.frameworks
        match net:
            case "crystal":
                chosen = (
                    frameworks if framework is None else [frameworks[framework]]
                )
                return build_in_crystal(
                    chosen, self.blocks, is_whole=framework is None
                )
            case "ideal":
                return self._build_ideal(frameworks[framework or 0])

    def _build_ideal(self, chosen: FrameworkNet) -> Framework:
        """Build one framework on the regular geometry of its net."""
        crystal, network, units = chosen.crystal, chosen.network, chosen.units
        if chosen.has_rods:
            # The regular geometry of a net says nothing about rods and sheets.
            return build_any(
                crystal,
                network,
                units,
                self.blocks,
                start="crystal",
                wrap=True,
            )[0]
        if network.rank < 2:
            raise DecompositionError(
                "PORMAKE builds layers and frameworks on a regular net, and this "
                "is a chain"
            )
        topology = chosen.ideal_topology
        network = with_single_edges(network)
        slots = fill_slots(crystal, network, units, self.blocks)
        framework = build_from_slots(topology, slots)
        framework.info["units"] = slots_of_nets(
            [chosen], lambda steps: steps
        ).holding([unit.name for unit, _ in units])
        return framework

    @override
    def __repr__(self) -> str:
        """Return what is exchanged."""
        exchanged = ", ".join(
            f"{name} -> {block.name}" for name, block in self.blocks.items()
        )
        return f"Design: {self.decomposition.name}, {exchanged or 'unchanged'}"
