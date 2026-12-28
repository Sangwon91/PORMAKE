"""New materials from a crystal by exchanging its building units."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Protocol, TypedDict, Unpack, override

from ..assembly.framework import Framework
from ..blocks.periodic_block import Block, check_block
from ..platform.input_checks import check_type
from .any_directions import build_any
from .errors import DecompositionError
from .exchanges import BlockFit, can_replace, known_blocks, rank_in_steps
from .framework_net import FrameworkNet
from .options import STARTING_NETS, StartingNet
from .rebuild import build_from_slots, fill_slots, with_single_edges
from .units import Unit
from .whole_crystal import build_in_crystal, slots_of_nets


def _check_exchange(unit: Unit, block: Block) -> None:
    """Raise an error if a block cannot take the place of a unit."""
    check_block(block)
    if can_replace(unit, block):
        return
    ours, theirs = getattr(block, "periodicity", 0), len(unit.shape.lattice)
    if ours != theirs:
        kinds = ("a finite unit", "a rod", "a sheet")
        raise ValueError(
            f"{unit.name} is {kinds[theirs]} and {block.name} is {kinds[ours]}"
        )
    if unit.n_connection_points == block.n_connection_points:
        raise ValueError(
            f"{block.name} cannot replace {unit.name}: each connection point "
            "needs the same number of bonds, or a single atom that forms all "
            "of them"
        )
    raise ValueError(
        f"{unit.name} has {unit.n_connection_points} connection points "
        f"and {block.name} has {block.n_connection_points}"
    )


def _check_net(net: str) -> None:
    """Raise an error if there is no such net to start from."""
    if net not in STARTING_NETS:
        raise ValueError(f"net must be 'crystal' or 'ideal', not {net!r}")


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
    """A crystal in which some building units are replaced by other blocks.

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
        """Replace more units.

        Parameters
        ----------
        blocks : dict
            See :meth:`Decomposition.replace`.

        Returns
        -------
        Design
            A new design with all replacements.

        Raises
        ------
        KeyError
            If a name is not that of a unit of the crystal.
        ValueError
            If a new block has a different number of connection points than the
            unit, or repeats in a different number of directions.
        """
        check_type(
            blocks,
            Mapping,
            'a dictionary such as {"linker1": block} as blocks',
        )
        chosen = dict(self.blocks)
        for name, block in blocks.items():
            for unit in self.decomposition.find(name):
                _check_exchange(unit, block)
                chosen[unit.name] = block
        return Design(self.decomposition, chosen)

    def rank_blocks(
        self,
        name: str,
        blocks: Iterable[Block] | None = None,
        *,
        n_built: int = 20,
        **options: Unpack[BuildOptions],
    ) -> list[BlockFit]:
        """Rank blocks by how well they fit in place of a unit, best first.

        Every block is compared with the unit: the directions of its bonds, its
        size, and the elements at its ends. The best ones are then built into
        the crystal, together with all other replacements of this design. That
        takes seconds for a crystal with a few hundred atoms.

        Parameters
        ----------
        name : str
            See :meth:`Decomposition.replace`.
        blocks : iterable of BuildingBlock or PeriodicBlock, optional
            The candidates. Those that have a different number of connection
            points than the unit are left out, as are those with incompatible
            bond counts or periods. By default, these are all blocks of the
            database that the crystal was compared with, and the bundled rods or
            sheets if the unit is one.
        n_built : int, optional
            How many of them are built.
        **options
            Options for :meth:`build`.

        Returns
        -------
        list of BlockFit
            Blocks whose ends are of the same elements as those of the unit come
            before the others. Within each of these two groups, blocks that were
            built come first: sound structures by their strain, then those with
            doubts, then those whose atoms overlap. Blocks that were not built
            follow by the directions of their bonds and, where these are about
            the same, by how close their size is to that of the unit. Blocks
            that cannot be built come last.

        Raises
        ------
        KeyError
            If the name is not that of a unit of the crystal.
        ValueError
            If one of the blocks is invalid, so that nothing can be built with
            it.

        Examples
        --------
        >>> import pormake as pm
        >>> parts = pm.decompose("MOF-5.cif")
        >>> longer = parts.replace({"linker1": pm.Database().get_bb("E34")})
        >>> [fit.name for fit in longer.rank_blocks("node1", n_built=3)[:3]]
        ['N16', 'N214', 'N577']
        """
        *_, fits = self.rank_blocks_in_steps(
            name, blocks, n_built=n_built, **options
        )
        return fits

    def rank_blocks_in_steps(
        self,
        name: str,
        blocks: Iterable[Block] | None = None,
        *,
        n_built: int = 20,
        **options: Unpack[BuildOptions],
    ) -> Iterator[list[BlockFit]]:
        """Do the same as :meth:`rank_blocks`, with a ranking after each build.

        Parameters
        ----------
        name, blocks, n_built, **options
            See :meth:`rank_blocks`.

        Yields
        ------
        list of BlockFit
            All blocks, the best first: once before the first one is built, and
            again after each build.
        """
        units = self.decomposition.find(name)
        _check_net(options.get("net", "crystal"))
        if n_built < 0:
            raise ValueError(f"n_built must not be negative: {n_built}")
        if blocks is None:
            net = self.decomposition.frameworks[0]
            blocks = known_blocks(
                units[0], net.database, with_rods=net.has_rods
            )
        candidates = list(blocks)
        for block in candidates:
            check_block(block)
        return rank_in_steps(
            units,
            candidates,
            lambda block: self.replace({name: block}).build(**options),
            n_built,
        )

    def build(
        self, *, net: StartingNet = "crystal", framework: int | None = None
    ) -> Framework:
        """Build the structure.

        Parameters
        ----------
        net : {"crystal", "ideal"}, optional
            Whether to change the crystal (``"crystal"``) or to build on the
            regular geometry of the net that it is named after (``"ideal"``). A
            net without a known name is drawn from its connectivity alone. In
            the crystal, every unit that is not replaced keeps its geometry and
            orientation, and moves only as far as the new blocks require.
            Without any replacement, the result is the crystal without the
            contents of its pores.
        framework : int, optional
            Index of the framework to build if the crystal has several separate
            ones, in the smallest cell that this framework has alone. By
            default, all are built at their positions in the crystal. How they
            interpenetrate does not follow from the parts, so on the regular net
            only one of them is built, by default the first.

        Returns
        -------
        Framework
            The new structure. It is not relaxed. With rods or sheets it has the
            primitive cell, even if the file has a centered one. Layers repeat
            along the first two vectors, chains along the last one.
            ``info["units"]`` gives, for every slot, the name of the unit that
            was there in the crystal: a tuple of names if several linkers join
            the same two nodes, and ``None`` if there is no linker.
            ``info["mirrored"]`` lists the slots that hold a mirror image of a
            unit or of its replacement.

        Raises
        ------
        DecompositionError
            If the blocks cannot be joined. The message gives the reason.
        """
        _check_net(net)
        frameworks = self.decomposition.frameworks
        if framework is not None and framework not in range(len(frameworks)):
            raise IndexError(
                f"framework must be the number of a framework, 0 to "
                f"{len(frameworks) - 1}, not {framework!r}"
            )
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
