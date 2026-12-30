"""Assemble building blocks onto a topology into a Framework.

This module hosts :class:`Builder`, the orchestrator that turns an
abstract net (a :class:`~pormake.nets.topology.Topology`) plus a set of
molecular fragments (:class:`~pormake.blocks.building_block.BuildingBlock`)
into a concrete periodic structure (:class:`~pormake.assembly.framework.Framework`).

The build proceeds in stages:

1. find every good way to put each node block on its slot
   (:mod:`~pormake.assembly.fits`), and decide which end of every linker goes where;
2. where nodes fit equally well in several orientations, pick the ones that
   suit their neighbors and the shape of the net
   (:mod:`~pormake.assembly.orientation`);
3. assemble the structure: rescale the net to the real building-block sizes
   with the :class:`~pormake.assembly.scaler.Scaler`, place the nodes on it, lay the
   linkers between them, turned to match their neighbors
   (:mod:`~pormake.assembly.twist`), fit the cell of layers and rods to their atoms
   (:mod:`~pormake.assembly.layers`), drop the "X" connection points and fuse the bonds
   they stood for;
4. pick the orientations again now that the shape of the net is known, and
   keep the best structure;
5. let all blocks settle together with the cell (:mod:`~pormake.assembly.settling`);
6. turn the methyl groups by the symmetry of all other atoms
   (:mod:`~pormake.assembly.methyl_symmetry`);
7. exchange the blocks that only take the place of others, such as the caps of
   a missing linker (:mod:`~pormake.assembly.capping`). Up to here the others stand in
   their slots, so a defect moves nothing else.

Without optimization, or with a custom locator, the
:class:`~pormake.assembly.locator.Locator` alone decides how the nodes are placed, and
nothing settles.
"""

import math
from collections.abc import Sequence
from types import NoneType
from typing import TypedDict, Unpack

import numpy as np

from ..blocks.periodic_block import Block
from ..nets.repeats import repeat
from ..nets.topology import Topology, check_topology
from ..platform.input_checks import check_type

# Scripts for version 0.2 find it here, too.
from ..platform.local_structure import LocalStructure as LocalStructure
from ..platform.log import logger
from .alike import turn_methyls_together
from .build_input import (
    GivenPermutations,
    check_input,
    check_permutations,
    permutations_by_slot,
    report_unused_mirror_images,
    share_equal_blocks,
    symmetrize_blocks,
)
from .capping import find_stand_ins
from .cells import place_blocks
from .doubts import find_doubts
from .exchange import exchange

# Others find it here, next to the builder that warns of worse fits.
from .fits import GOOD_FIT as GOOD_FIT
from .fits import mirror_gain
from .framework import Framework
from .layers import gather
from .locator import Locator
from .report import describe, describe_doubts, report_mirrored
from .scaler import Scaler
from .task import Options, make_task
from .typed_blocks import (
    EdgeBlocks,
    NodeBlocks,
    blocks_by_slot,
    warn_missing_linkers,
)

# Up to this number of atoms, a larger cell is taken without asking.
MAX_ENLARGED_ATOMS = 5000


# bb: building block.
class _BuildOptions(TypedDict, total=False):
    """The options of :meth:`Builder.build`, which says what they mean."""

    permutations: GivenPermutations | None
    accuracy: int
    wrap: bool
    optimize_orientation: bool
    gap: float
    mirror: bool | None
    settle: bool
    symmetrize: float | bool
    max_enlarged_atoms: int


class Builder:
    """Orchestrate assembly of a framework from blocks and a topology.

    Holds the two pluggable strategy objects the assembly depends on --
    a :class:`~pormake.assembly.locator.Locator` for orienting building blocks
    onto slots and a :class:`~pormake.assembly.scaler.Scaler` for resizing the
    topology cell -- and exposes :meth:`build` (and the per-type
    convenience wrappers) to run the full pipeline. Keeping locator and
    scaler injectable lets callers swap matching/scaling behavior without
    touching the orchestration logic.

    A locator of any class but :class:`~pormake.assembly.locator.Locator` itself has
    the last word on every orientation, as if :meth:`build` were called with
    ``optimize_orientation=False``. A custom scaler also has the last word,
    as if ``settle`` were ``False``, unless it allows the blocks to settle in
    its fixed cell.

    Parameters
    ----------
    locator : Locator, optional
        Strategy for finding the best orientation and permutation of a
        building block on a slot. A default :class:`Locator` is created
        when omitted.
    scaler : Scaler, optional
        Strategy for rescaling the topology unit cell to match real
        building-block sizes. A default :class:`Scaler` is created when
        omitted.

    Attributes
    ----------
    locator : Locator
        The orientation/permutation matcher used during the build.
    scaler : Scaler
        The cell-rescaling strategy used during the build.
    """

    # A block that nearly equals its mirror image is placed as the one of the two
    # that suits its neighbors better, even if its permutation is given. Whoever
    # knows the hands of these blocks, such as the decomposer, sets this.
    keeps_given_hands = False

    def __init__(
        self, locator: Locator | None = None, scaler: Scaler | None = None
    ) -> None:
        """Store the locator and scaler, creating defaults if needed."""
        for name, given, method in [
            ("locator", locator, "locate"),
            ("scaler", scaler, "scale"),
        ]:
            # Any class with the same methods will do, but no class itself.
            if given is not None and (
                isinstance(given, type)
                or not callable(getattr(given, method, None))
            ):
                raise TypeError(
                    f"{name} must be a {name.title()}, such as "
                    f"pormake.{name.title()}(), or None, not {given!r}"
                )
        self.locator = Locator() if locator is None else locator
        self.scaler = Scaler() if scaler is None else scaler

    def make_bbs_by_type(
        self,
        topology: Topology,
        node_bbs: NodeBlocks,
        edge_bbs: EdgeBlocks | None = None,
    ) -> list[Block | None]:
        """Build the per-slot building-block list from type maps.

        Expands compact, type-keyed dictionaries into the dense
        slot-indexed list that :meth:`build` expects, copying each
        building block so every slot owns an independent instance.
        Specifying blocks by type (rather than per slot) is the
        ergonomic way to describe a structure, since all nodes of the
        same type and all edges of the same type usually share a block.

        Edges between nodes of the same types need not be equivalent by
        symmetry. ``topology.node_types`` holds a negative number for every
        edge slot that tells such classes apart. It can be used as a key
        too, and takes priority over the pair of node types.

        Edges covered by neither key are logged and left empty (``None``),
        producing direct node-to-node bonds.

        Entries for edges that the net does not have are ignored, so one
        dictionary can serve several nets. However, if an edge of the net has no
        entry at the same time, this is most likely a mistake and raises an
        error.

        Parameters
        ----------
        topology : Topology
            Topology whose slots are being populated; supplies the node
            and edge indices and their types.
        node_bbs : dict
            Maps a node type (int) to the building block to place on
            every node of that type.
        edge_bbs : dict, optional
            Maps an edge type (a tuple of two ints, in either order) or an
            edge class (a negative int) to the linker building block for
            those edges. A value of ``None`` leaves those edges empty.
            Defaults to no edge blocks.

        Returns
        -------
        list
            Length ``topology.n_slots`` list whose entry ``i`` is the
            (copied) building block for slot ``i``, or ``None`` for empty
            edge slots.

        Raises
        ------
        ValueError
            If ``node_bbs`` has no block for a node type, or if ``edge_bbs``
            holds a key that is not an edge type, gives different linkers for
            the two orders of an edge type, or has entries for other edges but
            none for an edge of the net.
        """
        return blocks_by_slot(topology, node_bbs, edge_bbs)

    def build_by_type(
        self,
        topology: Topology,
        node_bbs: NodeBlocks,
        edge_bbs: EdgeBlocks | None = None,
        **kwargs: Unpack[_BuildOptions],
    ) -> Framework:
        """Assemble a framework from type-keyed building-block maps.

        Convenience wrapper that turns the type-keyed ``node_bbs`` and
        ``edge_bbs`` dictionaries into a per-slot list via
        :meth:`make_bbs_by_type` and forwards it to :meth:`build`. This
        is the usual public entry point for users who think in terms of
        node and edge *types* rather than individual slots.

        Parameters
        ----------
        topology : Topology
            Net the framework is assembled on.
        node_bbs : dict
            Maps node type (int) to its building block.
        edge_bbs : dict, optional
            Maps edge type (tuple of two ints) or edge class (negative int) to
            its linker building block, see :meth:`make_bbs_by_type`. Defaults to
            no edge blocks. A warning is logged if nodes of the same type are
            bonded directly because no linker was given, which is rarely
            intended. An explicit ``None`` value indicates that direct bonding
            is intended.
        **kwargs
            Forwarded to :meth:`build` (``permutations``, ``accuracy``,
            ``wrap``, ``optimize_orientation``, ``gap``, ``mirror``,
            ``settle``, ``symmetrize``, ``max_enlarged_atoms``).

        Returns
        -------
        Framework
            The assembled framework.

        Examples
        --------
        MOF-5. ``topology.describe()`` lists the types of a net:

        >>> import pormake as pm
        >>> database = pm.Database()
        >>> mof = pm.Builder().build_by_type(
        ...     database.get_topo("pcu"),
        ...     {0: database.get_bb("N16")},
        ...     {(0, 0): database.get_bb("E14")},
        ... )
        >>> mof.atoms.get_chemical_formula()
        'C192H96O104Zn32'
        >>> mof.write_cif("pcu-N16-E14.cif")
        """
        bbs = self.make_bbs_by_type(topology, node_bbs, edge_bbs)
        # Whoever makes the list first may still fill the empty slots.
        warn_missing_linkers(topology, edge_bbs)
        return self.build(topology, bbs, **kwargs)

    def build(
        self,
        topology: Topology,
        bbs: Sequence[Block | None],
        permutations: GivenPermutations | None = None,
        *,
        accuracy: int = 6,
        wrap: bool = True,
        optimize_orientation: bool = True,
        gap: float = 3.4,
        mirror: bool | None = None,
        settle: bool = True,
        symmetrize: float | bool = False,
        max_enlarged_atoms: int = MAX_ENLARGED_ATOMS,
    ) -> Framework:
        """Assemble a framework from a per-slot list of building blocks.

        Runs the full assembly pipeline described in the module docstring.

        Connection points alone do not fix the rotation of a linker about its
        axis, nor which of several equally good fits of a node to use. By
        default both are chosen so that every joint is as close to its preferred
        twist as the net allows. Conjugation favors coplanar groups (a
        carboxylate on an aromatic ring), while steric clashes twist groups out
        of plane (two aromatic rings, or a carboxylate next to bulky
        substituents). Where nodes fit equally well in several orientations,
        orientations that strain the net least are preferred.

        For blocks cut from crystals, among orientations that fit about
        equally well the search prefers the original partner element at
        each connection point, then the
        neighbors of that atom within its block. Either side of a bond can
        supply this information. The log and :func:`~pormake.find_doubts`
        report changes of partner element, even for given permutations.

        Some arrangements need more than one cell: in MOF-5 neighboring clusters
        are mirror images, which a ``pcu`` cell with its single node cannot
        hold, and bent linkers often need neighboring nodes oriented
        differently. The framework is then built on a supercell of the net as
        well. The builder takes the larger cell if it is clearly less
        strained or keeps more of the original bonds at comparable strain
        without introducing overlaps.

        Parameters
        ----------
        topology : Topology
            Net to assemble on. Node building blocks must correspond to
            the topology's node-type ordering.
        bbs : list
            Length ``topology.n_slots`` sequence where ``bbs[i]`` is the
            building block for node ``i`` (if ``i`` is a node index) or
            edge ``i`` (if an edge index). ``None`` leaves an edge empty: its
            nodes are bonded to each other. To leave a linker or a node out,
            see :func:`~pormake.assembly.capping.remove_linkers` and
            :func:`~pormake.assembly.capping.remove_nodes`. The rest of the framework
            is then the same as without the defect.
        permutations : dict or sequence, optional
            Maps a slot index to a pre-determined connection-point permutation,
            bypassing the search for that slot. A sequence holds one permutation
            for each slot, or ``None``. A supplied permutation is never
            overridden. A warning is logged if it fits poorly or only fits the
            mirror image of the block. Defaults to no pre-set permutations. To
            repeat a build with ``info["permutations"]``, build on
            ``topology * info["supercell"]``, which they belong to. Those saved
            with versions before 0.3 are not valid any more, because the order
            of the neighbors of a slot has changed.
        accuracy : int, optional
            Euler-angle grid resolution that the locator uses for a node whose
            best fit a coarse search does not find. It only matters where the
            locator has the last word on the orientation, see
            ``optimize_orientation``.
        wrap : bool, optional
            Whether to wrap the framework into the unit cell.
        optimize_orientation : bool, optional
            ``False`` keeps the first fit found for every node and leaves
            the rotation of linkers arbitrary, as in version 0.2. A
            custom locator has the same effect.
        gap : float, optional
            Distance in angstrom between the outermost atoms of neighboring
            layers or rods, measured along the directions in which such a net
            does not repeat. By default flat layers are stacked like
            graphite, one right above the other. Nets that repeat in all
            directions ignore it.
        mirror : bool, optional
            Whether node blocks may be placed as their mirror images. This
            matters only for chiral blocks; achiral blocks are identical to
            their mirror images. By default, a chiral block without a
            stereocenter can be mirrored to improve the fit by an RMSD of
            0.03, avoid strain or overlaps, or keep more recorded partners
            at a similar fit. Log messages report when a block is mirrored and
            when stereocenters prevent mirroring. ``True`` allows the mirror
            image wherever it fits equally well, ``False`` forbids it. Linkers
            are never mirrored. A block counts as achiral if its atoms are
            within 1 angstrom of those of its mirror image, and with ``False``
            only if :meth:`BuildingBlock.find_symmetry` finds an operation that
            turns it into its mirror image.
        settle : bool, optional
            Whether to move and turn all blocks at the end, and to deform the
            cell with them, until the bonds between blocks are as good as
            possible. Bent linkers need this: before it, every linker lies on
            the straight line between its nodes. Blocks keep their shape and
            their bonds. A structure that cannot be improved stays as it is.
            ``False`` leaves the blocks where the scaled net has them, as do
            ``optimize_orientation=False``, a custom locator, a custom scaler
            and blocks with open ends. Caps and vacancies made with
            :mod:`~pormake.assembly.capping` do not count as such blocks: they
            are put into the settled structure.
        symmetrize : bool or float, optional
            Whether to build with exactly symmetric blocks, see
            :meth:`~pormake.blocks.building_block.BuildingBlock.symmetrized`.
            ``True`` moves an atom by up to 0.1 angstrom; a number sets another
            limit, 0.5 at most. Blocks from crystals are slightly irregular, and
            then a framework cannot have the full symmetry of its net. By
            default they are not changed, since their geometry is often known
            better than that: with exactly symmetric blocks, structures usually
            get more symmetry, but not less strain. Caps and other blocks that
            replace a block are never changed.
        max_enlarged_atoms : int, optional
            Largest number of atoms for which the framework may be built on a
            supercell of the net, see above. Every cell of the net in it gets
            the same blocks and ``permutations``. ``0`` always keeps the cell of
            the net.

        Returns
        -------
        Framework
            The assembled periodic framework, with bonds, bond types,
            and build metadata in ``info``:

            ``topology``
                The scaled net with straight edges. If the blocks have settled,
                its nodes are at the centers of the blocks. Otherwise they can
                be a few tenths of an angstrom away from them.
            ``located_bbs``, ``permutations``
                Placed building block and connection-point permutation of
                every slot, ``None`` for empty edges.
            ``mirrored``
                The node slots with the mirror image of a chiral block. Those of
                blocks that count as achiral are not listed, see ``mirror``.
            ``relax_obj``
                Remaining misfit after scaling the net, before the blocks
                settle.
            ``loose_cell``
                Which property of the cell the building blocks do not determine.
                It is ``"volume"`` for a net that can fold up freely,
                ``"shape"`` for one that can change its angles or proportions,
                and ``None`` for most nets. The result has the shape closest to
                the regular net; real materials may differ and change it easily.
            ``max_rmsd``, ``mean_rmsd``
                Largest and mean RMSD between the connection points of the nodes
                and their slots in the scaled net, before settling. It shows how
                well the blocks suit the net. Once they have settled, even a
                perfect framework with bent linkers deviates from straight
                edges. Vacancies without any atom do not count.
            ``settled``
                Whether the blocks and the cell were moved at the end.
            ``before_settling``
                Dictionary with ``topology`` and ``located_bbs`` from before
                settling, in the same coordinate frame: the scaled net and the
                blocks as initially placed on it. Where a block such as a cap
                replaces another block, this entry holds the replaced block.
            ``strain``, ``strain_before``
                Strain of an average bond between two blocks, after and before
                settling. A gap of 0.1 angstrom or a bend of 15 degrees counts
                as 1. Twists and atoms that are too close count as well, so that
                a bond between two rings that cannot be coplanar always has some
                strain. Missing linkers and nodes count as if they were there.
                ``nan`` if a block has open ends.
            ``settled_symmetry``
                Symbol of the space group to which the unit cell and block
                motions were constrained during settling, or ``"P1"`` if no
                symmetry was preserved. ``None`` if settling did not run. This
                is not the space group of the atomic structure unless every
                block is as symmetric as its slot. Blocks from crystals rarely
                have exact symmetry; see ``symmetrize``.
            ``symmetrized``
                When ``symmetrize`` is enabled, a dict mapping each block name
                to ``(point_group, max_shift)``, where ``max_shift`` is the
                largest atomic displacement in angstrom. If multiple distinct
                blocks share a name, the entry with the largest shift is kept.
                Empty dict otherwise.
            ``folded``
                Whether the net had to be kept from folding up while the blocks
                settled. Its unit-cell volume is then arbitrary, and
                ``loose_cell`` is ``"volume"``.
            ``max_joint_length``
                Length in angstrom of the longest bond between two blocks.
                Blocks that do not suit the net leave gaps, so this is a
                good filter for unusable structures. 0 if no blocks are bonded.
            ``min_contact``
                Shortest distance between atoms more than two bonds apart, as
                a fraction of the sum of their van der Waals radii, 1 at most.
                Values below about 0.75 mean that atoms overlap. Atoms of the
                same block do not count, so that a block can be a pair of
                molecules held by hydrogen bonds. Its periodic images do, and
                so do two caps that replace the same block. If the builder
                warns that the cell is too small for its atoms, it skips
                the contact search and sets this value to 0.
            ``twist_residuals``
                Array of shape ``(n_slots, 2)``. Row ``e`` holds, for the first
                and the second end of edge slot ``e``, how far the angle between
                the planes that meet there is from the angle they prefer, in
                degrees. The preferred angle is 0 for a carboxylate on an
                aromatic ring and about 40 for two such rings. Without a linker,
                or with a straight linker, both entries hold the twist deviation
                between the two connected nodes. NaN marks node slots and ends
                without a planar group.
            ``max_twist``, ``mean_twist``
                Largest and average of these deviations, NaN without any.
            ``supercell``
                How often the cell of the net is repeated along the three cell
                vectors, ``(1, 1, 1)`` unless the blocks arrange better in a
                supercell. The other entries describe ``topology * supercell``
                then. The first ``topology.n_slots`` slots are those of the net
                itself.
            ``better_supercell``
                Repeats of the net, such as ``(2, 2, 2)``, that may allow a
                better arrangement of the blocks but were not tried because the
                supercell would exceed ``max_enlarged_atoms`` atoms, a custom
                scaler is used, or a block has open ends. Otherwise ``None``. To
                try it, build on ``topology * repeats``. This is an estimate and
                does not mean that anything is wrong with the structure.
            ``doubts``
                Possible problems of the structure in words, one text for each,
                including the risk of overlap in a collapsed cell.
                :func:`pormake.find_doubts` also reports measured overlaps.

        Raises
        ------
        ValueError
            If a slot has no suitable building block or permutation, if a
            permutation is for a slot that the net does not have, if
            ``gap`` is not positive, if ``symmetrize`` is negative or above
            0.5, if no block has an atom, or if a permutation only fits the mirror image
            of a block and ``mirror`` is ``False``.
        """
        check_topology(topology)
        if not 0 < gap < math.inf:
            raise ValueError(f"gap must be a positive length: {gap}")
        check_type(
            mirror, (bool, np.bool_, NoneType), "mirror=True or mirror=False"
        )
        given = permutations_by_slot(topology, permutations)
        finite = check_input(topology, bbs, given)
        n_atoms = sum(
            int(np.count_nonzero(bb.atoms.numbers))
            for bb in finite
            if bb is not None
        )
        net, topology = topology, gather(topology)
        originals, stand_ins = find_stand_ins(finite)
        blocks, symmetrized = symmetrize_blocks(
            share_equal_blocks(originals), symmetrize
        )
        nodes = {id(blocks[i]): blocks[i] for i in topology.node_indices}
        gains = {
            key: mirror_gain(bb, mirror)
            for key, bb in nodes.items()
            if bb is not None
        }
        suited = check_permutations(topology, blocks, given, gains, mirror)
        if mirror is None:
            report_unused_mirror_images(topology, blocks, given, gains)

        # Reorienting blocks would overrule a locator with ideas of its own.
        optimize = optimize_orientation and type(self.locator) is Locator
        can_settle = type(self.scaler) is Scaler or getattr(
            self.scaler, "fixed_cell", False
        )
        options = Options(
            locator=self.locator,
            scaler=self.scaler,
            gap=gap,
            accuracy=accuracy,
            optimize=optimize,
            # Objects with ideas of their own have the last word.
            may_settle=settle and optimize and can_settle,
            keeps_given_hands=self.keeps_given_hands,
        )
        task = make_task(topology, blocks, given, gains, options)
        structure = place_blocks(task, net, n_atoms, max_enlarged_atoms)

        # On several cells, the slots of the first are repeated.
        n_cells = math.prod(structure.cells)
        suited = repeat(suited, topology.n_slots, n_cells)
        stand_ins = repeat(stand_ins, topology.n_slots, n_cells)
        task, draft = structure.task, structure.draft
        blocks_before = structure.before.located_bbs
        if optimize and draft.has_room:
            draft, blocks_before = turn_methyls_together(
                draft, blocks_before, task.edges
            )
        if stand_ins:
            draft = exchange(task, draft, stand_ins)

        mirrored = report_mirrored(task.bbs, draft)
        info = describe(
            structure,
            draft,
            blocks_before,
            mirrored,
            symmetrized,
            describe_doubts(structure, draft, suited),
        )
        framework = Framework(
            draft.atoms,
            draft.bonds,
            draft.bond_types,
            info={**info},
            wrap=wrap,
            bond_images=draft.bond_images,
        )
        for doubt in find_doubts(framework):
            logger.warning("%s", doubt)
        logger.info(
            "Built %s with %d atoms per cell. RMSD of the nodes: at most "
            "%.3f, %.3f on average. Misfit of the net: %.3f. Longest bond "
            "between blocks: %.2f angstrom.",
            task.topology.name,
            len(framework.atoms),
            info["max_rmsd"],
            info["mean_rmsd"],
            info["relax_obj"],
            info["max_joint_length"],
        )
        if structure.better_supercell is not None:
            logger.info(
                "The blocks may suit each other better in a larger cell. "
                "Build on `topology * %s` to find out.",
                structure.better_supercell,
            )
        return framework
