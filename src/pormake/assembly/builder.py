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
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import compress
from numbers import Integral

import ase
import numpy as np

from ..blocks.block_symmetry import MAX_SHIFT
from ..blocks.periodic_block import PeriodicBlock
from ..contacts import (
    CLASH_FRACTION,
    closest_contact,
    has_room,
    number_parts,
    total_overlap,
)
from ..local_structure import LocalStructure
from ..log import logger
from ..nets.topology import Topology
from . import settling
from .capping import cap_ends
from .chirality import find_stereocenters
from .choice import nearly
from .edge_ends import list_joints, resolve_edge_ends
from .equivalence import Linkers, arrange_linkers, max_energy, typed_by_blocks
from .fits import (
    MIN_MIRROR_GAIN,
    good_fits,
    is_achiral,
    mirror_gain,
    superimpose,
)
from .framework import MAX_BOND_LENGTH, Framework
from .layers import finite_axes, gather, pack
from .locator import Locator
from .methyl import find_methyls, follow_methyls, turn_methyls
from .methyl_symmetry import SAME_CONTACT as SAME_METHYL_CONTACT
from .methyl_symmetry import turn_together
from .orientation import LONELY_WEIGHT, NodeOrientations
from .scaler import Scaler, _resize
from .twist import (
    BEND_WEIGHT,
    CLASH_WEIGHT,
    SAME_ENERGY,
    JointReport,
    connection_groups,
    groups_by_slot,
    is_straight,
    lay_linkers,
    measure_joints,
    stand_up,
)

# A structure with less strain per edge than this needs no further attempts to
# improve it.
SMALL_STRAIN = 1.0

# How often the orientations of the nodes are chosen anew on the net that
# resulted from the last choice.
MAX_ROUNDS = 3

# Structures whose strain differs by less than this fraction are equally good.
# The one is kept whose nodes fit their slots and whose net fits the blocks
# best, or the first one if the sum of the two deviations differs by less than
# the second value.
SAME_STRAIN = 0.02
SAME_FIT = 1e-3

# A larger cell is worth trying when it promises to save at least this much
# strain per edge, and at least this fraction of all strain. It is worth its
# atoms when the finished structure saves as much.
MIN_GAIN_OF_SUPERCELL = 0.1
# Closest contacts that differ by no more than this are equally good.
SAME_CONTACT = 0.01

# Up to this number of atoms, a larger cell is taken without asking.
MAX_ENLARGED_ATOMS = 5000

# A given permutation is reported when its fit exceeds the best one by this
# value and by this factor.
MAX_EXCESS_RMSD = 0.1
MAX_EXCESS_RATIO = 2.0

# If atoms overlap, mirror images are used if they raise the closest contact by
# this much, or remove the overlap.
MIN_CONTACT_GAIN = 0.05

# Blocks that fit worse than this do not suit their slot at all. A warning says
# so, and advice on how to arrange them would be misleading.
GOOD_FIT = 0.3

# Blocks do not suit a net if the bonds between them stay more strained than
# this after they settled. It corresponds to a bend of 30 degrees at each of
# them. Those of the crystals in the tests stay below 1.
MAX_SOUND_STRAIN = 4.0


@dataclass(frozen=True)
class _Draft:
    """An assembled framework and how well it came out.

    Attributes
    ----------
    blocks, permutations : list
        Building block and connection-point permutation used at every slot.
    mirrored : tuple of int
        Node slots with the mirror image of the block that was given.
    net : Topology
        The scaled net.
    relax_obj : float
        Remaining misfit of the scaled net.
    loose_cell : str or None
        What the blocks do not determine of the cell, see :class:`Scaler`.
    located_bbs : list
        Placed building blocks by slot.
    rmsds : numpy.ndarray
        Deviation of every node from its slot before anything settled.
    atoms, bonds, bond_types, bond_images
        The structure without connection points.
    owners : numpy.ndarray of int
        A number for the block that each atom belongs to. Every cap has its own.
    joint_lengths : numpy.ndarray
        Lengths of the bonds between blocks.
    lonely : list of tuple of int
        Where an atom has no partner, because the block on the other side has
        an open end: the slot of its block and that of the other one.
    joints : JointReport
        How well the blocks meet.
    settled : Settled or None
        How the blocks and the cell moved in the end.
    """

    blocks: list
    permutations: list
    mirrored: tuple[int, ...]
    net: Topology
    relax_obj: float
    loose_cell: str | None
    located_bbs: list
    rmsds: np.ndarray
    atoms: ase.Atoms
    bonds: np.ndarray
    bond_types: list
    bond_images: np.ndarray
    owners: np.ndarray
    joint_lengths: np.ndarray
    lonely: list
    joints: JointReport
    settled: settling.Settled | None = None

    @property
    def has_room(self):
        """Whether the cell is large enough for the atoms."""
        return has_room(len(self.atoms), self.atoms.cell[:])

    @cached_property
    def strain(self):
        """One number for everything that is wrong with the structure.

        It adds up twists, gaps and bends of the joints, overlapping atoms,
        and atoms without a partner. It is infinite if the cell has collapsed.
        """
        return (
            self.joints.strain
            + CLASH_WEIGHT * self.overlap
            + LONELY_WEIGHT * len(self.lonely)
        )

    @cached_property
    def overlap(self):
        """How much atoms overlap, see :func:`~pormake.contacts.total_overlap`."""
        return total_overlap(
            self.atoms, self.bonds, self.bond_images, self.owners
        )

    @cached_property
    def contact(self):
        """The closest contact, see :func:`~pormake.contacts.closest_contact`."""
        return closest_contact(
            self.atoms, self.bonds, self.bond_images, self.owners
        )


# bb: building block.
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
    ``optimize_orientation=False``. In the same way a scaler of any class but
    :class:`~pormake.assembly.scaler.Scaler` has the last word on the cell, as if
    ``settle`` were ``False``.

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

    def __init__(self, locator=None, scaler=None):
        """Store the locator and scaler, creating defaults if needed."""
        if locator is None:
            self.locator = Locator()
        else:
            self.locator = locator

        if scaler is None:
            self.scaler = Scaler()
        else:
            self.scaler = scaler

    def make_bbs_by_type(self, topology, node_bbs, edge_bbs=None):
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
        dictionary can serve several nets. If at the same time an edge of
        the net has no entry, that is most likely a mistake and an error.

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
            holds a key that is no edge type, contradicts itself, or misses
            the edges of the net.
        """
        bbs = [None] * topology.n_slots

        node_types = topology.unique_node_types.tolist()
        absent = [t for t in node_types if _lookup(node_bbs, t) is None]
        if absent:
            raise ValueError(
                f"{topology.name} has nodes of the types {node_types}, but "
                f"node_bbs holds no building block for {absent}"
            )
        for i in topology.node_indices:
            bbs[i] = node_bbs[topology.node_types[i]].copy()

        edge_bbs = _normalize_edge_types(edge_bbs or {})
        undefined = _find_undefined_edges(topology, edge_bbs)

        types = set()
        for i in topology.edge_indices:
            t, pair = _types_of_edge(topology, i)
            types |= {t, pair}
            bb = edge_bbs.get(t if t in edge_bbs else pair)
            if bb is not None:
                bbs[i] = bb.copy()

        missing = [
            t for t, bb in edge_bbs.items() if t not in types and bb is not None
        ]
        if undefined and missing:
            raise ValueError(
                f"{topology.name} has no edges of type {missing}, for which "
                f"edge_bbs holds linkers, but edges of type "
                f"{sorted(undefined)}, for which it holds none. Use None as "
                "the value to leave edges empty."
            )
        for t in undefined:
            logger.info("No edge building block for type %s in edge_bbs.", t)

        return bbs

    def build_by_type(self, topology, node_bbs, edge_bbs=None, **kwargs):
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
            Maps edge type (tuple of two ints) or edge class (negative
            int) to its linker building block, see
            :meth:`make_bbs_by_type`. Defaults to no edge blocks. A warning
            tells if nodes of one type are bonded to each other for want of a
            linker, which is seldom meant. An explicit ``None`` as the value
            says that it is.
        **kwargs
            Forwarded to :meth:`build` (``permutations``, ``accuracy``,
            ``wrap``, ``optimize_orientation``, ``gap``, ``mirror``,
            ``settle``, ``symmetrize``, ``max_enlarged_atoms``).

        Returns
        -------
        Framework
            The assembled framework.
        """
        bbs = self.make_bbs_by_type(topology, node_bbs, edge_bbs)
        # Whoever makes the list first may still fill the empty slots.
        _warn_missing_linkers(topology, edge_bbs)
        return self.build(topology, bbs, **kwargs)

    def build(
        self,
        topology,
        bbs,
        permutations=None,
        *,
        accuracy=6,
        wrap=True,
        optimize_orientation=True,
        gap=3.4,
        mirror=None,
        settle=True,
        symmetrize=False,
        max_enlarged_atoms=MAX_ENLARGED_ATOMS,
    ):
        """Assemble a framework from a per-slot list of building blocks.

        Runs the full assembly pipeline described in the module docstring.

        Connection points alone do not fix the rotation of a linker about
        its axis, nor which of several equally good fits of a node to use.
        By default both are chosen so that every joint is as close to its
        preferred twist as the net allows. Conjugation favors coplanar groups
        (a carboxylate on an aromatic ring), and atoms that would come too
        close turn them away from each other (two aromatic rings, or a
        carboxylate next to bulky substituents). Where nodes fit equally well
        in several orientations, those are preferred that strain the net
        least.

        Some arrangements need more than one cell: in MOF-5 neighboring
        clusters are mirror images, which a ``pcu`` cell with its single
        node cannot hold. The framework is then built on several cells of the
        net as well, and that one is returned if it is clearly less strained.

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
            Maps a slot index to a pre-determined connection-point
            permutation, bypassing the search for that slot. A sequence holds
            one for each slot, or ``None``. It is never
            overridden. A warning tells if it fits badly, or only fits the
            mirror image of the block. Defaults to no pre-set permutations.
            To repeat a build with ``info["permutations"]``, build on
            ``topology * info["supercell"]``, which they belong to.
            Those saved with versions before 0.3 are not valid any more,
            because the order of the neighbors of a slot has changed.
        accuracy : int, optional
            Euler-angle grid resolution that the locator uses for a node
            whose best fit a coarse search does not find. It only matters
            where the locator decides, see ``optimize_orientation``.
        wrap : bool, optional
            Whether to wrap the framework into the unit cell.
        optimize_orientation : bool, optional
            ``False`` keeps the first fit found for every node and leaves
            the rotation of linkers arbitrary, as before version 0.3. A
            custom locator has the same effect.
        gap : float, optional
            Distance in angstrom between the outermost atoms of neighboring
            layers or rods, measured along the directions in which such a net
            does not repeat. By default flat layers are stacked like
            graphite, one right above the other. Nets that repeat in all
            directions ignore it.
        mirror : bool, optional
            Whether node blocks may be placed as their mirror images. This
            matters for chiral blocks, the others equal their mirror images.
            By default a chiral block is mirrored only if the nodes fit
            clearly better in the end, by an RMSD of 0.03, or if atoms overlap
            otherwise, and never if it has a stereocenter. Log messages
            tell about both. ``True`` allows the mirror image wherever it
            fits equally well, ``False`` forbids it. Linkers are never
            mirrored.
        settle : bool, optional
            Whether to move and turn all blocks in the end, and to strain the
            cell with them, until the bonds between blocks are as good as
            they can be. Bent linkers need this: before it, every linker lies
            on the straight line between its nodes. Blocks keep their shape
            and their bonds. A structure that cannot be improved stays as it
            is. ``False`` leaves the blocks where the scaled net has them, as
            do ``optimize_orientation=False``, a custom locator, a custom
            scaler and blocks with open ends. Caps and vacancies made with
            :mod:`~pormake.assembly.capping` are no such blocks: they take their places
            in the settled structure.
        symmetrize : bool or float, optional
            Whether to build with blocks that have their point groups exactly,
            see :meth:`~pormake.blocks.building_block.BuildingBlock.symmetrized`.
            ``True`` moves an atom by up to 0.1 angstrom, a number is another
            limit, 0.5 at most. Blocks from crystals are slightly irregular, and then a
            framework cannot have the symmetry of its net. By default they
            stay as they are, since they are often known better than that:
            with exact ones, structures mostly get more symmetry, but not less
            strain. Caps and other blocks that replace a block are never
            changed.
        max_enlarged_atoms : int, optional
            Largest number of atoms for which the framework may get several
            cells of the net, see above. All of them get the same blocks and
            ``permutations``. ``0`` always keeps the cell of the net.

        Returns
        -------
        Framework
            The assembled periodic framework, with bonds, bond types,
            and build metadata in ``info``:

            ``topology``
                The scaled net with straight edges. If blocks have settled,
                its nodes are at their centers. Otherwise they can be some
                tenths of an angstrom away.
            ``located_bbs``, ``permutations``
                Placed building block and connection-point permutation of
                every slot, ``None`` for empty edges.
            ``mirrored``
                The node slots with the mirror image of a chiral block.
            ``relax_obj``
                Remaining misfit of the scaled net, before anything settled.
            ``loose_cell``
                What the building blocks do not determine of the cell. It is
                ``"volume"`` for a net that can fold up freely, ``"shape"``
                for one that can change its angles or proportions, and
                ``None`` for most. The result has the shape closest to the
                regular net, real materials may differ and change it easily.
            ``max_rmsd``, ``mean_rmsd``
                Deviation of the node connection points from their slots in
                the scaled net, before anything settled. It tells how well the
                blocks suit the net. Once they have settled, even a perfect
                framework with bent linkers deviates from straight edges.
                Vacancies without any atom do not count.
            ``settled``
                Whether the blocks and the cell were moved in the end.
            ``before_settling``
                Dictionary with the ``topology`` and the ``located_bbs`` from
                before that, in the same frame: the scaled net and the blocks
                where they were put on it. Where a block replaces another one,
                as a cap does, it holds the other one.
            ``strain``, ``strain_before``
                What is wrong with an average bond between two blocks, in the
                end and before anything settled. A gap of 0.1 angstrom or a
                bend of 15 degrees counts 1. Twists and atoms that are too
                close count as well, so that a bond between two rings that
                have no room to be coplanar is never without strain. Missing
                linkers and nodes count as if they were there. ``nan`` if a
                block has open ends.
            ``settled_symmetry``
                Symbol of the space group that the cell and the movement of
                the blocks were kept to, ``"P1"`` if there was no symmetry. It
                is ``None`` if nothing settled, or if there was a symmetry but
                spglib, which knows its name, is missing. It is not that of
                the atoms, unless every block is as symmetric as its slot.
                Blocks from crystals seldom are exactly, see ``symmetrize``.
            ``symmetrized``
                With ``symmetrize``, the name of every block with its point
                group and how far (angstrom) the farthest atom was moved for
                it. Of blocks with the same name, it is the one that was moved
                farthest. Empty otherwise.
            ``folded``
                Whether the net had to be kept from folding up while the
                blocks settled. Its volume means nothing then, and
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
                so do two caps that replace the same block.
            ``twist_residuals``
                Array of shape ``(n_slots, 2)``. Row ``e`` holds, for the
                first and the second end of edge slot ``e``, how far the
                angle between the planes that meet there is from the angle
                they prefer, in degrees. The preferred angle is 0 for a
                carboxylate on an aromatic ring and about 40 for two such
                rings. Without a linker, or with a straight one, both values
                are those of the two nodes. NaN marks node slots and ends
                without a planar group.
            ``max_twist``, ``mean_twist``
                Largest and average of these deviations, NaN without any.
            ``supercell``
                How many cells of the net it was built on, ``(1, 1, 1)``
                unless the blocks arrange better on several of them. The
                other entries describe ``topology * supercell`` then. The
                first ``topology.n_slots`` slots are those of the net itself.
            ``better_supercell``
                Repeats of the net, such as ``(2, 2, 2)``, that may allow a
                better arrangement of the blocks but were not tried: there
                would be more than ``max_enlarged_atoms``, the scaler is a
                custom one, or a block has open ends. Otherwise ``None``. To
                try it, build on ``topology * repeats``. This is an estimate
                and does not mean that anything is wrong with the structure.

        Raises
        ------
        ValueError
            If a slot has no suitable building block or permutation, if a
            permutation is for a slot that the net does not have, if
            ``gap`` is not positive, if ``symmetrize`` is negative or above
            0.5, if no block has an atom, or if a permutation only fits the mirror image
            of a block and ``mirror`` is ``False``.
        """
        if not gap > 0:
            raise ValueError(f"gap must be positive: {gap}")
        given = _by_slot(topology, permutations)
        _check_input(topology, bbs, given)
        n_atoms = sum(
            np.count_nonzero(bb.atoms.numbers) for bb in bbs if bb is not None
        )
        net, topology = topology, gather(topology)
        bbs, stand_ins = _find_stand_ins(bbs)
        bbs = _share_equal_blocks(bbs)
        bbs, symmetrized = _symmetrize(bbs, symmetrize)
        gains = {id(bbs[i]): bbs[i] for i in topology.node_indices}
        gains = {key: mirror_gain(bb, mirror) for key, bb in gains.items()}
        suited = _check_permutations(topology, bbs, given, gains, mirror)
        if mirror is None:
            _report_unused_mirror_images(topology, bbs, given, gains)

        # Reorienting blocks would overrule a locator with ideas of its own.
        optimize = optimize_orientation and type(self.locator) is Locator
        # Objects with ideas of their own have the last word.
        may_settle = settle and optimize and type(self.scaler) is Scaler
        options = (gains, gap, accuracy, optimize, may_settle)
        result = self._place_blocks(topology, bbs, given, *options)
        cells, better = (1, 1, 1), result.better_supercell
        n_cells = math.prod(better or cells)
        # A scaler with ideas of its own may only know this net, and without
        # a strain, nobody can tell which structure is better.
        may_compare = type(self.scaler) is Scaler and np.isfinite(result.strain)
        if better and may_compare and n_cells * n_atoms <= max_enlarged_atoms:
            n_slots = topology.n_slots
            larger = self._place_blocks(
                gather(net * better),
                bbs * n_cells,
                _repeat(given, n_slots, n_cells),
                *options,
            )
            if larger.is_better_than(result):
                logger.info(
                    "%s is built on %dx%dx%d cells, because its blocks arrange "
                    "better there: the strain falls from %.2f to %.2f. Pass "
                    "max_enlarged_atoms=0 to keep one cell.",
                    topology.name,
                    *better,
                    result.strain,
                    larger.strain,
                )
                cells, result, bbs = better, larger, bbs * n_cells
                given = _repeat(given, n_slots, n_cells)
                suited = _repeat(suited, n_slots, n_cells)
                stand_ins = _repeat(stand_ins, n_slots, n_cells)
            better = None
        topology, edges, draft = result.topology, result.edges, result.draft
        settled, n_joints = draft.settled, result.n_joints
        blocks_before = result.before.located_bbs
        if optimize and draft.has_room:
            draft, blocks_before = _turn_methyls_together(
                draft, blocks_before, edges
            )
        if stand_ins:
            draft = self._exchange(draft, edges, stand_ins, given, optimize)
        chiral = tuple(i for i in draft.mirrored if not is_achiral(bbs[i]))
        if chiral:
            logger.info(
                "Contains the mirror image of %s, see info['mirrored']; pass "
                "mirror=False to keep all blocks as they are.",
                " and ".join(sorted({bbs[i].name for i in chiral})),
            )
        if draft.has_room:
            _warn_poor_fits(topology, draft, suited)
            _warn_long_joints(topology, draft.joint_lengths)
            _warn_lonely_atoms(topology, draft)
            if draft.contact < CLASH_FRACTION:
                logger.warning(
                    "Atoms overlap: the closest are at %.0f%% of their van "
                    "der Waals distance.",
                    100 * draft.contact,
                )
        else:
            self._warn_no_room(topology, draft)
        if may_settle and draft.has_room:
            _warn_strain(topology, result.strain)
        if draft.loose_cell == "volume" != result.before.loose_cell:
            logger.warning(
                "%s folds up with these building blocks, so they do not "
                "determine its volume. It was held at half the volume that "
                "their bonds allow at most. Check the structure before you use "
                "it.",
                topology.name,
            )
        elif draft.loose_cell == "volume":
            logger.warning(
                "%s can fold up with these building blocks, so they do not "
                "determine its volume. Of the possible shapes the one closest "
                "to the regular net was taken. Check the structure before you "
                "use it.",
                topology.name,
            )
        elif draft.loose_cell == "shape":
            logger.info(
                "%s is flexible with these building blocks, so they do not "
                "determine the shape of the cell. Of the possible shapes the "
                "one closest to the regular net was taken.",
                topology.name,
            )

        residuals = draft.joints.residuals
        measured = residuals[~np.isnan(residuals)]
        rmsds = [
            rmsd
            for rmsd, slot in zip(
                draft.rmsds, topology.node_indices, strict=True
            )
            if draft.blocks[slot].atoms.numbers.any()
        ]
        info = {
            "topology": draft.net,
            "located_bbs": draft.located_bbs,
            "permutations": draft.permutations,
            "mirrored": chiral,
            "symmetrized": symmetrized,
            "relax_obj": draft.relax_obj,
            "loose_cell": draft.loose_cell,
            "settled": settled.changed,
            "before_settling": {
                "topology": result.before.net,
                "located_bbs": blocks_before,
            },
            "strain": result.strain,
            "strain_before": settled.strain_before / n_joints,
            "settled_symmetry": settled.space_group or None,
            "folded": settled.folded,
            "max_rmsd": np.max(rmsds) if rmsds else 0.0,
            "mean_rmsd": np.mean(rmsds) if rmsds else 0.0,
            "max_joint_length": np.max(draft.joint_lengths, initial=0.0),
            "min_contact": draft.contact,
            "twist_residuals": residuals,
            "max_twist": np.max(measured) if measured.size else np.nan,
            "mean_twist": np.mean(measured) if measured.size else np.nan,
            "supercell": cells,
            "better_supercell": better,
        }

        framework = Framework(
            draft.atoms,
            draft.bonds,
            draft.bond_types,
            info=info,
            wrap=wrap,
            bond_images=draft.bond_images,
        )
        logger.info(
            "Built %s with %d atoms per cell. RMSD of the nodes: at most "
            "%.3f, %.3f on average. Misfit of the net: %.3f. Longest joint: "
            "%.2f angstrom.",
            topology.name,
            len(framework.atoms),
            info["max_rmsd"],
            info["mean_rmsd"],
            info["relax_obj"],
            info["max_joint_length"],
        )
        if better is not None:
            logger.info(
                "The blocks may suit each other better in a larger cell. "
                "Build on `topology * %s` to find out.",
                better,
            )
        return framework

    def _place_blocks(
        self, topology, bbs, given, gains, gap, accuracy, optimize, may_settle
    ):
        """Arrange the blocks on a net and let them settle.

        Nothing is logged that only concerns this one structure, as it may be
        dropped for another one.

        Returns
        -------
        _Structure
        """
        edges = resolve_edge_ends(topology)
        permutations = [None] * topology.n_slots
        for edge in edges:
            permutations[edge.slot] = _order_linker(topology, edge, bbs, given)

        built = {}

        def find_draft(gains, net=topology):
            """Return the best structure and what it was chosen from."""
            if optimize:
                return self._arrange_nodes(
                    topology,
                    edges,
                    bbs,
                    permutations,
                    given,
                    gains,
                    gap,
                    built,
                    net,
                )
            blocks, orders, mirrored = self._locate_nodes(
                topology, bbs, permutations, given, gains, accuracy
            )
            orders = _turn_to_open_ends(edges, blocks, orders, given)
            return self._assemble(
                topology, edges, blocks, orders, mirrored, False, gap
            ), None

        draft, orientations = find_draft(gains)
        if any(gains[id(bbs[i])] > 0 for i in draft.mirrored):
            # The net adapts to its blocks, so what a mirror image gains is
            # only known in the end.
            own = {key: gain and np.inf for key, gain in gains.items()}
            own, own_orientations = find_draft(own)
            if own.has_room >= draft.has_room and (
                own.rmsds.max() < draft.rmsds.max() + MIN_MIRROR_GAIN
            ):
                draft, orientations = own, own_orientations
        if optimize and draft.contact < CLASH_FRACTION:
            # Both hands of a block without stereocenter exist, so using them
            # is better than atoms that overlap.
            free = {
                key: gain if np.isinf(gain) else 0.0
                for key, gain in gains.items()
            }
            if free != gains:
                other, other_orientations = find_draft(free, draft.net)
                wanted = min(CLASH_FRACTION, draft.contact + MIN_CONTACT_GAIN)
                if other.contact >= wanted and other.strain < draft.strain:
                    draft, orientations = other, other_orientations
        supercell = _suggest_supercell(draft, orientations)
        if optimize and draft.has_room:
            draft = _turn_alike(topology, draft, edges, given)
        before = draft
        draft = _settle(draft, edges, gap, topology.atoms.cell[:], may_settle)
        if draft.settled.changed and draft.strain < MIN_GAIN_OF_SUPERCELL * len(
            edges
        ):
            supercell = None
        return _Structure(topology, edges, before, draft, supercell)

    def _locate_nodes(
        self, topology, bbs, permutations, given, gains, accuracy
    ):
        """Let the locator orient the block of every node.

        The best RMSD of a block on a node type is determined once, on the
        first slot. Slots where the quick search ends above it are searched
        again with ``accuracy`` slices, then with the mirror image of the
        block.

        Returns
        -------
        blocks : list
            Oriented copies of the node blocks by slot, not yet translated.
            Edge slots hold their linkers.
        permutations : list
            The given ones completed by those of the nodes.
        mirrored : tuple of int
            Slots with the mirror image of their block.
        """
        blocks, permutations = list(bbs), list(permutations)
        mirrored = []
        best_rmsds = {}
        for i in map(int, topology.node_indices):
            bb, gain = bbs[i], gains[id(bbs[i])]
            target = topology.local_structure(i)
            if i in given:
                # Only orientation. Translations follow once the net is scaled.
                permutations[i] = given[i]
                fit, *_ = good_fits(
                    target.positions,
                    bb.local_structure().positions,
                    gain,
                    given[i],
                )
                if fit.mirrored:
                    bb = bb.make_chiral_building_block()
                    mirrored.append(i)
                blocks[i], _ = self.locator.locate_with_permutation(
                    target, bb, given[i]
                )
                continue

            key = (topology.get_node_type(i), id(bb))
            if key not in best_rmsds:
                best_rmsds[key] = self._best_rmsd(target, bb, gain, accuracy)
            limit = best_rmsds[key] * 1.01 + 1e-3
            fit = self.locator.locate(target, bb)
            if fit[-1] > limit:
                fit = self.locator.locate(target, bb, max_n_slices=accuracy)
            if fit[-1] > limit and gain < np.inf:
                other = self.locator.locate(
                    target,
                    bb.make_chiral_building_block(),
                    max_n_slices=accuracy,
                )
                if other[-1] < fit[-1] - gain:
                    fit = other
                    mirrored.append(i)
            blocks[i], permutations[i], rmsd = fit
            # The search on the first slot may have missed the best fit.
            best_rmsds[key] = min(best_rmsds[key], rmsd)
        return blocks, permutations, tuple(mirrored)

    def _best_rmsd(self, target, bb, gain, accuracy):
        """Return the RMSD that a block or its mirror image can reach."""
        rmsd = self.locator.calculate_rmsd(target, bb, max_n_slices=accuracy)
        if gain < np.inf:
            other = self.locator.calculate_rmsd(
                target, bb.make_chiral_building_block()
            )
            if other < rmsd - gain:
                return other
        return rmsd

    def _assemble(
        self,
        topology,
        edges,
        blocks,
        permutations,
        mirrored,
        align,
        gap,
        shifted=None,
    ):
        """Put the framework together for given node orientations.

        Parameters
        ----------
        topology : Topology
            The net before scaling.
        edges : list of EdgeEnds
            Ends of all edge slots.
        blocks : list of BuildingBlock or None
            Building blocks by slot.
        permutations : list
            Connection-point permutations by slot.
        mirrored : tuple of int
            Slots with the mirror image of the block that was given.
        align : bool
            Whether to shift the blocks and turn the linkers to match their
            neighbors.
        gap : float
            Distance between layers or rods.
        shifted : _Draft, optional
            A structure of the same blocks, which were shifted. Its net is
            used again, and the blocks stay at their nodes this time.

        Returns
        -------
        _Draft
            The finished structure and the numbers to judge it by.
        """
        if shifted is None:
            net, scaling = self.scaler.scale(
                topology=topology,
                bbs=blocks,
                perms=permutations,
                return_result=True,
            )
            misfit = scaling.fun
            # Custom scalers need not know about this.
            loose_cell = getattr(scaling, "loose_cell", None)
        else:
            net = shifted.net.copy()
            misfit, loose_cell = shifted.relax_obj, shifted.loose_cell

        located_bbs, rmsds = self._place_nodes(net, blocks, permutations)
        for edge in edges:
            located_bbs[edge.slot] = blocks[edge.slot]

        if align:
            if shifted is None:
                _close_gaps(net, edges, located_bbs, permutations)
            groups = _groups_of(blocks, located_bbs)
            linkers = lay_linkers(
                edges, net.atoms.cell[:], located_bbs, permutations, groups
            )
            for slot, linker in linkers.items():
                groups[slot] = groups[slot].moved(linker)
        else:
            linkers = self._place_linkers(net, edges, located_bbs, permutations)
            groups = None
        for slot, linker in linkers.items():
            located_bbs[slot] = linker
        pack(net, located_bbs, gap, topology.atoms.cell[:])

        return _Draft(
            blocks=blocks,
            permutations=permutations,
            mirrored=mirrored,
            relax_obj=misfit,
            loose_cell=loose_cell,
            rmsds=np.array(rmsds),
            **_connect(net, edges, located_bbs, permutations, groups),
        )

    def _exchange(self, draft, edges, stand_ins, given, align):
        """Put blocks into a finished structure in place of others.

        Parameters
        ----------
        draft : _Draft
            The structure with the original blocks.
        edges : list of EdgeEnds
            Ends of all edge slots.
        stand_ins : dict
            Maps a slot to the block that is to be there in the end. It
            ``replaces`` the one that is there now.
        given : dict
            Permutations by slot that must be kept.
        align : bool
            Whether to turn linkers to match their neighbors.

        Returns
        -------
        _Draft
            Nothing has moved in the slots without a new block. The new ones
            lie as the old ones did, unless another twist suits them better.
        """
        blocks, located_bbs = list(draft.blocks), list(draft.located_bbs)
        for slot, bb in stand_ins.items():
            if slot in draft.mirrored:
                bb = bb.make_chiral_building_block()
            blocks[slot] = bb
        old_permutations = draft.permutations
        # A given permutation says how the linker lay. Which of its ends has a
        # neighbor, and so gets the cap, was not known without it.
        for slot in _find_turned_away(edges, blocks, old_permutations):
            if slot in given and slot in stand_ins:
                blocks[slot] = _cap_other_end(blocks[slot])
        for slot in stand_ins:
            located_bbs[slot] = _put_in_place(blocks[slot], located_bbs[slot])

        permutations = _turn_to_open_ends(
            edges, blocks, old_permutations, given
        )
        draft = replace(
            draft,
            blocks=blocks,
            permutations=permutations,
            mirrored=tuple(i for i in draft.mirrored if i not in stand_ins),
        )

        def turn(slots):
            """Return the structure with the linkers of some slots laid anew."""
            return self._lay_again(
                draft,
                located_bbs,
                [edge for edge in edges if edge.slot in slots],
                edges,
                align,
            )

        # A linker with all atoms on its axis says nothing about the twist.
        loose = {
            edge.slot
            for edge in edges
            if permutations[edge.slot] is not old_permutations[edge.slot]
            or (
                edge.slot in stand_ins
                and is_straight(stand_ins[edge.slot].replaces)
            )
        }
        result = turn(loose)
        # Molecules as caps may prefer another twist than the linker, or need
        # more room.
        free = loose | {
            edge.slot
            for edge in edges
            if edge.slot in stand_ins and not is_straight(blocks[edge.slot])
        }
        if align and free != loose:
            other = turn(free)
            if other.strain < result.strain - SAME_ENERGY:
                return other
        return result

    def _lay_again(self, draft, located_bbs, turned, edges, align):
        """Turn some linkers of a structure to match their neighbors.

        Parameters
        ----------
        draft : _Draft
            Structure whose net, blocks and permutations are used.
        located_bbs : list
            Placed blocks by slot. They are not modified.
        turned : list of EdgeEnds
            Edges of the linkers.
        edges : list of EdgeEnds
            All edges.
        align : bool
            Whether their twist matters.

        Returns
        -------
        _Draft
            The structure of all blocks.
        """
        located_bbs = list(located_bbs)
        groups = _groups_of(draft.blocks, located_bbs) if align else None
        if align:
            linkers = lay_linkers(
                turned,
                draft.net.atoms.cell[:],
                located_bbs,
                draft.permutations,
                groups,
            )
        else:
            linkers = self._place_linkers(
                draft.net, turned, located_bbs, draft.permutations
            )
        for slot, linker in linkers.items():
            before = located_bbs[slot]
            if before.replaces is not None:
                linker.replaces = _moved_along(before.replaces, before, linker)
            located_bbs[slot] = linker
            if align:
                groups[slot] = groups[slot].moved(linker)
        return replace(
            draft,
            **_connect(
                draft.net, edges, located_bbs, draft.permutations, groups
            ),
        )

    def _arrange_nodes(
        self, topology, edges, bbs, permutations, given, gains, gap, built, net
    ):
        """Assemble the framework with the best orientations of its nodes.

        The orientations are chosen with simple models of the net, and then
        again for the shape that the blocks give it. Each
        choice is built and judged by the whole structure.

        Structures that are already in ``built`` are not built again, and new
        ones are added to it. The first choices are made for the shape of
        ``net``.

        Returns
        -------
        draft : _Draft
            The best structure.
        orientations : NodeOrientations
            Those that the nodes could have.
        """
        linkers = {
            id(bbs[edge.slot]): stand_up(bbs[edge.slot])
            for edge in edges
            if bbs[edge.slot] is not None
        }
        # The same block may be a node elsewhere.
        bbs = list(bbs)
        for edge in edges:
            bbs[edge.slot] = linkers.get(id(bbs[edge.slot]))
        fits = _list_fits(topology, bbs, given, gains)
        orientations = NodeOrientations(
            _typed_net(topology, bbs, given), edges, bbs, permutations, fits
        )
        mirror_images = {}
        drafts = {}

        def build(choice):
            """Return the structure for a choice of fits."""
            key = tuple(
                (fit.mirrored, tuple(fit.permutation))
                for fit in choice.fits.values()
            )
            if key not in built:
                built[key] = assemble(choice)
            return built[key]

        def assemble(choice):
            """Build the structure for a choice of fits."""
            blocks, orders = list(bbs), list(permutations)
            for i, fit in choice.fits.items():
                orders[i] = fit.permutation
                if fit.mirrored:
                    key = id(bbs[i])
                    if key not in mirror_images:
                        image = bbs[i].make_chiral_building_block()
                        mirror_images[key] = image
                    blocks[i] = mirror_images[key]
            orders = _turn_to_open_ends(edges, blocks, orders, given)
            mirrored = tuple(i for i, f in choice.fits.items() if f.mirrored)
            return self._assemble(
                topology, edges, blocks, orders, mirrored, True, gap
            )

        enough = SMALL_STRAIN * len(edges)

        def try_choices(choices):
            """Build choices until it is clear that others will not help."""
            strains = []
            for choice in choices:
                if choice.states in drafts:
                    continue
                drafts[choice.states] = draft = build(choice)
                logger.debug(
                    "Arrangement %d: strain %.4g, RMSD %.3f, misfit %.3f. It "
                    "is %sproven that no other suits this net better.",
                    len(drafts),
                    draft.strain,
                    draft.rmsds.max(),
                    draft.relax_obj,
                    "" if choice.is_optimal else "not ",
                )
                # Where one choice is as good as another, the next ones
                # hardly make a difference either.
                if draft.strain < enough or any(
                    math.isclose(draft.strain, other, rel_tol=SAME_STRAIN)
                    for other in strains
                ):
                    return
                strains.append(draft.strain)

        states, best = None, None
        for _ in range(MAX_ROUNDS):
            for choices in orientations.choices(net, states):
                try_choices(choices)
                states = _find_best(drafts)
                if drafts[states].strain < enough:
                    break
            last, best = best, drafts[states]
            if best is last or not best.has_room or best.strain < enough:
                break
            net = best.net

        if best.has_room and best.strain > best.joints.strain:
            # Closing the gaps may have pushed blocks into each other.
            unshifted = self._assemble(
                topology,
                edges,
                best.blocks,
                best.permutations,
                best.mirrored,
                True,
                gap,
                shifted=best,
            )
            if unshifted.strain < best.strain * (1 - SAME_STRAIN):
                best = unshifted
        return best, orientations

    def _warn_no_room(self, topology, draft):
        """Name the node block that made the cell collapse.

        The nodes may fit the collapsed net well, so ``max_rmsd`` does not give the
        problem away. Their fit to the net before scaling does.
        """
        rmsd, slot = max(
            (
                self.locator.locate_with_permutation(
                    topology.local_structure(i),
                    draft.blocks[i],
                    draft.permutations[i],
                )[1],
                int(i),
            )
            for i in topology.node_indices
        )
        logger.warning(
            "The unit cell of %s is too small for its atoms because building "
            "block %s does not suit node type %d (RMSD %.2f). The structure "
            "is not usable.",
            topology.name,
            draft.blocks[slot].name,
            topology.node_types[slot],
            rmsd,
        )

    def _place_nodes(self, net, blocks, permutations):
        """Fit the node blocks to the scaled net and move them into place.

        Returns
        -------
        located_bbs : list
            Placed node blocks by slot, ``None`` for edge slots.
        rmsds : list of float
            Deviation of every node from its slot.
        """
        located_bbs = [None] * net.n_slots
        rmsds = []
        for i in net.node_indices:
            located, rmsd = self.locator.locate_with_permutation(
                net.local_structure(i), blocks[i], permutations[i]
            )
            located.set_centroid(net.atoms.positions[i])
            located_bbs[i] = located
            rmsds.append(rmsd)
        return located_bbs, rmsds

    def _place_linkers(self, net, edges, bbs, permutations):
        """Lay every linker between its nodes, at whatever twist results.

        Parameters
        ----------
        net : Topology
            The scaled net.
        edges : list of EdgeEnds
            Ends of all edge slots.
        bbs : list of BuildingBlock or None
            Placed blocks in the node slots, linkers in the edge slots.
        permutations : list
            Connection-point permutations by slot.

        Returns
        -------
        dict
            Maps every edge slot with a linker to its placed copy.
        """
        laid = {}
        for edge in edges:
            if bbs[edge.slot] is None:
                continue
            start, stop = (
                bbs[node].connection_points[permutations[node][connection]]
                for node, connection in zip(
                    edge.nodes, edge.connections, strict=True
                )
            )
            stop = stop + np.array(edge.image) @ net.atoms.cell[:]
            target = LocalStructure(np.array([start, stop]), edge.nodes)
            located, _ = self.locator.locate_with_permutation(
                target, bbs[edge.slot], permutations[edge.slot]
            )
            located.set_centroid((start + stop) / 2)
            laid[edge.slot] = located
        return laid


@dataclass(frozen=True)
class _Structure:
    """What came out for the blocks on one choice of the cell.

    Attributes
    ----------
    topology : Topology
        The net before it was scaled.
    edges : list
        Its edges with their ends.
    before, draft : _Draft
        The structure before and after it settled. Nothing is missing in it
        yet.
    better_supercell : tuple of int or None
        Repeats of the net that promise a better arrangement.
    """

    topology: Topology
    edges: list
    before: _Draft
    draft: _Draft
    better_supercell: tuple[int, int, int] | None

    @property
    def n_joints(self):
        """Number of bonds between blocks. Only open ends may leave none."""
        return max(len(self.draft.joint_lengths), 1)

    @property
    def strain(self):
        """What is wrong with an average bond between two blocks."""
        return self.draft.settled.strain / self.n_joints

    def is_better_than(self, other):
        """Whether this structure is worth its larger number of atoms."""
        gain = MIN_GAIN_OF_SUPERCELL * max(1.0, other.strain)
        # Atoms that overlap a trifle more than before are no new overlap.
        least = min(CLASH_FRACTION, other.draft.contact - SAME_CONTACT)
        return (
            self.strain <= other.strain - gain and self.draft.contact >= least
        )


def _repeat(by_slot, n_slots, n_cells):
    """Return a mapping from slots for a net that is repeated."""
    return {
        slot + n_slots * cell: value
        for cell in range(n_cells)
        for slot, value in by_slot.items()
    }


def _normalize_edge_types(edge_bbs):
    """Return linkers by edge class or by sorted pair of node types."""
    normalized = {}
    for key, bb in edge_bbs.items():
        if isinstance(key, Integral) and key < 0:
            t = int(key)
        elif (
            isinstance(key, tuple)
            and len(key) == 2
            and all(isinstance(n, Integral) for n in key)
        ):
            t = tuple(sorted(map(int, key)))
        else:
            raise ValueError(
                f"The keys of edge_bbs must be pairs of node types like "
                f"(0, 1), or negative edge classes, not {key!r}"
            )
        if normalized.get(t, bb) is not bb:
            raise ValueError(
                f"edge_bbs holds different linkers for both orders of {t}"
            )
        normalized[t] = bb
    return normalized


def _lookup(blocks, node_type):
    """Return the block for a node type, None if there is none.

    A list serves as well as a dictionary, since types count from 0.
    """
    try:
        return blocks[node_type]
    except LookupError:
        return None


def _types_of_edge(topology, slot):
    """Return the class of an edge and the sorted types of its nodes."""
    pair = tuple(sorted(int(n) for n in topology.edge_types[slot]))
    return int(topology.node_types[slot]), pair


def _find_undefined_edges(topology, edge_bbs):
    """Return the pairs of node types that normalized linkers leave out."""
    kinds = {_types_of_edge(topology, i) for i in topology.edge_indices}
    return sorted(
        {
            pair
            for t, pair in kinds
            if t not in edge_bbs and pair not in edge_bbs
        }
    )


def _warn_missing_linkers(topology, edge_bbs):
    """Tell the user about nodes that are bonded to others of their type."""
    edge_bbs = _normalize_edge_types(edge_bbs or {})
    for pair in _find_undefined_edges(topology, edge_bbs):
        if pair[0] == pair[1]:
            logger.warning(
                "The nodes of type %d of %s are bonded to each other, because "
                "edge_bbs holds no linker for %s. If that is right, say so "
                "with edge_bbs={%s: None}.",
                pair[0],
                topology.name,
                pair,
                pair,
            )


def _by_slot(topology, permutations):
    """Return the given permutations as a dictionary by slot."""
    if permutations is None or len(permutations) == 0:
        return {}
    if not isinstance(permutations, Mapping):
        permutations = list(permutations)
        if len(permutations) != topology.n_slots:
            raise ValueError(
                f"{len(permutations)} permutations were given for the "
                f"{topology.n_slots} slots of {topology.name}. Those in the "
                "info of a framework belong to `topology * info['supercell']`"
            )
        permutations = dict(enumerate(permutations))
    return {
        int(i): np.array(permutation)
        for i, permutation in permutations.items()
        if permutation is not None
    }


def _check_input(topology, bbs, given):
    """Raise an error if blocks or permutations do not suit their slots."""
    if len(bbs) != topology.n_slots:
        raise ValueError(
            f"{len(bbs)} building blocks were given for the "
            f"{topology.n_slots} slots of {topology.name}"
        )
    for slot in given:
        if not 0 <= slot < topology.n_slots:
            raise ValueError(
                f"There is a permutation for slot {slot}, but "
                f"{topology.name} only has slots 0 to {topology.n_slots - 1}. "
                "The permutations in the info of a framework belong to "
                "`topology * info['supercell']`"
            )
    nodes = set(topology.node_indices.tolist())
    for i, bb in enumerate(bbs):
        kind = "node" if i in nodes else "edge"
        if bb is None:
            if kind == "node":
                raise ValueError(f"No building block for node slot {i}")
            continue
        if isinstance(bb, PeriodicBlock):
            shape = "rod" if bb.periodicity == 1 else "sheet"
            raise ValueError(
                f"{bb.name} is an endless {shape}. Builder joins finite "
                "blocks only, use PeriodicBuilder for this one"
            )
        n_neighbors = len(topology.neighbor_list[i])
        if bb.n_connection_points != n_neighbors:
            raise ValueError(
                f"{bb.name} has {bb.n_connection_points} connection points, "
                f"but {kind} slot {i} (type {topology.node_types[i]}) of "
                f"{topology.name} has {n_neighbors} neighbors"
            )
        if i in given and sorted(given[i].tolist()) != [*range(n_neighbors)]:
            raise ValueError(
                f"The permutation for slot {i} must be an order of the "
                f"numbers 0 to {n_neighbors - 1}, not {given[i].tolist()}"
            )
    if not any(bb is not None and bb.atoms.numbers.any() for bb in bbs):
        raise ValueError("No building block has an atom")


def _find_stand_ins(bbs):
    """Tell blocks apart from those that only take the place of others.

    Returns
    -------
    originals : list
        Blocks by slot. Where one ``replaces`` another, it is the other.
    stand_ins : dict
        Maps these slots to the blocks that were given.
    """
    # Rods and sheets have no such attribute. An error follows for them.
    originals = [getattr(bb, "replaces", None) for bb in bbs]
    stand_ins = {
        slot: bbs[slot] for slot, bb in enumerate(originals) if bb is not None
    }
    return [
        own or bb for own, bb in zip(originals, bbs, strict=True)
    ], stand_ins


def _put_in_place(bb, there):
    """Return a copy of a block that lies where the one it replaces does.

    ``there`` is a placed copy of the other block.
    """
    original = bb.replaces
    placed = _moved_along(bb, original, there)
    placed.replaces = _moved_along(original, original, there)
    # The methyl groups that are left have turned in the whole structure.
    follow_methyls(placed, there)
    follow_methyls(placed.replaces, there)
    return placed


def _moved_along(bb, start, stop):
    """Return a block moved like another one, given before and after."""
    origin, target = start.centroid, stop.centroid
    solid = np.ones(len(start.atoms), dtype=bool)
    for _, _, light in find_methyls(start):
        solid[light] = False
    turn, _ = superimpose(
        stop.atoms.positions[solid] - target,
        start.atoms.positions[solid] - origin,
    )
    moved = bb.copy()
    moved.atoms.positions = (bb.atoms.positions - origin) @ turn + target
    return moved


def _groups_of(blocks, located_bbs):
    """Return the :class:`~pormake.assembly.twist.Groups` of placed blocks by slot."""
    return [
        None if group is None else group.moved(bb)
        for group, bb in zip(groups_by_slot(blocks), located_bbs, strict=True)
    ]


def _share_equal_blocks(bbs):
    """Return blocks by slot with one object in place of equal ones.

    What was found out about a block then holds for all of them.
    """
    known = {}
    shared = []
    for bb in bbs:
        if bb is not None:
            # Names need not be unique.
            key = tuple(
                np.asarray(part).tobytes()
                for part in (
                    bb.atoms.numbers,
                    bb.atoms.positions,
                    bb.connection_point_indices,
                    bb.bonds,
                )
            )
            bb = known.setdefault((bb.name, *key), bb)
        shared.append(bb)
    return shared


def _symmetrize(bbs, max_shift):
    """Return blocks by slot with their symmetry made exact, and what was done.

    Equal blocks are one object, before and after. ``max_shift`` is the option
    ``symmetrize`` of :meth:`Builder.build`.
    """
    changed = {}
    if not max_shift:
        return bbs, changed
    if isinstance(max_shift, (bool, np.bool_)):
        max_shift = MAX_SHIFT
    known = {}
    for bb in bbs:
        if bb is None or id(bb) in known:
            continue
        group = bb.find_symmetry(max_shift)
        known[id(bb)] = copy = bb.copy()
        copy.atoms.set_positions(group.positions)
        # Names need not be unique.
        found = group.symbol, group.largest_shift
        changed[bb.name] = max(
            changed.get(bb.name, found), found, key=lambda each: each[1]
        )
    return [bb and known[id(bb)] for bb in bbs], changed


def _list_fits(topology, bbs, given, gains):
    """Return the good fits of every node slot. Equal slots share a list."""
    known = {}
    fits = {}
    for i in map(int, topology.node_indices):
        bb = bbs[i]
        target = topology.local_structure(i).positions
        order = given.get(i)
        key = (
            id(bb),
            target.round(5).tobytes(),
            None if order is None else tuple(order),
        )
        if key not in known:
            points = bb.local_structure().positions
            known[key] = good_fits(target, points, gains[id(bb)], order)
        fits[i] = known[key]
    return fits


def _report_unused_mirror_images(topology, bbs, given, gains):
    """Name the stereocenters that keep blocks from fitting better."""
    centers = {}
    for i in topology.node_indices:
        bb = bbs[i]
        if gains[id(bb)] < np.inf or i in given or bb.name in centers:
            continue
        target = topology.local_structure(i).positions
        points = bb.local_structure().positions
        own, other = (
            good_fits(target, hand * points)[0].rmsd for hand in (1, -1)
        )
        if other < own - MIN_MIRROR_GAIN:
            centers[bb.name] = [
                f"{bb.atoms.symbols[k]}{k}"
                for k in find_stereocenters(bb.atoms.numbers, bb.bonds)
            ]
    for name, atoms in centers.items():
        logger.info(
            "The mirror image of %s may fit better, but it is not used "
            "because of its stereocenters %s (element and index); pass "
            "mirror=True to allow it.",
            name,
            ", ".join(atoms),
        )


def _find_best(drafts):
    """Return the key of the best of several structures."""
    lowest = min(draft.strain for draft in drafts.values())
    if not np.isfinite(lowest):
        return next(iter(drafts))
    misfits = {
        key: draft.rmsds.max() + draft.relax_obj
        for key, draft in drafts.items()
        if draft.strain <= lowest * (1 + SAME_STRAIN)
    }
    limit = min(misfits.values()) + SAME_FIT
    return next(key for key, misfit in misfits.items() if misfit <= limit)


def _check_permutations(topology, bbs, given, gains, mirror):
    """Tell the user about permutations of nodes that do not fit.

    Returns
    -------
    dict
        The slots whose blocks have the right shape, as keys, with the RMSD
        that is possible. If such a block fits poorly, it is because of the
        permutation.

    Raises
    ------
    ValueError
        If a permutation only fits the mirror image of a block and ``mirror``
        is ``False``.
    """
    misfits, inverted, suited = [], {}, {}
    for i in map(int, topology.node_indices):
        if i not in given:
            continue
        bb, gain = bbs[i], gains[id(bbs[i])]
        target = topology.local_structure(i).positions
        points = bb.local_structure().positions
        rmsd = good_fits(target, points, gain, given[i])[0].rmsd
        best = good_fits(target, points, gain)[0].rmsd
        if best <= GOOD_FIT:
            suited[i] = best
        if rmsd > max(best + MAX_EXCESS_RMSD, best * MAX_EXCESS_RATIO):
            misfits.append((rmsd, best))
        if gain == 0:
            continue
        own, other = (
            good_fits(target, hand * points, permutation=given[i])[0].rmsd
            for hand in (1, -1)
        )
        if other < own - MIN_MIRROR_GAIN:
            if mirror is False:
                raise ValueError(
                    f"The permutation given for slot {i} of {topology.name} "
                    f"only fits the mirror image of {bb.name}, which "
                    "mirror=False excludes"
                )
            inverted.setdefault((bb.name, gain), []).append(i)

    if misfits:
        logger.warning(
            "The permutations given for %d nodes of %s fit badly, with an "
            "RMSD of up to %.2f where %.2f is possible. The order of the "
            "neighbors of a slot changed in version 0.3, so permutations "
            "saved with earlier versions cannot be used.",
            len(misfits),
            topology.name,
            *max(misfits),
        )
    for (name, gain), slots in inverted.items():
        logger.warning(
            "The permutations given for the slots %s only fit the mirror "
            "image of %s, %s.",
            slots,
            name,
            "which is used if the result is clearly better"
            if gain < np.inf
            else "but its stereocenters forbid that; pass mirror=True to "
            "allow it",
        )
    return suited


def _order_linker(topology, edge, bbs, given):
    """Return which end of a linker goes to which end of its edge.

    By default the first connection point goes to the node of lower type.
    """
    if edge.slot in given:
        return given[edge.slot]
    if bbs[edge.slot] is None:
        return None
    first, second = (topology.node_types[i] for i in edge.nodes)
    return np.array([0, 1] if first <= second else [1, 0])


def _turn_to_open_ends(edges, blocks, permutations, given):
    """Turn linkers with one open end if more open ends then meet each other.

    Parameters
    ----------
    edges : list of EdgeEnds
        Ends of all edge slots.
    blocks : list of BuildingBlock or None
        Blocks by slot.
    permutations : list
        Connection-point permutations by slot.
    given : dict
        Permutations by slot that must be kept.

    Returns
    -------
    list
        Permutations by slot, the same objects but for the linkers turned.
    """
    turned = list(permutations)
    for slot in _find_turned_away(edges, blocks, permutations):
        if slot not in given:
            turned[slot] = permutations[slot][::-1]
    return turned


def _find_turned_away(edges, blocks, permutations):
    """Return slots of linkers with one open end that is not at another one.

    More open ends would meet each other if these linkers were turned.
    """
    anchors = {id(bb): bb.anchors for bb in blocks if bb is not None}
    slots = []
    for edge in edges:
        linker = blocks[edge.slot]
        if linker is None:
            continue
        is_open = anchors[id(linker)][permutations[edge.slot]] < 0
        if is_open[0] == is_open[1]:
            continue
        opposite = [
            anchors[id(blocks[node])][permutations[node][connection]] < 0
            for node, connection in zip(
                edge.nodes, edge.connections, strict=True
            )
        ]
        if np.sum(is_open != opposite) > np.sum(is_open[::-1] != opposite):
            slots.append(edge.slot)
    return slots


def _cap_other_end(linker):
    """Return a linker with one cap that has it on its other end instead."""
    return cap_ends(linker.replaces, linker.cap, linker.open_ends)


def _warn_lonely_atoms(topology, draft):
    """Tell the user about atoms that have lost their partner."""
    if draft.lonely:
        slot, open_slot = draft.lonely[0]
        logger.warning(
            "%d atoms at the ends of building blocks of %s are bonded to "
            "nothing, because the block next to them has an open end there. "
            "The first one belongs to %s in slot %d, next to slot %d. Use "
            "remove_linkers, remove_nodes or cap_ends to put a cap there.",
            len(draft.lonely),
            topology.name,
            draft.blocks[slot].name,
            slot,
            open_slot,
        )


def _warn_long_joints(topology, lengths):
    """Tell the user about bonds between blocks that are too long for one."""
    n_long = np.count_nonzero(lengths > MAX_BOND_LENGTH)
    if n_long:
        logger.warning(
            "%d of %d bonds between building blocks of %s are longer than "
            "%.1f angstrom, the longest measures %.2f. The blocks do not suit "
            "the net and the structure is not usable.",
            n_long,
            len(lengths),
            topology.name,
            MAX_BOND_LENGTH,
            lengths.max(),
        )


def _suggest_supercell(draft, orientations):
    """Return repeats of the net that promise a better arrangement, or None."""
    # Blocks that do not suit their slots at all need no advice on how to
    # arrange them, and without strain there is nothing to gain.
    n_edges = len(draft.net.edge_indices)
    min_gain = MIN_GAIN_OF_SUPERCELL * max(n_edges, draft.strain)
    if (
        orientations is None
        or draft.rmsds.max() > GOOD_FIT
        or draft.strain < min_gain
    ):
        return None
    return orientations.find_better_supercell(draft.net, min_gain)


def _close_gaps(net, edges, bbs, permutations):
    """Shift the node blocks so that the gaps between blocks are smallest.

    The scaler hardly feels it when a node leaves the plane of its neighbors,
    since angles only change to second order. A flat block that followed the
    node would miss the ends of its edges by some tenths of an angstrom.

    Parameters
    ----------
    net : Topology
        The scaled net.
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Placed blocks in the node slots, linkers in the edge slots. The node
        blocks are moved.
    permutations : list
        Connection-point permutations by slot.
    """
    cell = net.atoms.cell[:]
    number = {int(slot): n for n, slot in enumerate(net.node_indices)}
    # The sum of all squared gaps is smallest where its gradient vanishes.
    # Moving all blocks together changes nothing, so a weak pull holds them.
    matrix = 1e-6 * np.eye(len(number))
    pulls = np.zeros((len(number), 3))
    for edge in edges:
        start, stop = (
            bbs[node].connection_points[permutations[node][connection]]
            for node, connection in zip(
                edge.nodes, edge.connections, strict=True
            )
        )
        gap = stop + np.array(edge.image) @ cell - start
        linker = bbs[edge.slot]
        if linker is not None:
            first, second = linker.connection_points
            length = np.linalg.norm(second - first)
            gap *= 1 - length / max(np.linalg.norm(gap), 1e-6)

        ends = [number[node] for node in edge.nodes]
        np.add.at(matrix, np.ix_(ends, ends), [[1, -1], [-1, 1]])
        np.add.at(pulls, ends, [gap, -gap])

    shifts = np.linalg.solve(matrix, pulls)
    for slot, n in number.items():
        bbs[slot].set_centroid(bbs[slot].centroid + shifts[n])


def _connect(net, edges, located_bbs, permutations, groups=None):
    """Join placed blocks and measure the result.

    Parameters
    ----------
    net : Topology
        The scaled net.
    edges : list of EdgeEnds
        Ends of all edge slots.
    located_bbs : list of BuildingBlock or None
        Placed blocks by slot.
    permutations : list
        Connection-point permutations by slot.
    groups : list of Groups or None, optional
        The groups of the placed blocks if they are known.

    Returns
    -------
    dict
        The attributes of :class:`_Draft` that follow from these.
    """
    atoms, owners, bonds, bond_types, bond_images, n_joints, lonely = (
        _join_blocks(located_bbs, edges, permutations)
    )
    atoms.set_pbc(True)
    atoms.set_cell(net.atoms.cell)
    first = len(bonds) - n_joints
    i, j = bonds[first:].T
    steps = (
        atoms.positions[j]
        - atoms.positions[i]
        + bond_images[first:] @ net.atoms.cell[:]
    )
    return {
        "net": net,
        "located_bbs": located_bbs,
        "atoms": atoms,
        "owners": owners,
        "bonds": bonds,
        "bond_types": bond_types,
        "bond_images": bond_images,
        "joint_lengths": np.linalg.norm(steps, axis=1),
        "lonely": lonely,
        "joints": measure_joints(net, edges, located_bbs, permutations, groups),
    }


def _typed_net(topology, bbs, given):
    """Return the net whose types tell which slots can be equivalent.

    What the source of the net says about this must not matter. But whoever
    gives the order of connection points describes one structure, such as a
    crystal that was taken apart, and the types of its net belong to it.
    """
    return topology if given else typed_by_blocks(topology, bbs)


def _turn_alike(topology, draft, edges, given):
    """Turn those linkers alike that symmetry makes equivalent."""
    # A linker between nodes of different types has the direction that was asked
    # for, and one with an open end points at another one.
    fixed = set(given) | {
        edge.slot
        for edge in edges
        if np.ptp(topology.node_types[list(edge.nodes)])
        or (
            draft.blocks[edge.slot] is not None
            and draft.blocks[edge.slot].open_ends.size
        )
    }
    bbs = list(draft.located_bbs)
    for edge in edges:
        bbs[edge.slot] = draft.blocks[edge.slot]
    groups = _groups_of(draft.blocks, bbs)
    linkers = Linkers(
        edges, draft.net.atoms.cell[:], bbs, draft.permutations, groups, fixed
    )
    arrangement = arrange_linkers(
        _typed_net(topology, bbs, given),
        linkers,
        bbs,
        linkers.twists_of(draft.located_bbs),
    )
    draft = _turn_methyls(draft, edges)
    if arrangement is None:
        return draft
    located_bbs = list(draft.located_bbs)
    permutations = list(draft.permutations)
    for n, slot in enumerate(linkers.slots):
        order, twist = arrangement.orders[n], arrangement.twists[n]
        located_bbs[slot] = bbs[slot].copy()
        located_bbs[slot].atoms.set_positions(
            linkers.rods[order][n].positions(twist)
        )
        groups[slot] = groups[slot].moved(located_bbs[slot])
        if order:
            permutations[slot] = np.asarray(permutations[slot])[::-1]
    result = replace(
        draft,
        permutations=permutations,
        **_connect(draft.net, edges, located_bbs, permutations, groups),
    )
    result = _turn_methyls(result, edges)
    logger.debug(
        "With %d kinds of linkers and %d operations the strain is %.4g instead "
        "of %.4g.",
        arrangement.n_kinds,
        arrangement.n_operations,
        result.strain,
        draft.strain,
    )
    limit = draft.strain
    if arrangement.n_kinds < arrangement.n_given:
        limit = max_energy(limit, linkers.n)
    return result if result.strain <= nearly(limit) else draft


def _turn_methyls(draft, edges):
    """Turn methyl groups that overlap with other atoms."""
    turned = turn_methyls(draft.located_bbs, draft.net.atoms.cell[:])
    if not turned:
        return draft
    located_bbs = list(draft.located_bbs)
    groups = _groups_of(draft.blocks, located_bbs)
    for slot, bb in turned.items():
        located_bbs[slot], groups[slot] = bb, connection_groups(bb)
    result = replace(
        draft,
        **_connect(draft.net, edges, located_bbs, draft.permutations, groups),
    )
    return result if result.strain <= nearly(draft.strain) else draft


def _turn_methyls_together(draft, before, edges):
    """Turn all methyl groups of a finished structure by its symmetry.

    Parameters
    ----------
    draft : _Draft
        The structure.
    before : list of BuildingBlock or None
        Its blocks before they settled.
    edges : list of EdgeEnds
        Ends of all edge slots.

    Returns
    -------
    draft : _Draft
        The structure with other hydrogen atoms.
    before : list of BuildingBlock or None
        The blocks from before with the same ones, so that every block still
        moves as a whole when it settles.
    """
    turned = turn_together(draft.located_bbs, draft.net.atoms.cell[:])
    if not turned:
        return draft, before
    given = before
    located_bbs, before = list(draft.located_bbs), list(before)
    for slot, bb in turned.items():
        before[slot] = (
            _laid_like(bb, located_bbs[slot], before[slot])
            if draft.settled.changed
            else bb
        )
        located_bbs[slot] = bb
    result = replace(
        draft,
        **_connect(draft.net, edges, located_bbs, draft.permutations),
    )
    closer = result.contact < draft.contact - SAME_METHYL_CONTACT
    if closer and result.overlap > draft.overlap:
        # Where the groups were turned one by one, there was more room.
        return draft, given
    return result, before


def _laid_like(bb, here, there):
    """Return a block where another copy of it lies.

    Parameters
    ----------
    bb : BuildingBlock
        The block. Its atoms may differ a little from those of the others.
    here, there : BuildingBlock
        Equal blocks in two places, the first one where ``bb`` is.
    """
    start, stop = here.atoms.positions, there.atoms.positions
    center, goal = start.mean(axis=0), stop.mean(axis=0)
    rotation, _ = superimpose(stop - goal, start - center)
    laid = bb.copy()
    moved = (bb.atoms.positions - center) @ rotation + goal
    # What did not change is where it was, to the last digit.
    same = (bb.atoms.positions == start).all(axis=1)
    laid.atoms.set_positions(np.where(same[:, None], stop, moved))
    return laid


def _settle(draft, edges, gap, regular_cell, may_settle):
    """Let the blocks of a structure settle together with its cell.

    Parameters
    ----------
    draft : _Draft
        The structure.
    edges : list of EdgeEnds
        Ends of all edge slots.
    gap : float
        Distance between layers or rods.
    regular_cell : numpy.ndarray of shape (3, 3)
        Cell of the net before scaling.
    may_settle : bool
        Otherwise only the strain is measured.

    Returns
    -------
    _Draft
        The given one, with its strain, if it cannot be improved, or if atoms
        would overlap more than they did. Blocks with open ends stay where
        they are, and their strain is not known.
    """
    slots = [i for i, bb in enumerate(draft.located_bbs) if bb is not None]
    different = {id(bb): bb for bb in draft.blocks if bb is not None}
    if any(bb.open_ends.size for bb in different.values()):
        cell = draft.net.atoms.cell[:]
        return replace(
            draft,
            settled=settling.Settled(
                [], cell, False, np.nan, np.nan, "", False
            ),
        )
    structure = (
        [draft.located_bbs[slot] for slot in slots],
        _list_joints(edges, draft.located_bbs, draft.permutations, slots),
        draft.net.atoms.cell[:],
    )
    if may_settle:
        # A net that can fold up freely got its volume from the scaler.
        keep_volume = draft.loose_cell == "volume"
        settled = settling.settle(*structure, keep_volume=keep_volume)
    else:
        settled = settling.unsettled(*structure)
    if not settled.changed:
        return replace(draft, settled=settled)

    located_bbs = list(draft.located_bbs)
    for slot, bb in zip(slots, settled.blocks, strict=True):
        located_bbs[slot] = bb
    centers = draft.net.atoms.positions.copy()
    nodes = draft.net.node_indices
    centers[nodes] = [located_bbs[slot].centroid for slot in nodes]
    net = _resize(
        draft.net, edges, centers @ np.linalg.inv(settled.cell), settled.cell
    )
    pack(net, located_bbs, gap, regular_cell)
    accepted = max(settled.strain_before, settled.strain)
    if finite_axes(net):
        # Layers and rods may touch now, or may not any more.
        blocks = [located_bbs[slot] for slot in slots]
        packed = settling.unsettled(blocks, structure[1], net.atoms.cell[:])
        settled = replace(settled, strain=packed.strain)
    result = replace(
        draft,
        settled=settled,
        loose_cell="volume" if settled.folded else draft.loose_cell,
        **_connect(net, edges, located_bbs, draft.permutations),
    )
    if result.contact < min(draft.contact, CLASH_FRACTION):
        logger.debug(
            "The blocks of %s do not settle, because atoms would overlap: the "
            "closest contact would be %.2f instead of %.2f.",
            net.name,
            result.contact,
            draft.contact,
        )
        return replace(draft, settled=settling.unsettled(*structure))
    if settled.strain > accepted * (1 + SAME_STRAIN):
        logger.debug(
            "The blocks of %s do not settle, because neighboring layers or "
            "rods would be in each other's way.",
            net.name,
        )
        return replace(draft, settled=settling.unsettled(*structure))
    return result


def _warn_poor_fits(topology, draft, suited):
    """Tell the user about nodes that have another shape than their slots.

    Those on the slots ``suited`` have the right one, see
    :func:`_check_permutations`.
    """
    worst = {}
    for rmsd, slot in zip(draft.rmsds, topology.node_indices, strict=True):
        bb = draft.blocks[slot]
        # A vacancy has no shape that could matter.
        is_known = slot in suited or not bb.atoms.numbers.any()
        if rmsd > GOOD_FIT and not is_known:
            key = bb.name, int(topology.node_types[slot])
            worst[key] = max(rmsd, worst.get(key, 0.0))
    for (name, node_type), rmsd in worst.items():
        logger.warning(
            "%s fits the nodes of type %d of %s poorly (RMSD %.2f). Above %.1f "
            "structures are often distorted. Choose a block with a better fit.",
            name,
            node_type,
            topology.name,
            rmsd,
            GOOD_FIT,
        )


def _warn_strain(topology, strain):
    """Tell the user about blocks that settled and still do not fit."""
    if strain > MAX_SOUND_STRAIN:
        logger.warning(
            "The building blocks do not suit %s: after they settled, the bonds "
            "between them are still strained as if each was bent by %.0f "
            "degrees.",
            topology.name,
            np.degrees((strain / BEND_WEIGHT) ** 0.5),
        )


def _list_joints(edges, bbs, permutations, slots):
    """Return the bonds between blocks as :mod:`~pormake.assembly.settling` takes them.

    Parameters
    ----------
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Placed blocks by slot.
    permutations : list
        Connection-point permutations by slot.
    slots : list of int
        The slots with a block, in the order in which these are counted.
    """
    number = {slot: n for n, slot in enumerate(slots)}
    return np.array(
        [
            (number[slot], point, number[other], other_point, *image)
            for slot, point, other, other_point, image in list_joints(
                edges, bbs, permutations
            )
        ],
        dtype=int,
    )


def _join_blocks(bbs, edges, permutations):
    """Merge placed blocks into one structure without connection points.

    Two blocks meet at a pair of "X" atoms. Both are removed, and the atoms
    they were attached to are bonded instead. At an open end there is no such
    atom, and nothing is bonded.

    Returns
    -------
    atoms : ase.Atoms
        All real atoms, in slot order.
    owners : numpy.ndarray of int
        A number for the block that each atom belongs to. Every cap has its own.
    bonds : numpy.ndarray of shape (n_bonds, 2)
        Bonded pairs: first those within the blocks, then the joints.
    bond_types : list of str
        One label per bond.
    bond_images : numpy.ndarray of int, shape (n_bonds, 3)
        Lattice translation of the copy of the second atom that is bonded to
        the first one.
    n_joints : int
        Number of joints that are bonds.
    lonely : list of tuple of int
        See :class:`_Draft`.
    """
    offsets = np.cumsum([0] + [0 if bb is None else bb.n_atoms for bb in bbs])

    atoms = None
    bonds, bond_types = [], []
    for bb, offset in zip(bbs, offsets, strict=False):
        if bb is None:
            continue
        if atoms is None:
            atoms = bb.atoms.copy()
        else:
            atoms += bb.atoms
        bonds += [(int(i), int(j)) for i, j in bb.bonds + offset]
        bond_types += bb.bond_types

    anchors = [None if bb is None else bb.anchors for bb in bbs]
    joined, joint_images, lonely = [], [], []
    for slot, point, other, other_point, image in list_joints(
        edges, bbs, permutations
    ):
        atom, partner = anchors[slot][point], anchors[other][other_point]
        if atom >= 0 and partner >= 0:
            joined.append((atom + offsets[slot], partner + offsets[other]))
            joint_images.append(image)
        elif atom >= 0:
            lonely.append((slot, other))
        elif partner >= 0:
            lonely.append((other, slot))

    is_x = atoms.symbols == "X"
    kept = [not (is_x[i] or is_x[j]) for i, j in bonds]
    bonds = [*compress(bonds, kept), *joined]
    bond_types = [*compress(bond_types, kept), *["S"] * len(joined)]
    bond_images = np.zeros((len(bonds), 3), dtype=int)
    bond_images[len(bonds) - len(joined) :] = np.reshape(joint_images, (-1, 3))

    owners = number_parts([bb for bb in bbs if bb is not None])[~is_x]
    new_index = np.cumsum(~is_x) - 1
    del atoms[is_x]
    bonds = new_index[np.array(bonds, dtype=int).reshape(-1, 2)]
    return atoms, owners, bonds, bond_types, bond_images, len(joined), lonely
