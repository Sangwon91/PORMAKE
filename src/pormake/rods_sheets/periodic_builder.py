"""Build frameworks from rods or sheets joined by linkers.

A block that repeats in ``d`` directions already fills these directions of
space. Shrink every such block to a point, and what remains of the framework
is a net that repeats in the other ``3 - d`` directions only: a layer for
parallel rods (``hcb`` for MOF-74, ``sql`` for MIL-53), and a simple chain
for a stack of sheets (:func:`stack`). :class:`PeriodicBuilder` takes such a
net, a :class:`~pormake.blocks.periodic_block.PeriodicBlock` for every node and a
linker for every edge. One edge stands for all linkers between two blocks,
as many per period as there are connection points facing each other.

The build is a search followed by a refinement:

1. Give all blocks a common period along the directions in which they repeat.
2. For every node, list the orientations of its block, rotated, turned over
   or mirrored, that point connection points at every neighbor.
3. For every edge and every pair of orientations, find the ways to pair up
   the connection points through linkers (:mod:`~pormake.rods_sheets.pairings`),
   and combine the best ones over the whole net.
4. Refine the most promising combinations: the free cell vectors, the
   position of every block, the rotation of rods about their axis and that
   of every linker are chosen such that all joints fit as well as possible.
   Blocks and linkers stay rigid.
5. Drop copies of the same crystal. Where atoms would overlap, turn straight
   linkers about their axes, and where that is not enough, bent ones about the
   line between their ends, which bends their joints. The best fit among the
   arrangements without overlap wins. Fuse the bonds into a
   :class:`~pormake.assembly.framework.Framework`.

If the net and its blocks repeat within the cell, all this happens in the
smallest cell (:mod:`~pormake.nets.repeats`), and if the blocks do not fit there, in
larger ones (:mod:`~pormake.rods_sheets.larger_cells`). Each layer of a net stands for one
period of the rods, so a net that is repeated across its layers gives longer
rods, and one that is repeated within them more rods. Blocks that are missing are
arranged as if they were there, and exchanged in the end.

Blocks are symmetric, so many choices are equally good and only rounding
errors tell them apart, which differ from one library for linear algebra to
the next. All decisions therefore treat numbers as equal that nearly are, and
then follow a fixed order (:func:`~pormake.rods_sheets.periodic_joints.ranked`).

Every stage has a module: :mod:`~pormake.rods_sheets.parallel_task` prepares the input,
:mod:`~pormake.rods_sheets.combining` and :mod:`~pormake.rods_sheets.refinement` search,
:mod:`~pormake.rods_sheets.copies` drops copies,
:mod:`~pormake.rods_sheets.making_room` turns linkers,
:mod:`~pormake.rods_sheets.arrangements` calls all of these, and
:mod:`~pormake.rods_sheets.parallel_framework` makes the result.

All of this is for parallel rods, or parallel sheets, on every node. Nets that have
finite blocks on some nodes, and those that repeat in three directions, where rods lie
on strands, are left to :mod:`~pormake.rods_sheets.mixed_nets`.
"""

import math
from collections.abc import Mapping, Sequence
from types import NoneType
from typing import NamedTuple, TypedDict, Unpack

import numpy as np

from ..assembly.builder import MAX_ENLARGED_ATOMS, Builder
from ..assembly.capping import find_stand_ins
from ..assembly.contacts import has_room
from ..assembly.doubts import find_doubts
from ..assembly.edge_ends import check_slots
from ..assembly.framework import Framework
from ..blocks.block_defects import refuse_defects
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block
from ..nets.net import NetDescription, NetEdge, NetNode
from ..nets.repeats import repeat
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from ..platform.input_checks import check_type
from ..platform.log import logger

# Whoever builds needs the error as well.
from .block_net import PeriodicBuildError as PeriodicBuildError
from .combining import N_REFINED as N_REFINED  # The page counts with it, too.
from .given_time import time_limit
from .larger_cells import arrange
from .layouts import SCORE_TOLERANCE
from .mixed_nets import build_on_net, is_mixed, try_groups
from .parallel_framework import make_framework

#: Name of the net that :func:`stack` makes. No database has it.
STACK = "stack"


def stack(n_sheets: int = 1) -> Topology:
    """Return the net for a stack of sheets.

    Parameters
    ----------
    n_sheets : int, optional
        Number of sheets in one period of the stack. Each has a node type of
        its own, so ``stack(2)`` allows for two different sheets.

    Returns
    -------
    Topology
        A chain along the third cell vector.
    """
    n = n_sheets
    return Topology.from_net(
        NetDescription(
            name=STACK,
            space_group="P1",
            cell=(10.0, 10.0, float(n), 90.0, 90.0, 90.0),
            nodes=tuple(
                NetNode(f"V{k + 1}", 2, (0.0, 0.0, k / n)) for k in range(n)
            ),
            edges=tuple(
                NetEdge(
                    (0.0, 0.0, (k + 0.5) / n),
                    ((0.0, 0.0, k / n), (0.0, 0.0, (k + 1) / n)),
                )
                for k in range(n)
            ),
            periodicity=1,
        )
    )


class _Options(TypedDict, total=False):
    """What :meth:`PeriodicBuilder.build` takes by name."""

    mirror: bool | None
    wrap: bool
    seconds: float | None
    max_enlarged_atoms: int


class _Search(NamedTuple):
    """What the user wants to be tried, see :meth:`PeriodicBuilder.build`."""

    mirror: bool | None
    wrap: bool
    seconds: float | None
    max_enlarged_atoms: int


class PeriodicBuilder:
    """Build frameworks from rods or sheets joined by linkers.

    The counterpart of :class:`~pormake.assembly.builder.Builder` for nets with
    :class:`~pormake.blocks.periodic_block.PeriodicBlock` instances on their nodes.
    """

    def build_by_type(
        self,
        topology: Topology,
        node_bbs: Mapping[int, Block],
        edge_bbs: Mapping[tuple[int, int] | int, Block | None] | None = None,
        **kwargs: Unpack[_Options],
    ) -> Framework:
        """Build a framework from the blocks of each node and edge type.

        Parameters
        ----------
        topology : Topology
            See :meth:`build`.
        node_bbs : dict
            Maps node type to its block, periodic or finite.
        edge_bbs : dict, optional
            Maps edge type (tuple of two node types) or edge class (a negative
            number in ``topology.node_types``) to its linker, or to the rod or
            sheet lying along those edges. The blocks at both ends of other
            edges are bonded directly.
        **kwargs
            Forwarded to :meth:`build`.

        Returns
        -------
        Framework
            See :meth:`build`.
        """
        bbs = Builder().make_bbs_by_type(topology, node_bbs, edge_bbs)
        return self.build(topology, bbs, **kwargs)

    def build(
        self,
        topology: Topology,
        bbs: Sequence[Block | None],
        *,
        mirror: bool | None = None,
        wrap: bool = True,
        seconds: float | None = None,
        max_enlarged_atoms: int = MAX_ENLARGED_ATOMS,
    ) -> Framework:
        """Build a framework from a block for every slot of the net.

        For parallel rods or sheets, the search uses the partners recorded
        at the cuts to help decide which points to join. The log and
        :func:`~pormake.find_doubts` list changes of partner element.

        Parameters
        ----------
        topology : Topology
            A layer (``periodicity`` 2) for parallel rods, a chain
            (``periodicity`` 1, see :func:`stack`) for sheets, or a net that
            repeats in three directions, in which rods lie on strands of nodes
            and edges, like ``etb`` for MOF-74. Only its connectivity and the
            approximate directions of its edges are used. Repeat it to have room
            for defects: ``topology * (2, 1, 3)`` gives two copies of each rod
            in the net, each spanning three periods. All periods need the same
            blocks, except for what is missing.
        bbs : list
            Block of every slot. Nodes have a ``PeriodicBlock`` or a
            ``BuildingBlock``, such as a cluster or a linker with three
            connection points. In a layer or chain, as many copies of a finite
            block are placed per period as needed to match the connection points
            of the rods. Edges have a ``BuildingBlock``, or ``None`` to bond the
            nodes directly. In a net that repeats in three directions, a rod or
            sheet is given for its nodes and for the edges between them as well.
            :func:`~pormake.rods_sheets.mixed_nets.find_strands` lists the edges
            on which it can lie, and if there is only one choice, they may be
            left empty. Where the functions of :mod:`pormake.assembly.capping`
            took something out, everything else stays where it is in the whole
            framework.
        mirror : bool, optional
            Whether blocks may be placed as their mirror images. By default, all
            but those with stereocenters may; a log message names the atoms if
            that excludes mirror images. A rod can be chiral without
            stereocenters: MOF-74 contains both left- and right-handed helices.
            A finite node or linker may be mirrored when its whole set of bonds
            is matched to rods after the usual search fails.
        wrap : bool, optional
            Whether to move all atoms into the unit cell.
        seconds : float, optional
            Time limit in seconds for the search, unlimited by default.
            Searching for an impossible arrangement can take minutes.
        max_enlarged_atoms : int, optional
            In crystals, neighboring rods or sheets are often oriented
            differently, which a single unit cell of the net may not
            accommodate. If the blocks do not fit in one cell, or only fit with
            overlapping atoms, bonds bent by more than 10 degrees, or changed
            partners, the search tries up to four cells with at most
            ``max_enlarged_atoms`` atoms. With finite nodes between rods,
            the layer can double along one or both axes if one cell fails. ``0``
            always keeps the cell of the net. A net that repeats in three
            directions keeps it as well.

        Returns
        -------
        Framework
            The framework that fits best. Several may fit equally well, and
            then it takes :meth:`build_all` to find the one that a material
            adopts; a log message says so. Rods on a layer run along the third
            cell vector, sheets on a chain along the first two. ``info`` holds

            ``topology``
                The net in its final geometry.
            ``located_bbs``
                Per slot, the placed block of a node, of which a
                ``PeriodicBlock`` is one period, or a tuple with the placed
                linkers of an edge. A finite node with several copies per period
                has a tuple, too. The rod on a strand is on the first of its
                node slots, and the others hold ``None``.
            ``junctions``
                A :class:`Junction` for each side of every new bond. There are
                none at open ends.
            ``max_joint_length``
                Longest bond between two blocks in angstrom.
            ``max_gap``, ``max_bend``, ``max_twist``
                Largest gap (angstrom), bend and twist (degrees) of all
                junctions.
            ``min_contact``
                Shortest distance between atoms more than two bonds apart, as a
                fraction of the sum of their van der Waals radii. Values below
                about 0.75 mean that atoms overlap. Atoms of the same rod, sheet
                or linker do not count, as blocks are rigid, but those of its
                periodic images do, and so do two caps that replace the same
                linker. Straight linkers are turned about their axes, away from
                the coplanar arrangement, where that prevents overlap. Bent
                linkers with two connection points are turned about the line
                between them, which bends their bonds to the blocks. Such an
                arrangement is returned only if it fits better than all
                arrangements that avoid overlap without bending.
            ``mirrored``
                Slots with a mirrored chiral rod or sheet, or a mirrored
                finite block.
            ``strains``
                Per slot, the relative change of the period of a node.
            ``relax_obj``
                Sum of the squared gaps and bends, where a bend of 0.1 rad
                counts like a gap of 0.05 angstrom (square angstrom).
            ``max_rmsd``, ``mean_rmsd``
                Maximum and mean root-mean-square gap of the linkers in
                angstrom.
            ``doubts``
                Possible problems of the structure in words, one text for each,
                apart from atoms that overlap. :func:`pormake.find_doubts`
                returns both.
            ``supercell``
                How often the cell of the net is repeated along the three cell
                vectors, ``(1, 1, 1)`` unless the blocks fit together better in
                a supercell. The other entries describe ``topology * supercell``
                then. The first ``topology.n_slots`` slots are those of the net
                itself.

        Raises
        ------
        TypeError
            If ``mirror`` is neither a boolean nor ``None``.
        PeriodicBuildError
            If the blocks do not suit the net, have no common period, leave
            connection points unpaired or cannot be joined without large gaps or
            bends, if the cell would have no room for the atoms, or if the time
            limit expires.
        """
        options = _Search(mirror, wrap, seconds, max_enlarged_atoms)
        return self._frameworks(topology, bbs, options, only_best=True)[0]

    def build_all(
        self,
        topology: Topology,
        bbs: Sequence[Block | None],
        *,
        mirror: bool | None = None,
        wrap: bool = True,
        seconds: float | None = None,
        max_enlarged_atoms: int = MAX_ENLARGED_ATOMS,
    ) -> list[Framework]:
        """Build every distinct way in which the blocks fit together.

        Rods and sheets can often be joined in several ways, for example with
        neighboring rods of equal or of opposite handedness, and which one a
        material adopts may depend on more than the fit of its bonds.

        Parameters
        ----------
        topology, bbs, mirror, wrap
            See :meth:`build`.
        seconds : float, optional
            Time limit in seconds for the search, unlimited by default. Raises
            ``PeriodicBuildError`` if the search does not finish in time.
        max_enlarged_atoms : int, optional
            See :meth:`build`. Arrangements on several cells of the net are returned
            only if they fit clearly better than the best one on a single cell.

        Returns
        -------
        list of Framework
            The frameworks that were found, at most 48. Those without
            overlapping atoms come first, by how well the blocks fit: first
            those without gaps and bends, then by the bends and twists of all
            joints. One whose bonds were bent deliberately to avoid clashes
            comes after all arrangements that fit equally well without bending.
            If the net and its blocks repeat within the cell, those that repeat
            in the same way come before all others, unless a bond in the best of
            them is bent by more than 10 degrees. The first is the result of
            :meth:`build`. Mirror images are left out, and a linker with two
            different ends is placed in one direction only.

        Raises
        ------
        TypeError
            If ``mirror`` is neither a boolean nor ``None``.
        PeriodicBuildError
            See :meth:`build`. Also raised if the time limit expires.
        """
        options = _Search(mirror, wrap, seconds, max_enlarged_atoms)
        return self._frameworks(topology, bbs, options, only_best=False)

    def _frameworks(
        self,
        topology: Topology,
        bbs: Sequence[Block | None],
        options: _Search,
        *,
        only_best: bool,
    ) -> list[Framework]:
        """Return the frameworks for :meth:`build` and :meth:`build_all`."""
        check_slots(topology, bbs)
        check_type(
            options.mirror,
            (bool, np.bool_, NoneType),
            "mirror=True or mirror=False",
        )
        refuse_defects(bb for bb in bbs if isinstance(bb, BuildingBlock))
        for block in bbs:
            if block is not None and block.has_several_bonds:
                raise PeriodicBuildError(
                    f"{block.name} has several bonds at a connection point. "
                    "PeriodicBuilder needs one point per bond."
                )
        check = time_limit(options.seconds)
        try:
            return self._search(topology, bbs, options, only_best)
        except PeriodicBuildError:
            check()
            found = try_groups(
                topology,
                bbs,
                options.mirror,
                options.wrap,
                options.max_enlarged_atoms,
                check,
            )
            if not found:
                raise
            self._report(found, bbs)
            return found

    def _search(
        self,
        topology: Topology,
        bbs: Sequence[Block | None],
        options: _Search,
        only_best: bool,
    ) -> list[Framework]:
        """Search the usual orientations before trying whole groups of bonds."""
        frameworks: list[Framework]
        if is_mixed(topology, find_stand_ins(bbs)[0]):
            frameworks = build_on_net(
                topology,
                bbs,
                mirror=options.mirror,
                wrap=options.wrap,
                seconds=options.seconds,
            )
            frameworks = _with_room(frameworks, topology, bbs)
            if only_best:
                frameworks = frameworks[:1]
            self._report(frameworks, bbs)
            return frameworks
        bbs, stand_ins = find_stand_ins(bbs)
        found = arrange(
            topology,
            bbs,
            options.mirror,
            every=not only_best,
            seconds=options.seconds,
            max_atoms=options.max_enlarged_atoms,
        )
        chosen = [(each, solution) for each in found for solution in each.free]
        chosen += [
            (each, solution) for each in found for solution in each.overlapping
        ]
        frameworks = [
            make_framework(
                each.task,
                solution,
                options.wrap,
                repeat(stand_ins, topology.n_slots, math.prod(each.cells)),
                each.cells,
            )
            for each, solution in chosen[: 1 if only_best else N_REFINED]
        ]
        frameworks = _with_room(frameworks, topology, bbs)
        self._report(frameworks, bbs)
        free = found[0].free
        equal = [
            s for s in free if s.misfit <= free[0].misfit + SCORE_TOLERANCE
        ]
        if only_best and len(equal) > 1:
            logger.info(
                "The blocks fit equally well in another arrangement; "
                "build_all returns all of them."
            )
        return frameworks

    @staticmethod
    def _report(
        frameworks: Sequence[Framework], bbs: Sequence[Block | None]
    ) -> None:
        """Log what speaks against the best framework, and mirror images."""
        for doubt in find_doubts(frameworks[0]):
            logger.warning("%s", doubt)
        if mirrored := {
            bbs[i % len(bbs)].name
            for f in frameworks
            for i in f.info["mirrored"]
        }:
            logger.info(
                "Contains the mirror image of %s, see info['mirrored']; pass "
                "mirror=False to keep all blocks as they are.",
                " and ".join(sorted(mirrored)),
            )


def _with_room(
    frameworks: list[Framework],
    topology: Topology,
    bbs: Sequence[Block | None],
) -> list[Framework]:
    """Leave out what has more atoms in its cell than there is room for.

    Raises
    ------
    PeriodicBuildError
        If nothing is left.
    """
    left = [
        framework
        for framework in frameworks
        if has_room(len(framework.atoms), cell_of(framework.atoms))
    ]
    if not left:
        names = " and ".join(
            dict.fromkeys(b.name for b in bbs if b is not None)
        )
        raise PeriodicBuildError(
            f"{names} would lie on top of each other on {topology.name}: the "
            "cell has no room for the atoms. This happens if the connection "
            "points of a rod or sheet lie inside of it, where only a longer "
            "linker reaches them. Take another linker, rod or sheet."
        )
    return left
