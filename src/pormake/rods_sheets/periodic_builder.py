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
   the connection points through linkers (:mod:`~pormake.rods_sheets.periodic_joints`),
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
smallest cell (:mod:`~pormake.nets.repeats`). Each layer of a net stands for one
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

from collections.abc import Mapping, Sequence
from typing import TypedDict, Unpack

import numpy as np
from ase.data import atomic_numbers

from ..assembly.builder import Builder
from ..assembly.capping import find_stand_ins
from ..assembly.contacts import CLASH_FRACTION
from ..assembly.donors import describe_carbon_on_metals
from ..assembly.framework import Framework
from ..blocks.metals import needs_donor
from ..nets.net import NetDescription, NetEdge, NetNode
from ..nets.topology import Topology
from ..platform.log import logger
from .arrangements import find_arrangements
from .block_net import Block, Junction

# Whoever builds needs the error as well.
from .block_net import PeriodicBuildError as PeriodicBuildError
from .combining import N_REFINED
from .joint_lengths import is_sound, usual_length
from .layouts import SCORE_TOLERANCE
from .mixed_nets import build_on_net, is_mixed
from .parallel_framework import make_framework
from .parallel_task import make_task

# A bend that relaxes without much strain; larger ones are reported.
LARGE_BEND = 10.0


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
            name="stack",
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
            sheet that goes on there. The blocks at both ends of other edges are
            bonded directly.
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
    ) -> Framework:
        """Build a framework from a block for every slot of the net.

        Parameters
        ----------
        topology : Topology
            A layer (``periodicity`` 2) for parallel rods, a chain
            (``periodicity`` 1, see :func:`stack`) for sheets, or a net that
            repeats in three directions, in which rods lie on strands of nodes
            and edges, like ``etb`` for MOF-74. Only its connectivity and the
            approximate directions of its edges are used. Repeat it to have
            room for defects: ``topology * (2, 1, 3)`` has two rods for each
            of the net and three periods of them. All periods need the same
            blocks, except for what is missing.
        bbs : list
            Block of every slot. Nodes have a ``PeriodicBlock`` or a
            ``BuildingBlock``, such as a cluster or a linker with three
            connection points. In a layer or chain, there are as many copies of
            a finite block per period as the connection points of the rods ask
            for. Edges have a ``BuildingBlock``, or ``None`` to bond the nodes
            directly. In a net that repeats in three directions, a rod or sheet
            is given for its nodes and for the edges between them as well.
            :func:`~pormake.rods_sheets.mixed_nets.find_strands` lists the
            edges on which it can lie, and if there is only one choice, they
            may be left empty. Where the functions of
            :mod:`pormake.assembly.capping` took something out, everything
            else stays where it is in the whole framework.
        mirror : bool, optional
            Whether rods and sheets may be placed as their mirror images. By
            default, all but those with stereocenters may; a log message
            names the atoms if that excludes mirror images. A rod can be
            chiral without them: MOF-74 contains helices of both hands.
            Linkers are never mirrored.
        wrap : bool, optional
            Whether to move all atoms into the unit cell.
        seconds : float, optional
            Longest time for the search, unlimited by default. That for an
            arrangement that does not exist can take minutes.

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
                Largest values among the junctions.
            ``min_contact``
                Shortest distance between atoms more than two bonds apart, as
                a fraction of the sum of their van der Waals radii. Values
                below about 0.75 mean that atoms overlap. Atoms of the same
                rod, sheet or linker do not count, as blocks are rigid, but
                those of its periodic images do, and so do two caps that
                replace the same linker. Straight linkers are turned
                about their axes, away from the coplanar arrangement, where
                that prevents overlap. Bent linkers with two connection points
                are turned about the line between them, which bends their bonds
                to the blocks. Such an arrangement is returned only if it fits
                better than all that have room without.
            ``mirrored``
                The node slots with the mirror image of a chiral block.
            ``strains``
                Per slot, the relative change of the period of a node.
            ``relax_obj``
                Sum of the squared gaps and bends, where a bend of 0.1 rad
                counts like a gap of 0.05 angstrom (square angstrom).
            ``max_rmsd``, ``mean_rmsd``
                Root mean square gap of the linkers in angstrom.

        Raises
        ------
        PeriodicBuildError
            If the blocks do not suit the net, have no common period, leave
            connection points unpaired or cannot be joined without large
            gaps or bends. Also if the time is over.
        """
        return self._frameworks(
            topology, bbs, mirror, wrap, only_best=True, seconds=seconds
        )[0]

    def build_all(
        self,
        topology: Topology,
        bbs: Sequence[Block | None],
        *,
        mirror: bool | None = None,
        wrap: bool = True,
        seconds: float | None = None,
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
            Longest time for the search, unlimited by default. Nothing is
            returned if it does not suffice.

        Returns
        -------
        list of Framework
            The frameworks that were found, at most 48. Those without
            overlapping atoms come first, by how well the blocks fit: first
            those without gaps and bends, then by the bends and twists of all
            joints. One whose bonds were bent on purpose to make room comes
            after all that fit as well without. If the net and its blocks
            repeat within the cell, those that repeat in the same way come
            before all others. The first is the result of :meth:`build`. Mirror images are left out, and a linker with two
            different ends is placed in one direction only.

        Raises
        ------
        PeriodicBuildError
            See :meth:`build`. Also if the time is over.
        """
        return self._frameworks(
            topology, bbs, mirror, wrap, only_best=False, seconds=seconds
        )

    def _frameworks(
        self,
        topology: Topology,
        bbs: Sequence[Block | None],
        mirror: bool | None,
        wrap: bool,
        only_best: bool,
        seconds: float | None,
    ) -> list[Framework]:
        """Return the frameworks for :meth:`build` and :meth:`build_all`."""
        frameworks: list[Framework]
        if is_mixed(topology, find_stand_ins(bbs)[0]):
            frameworks = build_on_net(
                topology, bbs, mirror=mirror, wrap=wrap, seconds=seconds
            )
            if only_best:
                frameworks = frameworks[:1]
            self._report(frameworks, bbs)
            return frameworks
        bbs, stand_ins = find_stand_ins(bbs)
        task = make_task(topology, bbs, mirror, seconds)
        free, overlapping = find_arrangements(task, every=not only_best)
        chosen = (free + overlapping)[: 1 if only_best else N_REFINED]
        frameworks = [
            make_framework(task, found, wrap, stand_ins) for found in chosen
        ]
        self._report(frameworks, bbs)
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
            bbs[i].name for f in frameworks for i in f.info["mirrored"]
        }:
            logger.info(
                "Contains the mirror image of %s, see info['mirrored']; pass "
                "mirror=False to keep all blocks as they are.",
                " and ".join(sorted(mirrored)),
            )


def find_doubts(framework: Framework) -> list[str]:
    """Say in words what speaks against a framework of rods or sheets.

    Parameters
    ----------
    framework : Framework
        A framework made by :class:`PeriodicBuilder`.

    Returns
    -------
    list of str
        One text for each problem: overlapping atoms, and bonds between
        blocks that are strongly bent, have an unusual length or join metal atoms
        to carbon atoms that do not bind them. These are the warnings that the
        builder logs for the best framework; :meth:`PeriodicBuilder.build_all`
        returns others.
    """
    doubts = []
    if (contact := framework.info["min_contact"]) < CLASH_FRACTION:
        doubts.append(
            f"Atoms overlap: the closest are at {100 * contact:.0f}% of "
            "their van der Waals distance."
        )
    if (bend := framework.info["max_bend"]) > LARGE_BEND:
        doubts.append(
            "The linker does not suit the blocks: bonds between them are "
            f"bent by up to {bend:.0f} degrees."
        )
    junctions = framework.info["junctions"]
    return doubts + _odd_lengths(junctions) + _odd_donors(framework, junctions)


def _odd_donors(
    framework: Framework, junctions: Sequence[Junction]
) -> list[str]:
    """Name metal atoms that got a linker without a donor atom."""
    pairs = {frozenset(junction.elements) for junction in junctions}
    if not any("C" in pair and any(map(needs_donor, pair)) for pair in pairs):
        return []
    symbols = framework.atoms.get_chemical_symbols()
    bonds = np.reshape(framework.bonds, (-1, 2))
    doubt = describe_carbon_on_metals(symbols, bonds, bonds)
    return [doubt] if doubt else []


def _odd_lengths(junctions: Sequence[Junction]) -> list[str]:
    """Name the elements whose bonds between blocks are too short or too long.

    There is one sentence for each two of them, about the worst bond.
    """
    worst: dict[tuple[str, ...], tuple[float, str]] = {}
    for junction in junctions:
        one, other = (atomic_numbers[symbol] for symbol in junction.elements)
        if is_sound(one, other, junction.length):
            continue
        pair = tuple(sorted(junction.elements))
        usual = usual_length(one, other)
        found = (
            abs(junction.length - usual),
            f"Bonds between blocks have an unusual length: {'-'.join(pair)} "
            f"measures {junction.length:.2f} angstrom, and about {usual:.2f} "
            "is common.",
        )
        worst[pair] = max(found, worst.get(pair, found))
    return [sentence for _, sentence in worst.values()]
