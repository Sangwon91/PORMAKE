"""Assemble building blocks onto a topology into a Framework.

This module hosts :class:`Builder`, the orchestrator that turns an
abstract net (a :class:`~pormake.topology.Topology`) plus a set of
molecular fragments (:class:`~pormake.building_block.BuildingBlock`)
into a concrete periodic structure (:class:`~pormake.framework.Framework`).

The build proceeds in stages:

1. match every node block to its slot with the
   :class:`~pormake.locator.Locator`, and decide which end of every linker
   goes where;
2. assemble the structure: rescale the net to the real building-block sizes
   with the :class:`~pormake.scaler.Scaler`, place the nodes on it, lay the
   linkers between them, turned to match their neighbors
   (:mod:`~pormake.twist`), fit the cell of layers and rods to their atoms
   (:mod:`~pormake.layers`), drop the "X" connection points and fuse the bonds
   they stood for;
3. where nodes fit equally well in several orientations, pick the ones that
   suit their neighbors and the shape of the net
   (:mod:`~pormake.orientation`), assemble the structure again and keep the
   best one.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import compress
from numbers import Integral

import ase
import numpy as np

from .contacts import has_room, total_overlap
from .edge_ends import resolve_edge_ends
from .framework import MAX_BOND_LENGTH, Framework
from .layers import gather, pack
from .local_structure import LocalStructure
from .locator import Locator
from .log import logger
from .orientation import NodeOrientations
from .scaler import Scaler
from .topology import Topology
from .twist import CLASH_WEIGHT, JointReport, lay_linkers, measure_joints

# A structure with less strain per edge than this needs no further attempts to
# improve it.
SMALL_STRAIN = 1.0

# A larger cell is worth mentioning when it promises to save at least this much
# strain per edge, and at least this fraction of all strain.
MIN_GAIN_OF_SUPERCELL = 0.1

# Orientations are never improved at the expense of the fit of the nodes or
# of the cell. Changes of the RMSD and of the misfit of the scaled net below
# these values do not count.
MAX_RMSD_INCREASE = 0.01
MAX_MISFIT_INCREASE = 0.02

# A given permutation is reported when its fit exceeds the best one by this
# value and by this factor.
MAX_EXCESS_RMSD = 0.1
MAX_EXCESS_RATIO = 2.0

# Blocks that fit worse than this do not suit their slot at all, and advice
# on how to arrange them would be misleading.
MAX_RMSD_FOR_ADVICE = 0.3


@dataclass(frozen=True)
class _Draft:
    """An assembled framework and how well it came out.

    Attributes
    ----------
    blocks, permutations : list
        Building block and connection-point permutation used at every slot.
    net : Topology
        The scaled net.
    relax_obj : float
        Remaining misfit of the scaled net.
    loose_cell : str or None
        What the blocks do not determine of the cell, see :class:`Scaler`.
    located_bbs : list
        Placed building blocks by slot.
    rmsds : numpy.ndarray
        Deviation of every node from its slot.
    atoms, bonds, bond_types, bond_images
        The structure without connection points.
    joint_lengths : numpy.ndarray
        Lengths of the bonds between blocks.
    joints : JointReport
        How well the blocks meet.
    """

    blocks: list
    permutations: list
    net: Topology
    relax_obj: float
    loose_cell: str | None
    located_bbs: list
    rmsds: np.ndarray
    atoms: ase.Atoms
    bonds: np.ndarray
    bond_types: list
    bond_images: np.ndarray
    joint_lengths: np.ndarray
    joints: JointReport

    @property
    def has_room(self):
        """Whether the cell is large enough for the atoms."""
        return has_room(len(self.atoms), self.atoms.cell[:])

    def fits_like(self, other):
        """Return whether nodes and cell fit as well as in another draft."""
        return (
            self.rmsds.max() <= other.rmsds.max() + MAX_RMSD_INCREASE
            and self.relax_obj <= other.relax_obj + MAX_MISFIT_INCREASE
        )

    @cached_property
    def strain(self):
        """One number for everything that is wrong with the structure.

        It adds up twists, gaps and bends of the joints, and overlapping
        atoms. It is infinite if the cell has collapsed.
        """
        return self.joints.strain + CLASH_WEIGHT * total_overlap(
            self.atoms, self.bonds, self.bond_images
        )


# bb: building block.
class Builder:
    """Orchestrate assembly of a framework from blocks and a topology.

    Holds the two pluggable strategy objects the assembly depends on --
    a :class:`~pormake.locator.Locator` for orienting building blocks
    onto slots and a :class:`~pormake.scaler.Scaler` for resizing the
    topology cell -- and exposes :meth:`build` (and the per-type
    convenience wrappers) to run the full pipeline. Keeping locator and
    scaler injectable lets callers swap matching/scaling behavior without
    touching the orchestration logic.

    A locator of any class but :class:`~pormake.locator.Locator` itself has
    the last word on every orientation, as if :meth:`build` were called with
    ``optimize_orientation=False``.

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
            If ``edge_bbs`` holds a key that is no edge type, contradicts
            itself, or misses the edges of the net.
        """
        bbs = [None] * topology.n_slots

        for i in topology.node_indices:
            t = topology.node_types[i]
            bbs[i] = node_bbs[t].copy()

        edge_bbs = _normalize_edge_types(edge_bbs or {})

        used, undefined = set(), set()
        for i in topology.edge_indices:
            t = int(topology.node_types[i])
            if t not in edge_bbs:
                t = tuple(sorted(int(n) for n in topology.edge_types[i]))
            if t not in edge_bbs:
                undefined.add(t)
                continue
            used.add(t)
            if edge_bbs[t] is not None:
                bbs[i] = edge_bbs[t].copy()

        unused = [
            t for t, bb in edge_bbs.items() if t not in used and bb is not None
        ]
        if undefined and unused:
            raise ValueError(
                f"{topology.name} has no edges of type {unused}, for which "
                f"edge_bbs holds linkers, but edges of type "
                f"{sorted(undefined)}, for which it holds none. Use None as "
                "the value to leave edges empty."
            )
        for t in sorted(undefined):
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
            :meth:`make_bbs_by_type`. Defaults to no edge blocks.
        **kwargs
            Forwarded to :meth:`build` (``permutations``, ``accuracy``,
            ``wrap``, ``optimize_orientation``, ``gap``).

        Returns
        -------
        Framework
            The assembled framework.
        """
        bbs = self.make_bbs_by_type(topology, node_bbs, edge_bbs)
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
        node cannot hold. The result then names a larger cell to try.

        Parameters
        ----------
        topology : Topology
            Net to assemble on. Node building blocks must correspond to
            the topology's node-type ordering.
        bbs : list
            Length ``topology.n_slots`` sequence where ``bbs[i]`` is the
            building block for node ``i`` (if ``i`` is a node index) or
            edge ``i`` (if an edge index). ``None`` leaves an edge empty.
        permutations : dict, optional
            Maps a slot index to a pre-determined connection-point
            permutation, bypassing the search for that slot. It is never
            overridden, and applied to the mirror image of the block if only
            that fits. Defaults to no pre-set permutations. Those saved with
            versions before 0.3 are not valid any more, because the order of
            the neighbors of a slot has changed. A warning tells when they
            fit badly.
        accuracy : int, optional
            Euler-angle grid resolution used when a coarse search does not
            find the best fit of a node.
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

        Returns
        -------
        Framework
            The assembled periodic framework, with bonds, bond types,
            and build metadata in ``info``:

            ``topology``
                The scaled net.
            ``located_bbs``, ``permutations``
                Placed building block and connection-point permutation of
                every slot, ``None`` for empty edges.
            ``relax_obj``
                Remaining misfit of the scaled net.
            ``loose_cell``
                What the building blocks do not determine of the cell. It is
                ``"volume"`` for a net that can fold up freely, ``"shape"``
                for one that can change its angles or proportions, and
                ``None`` for most. The result has the shape closest to the
                regular net, real materials may differ and change it easily.
            ``max_rmsd``, ``mean_rmsd``
                Deviation of the node connection points from their slots.
            ``max_joint_length``
                Length in angstrom of the longest bond between two blocks.
                Blocks that do not suit the net leave gaps, so this is a
                good filter for unusable structures.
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
            ``better_supercell``
                Repeats of the net, such as ``(2, 2, 2)``, that may allow a
                better arrangement of the blocks, or ``None``. To try it,
                build on ``topology * repeats``. This is an estimate and
                does not mean that anything is wrong with the structure.

        Raises
        ------
        ValueError
            If a slot has no suitable building block or permutation, or if
            ``gap`` is not positive.
        """
        if not gap > 0:
            raise ValueError(f"gap must be positive: {gap}")
        given = {
            int(i): np.array(permutation)
            for i, permutation in (permutations or {}).items()
            if permutation is not None
        }
        _check_input(topology, bbs, given)
        topology = gather(topology)
        edges = resolve_edge_ends(topology)
        # Reorienting blocks would overrule a locator with ideas of its own.
        optimize_orientation &= type(self.locator) is Locator

        blocks, chosen = self._match_nodes(topology, bbs, given, accuracy)
        for edge in edges:
            blocks[edge.slot] = bbs[edge.slot]
            chosen[edge.slot] = _order_linker(topology, edge, bbs, given)

        draft = self._assemble(
            topology, edges, blocks, chosen, optimize_orientation, gap
        )
        supercell = None
        if optimize_orientation:
            draft, supercell = self._turn_nodes(
                topology, edges, draft, given, gap
            )
        if draft.has_room:
            _warn_long_joints(topology, draft.joint_lengths)
        else:
            self._warn_no_room(topology, draft)
        if draft.loose_cell == "volume":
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
        info = {
            "topology": draft.net,
            "located_bbs": draft.located_bbs,
            "permutations": draft.permutations,
            "relax_obj": draft.relax_obj,
            "loose_cell": draft.loose_cell,
            "max_rmsd": np.max(draft.rmsds),
            "mean_rmsd": np.mean(draft.rmsds),
            "max_joint_length": np.max(draft.joint_lengths),
            "twist_residuals": residuals,
            "max_twist": np.max(measured) if measured.size else np.nan,
            "mean_twist": np.mean(measured) if measured.size else np.nan,
            "better_supercell": supercell,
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
        if supercell is not None:
            logger.info(
                "The blocks may suit each other better in a larger cell. "
                "Build on `topology * %s` to find out.",
                supercell,
            )
        return framework

    def _match_nodes(self, topology, bbs, given, accuracy):
        """Find an orientation and permutation for the block of every node.

        The best RMSD of a block on a node type is determined once, on the
        first slot. Slots where the quick search ends more than 1% above it
        are searched again with ``accuracy`` slices, then with the mirror
        image of the block.

        Returns
        -------
        blocks : list
            Oriented copies of the node blocks by slot, not yet translated.
            Edge slots are ``None``.
        permutations : list
            Connection-point permutations by slot, ``None`` for edges.
        """
        blocks = [None] * topology.n_slots
        permutations = [None] * topology.n_slots

        best_rmsds = {}
        misfits = []
        for i in topology.node_indices:
            bb = bbs[i]
            target = topology.local_structure(i)

            # Only the shape counts: names need not be unique.
            shape = bb.local_structure().positions
            key = (topology.get_node_type(i), shape.tobytes())
            if key not in best_rmsds:
                best_rmsds[key] = min(
                    self.locator.calculate_rmsd(
                        target, bb, max_n_slices=accuracy
                    ),
                    self.locator.calculate_rmsd(
                        target, bb.make_chiral_building_block()
                    ),
                )
            best = best_rmsds[key]

            # Only orientation. Translations follow once the net is scaled.
            if i in given:
                permutations[i] = given[i]
                blocks[i], rmsd = self._apply_permutation(
                    target, bb, given[i], best
                )
                if rmsd > max(best + MAX_EXCESS_RMSD, best * MAX_EXCESS_RATIO):
                    misfits.append((rmsd, best))
            else:
                blocks[i], permutations[i], rmsd = self._search_fit(
                    target, bb, best, accuracy
                )
            # The search on the first slot may have missed the best fit.
            best_rmsds[key] = min(best, rmsd)
            logger.debug(
                "Fitted %s to node slot %d with RMSD %.2E", bb.name, i, rmsd
            )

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
        return blocks, permutations

    def _apply_permutation(self, target, bb, permutation, best):
        """Fit a block or its mirror image with a given permutation.

        A framework may contain mirror images, but its permutations do not
        say so. The mirror image is used if the block itself does not fit.
        """
        located, rmsd = self.locator.locate_with_permutation(
            target, bb, permutation
        )
        if rmsd > best * 1.01 + 1e-3:
            mirrored, mirrored_rmsd = self.locator.locate_with_permutation(
                target, bb.make_chiral_building_block(), permutation
            )
            if mirrored_rmsd < rmsd - 1e-3:
                return mirrored, mirrored_rmsd
        return located, rmsd

    def _search_fit(self, target, bb, best, accuracy):
        """Fit a block to a slot, with as little effort as is needed.

        Returns the oriented block, its permutation and the RMSD.
        """
        fit = self.locator.locate(target, bb)
        if fit[-1] > best * 1.01:
            fit = self.locator.locate(target, bb, max_n_slices=accuracy)
        if fit[-1] > best * 1.01:
            mirrored = self.locator.locate(
                target, bb.make_chiral_building_block(), max_n_slices=accuracy
            )
            if mirrored[-1] < fit[-1]:
                logger.debug("Use the mirror image of %s.", bb.name)
                return mirrored
        return fit

    def _assemble(self, topology, edges, blocks, permutations, align, gap):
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
        align : bool
            Whether to shift the blocks and turn the linkers to match their
            neighbors.
        gap : float
            Distance between layers or rods.

        Returns
        -------
        _Draft
            The finished structure and the numbers to judge it by.
        """
        net, scaling = self.scaler.scale(
            topology=topology,
            bbs=blocks,
            perms=permutations,
            return_result=True,
        )

        located_bbs, rmsds = self._place_nodes(net, blocks, permutations)
        for edge in edges:
            located_bbs[edge.slot] = blocks[edge.slot]

        if align:
            _close_gaps(net, edges, located_bbs, permutations)
            linkers = lay_linkers(
                edges, net.atoms.cell[:], located_bbs, permutations
            )
        else:
            linkers = self._place_linkers(net, edges, located_bbs, permutations)
        for slot, linker in linkers.items():
            located_bbs[slot] = linker
        pack(net, located_bbs, gap, topology.atoms.cell[:])

        atoms, bonds, bond_types, bond_images, n_joints = _join_blocks(
            located_bbs, edges, permutations
        )
        atoms.set_pbc(True)
        atoms.set_cell(net.atoms.cell)
        i, j = bonds[-n_joints:].T
        joints = (
            atoms.positions[j]
            - atoms.positions[i]
            + bond_images[-n_joints:] @ net.atoms.cell[:]
        )

        return _Draft(
            blocks=blocks,
            permutations=permutations,
            net=net,
            relax_obj=scaling.fun,
            # Custom scalers need not know about this.
            loose_cell=getattr(scaling, "loose_cell", None),
            located_bbs=located_bbs,
            rmsds=np.array(rmsds),
            atoms=atoms,
            bonds=bonds,
            bond_types=bond_types,
            bond_images=bond_images,
            joint_lengths=np.linalg.norm(joints, axis=1),
            joints=measure_joints(net, edges, located_bbs, permutations),
        )

    def _turn_nodes(self, topology, edges, draft, given, gap):
        """Return the draft with the best node orientations that were found.

        The orientations are chosen with simple models of the net. So the
        result is built and only accepted if the whole structure is better
        and the nodes fit about as well as before.

        Returns
        -------
        draft : _Draft
            The given one if there is none better.
        supercell : tuple of int or None
            Repeats of the net that promise a better arrangement.
        """
        orientations = NodeOrientations(
            topology,
            draft.net,
            edges,
            draft.blocks,
            draft.permutations,
            fixed=given,
        )
        best = draft
        for choice in orientations.choices():
            blocks = list(draft.blocks)
            permutations = list(draft.permutations)
            for i, fit in choice.fits.items():
                permutations[i] = fit.permutation
                if fit.mirrored:
                    blocks[i] = blocks[i].make_chiral_building_block()

            candidate = self._assemble(
                topology, edges, blocks, permutations, align=True, gap=gap
            )
            accepted = (
                candidate.fits_like(draft) and candidate.strain < best.strain
            )
            logger.debug(
                "Turned over nodes %s to suit their neighbors. It is %sproven "
                "that no other choice suits them better. The strain changes "
                "from %.3g to %.3g, so the result is %s.",
                list(choice.fits),
                "" if choice.is_optimal else "not ",
                best.strain,
                candidate.strain,
                "kept" if accepted else "discarded",
            )
            if accepted:
                best = candidate
            if best.strain < SMALL_STRAIN * len(edges):
                break

        # Blocks that do not suit their slots at all need no advice on how to
        # arrange them, and without strain there is nothing to gain.
        min_gain = MIN_GAIN_OF_SUPERCELL * max(len(edges), best.strain)
        if best.rmsds.max() > MAX_RMSD_FOR_ADVICE or best.strain < min_gain:
            return best, None
        return best, orientations.find_better_supercell(min_gain)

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


def _check_input(topology, bbs, given):
    """Raise an error if blocks or permutations do not suit their slots."""
    if len(bbs) != topology.n_slots:
        raise ValueError(
            f"{len(bbs)} building blocks were given for the "
            f"{topology.n_slots} slots of {topology.name}"
        )
    nodes = set(topology.node_indices.tolist())
    for i, bb in enumerate(bbs):
        kind = "node" if i in nodes else "edge"
        if bb is None:
            if kind == "node":
                raise ValueError(f"No building block for node slot {i}")
            continue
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


def _join_blocks(bbs, edges, permutations):
    """Merge placed blocks into one structure without connection points.

    Two blocks meet at a pair of "X" atoms. Both are removed, and the atoms
    they were attached to are bonded instead.

    Returns
    -------
    atoms : ase.Atoms
        All real atoms, in slot order.
    bonds : numpy.ndarray of shape (n_bonds, 2)
        Bonded pairs: first those within the blocks, then the joints.
    bond_types : list of str
        One label per bond.
    bond_images : numpy.ndarray of int, shape (n_bonds, 3)
        Lattice translation of the copy of the second atom that is bonded to
        the first one.
    n_joints : int
        Number of joints.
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

    # A linker starts at the first node of its edge and ends at the copy of
    # the second one.
    attached = [None if bb is None else bb.attached_atoms for bb in bbs]
    joints, joint_images = [], []
    for edge in edges:
        node_atoms = [
            attached[node][permutations[node][connection]] + offsets[node]
            for node, connection in zip(
                edge.nodes, edge.connections, strict=True
            )
        ]
        linker = bbs[edge.slot]
        if linker is None:
            joints.append(node_atoms)
            joint_images.append(edge.image)
        else:
            linker_atoms = attached[edge.slot][permutations[edge.slot]]
            joints += zip(
                linker_atoms + offsets[edge.slot], node_atoms, strict=True
            )
            joint_images += [(0, 0, 0), edge.image]

    is_x = atoms.symbols == "X"
    kept = [not (is_x[i] or is_x[j]) for i, j in bonds]
    bonds = [*compress(bonds, kept), *joints]
    bond_types = [*compress(bond_types, kept), *["S"] * len(joints)]
    bond_images = np.zeros((len(bonds), 3), dtype=int)
    bond_images[-len(joints) :] = joint_images

    new_index = np.cumsum(~is_x) - 1
    del atoms[is_x]
    bonds = new_index[np.array(bonds)]
    return atoms, bonds, bond_types, bond_images, len(joints)
