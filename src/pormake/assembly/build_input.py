"""Check the blocks and permutations that a build is given, and prepare them.

Input that cannot be right is an error. Permutations that fit badly are not, but the
user is told, and so about blocks that would fit better as their mirror images.
"""

from collections.abc import Mapping

import numpy as np

from ..blocks.block_symmetry import MAX_SHIFT
from ..blocks.periodic_block import PeriodicBlock
from ..platform.log import logger
from .chirality import find_stereocenters
from .fits import GOOD_FIT, MIN_MIRROR_GAIN, good_fits

# A given permutation is reported when its fit exceeds the best one by this
# value and by this factor.
MAX_EXCESS_RMSD = 0.1
MAX_EXCESS_RATIO = 2.0


def permutations_by_slot(topology, permutations):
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


def check_input(topology, bbs, given):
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


def share_equal_blocks(bbs):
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


def symmetrize_blocks(bbs, max_shift):
    """Return blocks by slot with their symmetry made exact, and what was done.

    Equal blocks are one object, before and after. ``max_shift`` is the option
    ``symmetrize`` of :meth:`~pormake.assembly.builder.Builder.build`.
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


def check_permutations(topology, bbs, given, gains, mirror):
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


def report_unused_mirror_images(topology, bbs, given, gains):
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
