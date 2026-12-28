"""Check the blocks and permutations that a build is given, and prepare them.

Input that cannot be right is an error. Permutations that fit badly are not, but the
user is told, and so about blocks that would fit better as their mirror images.
"""

from collections.abc import Mapping, Sequence
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..blocks.block_defects import refuse_defects
from ..blocks.block_symmetry import MAX_SHIFT
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.topology import Topology
from ..platform.ase_values import partner_key
from ..platform.input_checks import check_type
from ..platform.log import logger
from .chirality import find_stereocenters
from .edge_ends import Blocks, check_slots, filled
from .fits import GOOD_FIT, MIN_MIRROR_GAIN, good_fits

# A given permutation is reported when its fit exceeds the best one by this
# value and by this factor.
MAX_EXCESS_RMSD = 0.1
MAX_EXCESS_RATIO = 2.0


#: Permutations as users give them: for some slots by number, or for all.
type GivenPermutations = (
    Mapping[int, ArrayLike | None] | Sequence[ArrayLike | None]
)


def permutations_by_slot(
    topology: Topology,
    permutations: GivenPermutations | None,
) -> dict[int, NDArray[np.int64]]:
    """Return the given permutations as a dictionary by slot."""
    if permutations is None or len(permutations) == 0:
        return {}
    if not isinstance(permutations, Mapping):
        permutations = list(permutations)
        if len(permutations) != topology.n_slots:
            raise ValueError(
                f"{len(permutations)} permutations were given for the "
                f"{topology.n_slots} slots of {topology.name}. The "
                "permutations in the `info` of a framework belong to "
                "`topology * info['supercell']`"
            )
        permutations = dict(enumerate(permutations))
    for slot in permutations:
        check_type(slot, (int, np.integer), "permutations by slot number")
    return {
        int(i): np.array(permutation)
        for i, permutation in permutations.items()
        if permutation is not None
    }


def check_input(
    topology: Topology,
    bbs: Sequence[Block | None],
    given: Mapping[int, NDArray[np.int64]],
) -> list[BuildingBlock | None]:
    """Raise an error if blocks or permutations do not suit their slots.

    Returns
    -------
    list of BuildingBlock or None
        The blocks. None of them is a rod or a sheet.
    """
    check_slots(topology, bbs)
    for slot in given:
        if not 0 <= slot < topology.n_slots:
            raise ValueError(
                f"There is a permutation for slot {slot}, but {topology.name} "
                f"only has slots 0 to {topology.n_slots - 1}. The "
                "permutations in the `info` of a framework belong to "
                "`topology * info['supercell']`"
            )
    nodes = set(topology.node_indices.tolist())
    finite: list[BuildingBlock | None] = []
    for i, given_block in enumerate(bbs):
        if given_block is None:
            finite.append(None)
            continue
        bb = _refuse_endless(given_block)
        n_neighbors = len(topology.neighbor_list[i])
        if bb.n_connection_points != n_neighbors:
            kind = "node" if i in nodes else "edge"
            raise ValueError(
                f"{bb.name} has {bb.n_connection_points} connection points, "
                f"but {kind} slot {i} (type {topology.node_types[i]}) of "
                f"{topology.name} has {n_neighbors} neighbors"
            )
        if n_neighbors == 1:
            raise ValueError(
                f"Node slot {i} (type {topology.node_types[i]}) of "
                f"{topology.name} has only one neighbor, so the orientation "
                "of a block there is undetermined. Leave the node out of the "
                "net, and add its group to the block of its neighbor"
            )
        if i in given and sorted(given[i].tolist()) != [*range(n_neighbors)]:
            raise ValueError(
                f"The permutation for slot {i} must have each of the numbers 0 "
                f"to {n_neighbors - 1} once, not {given[i].tolist()}"
            )
        finite.append(bb)
    refuse_defects(finite)
    if not any(bb is not None and bb.atoms.numbers.any() for bb in finite):
        raise ValueError("No building block contains any atoms")
    return finite


def _refuse_endless(block: Block) -> BuildingBlock:
    """Return a finite block, and raise an error for a rod or a sheet."""
    match block:
        case BuildingBlock():
            return block
        case PeriodicBlock():
            shape = "rod" if block.periodicity == 1 else "sheet"
            raise ValueError(
                f"{block.name} is an infinite {shape}. Builder joins finite "
                "blocks only; use PeriodicBuilder for this one"
            )


def share_equal_blocks(bbs: Blocks) -> list[BuildingBlock | None]:
    """Return blocks by slot with one object in place of equal ones.

    What was found out about a block then holds for all of them.
    """
    known: dict[tuple[str | bytes, ...], BuildingBlock] = {}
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
                    bb.has_several_bonds,
                )
            )
            bb = known.setdefault((bb.name, *key, partner_key(bb.atoms)), bb)
        shared.append(bb)
    return shared


def symmetrize_blocks(
    bbs: list[BuildingBlock | None],
    max_shift: float | np.bool_ | np.floating | np.integer,
) -> tuple[list[BuildingBlock | None], dict[str, tuple[str, float]]]:
    """Return blocks by slot with their symmetry made exact, and what was done.

    Equal blocks are one object, before and after. ``max_shift`` is the option
    ``symmetrize`` of :meth:`~pormake.assembly.builder.Builder.build`.
    """
    changed: dict[str, tuple[str, float]] = {}
    if not max_shift:
        return bbs, changed
    check_type(
        max_shift,
        (Real, np.bool_),
        "True, False or a length in angstrom as symmetrize",
    )
    match max_shift:
        case bool() | np.bool_():
            limit = MAX_SHIFT
        case float() | int():
            limit = max_shift
        case np.floating() | np.integer():
            limit = max_shift.item()
    known = {}
    for bb in bbs:
        if bb is None or id(bb) in known:
            continue
        group = bb.find_symmetry(limit)
        known[id(bb)] = copy = bb.copy()
        copy.atoms.set_positions(group.positions)
        # Names need not be unique.
        found = group.symbol, group.largest_shift
        changed[bb.name] = max(
            changed.get(bb.name, found), found, key=lambda each: each[1]
        )
    return [bb and known[id(bb)] for bb in bbs], changed


def check_permutations(
    topology: Topology,
    bbs: Blocks,
    given: Mapping[int, NDArray[np.int64]],
    gains: Mapping[int, float],
    mirror: bool | None,
) -> dict[int, float]:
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
    misfits = []
    inverted: dict[tuple[str, float], list[int]] = {}
    suited = {}
    for i in map(int, topology.node_indices):
        if i not in given:
            continue
        bb, gain = filled(bbs, i), gains[id(bbs[i])]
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
            "neighbors of a slot changed in version 1.0, so permutations "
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


def report_unused_mirror_images(
    topology: Topology,
    bbs: Blocks,
    given: Mapping[int, NDArray[np.int64]],
    gains: Mapping[int, float],
) -> None:
    """Name the stereocenters that keep blocks from fitting better."""
    centers = {}
    for i in topology.node_indices:
        bb = filled(bbs, i)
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
                for k in find_stereocenters(
                    bb.atoms.numbers, bb.bonds, joint_bonds=bb.has_several_bonds
                )
            ]
    for name, atoms in centers.items():
        logger.info(
            "The mirror image of %s may fit better, but it is not used "
            "because of its stereocenters %s (element and index); pass "
            "mirror=True to allow it.",
            name,
            ", ".join(atoms),
        )
