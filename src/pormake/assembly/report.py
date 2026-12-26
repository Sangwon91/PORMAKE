"""Say in messages and numbers how a structure came out.

Blocks that fit badly are built all the same, so whoever reads the log or ``info`` has to
learn how good the result is.
"""

from collections import defaultdict
from collections.abc import Container, Sequence
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.metals import is_metal
from ..nets.topology import Topology
from ..platform.log import logger
from .cells import Structure
from .contacts import CLASH_FRACTION
from .draft import Draft
from .edge_ends import Blocks, Image, filled
from .fits import GOOD_FIT, is_achiral
from .framework import MAX_BOND_LENGTH
from .locator import Locator
from .twist import BEND_WEIGHT

# Blocks do not suit a net if the bonds between them stay more strained than
# this after they settled. It corresponds to a bend of 30 degrees at each of
# them. Those of the crystals in the tests stay below 1.
MAX_SOUND_STRAIN = 4.0


class BeforeSettling(TypedDict):
    """The net and the placed blocks before the blocks settled."""

    topology: Topology
    located_bbs: list[BuildingBlock | None]


class BuildInfo(TypedDict):
    """What a builder writes into the ``info`` of a framework.

    :meth:`~pormake.assembly.builder.Builder.build` says what it means.
    """

    topology: Topology
    located_bbs: list[BuildingBlock | None]
    permutations: list[NDArray[np.int64] | None]
    mirrored: tuple[int, ...]
    symmetrized: dict[str, tuple[str, float]]
    relax_obj: float
    loose_cell: str | None
    settled: bool
    before_settling: BeforeSettling
    strain: float
    strain_before: float
    settled_symmetry: str | None
    folded: bool
    max_rmsd: float
    mean_rmsd: float
    max_joint_length: float
    min_contact: float
    twist_residuals: NDArray[np.float64]
    max_twist: float
    mean_twist: float
    supercell: Image
    better_supercell: Image | None


def report_mirrored(bbs: Blocks, draft: Draft) -> tuple[int, ...]:
    """Tell the user about chiral blocks that were replaced by mirror images.

    Parameters
    ----------
    bbs : list of BuildingBlock or None
        Blocks by slot as they were given.
    draft : Draft
        The structure.

    Returns
    -------
    tuple of int
        Their slots.
    """
    chiral = tuple(i for i in draft.mirrored if not is_achiral(filled(bbs, i)))
    if chiral:
        logger.info(
            "Contains the mirror image of %s, see info['mirrored']; pass "
            "mirror=False to keep all blocks as they are.",
            " and ".join(sorted({filled(bbs, i).name for i in chiral})),
        )
    return chiral


def warn_of_doubts(
    structure: Structure, draft: Draft, suited: Container[int]
) -> None:
    """Tell the user what speaks against a structure.

    Parameters
    ----------
    structure : Structure
        What came out when the blocks had settled.
    draft : Draft
        The same after methyl groups were turned and blocks exchanged.
    suited : dict
        Slots whose blocks have the right shape, see
        :func:`~pormake.assembly.build_input.check_permutations`.
    """
    topology, options = structure.task.topology, structure.task.options
    if draft.has_room:
        _warn_poor_fits(topology, draft, suited)
        _warn_long_joints(topology, draft.joint_lengths)
        _warn_lonely_atoms(topology, draft)
        _warn_carbon_on_metals(draft)
        if draft.contact < CLASH_FRACTION:
            logger.warning(
                "Atoms overlap: the closest are at %.0f%% of their van "
                "der Waals distance.",
                100 * draft.contact,
            )
        if options.may_settle:
            _warn_strain(topology, structure.strain)
    else:
        _warn_no_room(options.locator, topology, draft)
    _warn_loose_cell(topology, structure.before, draft)


def describe(
    structure: Structure,
    draft: Draft,
    blocks_before: list[BuildingBlock | None],
    mirrored: tuple[int, ...],
    symmetrized: dict[str, tuple[str, float]],
) -> BuildInfo:
    """Return the numbers and objects for ``info``.

    :meth:`~pormake.assembly.builder.Builder.build` says what they mean.

    Parameters
    ----------
    structure : Structure
        What came out when the blocks had settled.
    draft : Draft
        The same after methyl groups were turned and blocks exchanged.
    blocks_before : list of BuildingBlock or None
        Blocks by slot before they settled.
    mirrored : tuple of int
        Slots with the mirror image of a chiral block.
    symmetrized : dict
        What was done to give the blocks exact symmetry.
    """
    residuals = draft.joints.residuals
    measured = residuals[~np.isnan(residuals)]
    rmsds = [
        rmsd
        for rmsd, slot in zip(
            draft.rmsds, structure.task.topology.node_indices, strict=True
        )
        if filled(draft.blocks, slot).atoms.numbers.any()
    ]
    return {
        "topology": draft.net,
        "located_bbs": draft.located_bbs,
        "permutations": draft.permutations,
        "mirrored": mirrored,
        "symmetrized": symmetrized,
        "relax_obj": draft.relax_obj,
        "loose_cell": draft.loose_cell,
        "settled": draft.outcome.changed,
        "before_settling": {
            "topology": structure.before.net,
            "located_bbs": blocks_before,
        },
        "strain": structure.strain,
        "strain_before": draft.outcome.strain_before / structure.n_joints,
        "settled_symmetry": draft.outcome.space_group or None,
        "folded": draft.outcome.folded,
        "max_rmsd": np.max(rmsds) if rmsds else 0.0,
        "mean_rmsd": np.mean(rmsds) if rmsds else 0.0,
        "max_joint_length": np.max(draft.joint_lengths, initial=0.0),
        "min_contact": draft.contact,
        "twist_residuals": residuals,
        "max_twist": np.max(measured) if measured.size else np.nan,
        "mean_twist": np.mean(measured) if measured.size else np.nan,
        "supercell": structure.cells,
        "better_supercell": structure.better_supercell,
    }


def _warn_poor_fits(
    topology: Topology, draft: Draft, suited: Container[int]
) -> None:
    """Tell the user about nodes that have another shape than their slots.

    Those on the slots ``suited`` have the right one, see
    :func:`~pormake.assembly.build_input.check_permutations`.
    """
    worst: dict[tuple[str, int], float] = {}
    for rmsd, slot in zip(draft.rmsds, topology.node_indices, strict=True):
        bb = filled(draft.blocks, slot)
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


def _warn_long_joints(topology: Topology, lengths: NDArray[np.float64]) -> None:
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


def _warn_lonely_atoms(topology: Topology, draft: Draft) -> None:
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
            filled(draft.blocks, slot).name,
            slot,
            open_slot,
        )


def _warn_carbon_on_metals(draft: Draft) -> None:
    """Tell the user about metal atoms that got a linker without a donor atom."""
    symbols = draft.atoms.get_chemical_symbols()
    neighbors: defaultdict[int, list[int]] = defaultdict(list)
    for i, j in draft.bonds.tolist():
        neighbors[i].append(j)
        neighbors[j].append(i)
    first, second = draft.bonds.reshape(-1, 2).T
    joints = draft.bonds[draft.owners[first] != draft.owners[second]].tolist()
    metals = [
        symbols[metal]
        for pair in joints
        for metal, carbon in (pair, pair[::-1])
        if is_metal(symbols[metal])
        and symbols[carbon] == "C"
        and not _binds_metals(carbon, symbols, neighbors)
    ]
    if metals:
        logger.warning(
            "%d bonds between building blocks join %s to carbon atoms that do "
            "not bind metal atoms, unlike those of cyanide, carbonyl, alkynyl "
            "and carbene groups. Choose linkers that end in nitrogen or oxygen, "
            "such as E_pyrazine or E_bipyridine.",
            len(metals),
            ", ".join(sorted(set(metals))),
        )


def _binds_metals(
    carbon: int, symbols: Sequence[str], neighbors: dict[int, list[int]]
) -> bool:
    """Tell whether carbon atoms like this one are known to bind metal atoms.

    That of a cyanide, carbonyl or alkynyl group has one other neighbor. That of a
    carbene lies between hetero atoms, one of them a nitrogen atom with three
    bonds. In a triazine or tetrazine ring nitrogen has only two.
    """
    others = [i for i in neighbors[carbon] if not is_metal(symbols[i])]
    if len(others) <= 1:
        return True
    return all(symbols[i] in ("N", "O", "S") for i in others) and any(
        symbols[i] == "N" and len(neighbors[i]) == 3 for i in others
    )


def _warn_no_room(locator: Locator, topology: Topology, draft: Draft) -> None:
    """Name the node block that made the cell collapse.

    The nodes may fit the collapsed net well, so ``max_rmsd`` does not give the
    problem away. Their fit to the net before scaling does.
    """
    rmsd, slot = max(
        (
            locator.locate_with_permutation(
                topology.local_structure(i),
                filled(draft.blocks, i),
                filled(draft.permutations, i),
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
        filled(draft.blocks, slot).name,
        topology.node_types[slot],
        rmsd,
    )


def _warn_strain(topology: Topology, strain: float) -> None:
    """Tell the user about blocks that settled and still do not fit."""
    if strain > MAX_SOUND_STRAIN:
        logger.warning(
            "The building blocks do not suit %s: after they settled, the bonds "
            "between them are still strained as if each was bent by %.0f "
            "degrees.",
            topology.name,
            np.degrees((strain / BEND_WEIGHT) ** 0.5),
        )


def _warn_loose_cell(topology: Topology, before: Draft, draft: Draft) -> None:
    """Tell the user what the blocks do not determine of the cell.

    ``before`` and ``draft`` are the structure before and after it settled.
    """
    if draft.loose_cell == "volume" != before.loose_cell:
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
