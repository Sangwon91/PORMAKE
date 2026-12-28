"""Say in messages and numbers how a structure came out.

Blocks that fit badly are built all the same, so whoever reads the log or ``info`` has to
learn how good the result is.
"""

from collections.abc import Container
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from ..platform.log import logger
from .bond_lengths import describe_odd_lengths
from .bond_partners import End, describe_changes, on_bonds, points_of
from .cells import Structure
from .donors import describe_carbon_on_metals
from .doubts import NO_ROOM
from .draft import Draft
from .edge_ends import Blocks, Image, filled, list_joints
from .fits import GOOD_FIT, is_achiral
from .framework import MAX_BOND_LENGTH
from .locator import Locator
from .scaler import LooseCell
from .several_bonds import join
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
    loose_cell: LooseCell | None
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
    doubts: list[str]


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


def describe_doubts(
    structure: Structure, draft: Draft, suited: Container[int]
) -> list[str]:
    """Say what speaks against a structure, apart from atoms that overlap.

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
    changes = _changes(structure, draft) if structure.task.points else []
    if not draft.has_room:
        return [
            *changes,
            _describe_missing_room(options.locator, topology, draft),
            *_describe_loose_cell(topology, structure.before, draft),
        ]
    return [
        *changes,
        *_describe_poor_fits(topology, draft, suited),
        *_describe_long_joints(topology, draft.joint_lengths),
        *_describe_odd_lengths(draft),
        *_describe_lonely_atoms(topology, draft),
        *_describe_carbon_on_metals(draft),
        *(
            _describe_strain(topology, structure.strain)
            if options.may_settle
            else ()
        ),
        *_describe_loose_cell(topology, structure.before, draft),
    ]


def _changes(structure: Structure, draft: Draft) -> list[str]:
    """Compare both ends of the bonds actually made, after exchanges."""
    blocks = draft.located_bbs
    points = {i: points_of(b) for i, b in enumerate(blocks) if b is not None}
    bonds: list[tuple[End, End]] = []
    for i, p, j, q, image in list_joints(
        structure.task.edges, blocks, draft.permutations
    ):
        a, b = points[i][p].ends, points[j][q].ends
        if not a or not b:
            continue
        if len(a) == len(b) == 1:
            bonds.append((a[0], b[0]))
            continue
        one, other = filled(blocks, i), filled(blocks, j)
        left, right = list(one.holders[p]), list(other.holders[q])
        pairs = join(one, p, other, q, image @ draft.atoms.cell.array)
        xs, ys = map(list, zip(*pairs, strict=True))
        ends = on_bonds(
            points[i][p], left, xs, [other.atoms[y].symbol for y in ys]
        )
        partners = on_bonds(
            points[j][q], right, ys, [one.atoms[x].symbol for x in xs]
        )
        bonds.extend(zip(ends, partners, strict=True))
    return describe_changes(bonds)


def describe(
    structure: Structure,
    draft: Draft,
    blocks_before: list[BuildingBlock | None],
    mirrored: tuple[int, ...],
    symmetrized: dict[str, tuple[str, float]],
    doubts: list[str],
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
    doubts : list of str
        What :func:`describe_doubts` says.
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
        "doubts": doubts,
    }


def _describe_poor_fits(
    topology: Topology, draft: Draft, suited: Container[int]
) -> list[str]:
    """Name nodes that have another shape than their slots.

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
    return [
        f"{name} fits the nodes of type {node_type} of {topology.name} poorly "
        f"(RMSD {rmsd:.2f}). Above {GOOD_FIT:.1f} structures are often distorted. "
        "Choose a block with a better fit."
        for (name, node_type), rmsd in worst.items()
    ]


def _describe_long_joints(
    topology: Topology, lengths: NDArray[np.float64]
) -> list[str]:
    """Count bonds between blocks that are too long for one."""
    n_long = np.count_nonzero(lengths > MAX_BOND_LENGTH)
    if not n_long:
        return []
    return [
        f"{n_long} of {len(lengths)} bonds between building blocks of "
        f"{topology.name} are longer than {MAX_BOND_LENGTH:.1f} angstrom; the "
        f"longest is {lengths.max():.2f} angstrom. The blocks do not suit the "
        "net and the structure is not usable."
    ]


def _describe_odd_lengths(draft: Draft) -> list[str]:
    """Name bonds between blocks that are too short or too long for them."""
    symbols = draft.atoms.get_chemical_symbols()
    # The bonds between blocks are the last ones.
    joints = draft.bonds[len(draft.bonds) - len(draft.joint_lengths) :]
    return describe_odd_lengths(
        (symbols[i], symbols[j], length)
        for (i, j), length in zip(
            joints.tolist(), draft.joint_lengths.tolist(), strict=True
        )
    )


def _describe_lonely_atoms(topology: Topology, draft: Draft) -> list[str]:
    """Count atoms that have lost their partner."""
    if not draft.lonely:
        return []
    slot, open_slot = draft.lonely[0]
    return [
        f"{len(draft.lonely)} atoms at the ends of building blocks of "
        f"{topology.name} are bonded to nothing, because the block next to them "
        "has an open end there. The first one belongs to "
        f"{filled(draft.blocks, slot).name} in slot {slot}, next to slot "
        f"{open_slot}. Use remove_linkers, remove_nodes or cap_ends to put a cap "
        "there."
    ]


def _describe_carbon_on_metals(draft: Draft) -> list[str]:
    """Name metal atoms that got a linker without a donor atom."""
    first, second = draft.bonds.reshape(-1, 2).T
    joints = draft.bonds[draft.owners[first] != draft.owners[second]]
    symbols = draft.atoms.get_chemical_symbols()
    doubt = describe_carbon_on_metals(symbols, draft.bonds, joints)
    return [doubt] if doubt else []


def _describe_missing_room(
    locator: Locator, topology: Topology, draft: Draft
) -> str:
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
    return (
        f"The unit cell of {topology.name} {NO_ROOM} because "
        f"building block {filled(draft.blocks, slot).name} does not suit node "
        f"type {topology.node_types[slot]} (RMSD {rmsd:.2f}). The structure is "
        "not usable."
    )


def _describe_strain(topology: Topology, strain: float) -> list[str]:
    """Tell about blocks that settled and still do not fit."""
    if not strain > MAX_SOUND_STRAIN:
        return []
    bend = np.degrees((strain / BEND_WEIGHT) ** 0.5)
    return [
        f"The building blocks do not suit {topology.name}: after they settled, "
        "the bonds between them are still strained as if each was bent by "
        f"{bend:.0f} degrees."
    ]


def _describe_loose_cell(
    topology: Topology, before: Draft, draft: Draft
) -> list[str]:
    """Tell what the blocks do not determine of the cell.

    ``before`` and ``draft`` are the structure before and after it settled. A shape that
    is not determined is no reason to doubt the structure, and is only logged.
    """
    match draft.loose_cell, before.loose_cell:
        case "volume", "volume":
            return [
                f"{topology.name} can fold up with these building blocks, so "
                "they do not determine its volume. Of the possible shapes the "
                "one closest to the regular net was taken. Check the structure "
                "before you use it."
            ]
        case "volume", _:
            return [
                f"{topology.name} folds up with these building blocks, so "
                "they do not determine its volume. It was held at half the "
                "maximum volume that their bonds allow. Check the structure "
                "before you use it."
            ]
        case "shape", _:
            logger.info(
                "%s is flexible with these building blocks, so they do not "
                "determine the shape of the cell. Of the possible shapes the "
                "one closest to the regular net was taken.",
                topology.name,
            )
        case None, _:
            pass
    return []
