"""Join placed blocks into one structure, and tell how good it is.

Every stage of a build that moves blocks ends here: the connection points are dropped,
the atoms behind them are bonded, and the strain of the result is measured. So the
structures of all stages can be compared by the same numbers.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import compress
from typing import NamedTuple, TypedDict

import ase
import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..nets.topology import Topology
from ..platform.ase_values import cell_of
from . import settling
from .contacts import closest_contact, has_room, number_parts, total_overlap
from .edge_ends import Blocks, EdgeEnds, Permutations, filled, list_joints
from .joint_types import common_type, types_at_points
from .orientation import LONELY_WEIGHT
from .scaler import LooseCell
from .several_bonds import join
from .twist import (
    CLASH_WEIGHT,
    Groups,
    JointReport,
    groups_by_slot,
    measure_joints,
)

# Structures whose strain differs by less than this fraction are equally good.
# The one is kept whose nodes fit their slots and whose net fits the blocks
# best, or the first one if the sum of the two deviations differs by less than
# the second value.
SAME_STRAIN = 0.02
SAME_FIT = 1e-3


@dataclass(frozen=True)
class Draft:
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
    loose_cell : "volume", "shape" or None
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
        Lengths of the bonds between blocks. Where a connection point stands for
        several bonds, each of them counts.
    lonely : list of tuple of int
        Where an atom has no partner, because the block on the other side has
        an open end: the slot of its block and that of the other one.
    joints : JointReport
        How well the blocks meet.
    settled : Settled or None
        How the blocks and the cell moved in the end.
    """

    blocks: list[BuildingBlock | None]
    permutations: list[NDArray[np.int64] | None]
    mirrored: tuple[int, ...]
    net: Topology
    relax_obj: float
    loose_cell: LooseCell | None
    located_bbs: list[BuildingBlock | None]
    rmsds: NDArray[np.float64]
    atoms: ase.Atoms
    bonds: NDArray[np.int64]
    bond_types: list[str]
    bond_images: NDArray[np.int64]
    owners: NDArray[np.int64]
    joint_lengths: NDArray[np.float64]
    lonely: list[tuple[int, int]]
    joints: JointReport
    settled: settling.Settled | None = None

    @property
    def has_room(self) -> bool:
        """Whether the cell is large enough for the atoms."""
        return has_room(len(self.atoms), cell_of(self.atoms))

    @property
    def outcome(self) -> settling.Settled:
        """What came of settling, once it was tried."""
        assert self.settled is not None
        return self.settled

    @cached_property
    def strain(self) -> float:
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
    def overlap(self) -> float:
        """How much atoms overlap, see :func:`~pormake.assembly.contacts.total_overlap`."""
        return total_overlap(
            self.atoms, self.bonds, self.bond_images, self.owners
        )

    @cached_property
    def contact(self) -> float:
        """The closest contact, see :func:`~pormake.assembly.contacts.closest_contact`."""
        return closest_contact(
            self.atoms, self.bonds, self.bond_images, self.owners
        )


def find_best[Key](drafts: Mapping[Key, Draft]) -> Key:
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


def groups_of(blocks: Blocks, located_bbs: Blocks) -> list[Groups | None]:
    """Return the :class:`~pormake.assembly.twist.Groups` of placed blocks by slot."""
    return [
        None if group is None or bb is None else group.moved(bb)
        for group, bb in zip(groups_by_slot(blocks), located_bbs, strict=True)
    ]


class Connected(TypedDict):
    """What :func:`connect` finds out: attributes of a :class:`Draft`."""

    net: Topology
    located_bbs: list[BuildingBlock | None]
    atoms: ase.Atoms
    owners: NDArray[np.int64]
    bonds: NDArray[np.int64]
    bond_types: list[str]
    bond_images: NDArray[np.int64]
    joint_lengths: NDArray[np.float64]
    lonely: list[tuple[int, int]]
    joints: JointReport


def connect(
    net: Topology,
    edges: Sequence[EdgeEnds],
    located_bbs: list[BuildingBlock | None],
    permutations: Permutations,
    groups: Sequence[Groups | None] | None = None,
) -> Connected:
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
    Connected
        The attributes of :class:`Draft` that follow from these.
    """
    joined = _join_blocks(located_bbs, edges, permutations, cell_of(net.atoms))
    atoms, bonds, bond_images = joined.atoms, joined.bonds, joined.bond_images
    atoms.set_pbc(True)
    atoms.set_cell(net.atoms.cell)
    first = len(bonds) - joined.n_joints
    i, j = bonds[first:].T
    steps = (
        atoms.positions[j]
        - atoms.positions[i]
        + bond_images[first:] @ cell_of(net.atoms)
    )
    return {
        "net": net,
        "located_bbs": located_bbs,
        "atoms": atoms,
        "owners": joined.owners,
        "bonds": bonds,
        "bond_types": joined.bond_types,
        "bond_images": bond_images,
        "joint_lengths": np.linalg.norm(steps, axis=1),
        "lonely": joined.lonely,
        "joints": measure_joints(net, edges, located_bbs, permutations, groups),
    }


class _Joined(NamedTuple):
    """Blocks that were merged into one structure.

    Attributes
    ----------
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
        Number of bonds between blocks.
    lonely : list of tuple of int
        See :class:`Draft`.
    """

    atoms: ase.Atoms
    owners: NDArray[np.int64]
    bonds: NDArray[np.int64]
    bond_types: list[str]
    bond_images: NDArray[np.int64]
    n_joints: int
    lonely: list[tuple[int, int]]


def _join_blocks(
    bbs: Blocks,
    edges: Sequence[EdgeEnds],
    permutations: Permutations,
    cell: NDArray[np.float64],
) -> _Joined:
    """Merge placed blocks into one structure without connection points.

    Two blocks meet at a pair of "X" atoms. Both are removed, and the atoms
    they were attached to are bonded instead. At an open end there is no such
    atom, and nothing is bonded. Where an "X" atom stands for several bonds,
    :func:`~pormake.assembly.several_bonds.pair_atoms` says which.
    """
    offsets = np.cumsum([0] + [0 if bb is None else bb.n_atoms for bb in bbs])

    first, *others = (bb.atoms for bb in bbs if bb is not None)
    atoms = first.copy()
    # Extending one block at a time copies every earlier atom again.
    # Leave mixed arrays (e.g. masses on only some blocks) to ASE.
    if all(more.arrays.keys() == first.arrays.keys() for more in others):
        for name, values in atoms.arrays.items():
            atoms.arrays[name] = np.concatenate(
                [values, *(more.arrays[name] for more in others)],
                dtype=values.dtype,
                casting="unsafe",
            )
    else:
        for more in others:
            atoms += more
    pairs: list[tuple[int, int]] = []
    bond_types: list[str] = []
    for bb, offset in zip(bbs, offsets, strict=False):
        if bb is None:
            continue

        pairs += [(int(i), int(j)) for i, j in bb.bonds + offset]
        bond_types += bb.bond_types

    anchors = [None if bb is None else bb.anchors for bb in bbs]
    at_points = [{} if bb is None else types_at_points(bb) for bb in bbs]
    joined, joint_images, joint_types, lonely = [], [], [], []
    for slot, point, other, other_point, image in list_joints(
        edges, bbs, permutations
    ):
        atom, partner = (
            filled(anchors, slot)[point],
            filled(anchors, other)[other_point],
        )
        if atom >= 0 and partner >= 0:
            pairs_of_joint = [(atom, partner)]
            block, neighbor = filled(bbs, slot), filled(bbs, other)
            if block.has_several_bonds or neighbor.has_several_bonds:
                pairs_of_joint = join(
                    block, point, neighbor, other_point, image @ cell
                )
            for i, j in pairs_of_joint:
                joined.append((i + offsets[slot], j + offsets[other]))
                joint_images.append(image)
                joint_types.append(
                    common_type(
                        at_points[slot].get((point, i)),
                        at_points[other].get((other_point, j)),
                    )
                )
        elif atom >= 0:
            lonely.append((slot, other))
        elif partner >= 0:
            lonely.append((other, slot))

    is_x = atoms.numbers == 0
    kept = [not (is_x[i] or is_x[j]) for i, j in pairs]
    pairs = [*compress(pairs, kept), *joined]
    bond_types = [*compress(bond_types, kept), *joint_types]
    bond_images = np.zeros((len(pairs), 3), dtype=int)
    bond_images[len(pairs) - len(joined) :] = np.reshape(joint_images, (-1, 3))

    owners = number_parts([bb for bb in bbs if bb is not None])[~is_x]
    new_index = np.cumsum(~is_x) - 1
    del atoms[is_x]
    return _Joined(
        atoms=atoms,
        owners=owners,
        bonds=new_index[np.array(pairs, dtype=int).reshape(-1, 2)],
        bond_types=bond_types,
        bond_images=bond_images,
        n_joints=len(joined),
        lonely=lonely,
    )
