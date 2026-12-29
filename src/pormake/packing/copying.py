"""Make a framework of moved copies of a part of another one.

What belongs to a copy is a :class:`Unit`: atoms, and the slots of the net that they
lie on. The bonds, the net and ``info`` of the new framework follow from those of the
given one.
"""

import dataclasses
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, NotRequired, TypedDict

import ase
import numpy as np
from numpy.typing import NDArray

from ..assembly.contacts import closest_contact
from ..assembly.fits import is_achiral
from ..assembly.framework import Framework, bond_images_of
from ..assembly.owners import Owners, Placed, blocks_of, find_owners, slot_order
from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..nets.neighbor_list import NeighborList
from ..nets.subgroups import INFO_KEY as _SYMMETRY_KEY
from ..nets.topology import Topology
from ..platform.ase_values import cell_of


class _Packing(TypedDict):
    """What the entry ``packing`` of ``info`` says about every packing."""

    summary: str
    copies: int
    room: float
    # Known when the atoms are put together.
    copy_of_atom: NotRequired[NDArray[np.int64]]


class LayerPacking(_Packing):
    """The entry ``packing`` for stacked layers."""

    kind: Literal["layers"]
    stacking: str
    offsets: NDArray[np.float64]
    spacing: float
    slip: float | None
    direction: float | None


class CopyPacking(_Packing):
    """The entry ``packing`` for copies that are put into each other."""

    kind: Literal["interpenetration"]
    inverted: bool
    shifts: NDArray[np.float64]


def summarize_layers(name: str, n: int, spacing: float) -> str:
    """Return the one line about stacked layers that CIF files repeat."""
    layers = "layer" if n == 1 else "layers"
    return f"{name}, {n} {layers} per cell, {spacing:.2f} angstrom apart"


@dataclass(frozen=True)
class NetPart:
    """The slots of a net that belong to a unit.

    Attributes
    ----------
    net : Topology
        The net of the given framework.
    slots : numpy.ndarray of int, shape (n,)
        Its slots that belong to the unit.
    slot_cells, block_cells : numpy.ndarray of int, shape (net.n_slots, 3)
        The cells from which slots and their blocks are taken.
    """

    net: Topology
    slots: NDArray[np.int64]
    slot_cells: NDArray[np.int64]
    block_cells: NDArray[np.int64]


@dataclass(frozen=True)
class Unit:
    """The part of a framework that is copied, in one piece.

    Attributes
    ----------
    atoms : numpy.ndarray of int, shape (n,)
        Indices of its atoms.
    cells : numpy.ndarray of int, shape (n_all_atoms, 3)
        The cell from which each atom is taken.
    basis : numpy.ndarray of int, shape (3, 3)
        Cell vectors of the result in terms of the given ones, except that the
        third may be replaced by any other if no bond of the unit follows it.
    owners : Owners or None
        See there.
    part : NetPart or None
        What belongs to it of the net. ``None`` if nobody can tell.
    """

    atoms: NDArray[np.int64]
    cells: NDArray[np.int64]
    basis: NDArray[np.int64]
    owners: Owners | None
    part: NetPart | None

    @property
    def keeps_axes(self) -> bool:
        """Whether the cell vectors have not been exchanged."""
        return bool((self.basis == np.eye(3)).all())


def whole(framework: Framework) -> Unit:
    """Return a framework as a unit, with every block in one piece."""
    net: Topology | None = framework.info.get("topology")
    part = None
    if net is not None:
        still = np.zeros((net.n_slots, 3), dtype=int)
        part = NetPart(net, np.arange(net.n_slots), still, still)
    owners = find_owners(framework)
    n = len(framework.atoms)
    return Unit(
        atoms=np.arange(n),
        cells=np.zeros((n, 3), dtype=int)
        if owners is None
        else owners.as_placed(framework),
        basis=np.eye(3, dtype=int),
        owners=owners,
        part=part,
    )


class Placement(NamedTuple):
    """Where a copy goes.

    Attributes
    ----------
    sign : int
        1, or -1 to invert it through the origin.
    shift : numpy.ndarray of shape (3,)
        The Cartesian vector by which it is moved afterwards.
    """

    sign: int
    shift: NDArray[np.float64]


def assemble(
    framework: Framework,
    unit: Unit,
    placements: list[Placement],
    cell: NDArray[np.float64],
    packing: LayerPacking | CopyPacking,
) -> Framework:
    """Make a framework of moved copies of a part of another one.

    Parameters
    ----------
    framework : Framework
        The given framework.
    unit : Unit
        What is copied.
    placements : list of Placement
        Where each copy goes.
    cell : numpy.ndarray of shape (3, 3)
        The new cell.
    packing : LayerPacking or CopyPacking
        What to tell about it.
    """
    old = framework.atoms.cell.array
    n, n_copies = len(unit.atoms), len(placements)
    positions = framework.atoms.positions + unit.cells @ old
    bonds = np.reshape(framework.bonds, (-1, 2)).astype(int)
    inside = np.flatnonzero(np.isin(bonds[:, 0], unit.atoms))
    i, j = bonds[inside].T
    images = bond_images_of(framework)[inside] + unit.cells[i] - unit.cells[j]
    images = np.rint(images @ np.linalg.inv(unit.basis)).astype(int)
    bonds = np.searchsorted(unit.atoms, bonds[inside])

    atoms = framework.atoms.copy()
    # A constraint names atoms by numbers that have changed.
    atoms.set_constraint()
    atoms = atoms[np.tile(unit.atoms, n_copies)]
    atoms.set_cell(cell)
    atoms.set_positions(
        np.vstack([sign * positions[unit.atoms] + s for sign, s in placements])
    )
    copy_of_atom = np.repeat(np.arange(n_copies), n)
    bonds = np.vstack([bonds + k * n for k in range(n_copies)])
    images = np.vstack([sign * images for sign, _ in placements])
    bond_types = [framework.bond_types[k] for k in inside] * n_copies

    info = carry_info(framework, unit, placements, cell)
    if unit.part is not None:
        info["topology"] = _copy_net(framework, unit.part, placements, cell)
    if "min_contact" in framework.info and unit.owners is not None:
        info["min_contact"] = _closest_contact(
            atoms, bonds, images, unit, unit.owners, copy_of_atom, old
        )
    order = order_atoms(unit, n_copies, info)
    info["packing"] = {**packing, "copy_of_atom": copy_of_atom[order]}
    return Framework(
        atoms[order],
        np.argsort(order)[bonds],
        bond_types,
        info=info,
        wrap=True,
        bond_images=images,
    )


def order_atoms(
    unit: Unit, n_copies: int, info: dict[str, Any]
) -> NDArray[np.int64]:
    """Return the order in which a builder lists the atoms of several copies.

    Parameters
    ----------
    unit : Unit
        What was copied.
    n_copies : int
        How often. Before sorting, each copy occupies one range of atoms.
    info : dict
        That of the new framework.
    """
    owners, part = unit.owners, unit.part
    if owners is None or part is None or "junctions" not in info:
        return np.arange(len(unit.atoms) * n_copies)
    # PeriodicBuilder lists the blocks of all nodes before those of the edges.
    ranks = np.argsort(slot_order(info))
    slots = np.searchsorted(part.slots, owners.slots[unit.atoms])
    slots = slots + len(part.slots) * np.arange(n_copies)[:, None]
    order: NDArray[np.int64] = np.argsort(ranks[slots.ravel()], kind="stable")
    return order


def _closest_contact(
    atoms: ase.Atoms,
    bonds: NDArray[np.int64],
    images: NDArray[np.int64],
    unit: Unit,
    owners: Owners,
    copy_of_atom: NDArray[np.int64],
    old: NDArray[np.float64],
) -> float:
    """Return the closest contact between the blocks of a new structure.

    That of the given one does not tell: its layers had other neighbors.

    Parameters
    ----------
    atoms, bonds, images
        The structure, with every block in one piece.
    unit : Unit
        What was copied.
    owners : Owners
        Which atoms of the given structure belong to which block.
    copy_of_atom : numpy.ndarray of int
        The number of the copy.
    old : numpy.ndarray of shape (3, 3)
        The given cell.
    """
    n = owners.parts.max() + 1
    parts = np.tile(owners.parts[unit.atoms], copy_of_atom[-1] + 1)
    lattices = {
        int(part + k * n): lattice @ old
        for k in range(copy_of_atom[-1] + 1)
        for part, lattice in owners.lattices.items()
    }
    contact: float = closest_contact(
        atoms, bonds, images, parts + n * copy_of_atom, lattices
    )
    return contact


# Entries of ``info`` that hold for every copy and so for all of them.
_SAME_FOR_ALL = (
    "max_rmsd",
    "mean_rmsd",
    "max_joint_length",
    "max_twist",
    "mean_twist",
    "max_gap",
    "max_bend",
    "settled",
    "strain",
    "strain_before",
    "settled_symmetry",
    "symmetrized",
    "folded",
    "doubts",
)


def carry_info(
    framework: Framework,
    unit: Unit,
    placements: list[Placement],
    cell: NDArray[np.float64],
) -> dict[str, Any]:
    """Return the entries of ``info`` that are known for copies of a part.

    The net and the closest contact are not among them, as they depend on more than
    the copies. The parameters are those of :func:`assemble`.
    """
    info = framework.info
    carried = {key: info[key] for key in _SAME_FOR_ALL if key in info}
    if unit.keeps_axes:
        for key in ("supercell", "better_supercell"):
            if key in info:
                carried[key] = info[key]
    part = unit.part
    n_slots = 0 if part is None else len(part.slots) * len(placements)
    if "relax_obj" in info:
        # Builder returns an average over the net, PeriodicBuilder a sum.
        share: float = 1
        if part is not None and n_slots and "junctions" in info:
            share = n_slots / part.net.n_slots
        carried["relax_obj"] = info["relax_obj"] * share
    if part is not None and n_slots:
        carried |= _carry_by_slot(framework, part, placements, cell)
    return carried


def _carry_by_slot(
    framework: Framework,
    part: NetPart,
    placements: list[Placement],
    cell: NDArray[np.float64],
) -> dict[str, Any]:
    """Return what ``info`` says about each slot of the net."""
    info = framework.info
    net, slots, n = part.net, part.slots, len(part.slots)
    placements = _in_net(framework, part, placements, cell)[0]
    carried: dict[str, Any] = {}

    number = np.full(net.n_slots, -1)
    number[slots] = np.arange(n)
    copies = range(len(placements))
    if info.get("located_bbs") is not None:
        moves = part.block_cells @ cell_of(net.atoms)
        carried["located_bbs"] = [
            _move_blocks(info["located_bbs"][slot], sign, moves[slot], shift)
            for sign, shift in placements
            for slot in slots
        ]
    for key in ("permutations", "units"):
        if info.get(key) is not None:
            carried[key] = [info[key][slot] for _ in copies for slot in slots]
    if "twist_residuals" in info:
        carried["twist_residuals"] = np.vstack(
            [np.asarray(info["twist_residuals"])[slots] for _ in copies]
        )
    if "junctions" in info:
        carried["junctions"] = [
            dataclasses.replace(
                junction,
                edge=int(number[junction.edge]) + k * n,
                node=int(number[junction.node]) + k * n,
            )
            for k in copies
            for junction in info["junctions"]
            if number[junction.edge] >= 0
        ]
    if "strains" in info:
        carried["strains"] = {
            int(number[slot]) + k * n: strain
            for k in copies
            for slot, strain in info["strains"].items()
            if number[slot] >= 0
        }
    if "mirrored" in info:
        carried["mirrored"] = _count_mirrored(info, placements, number, n)
    return carried


def _is_chiral(block: Block) -> bool:
    """Return whether a block of any kind differs from its mirror image."""
    match block:
        case PeriodicBlock():
            return block.is_chiral
        case BuildingBlock():
            return not is_achiral(block)


def _count_mirrored(
    info: dict[str, Any],
    placements: list[Placement],
    number: NDArray[np.int64],
    n: int,
) -> tuple[int, ...]:
    """Return the slots with mirror images of chiral blocks."""
    straight = {int(slot) for slot in info["mirrored"]}
    inverted = straight
    if any(sign < 0 for sign, _ in placements):
        # Inversion turns the others into mirror images, and these back.
        inverted = {
            int(slot)
            for slot in info["topology"].node_indices
            if _is_chiral(info["located_bbs"][slot])
        } - straight
    return tuple(
        int(number[slot]) + k * n
        for k, (sign, _) in enumerate(placements)
        for slot in sorted(straight if sign > 0 else inverted)
        if number[slot] >= 0
    )


def _in_net(
    framework: Framework,
    part: NetPart,
    placements: list[Placement],
    cell: NDArray[np.float64],
) -> tuple[list[Placement], NDArray[np.float64]]:
    """Return the placements and the new cell for the net and the placed blocks.

    The net follows the atoms, even if their cell was changed since it was built.
    """
    old = framework.atoms.cell.array
    change = np.linalg.inv(old) @ part.net.atoms.cell.array
    return (
        [Placement(sign, shift @ change) for sign, shift in placements],
        cell @ change,
    )


def _copy_net(
    framework: Framework,
    part: NetPart,
    placements: list[Placement],
    cell: NDArray[np.float64],
) -> Topology:
    """Return a net of moved copies of some slots of another."""
    placements, cell = _in_net(framework, part, placements, cell)
    net, slots, n = part.net, part.slots, len(part.slots)
    number = np.full(net.n_slots, -1)
    number[slots] = np.arange(n)
    positions = net.atoms.positions + part.slot_cells @ net.atoms.cell.array

    packed = net.copy()
    packed.atoms = packed.atoms[np.tile(slots, len(placements))]
    packed.atoms.set_cell(cell)
    packed.atoms.set_positions(
        np.vstack([sign * positions[slots] + s for sign, s in placements])
    )
    packed.neighbor_list = NeighborList(
        [
            [
                (
                    int(number[neighbor.index]) + k * n,
                    sign * np.asarray(neighbor.distance_vector),
                )
                for neighbor in net.neighbor_list[slot]
            ]
            for k, (sign, _) in enumerate(placements)
            for slot in slots
        ]
    )
    coordination = net.atoms.info["cn"]
    packed.atoms.info["cn"] = [
        coordination[slot] for _ in placements for slot in slots
    ]
    if len(packed.atoms) != net.n_slots or not np.allclose(
        cell, net.atoms.cell.array, atol=1e-6
    ):
        # The symmetry of a single net is not that of the packing.
        packed.atoms.info["spacegroup"] = "P1"
        packed.atoms.info.pop(_SYMMETRY_KEY, None)
    packed.update_properties()
    return packed


def _move_blocks(
    entry: Placed,
    sign: int,
    move: NDArray[np.float64],
    shift: NDArray[np.float64],
) -> Placed:
    """Return moved copies of what lies on a slot."""
    if entry is None:
        return None
    moved = [_move(block, sign, move, shift) for block in blocks_of(entry)]
    return tuple(moved) if isinstance(entry, tuple) else moved[0]


def _move(
    block: Block,
    sign: int,
    move: NDArray[np.float64],
    shift: NDArray[np.float64],
) -> Block:
    """Return a copy of a block that was moved by ``move`` before the inversion."""
    match block:
        case BuildingBlock():
            return _move_atoms(block, sign, move, shift)
        case PeriodicBlock():
            return _move_atoms(block, sign, move, shift)


def _move_atoms[Kind: (BuildingBlock, PeriodicBlock)](
    block: Kind,
    sign: int,
    move: NDArray[np.float64],
    shift: NDArray[np.float64],
) -> Kind:
    """Do the same for a block of a known kind."""
    copy, original = block.copy(), block.replaces
    copy.atoms.set_positions(sign * (block.atoms.positions + move) + shift)
    match copy:
        case PeriodicBlock():
            copy.bond_vectors = sign * copy.bond_vectors
        case BuildingBlock():
            pass
    if original is not None:
        # The block that is missing goes along with its caps.
        copy.replaces = _move_atoms(original, sign, move, shift)
    return copy
