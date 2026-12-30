"""Build frameworks whose units repeat in different directions.

Parallel rods, or parallel sheets, leave a net of points that
:mod:`~pormake.decomposer.rods` finds. Rods that cross, and rods or sheets next to
clusters and branched linkers, do not. But every framework is a net of blocks, see
:mod:`~pormake.rods_sheets.block_net`, and taking the crystal apart gives all of
it: which connection points are joined, and along which lattice vectors each block
repeats. The geometry can be worked out from that alone. The search finds the nearest
arrangement of least strain, though, so it may take a start from the crystal to find
the right one, and whoever uses this has to say so.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..assembly.fits import good_fits, mirror_gain
from ..assembly.framework import Framework
from ..blocks.periodic_block import Block
from ..platform.ase_values import cell_of
from ..rods_sheets.block_framework import framework_of, net_of_slots, slots_of
from ..rods_sheets.block_net import (
    BlockNet,
    PeriodicBuildError,
    outward,
    regular_start,
    solve,
)
from ..rods_sheets.poses import find_poses
from .crystal import Crystal
from .errors import DecompositionError
from .graph import add, subtract
from .laying_back import fit_period
from .matching import fit
from .network import Network
from .rebuild import crystal_of
from .units import (
    End,
    Fragment,
    Member,
    Part,
    Unit,
    UnitCopy,
    finite,
    periodic,
    shape_of,
)

#: Where the search for an arrangement begins, see :func:`build_any`.
type Start = Literal["bonds", "places", "crystal"]


@dataclass(frozen=True, eq=False)
class PlacedNet:
    """A framework as a net of blocks, in the cell of the framework.

    Attributes
    ----------
    net : BlockNet
        One block for every fragment.
    cell : numpy.ndarray of shape (3, 3)
        Cell of the framework in the crystal.
    centers : numpy.ndarray of shape (n, 3)
        Means of the connection points in the crystal.
    turns : list of numpy.ndarray of shape (3, 3)
        How each block is turned in the crystal, ``None`` for exchanged ones.
    atoms : list of numpy.ndarray of int
        For every block that was not exchanged the atoms of the crystal in the order
        of its own.
    mirrored : list of int
        The blocks that are mirror images of their unit, or of the block that was
        chosen instead.
    """

    net: BlockNet
    cell: NDArray[np.float64]
    centers: NDArray[np.float64]
    turns: list[NDArray[np.float64] | None]
    atoms: list[NDArray[np.int64]]
    mirrored: list[int]


def net_of_blocks(
    crystal: Crystal,
    network: Network,
    units: Sequence[UnitCopy],
    replacements: Mapping[str, Block] | None = None,
) -> PlacedNet:
    """Return a framework as a net of blocks.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    network : Network
        The net of the framework, for its cell.
    units : list of (Unit, Member)
        The unit of every fragment.
    replacements : dict, optional
        Other blocks by the name of the unit whose place they take.

    Returns
    -------
    PlacedNet

    Raises
    ------
    DecompositionError
        If a new block cannot take the place of a unit, with the reason.
    """
    chosen = replacements or {}
    part = network.part
    if network.rank == 2:
        # The last basis vector only completes the integer coordinates.
        # Give the isolated layer room along its normal for the contact search.
        layer, _ = crystal_of(crystal, network)
        cell = layer.cell
    else:
        cell = network.basis @ cell_of(crystal.atoms)
    to_framework = np.linalg.inv(network.basis)
    found = [
        _block_at(crystal, fragment, unit, member, chosen.get(unit.name))
        for fragment, (unit, member) in zip(part.fragments, units, strict=True)
    ]
    joints = joints_of(crystal, part, found)

    def in_framework(cells: ArrayLike) -> NDArray[np.int64]:
        steps = np.rint(np.reshape(cells, (-1, 3)) @ to_framework)
        if network.rank == 2 and steps[:, 2].any():
            raise DecompositionError("a bond or period leaves the layer")
        whole: NDArray[np.int64] = steps.astype(int)
        return whole

    joints[:, 4:] = in_framework(joints[:, 4:])
    try:
        net = BlockNet(
            [one.block for one in found],
            [in_framework(one.periods) for one in found],
            joints,
        )
    except PeriodicBuildError as error:
        raise DecompositionError(f"PORMAKE cannot build it: {error}") from error
    return PlacedNet(
        net,
        cell,
        np.array([one.center for one in found]),
        [one.turn for one in found],
        [member.atoms for _, member in units],
        [k for k, one in enumerate(found) if one.is_mirrored],
    )


def joints_of(
    crystal: Crystal, part: Part, blocks: Sequence["AtPlace"]
) -> NDArray[np.int64]:
    """Return which connection points of the blocks of a framework are joined.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    part : Part
        The framework in fragments.
    blocks : list of AtPlace
        The block for every fragment.

    Returns
    -------
    numpy.ndarray of int, shape (m, 7)
        As :class:`~pormake.rods_sheets.block_net.BlockNet` has them, but in unit
        cells of the crystal.
    """
    places = {
        end: (f, fragment.point_of[k])
        for f, fragment in enumerate(part.fragments)
        for k, end in enumerate(fragment.ends)
    }
    rows = []
    used = set()
    for bond in sorted({end.bond for end in places}):
        (a, i), (b, j) = (places[End(bond, side)] for side in (0, 1))
        if (a, i) in used:
            continue
        used.update(((a, i), (b, j)))
        first, second, image = crystal.graph.bonds[bond]
        step = subtract(
            add(part.fragments[a].cell_of[first], image),
            part.fragments[b].cell_of[second],
        )
        (p, before), (q, beyond) = blocks[a].ends[i], blocks[b].ends[j]
        rows.append((a, p, b, q, *(np.array(step) + before - beyond)))
    return np.array(rows, dtype=int).reshape(-1, 7)


@dataclass(frozen=True, eq=False)
class AtPlace:
    """A block for one fragment.

    ``periods`` are its lattice vectors in cells of the crystal. ``ends`` has for
    every point of the fragment the connection point of the block, and how many cells
    away from the end it is. ``turn`` is that of the unit in the crystal, and
    ``is_mirrored`` tells whether it is the mirror image of the block that was asked for.
    """

    block: Block
    periods: NDArray[np.int64]
    center: NDArray[np.float64]
    ends: list[tuple[int, NDArray[np.int64]]]
    turn: NDArray[np.float64] | None = None
    is_mirrored: bool = False


def in_order(
    fragment: Fragment, member: Member, block: Block
) -> NDArray[np.int64]:
    """Return where each atom of a block is in the shape of its fragment."""
    index = {i: k for k, i in enumerate(fragment.atoms)}
    is_point = block.atoms.numbers == 0
    order = np.empty(block.n_atoms, dtype=int)
    order[~is_point] = [index[i] for i in member.atoms.tolist()]
    order[is_point] = len(fragment.atoms) + member.points
    return order


def _block_at(
    crystal: Crystal,
    fragment: Fragment,
    unit: Unit,
    member: Member,
    new: Block | None,
) -> AtPlace:
    """Return the block that takes the place of a fragment.

    ``new`` is the block that was chosen instead of that of the unit, if any.
    """
    if unit.is_periodic:
        return rod_at(crystal, fragment, unit, member, new)
    shape = shape_of(crystal, fragment)
    ends = shape.positions[shape.numbers == 0]
    turn, is_mirrored = None, member.is_mirrored
    if new is None:
        block, points = finite(unit.block), np.argsort(member.points)
        if is_mirrored:
            block = block.make_chiral_building_block()
        targets = shape.positions[in_order(fragment, member, block)]
        turn = fit(block.atoms.positions, targets)[0]
    else:
        new = finite(new)
        target, own = (
            x - x.mean(axis=0) for x in (ends, new.connection_points)
        )
        best = good_fits(target, own, mirror_gain(new))[0]
        block, points, is_mirrored = new, best.permutation, best.mirrored
        if is_mirrored:
            block = new.make_chiral_building_block()
    return AtPlace(
        block,
        np.zeros((0, 3), dtype=int),
        ends.mean(axis=0),
        [(int(p), np.zeros(3, dtype=int)) for p in points],
        turn,
        is_mirrored,
    )


def rod_at(
    crystal: Crystal,
    fragment: Fragment,
    unit: Unit,
    member: Member,
    new: Block | None,
) -> AtPlace:
    """Return the rod or sheet that takes the place of a fragment."""
    shape, block = shape_of(crystal, fragment), periodic(unit.block)
    lattice = np.array(fragment.lattice, dtype=int)
    is_point = block.atoms.numbers == 0
    targets = shape.positions[in_order(fragment, member, block)]
    matrix, steps = fit_period(unit, member, targets, shape.lattice)
    places = targets[is_point]
    if new is not None:
        try:
            pose = find_poses(
                periodic(new), places, outward(block) @ matrix, shape.lattice
            )[0]
        except PeriodicBuildError as error:
            raise DecompositionError(str(error)) from error
        # The connection points of the block in the order of the ends.
        ends = [
            (pose.points[k], pose.steps[k] @ lattice)
            for k in np.argsort(member.points).tolist()
        ]
        return AtPlace(
            pose.block, lattice, pose.center, ends, None, pose.is_mirrored
        )
    whole = block.lattice @ matrix @ np.linalg.pinv(shape.lattice)
    if member.is_mirrored:
        mirror = np.diag([1.0, 1.0, -1.0])
        block, matrix = block.transformed(mirror), mirror @ matrix
    steps = steps[is_point]
    return AtPlace(
        block,
        np.rint(whole).astype(int) @ lattice,
        (places + steps @ shape.lattice).mean(axis=0),
        [(int(p), steps[p] @ lattice) for p in np.argsort(member.points)],
        matrix,
        member.is_mirrored,
    )


def _check_layer(net: BlockNet) -> None:
    """Check that each point gives a direction for the initial turn."""
    for block in net.blocks:
        # In particular, the only point of a rod is at its center.
        points = block.connection_points
        if np.any(np.all(points == points.mean(axis=0), axis=1)):
            raise DecompositionError(
                f"a connection point at the center of {block.name} "
                "gives no direction for its initial turn"
            )


def build_any(
    crystal: Crystal,
    network: Network,
    units: Sequence[UnitCopy],
    replacements: Mapping[str, Block] | None = None,
    *,
    start: Start = "bonds",
    wrap: bool = False,
) -> tuple[Framework, NDArray[np.int64]]:
    """Build a framework from its units, whichever way these repeat.

    Parameters
    ----------
    crystal, network, units, replacements
        See :func:`net_of_blocks`.
    start : {"bonds", "places", "crystal"}, optional
        Where the search for the arrangement of least strain begins. ``"bonds"``
        takes nothing from the crystal but what is joined to what, see
        :func:`~pormake.rods_sheets.block_net.regular_start`. ``"places"`` takes the
        cell and the places of the units as well, and ``"crystal"`` also how they
        are turned. A layer can only start from the places of its blocks.
    wrap : bool, optional
        Whether to move all atoms into the unit cell.

    Returns
    -------
    framework : Framework
        The structure, see
        :func:`~pormake.rods_sheets.block_framework.framework_of`. Its net has a
        slot for every unit.
    atoms : numpy.ndarray of int
        For every atom of the structure the one of the crystal that it stands
        for, empty if a block was exchanged.

    Raises
    ------
    DecompositionError
        If the blocks do not fit together, with the reason.
    """
    match start:
        case "bonds" | "crystal":
            minimum_rank = 3
        case "places":
            minimum_rank = 2
    if network.rank < minimum_rank:
        raise DecompositionError(
            "its rods or sheets are joined into a structure that repeats in "
            f"only {network.rank} directions"
        )
    placed = net_of_blocks(crystal, network, units, replacements)
    if network.rank == 2:
        _check_layer(placed.net)
    try:
        match start:
            case "bonds":
                cell, centers = regular_start(placed.net)
                if np.linalg.det(placed.cell) < 0:
                    cell, centers = -cell, -centers
                turns = None
            case "places":
                cell, centers, turns = placed.cell, placed.centers, None
            case "crystal":
                cell, centers = placed.cell, placed.centers
                turns = placed.turns
        solution = solve(placed.net, cell, centers, turns)
        solution.check("the net of the crystal")
    except PeriodicBuildError as error:
        raise DecompositionError(f"PORMAKE cannot build it: {error}") from error
    if network.rank == 2:
        # Refinement can tilt the layer. Only the first two vectors enter
        # bonds and periods, so put the empty space along the new normal.
        a, b = solution.cell[:2]
        normal = np.cross(a, b)
        normal *= np.linalg.norm(cell[2]) / np.linalg.norm(normal)
        solution = replace(solution, cell=np.vstack([a, b, normal]))
    slots = slots_of(placed.net)
    centers = np.array(
        [block.connection_points.mean(axis=0) for block in solution.blocks]
    )
    topology = net_of_slots(
        slots, solution.cell, centers, crystal.name, periodicity=network.rank
    )
    framework = framework_of(
        solution, slots, topology, mirrored=placed.mirrored, wrap=wrap
    )
    framework.info["units"] = slots.holding([unit.name for unit, _ in units])
    if replacements:
        return framework, np.zeros(0, dtype=int)
    return framework, np.concatenate([placed.atoms[k] for k in slots.order])
