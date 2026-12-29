"""Build a crystal again as it is, with all of its nets and with new blocks in it.

:mod:`~pormake.decomposer.rebuild` puts representative blocks on the net and finds out
what follows from them, which is a test of the parts. This module keeps what the crystal
says: every unit that stays is the copy that is there, turned as it is there, and all nets
and layers keep their places. See :mod:`~pormake.rods_sheets.changed_net` for how the rest
follows new blocks.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import ase.geometry
import numpy as np
from numpy.typing import NDArray

from ..assembly.contacts import CLASH_FRACTION
from ..assembly.doubts import find_doubts
from ..assembly.edge_cells import on_their_edges
from ..assembly.framework import Framework
from ..assembly.resting_blocks import Newcomer, compare_ends
from ..blocks.periodic_block import Block, PeriodicBlock
from ..platform.ase_values import cell_of
from ..platform.input_checks import SINGLE
from ..platform.log import logger
from ..rods_sheets.block_framework import (
    Edge,
    Slots,
    framework_of,
    net_of_slots,
    slots_of,
)
from ..rods_sheets.block_net import BlockNet, PeriodicBuildError
from ..rods_sheets.changed_net import Places, change
from .any_directions import AtPlace, in_order, joints_of, rod_at
from .crystal import Crystal
from .errors import DecompositionError
from .framework_net import FrameworkNet
from .graph import Cell, lattice_basis
from .matching import Shape
from .network import Network
from .rebuild import with_single_edges
from .taking_places import take_place, take_rod_place
from .units import Fragment, Member, Unit, finite, periodic, shape_of


@dataclass(frozen=True, eq=False)
class _Placed:
    """The blocks of some nets of a crystal, one for every fragment.

    Attributes
    ----------
    blocks : list of AtPlace
        The blocks, one net after the other.
    newcomers : list of (Newcomer or None)
        What each new one takes over from its unit. ``None`` marks the own ones of
        the crystal.
    names : list of str
        The unit that is, or was, at the place of each.
    is_mirrored : list of bool
        Whether each is the mirror image of its unit, or of the new block.
    """

    blocks: list[AtPlace]
    newcomers: list[Newcomer | None]
    names: list[str]
    is_mirrored: list[bool]


def build_in_crystal(
    frameworks: Sequence[FrameworkNet],
    replacements: Mapping[str, Block],
    *,
    is_whole: bool,
) -> Framework:
    """Build some nets of a crystal where they are, with other blocks in them.

    Parameters
    ----------
    frameworks : list of FrameworkNet
        The nets, all of the same crystal.
    replacements : dict
        New blocks by the name of the unit whose place they take.
    is_whole : bool
        Whether to build all copies that the lattice of the crystal makes of the nets.
        Otherwise the cell is that of the net alone.

    Returns
    -------
    Framework
        Its ``info`` has the entries of :class:`~pormake.rods_sheets.PeriodicBuilder`,
        and ``units``, the name of the unit at every slot. If atoms overlap,
        ``crystal_contact`` is the ``min_contact`` of the crystal without exchanges.

    Raises
    ------
    DecompositionError
        If the blocks do not fit together, with the reason.
    """
    crystal = frameworks[0].crystal
    cell = cell_of(crystal.atoms)
    basis, rank = _choose_cell(frameworks, cell, is_whole)
    to_cell = np.linalg.inv(basis)

    def in_cells(steps: NDArray[np.int64]) -> NDArray[np.int64]:
        """Count steps in the cells of the result."""
        whole = np.rint(np.reshape(steps, (-1, 3)) @ to_cell)
        images: NDArray[np.int64] = whole.astype(int)
        return images

    placed = _place_blocks(crystal, frameworks, replacements)
    blocks, first, rows = placed.blocks, 0, []
    for one in frameworks:
        n = len(one.units)
        joints = joints_of(crystal, one.network.part, blocks[first : first + n])
        joints[:, [0, 2]] += first
        rows.append(joints)
        first += n
    joints = np.vstack(rows)
    joints[:, 4:] = in_cells(joints[:, 4:])
    try:
        net = BlockNet(
            [one.block for one in blocks],
            [in_cells(one.periods) for one in blocks],
            joints,
        )
        solution = change(
            Places(
                net,
                basis @ cell,
                np.array([one.center for one in blocks]),
                rank,
            ),
            placed.newcomers,
        )
        solution.check("the net of the crystal")
    except PeriodicBuildError as error:
        reason = f"PORMAKE cannot build it: {error}"
        if is_whole and sum(one.copies for one in frameworks) > 1:
            reason += (
                ". The crystal has several frameworks, which have to leave room "
                "for each other; framework=0 builds the first one alone"
            )
        raise DecompositionError(reason) from error

    has_rods = any(one.has_rods for one in frameworks)
    slots = slots_of(net) if has_rods else slots_of_nets(frameworks, in_cells)
    centers = np.array(
        [block.connection_points.mean(axis=0) for block in solution.blocks]
    )
    topology = net_of_slots(
        slots, solution.cell, centers, crystal.name, periodicity=rank
    )
    framework: Framework = framework_of(
        solution,
        slots,
        topology,
        mirrored=[k for k, is_it in enumerate(placed.is_mirrored) if is_it],
        # Atoms that the crystal has too close to each other count here.
        measures_contact=True,
        known=_kept_bonds(frameworks, replacements),
    )
    framework.info["units"] = slots.holding(placed.names)
    if not has_rods:
        # As the finite builder has it.
        framework.info["located_bbs"] = on_their_edges(
            topology,
            slots.holding(solution.blocks),
            framework.info["junctions"],
        )
    if framework.info["min_contact"] < CLASH_FRACTION:
        own = (
            build_in_crystal(frameworks, {}, is_whole=is_whole)
            if replacements
            else framework
        )
        framework.info["crystal_contact"] = own.info["min_contact"]
    if replacements:
        for doubt in find_doubts(framework):
            logger.warning("%s", doubt)
    return framework


def _kept_bonds(
    frameworks: Sequence[FrameworkNet], replacements: Mapping[str, Block]
) -> dict[tuple[int, int], dict[tuple[int, int], str]]:
    """Keep each partner and bond type at unchanged, multi-bond joints.

    A single connection point can hide two different bonds to the same atom.
    """
    known = {}
    offset = 0
    for framework in frameworks:
        part = framework.network.part
        for joint in part.joints:
            if len(joint.bonds) == 1 or framework.has_rods:
                continue
            if any(
                framework.units[f][0].name in replacements
                for f in joint.fragments
            ):
                continue
            for side, f in enumerate(joint.fragments):
                other = joint.fragments[1 - side]
                _, member = framework.units[f]
                fragment = part.fragments[f]
                point = fragment.point_of[joint.bonds[0][side]]
                p = int(np.argsort(member.points)[point])
                here = {a: i for i, a in enumerate(member.atoms.tolist())}
                there = {
                    a: i
                    for i, a in enumerate(
                        framework.units[other][1].atoms.tolist()
                    )
                }
                pairs = {}
                labels = framework.crystal.bond_types
                for bond in joint.bonds:
                    end = fragment.ends[bond[side]]
                    atoms = framework.crystal.graph.bonds[end.bond]
                    pair = here[atoms[end.side]], there[atoms[1 - end.side]]
                    pairs[pair] = SINGLE if labels is None else labels[end.bond]
                known[offset + f, p] = pairs
        offset += len(part.fragments)
    return known


def _place_blocks(
    crystal: Crystal,
    frameworks: Sequence[FrameworkNet],
    replacements: Mapping[str, Block],
) -> _Placed:
    """Return the block for every fragment of some nets."""
    placed = _Placed([], [], [], [])
    for framework in frameworks:
        for fragment, (unit, member) in zip(
            framework.network.part.fragments, framework.units, strict=True
        ):
            new = replacements.get(unit.name)
            make = _own_rod if unit.is_periodic else _own_block
            block, newcomer = make(crystal, fragment, unit, member), None
            if new is not None:
                old, own = block.block, block.ends
                take = _new_rod if unit.is_periodic else _new_block
                block, turn, is_copy = take(new, block)
                points = np.empty(len(own), dtype=int)
                for (before, _), (after, _) in zip(
                    own, block.ends, strict=True
                ):
                    points[before] = after
                newcomer = compare_ends(
                    block.block, old, points, turn, is_copy=is_copy
                )
            placed.blocks.append(block)
            placed.newcomers.append(newcomer)
            placed.names.append(unit.name)
            placed.is_mirrored.append(block.is_mirrored)
    return placed


def _copy_types(block: Block, shape: Shape, order: NDArray[np.int64]) -> None:
    """Give a placed copy the types of its own bonds in the crystal.

    The representative can have different labels, even on the same ring.
    The order maps its atoms and connection points to those of this copy.
    """
    if shape.types is None:
        return
    labels = {
        (min(i, j), max(i, j)): kind
        for (i, j), kind in zip(shape.bonds, shape.types, strict=True)
    }
    block.bond_types[:] = [
        labels[min(i, j), max(i, j)] for i, j in order[block.bonds].tolist()
    ]


def _own_block(
    crystal: Crystal, fragment: Fragment, unit: Unit, member: Member
) -> AtPlace:
    """Return the copy of a unit that is in the crystal at some place."""
    shape = shape_of(crystal, fragment)
    block = finite(unit.block).copy()
    order = in_order(fragment, member, block)
    block.atoms.set_positions(shape.positions[order])
    _copy_types(block, shape, order)
    still = np.zeros(3, dtype=int)
    return AtPlace(
        block,
        np.zeros((0, 3), dtype=int),
        block.connection_points.mean(axis=0),
        [(int(p), still) for p in np.argsort(member.points)],
        None,
        member.is_mirrored,
    )


def _own_rod(
    crystal: Crystal, fragment: Fragment, unit: Unit, member: Member
) -> AtPlace:
    """Return the rod or sheet that is in the crystal at some place."""
    laid = rod_at(crystal, fragment, unit, member, None)
    assert laid.turn is not None
    block = periodic(laid.block).transformed(laid.turn)
    shape = shape_of(crystal, fragment)
    order = in_order(fragment, member, block)
    _copy_types(block, shape, order)
    lattice = np.array(fragment.lattice, dtype=int)
    # The atoms in the order of the block, in the period in which it has them.
    cell = cell_of(crystal.atoms)
    along = np.linalg.pinv(shape.lattice)
    start = block.atoms.positions - shape.positions[order]
    steps = np.rint((start - start[0]) @ along).astype(int)
    places = shape.positions[order] + steps @ shape.lattice
    return AtPlace(
        _moved_rod(block, places, laid.periods @ cell),
        laid.periods,
        places[block.connection_point_indices].mean(axis=0),
        [
            (int(p), steps[block.connection_point_indices[p]] @ lattice)
            for p in np.argsort(member.points)
        ],
        None,
        member.is_mirrored,
    )


def _moved_rod(
    block: PeriodicBlock,
    places: NDArray[np.float64],
    lattice: NDArray[np.float64],
) -> PeriodicBlock:
    """Return a rod or sheet with other places for its atoms and other periods."""
    first, second = block.bonds.reshape(-1, 2).T
    positions = block.atoms.positions
    ahead = block.bond_vectors - (positions[second] - positions[first])
    steps = np.rint(ahead @ np.linalg.pinv(block.lattice))
    moved = block.copy()
    moved.atoms.set_positions(places)
    cell = np.zeros((3, 3))
    cell[block.atoms.pbc] = lattice
    moved.atoms.set_cell(cell)
    moved.bond_vectors = places[second] - places[first] + steps @ lattice
    return moved


def _new_block(
    new: Block, old: AtPlace
) -> tuple[AtPlace, NDArray[np.float64], bool]:
    """Return a block that takes the place of a finite unit, and how it is turned."""
    placed = take_place(finite(new), finite(old.block))
    ends = [(int(placed.points[p]), step) for p, step in old.ends]
    block, turn = placed.block, placed.turn
    if placed.is_copy:
        # Put the rigid copy where its contacts in the crystal can be measured.
        block = block.transformed(turn, old.center - block.centroid @ turn)
        turn = np.eye(3)
    return (
        AtPlace(
            block,
            old.periods,
            old.center,
            ends,
            None,
            placed.is_mirrored,
        ),
        turn,
        placed.is_copy,
    )


def _new_rod(
    new: Block, old: AtPlace
) -> tuple[AtPlace, NDArray[np.float64], bool]:
    """Do so for a rod or sheet."""
    try:
        pose = take_rod_place(periodic(new), periodic(old.block))
    except PeriodicBuildError as error:
        raise DecompositionError(str(error)) from error
    ends = [
        (pose.points[p], step + pose.steps[p] @ old.periods)
        for p, step in old.ends
    ]
    return (
        AtPlace(
            pose.block, old.periods, pose.center, ends, None, pose.is_mirrored
        ),
        pose.turn,
        False,
    )


def _choose_cell(
    frameworks: Sequence[FrameworkNet],
    cell: NDArray[np.float64],
    is_whole: bool,
) -> tuple[NDArray[np.int64], int]:
    """Return the cell of the result in cells of the crystal, and its rank.

    Layers repeat along the first two vectors and chains along the last one, as PORMAKE
    expects it.
    """
    steps = [v for one in frameworks for v in one.network.part.piece.lattice]
    lattice = lattice_basis(steps)
    rank = len(lattice)
    unit = np.eye(3, dtype=int)
    # Layers across the last axis and chains along it need no other cell.
    across = (
        np.array(lattice)[:, :2] if rank == 1 else np.array(lattice)[:, rank:]
    )
    basis = _cell_along(lattice, cell) if across.any() else unit
    if is_whole:
        return basis, rank
    inside = slice(2, 3) if rank == 1 else slice(rank)
    own = np.array(lattice)
    if (
        abs(np.linalg.det(np.vstack([own, np.delete(basis, inside, axis=0)])))
        > 1.5
    ):
        # The crystal has more cells than the framework.
        basis = basis.copy()
        basis[inside] = _shortened(own, cell)
        if np.linalg.det(basis) < 0:
            basis[2 if rank == 2 else 0] *= -1
    return basis, rank


def _cell_along(
    lattice: Sequence[Cell], cell: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Return a cell of a crystal some of whose vectors span a line or a plane.

    Parameters
    ----------
    lattice : list of (int, int, int)
        One or two vectors of the crystal in this line or plane.
    cell : numpy.ndarray of shape (3, 3)
        The cell of the crystal.

    Returns
    -------
    numpy.ndarray of int, shape (3, 3)
        Short vectors that have the volume of one cell together, right-handed if the
        cell is. The first two span the plane, or the last one the line.
    """
    rank = len(lattice)
    # The columns of an invertible matrix that sends the lattice to its first ones.
    left = np.array(lattice, dtype=int)
    whole = np.eye(3, dtype=int)
    for row in range(rank):
        while np.count_nonzero(left[row, row:]) > 1 or not left[row, row]:
            size = np.abs(left[row, row:])
            size[size == 0] = np.iinfo(size.dtype).max
            pivot = row + int(np.argmin(size))
            left[:, [row, pivot]] = left[:, [pivot, row]]
            whole[:, [row, pivot]] = whole[:, [pivot, row]]
            for other in range(row + 1, 3):
                factor = left[row, other] // left[row, row]
                left[:, other] -= factor * left[:, row]
                whole[:, other] -= factor * whole[:, row]
    basis = np.rint(np.linalg.inv(whole)).astype(int)
    # First the vectors inside are made short, then the others by adding these.
    inside = _shortened(basis[:rank], cell)
    vectors = inside @ cell
    outside = basis[rank:]
    if rank == 1:
        across = outside @ cell
        across = across - across @ np.linalg.pinv(vectors) @ vectors
        outside = _short_pair(across) @ outside
    steps = np.rint(outside @ cell @ np.linalg.pinv(vectors)).astype(int)
    outside = outside - steps @ inside
    basis = np.vstack([outside, inside] if rank == 1 else [inside, outside])
    if np.linalg.det(basis) < 0:
        basis[0 if rank == 1 else 2] *= -1
    return basis


def _shortened(
    rows: NDArray[np.int64], cell: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Return short vectors that generate the same lattice as up to three."""
    if len(rows) == 1:
        return rows
    if len(rows) == 2:
        return _short_pair(rows @ cell) @ rows
    _, combined = ase.geometry.minkowski_reduce(rows @ cell)
    short: NDArray[np.int64] = np.asarray(combined) @ rows
    return short


def _short_pair(vectors: NDArray[np.float64]) -> NDArray[np.int64]:
    """Return the combinations of two vectors that make the shortest pair."""
    normal = np.cross(*vectors)
    _, combined = ase.geometry.minkowski_reduce(
        np.vstack([vectors, normal]),
        # ASE takes one value for each direction, too, but has no annotation.
        pbc=[True, True, False],  # pyright: ignore[reportArgumentType]
    )
    pair: NDArray[np.int64] = np.asarray(combined)[:2, :2]
    return pair


def slots_of_nets(
    frameworks: Sequence[FrameworkNet],
    in_cells: Callable[[NDArray[np.int64]], NDArray[np.int64]],
) -> Slots:
    """Return the slots of nets without rods, as each net has them.

    First come the vertices of all nets and then their edges.
    """
    vertices: list[int] = []
    edges: list[Edge] = []
    first = 0
    for framework in frameworks:
        network: Network = with_single_edges(framework.network)
        offset = len(vertices)
        vertices += [first + fragment for fragment in network.vertices]
        images = in_cells(np.array([edge.cell for edge in network.edges]))
        edges += [
            Edge(
                (offset + edge.ends[0], offset + edge.ends[1]),
                tuple(image),
                tuple(first + step.fragment for step in edge.steps),
            )
            for edge, image in zip(network.edges, images.tolist(), strict=True)
        ]
        first += len(framework.units)
    return Slots(vertices, edges)
