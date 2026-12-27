"""Lay blocks and net back into the crystal and see whether they are all of it.

Nothing that was noted when the crystal was taken apart is believed here, except
which atom of the crystal belongs to which atom of a block. Every block is taken as it
is now, moved as a rigid body onto its atoms, and measured. Its bonds are looked up in
the crystal together with their images, and so is every step along the edges of the
net. A net has its name if there is a map between its edges and those of the known net.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..database.net_identity import identify_as, is_net
from ..rods_sheets.periodic_builder import stack
from .crystal import Crystal
from .elements import HYDROGEN
from .errors import DecompositionError
from .framework_net import FrameworkNet
from .graph import HOME, Bond, Cell, add, lattice_basis, reduce_cell, subtract
from .matching import fit
from .network import Network
from .units import Fragment, Member, Part, Unit, periodic, shape_of

# Atoms except hydrogen, and connection points, farther than this (angstrom) from their
# places belong to another block.
FARTHEST = 0.5
# The same for hydrogen, whose places are the least certain ones in a crystal.
FARTHEST_HYDROGEN = 1.0

# Rods and sheets may have periods that differ by this share from those in the crystal.
_PERIOD_ERROR = 0.15


@dataclass(frozen=True, eq=False)
class LaidBack:
    """A block at the place of one fragment.

    Attributes
    ----------
    atoms : numpy.ndarray of int
        Atoms of the crystal, in the order of the atoms of the block.
    bonds : list of int
        Numbers of the bonds of the crystal inside of the block.
    ends : list of (int, int)
        For every end of the fragment, the bond and its side.
    offsets : numpy.ndarray of shape (n, 3)
        From the place of every atom to where the block has it.
    end_offsets : numpy.ndarray of shape (m, 3)
        The same for the connection points, which belong into the middle of the
        bonds that were cut. In the order of ``ends``.
    """

    atoms: NDArray[np.int64]
    bonds: list[int]
    ends: list[tuple[int, int]]
    offsets: NDArray[np.float64]
    end_offsets: NDArray[np.float64]


def lay_back(crystal: Crystal, framework: FrameworkNet) -> list[LaidBack]:
    """Lay all blocks of a framework back into the crystal.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    framework : FrameworkNet
        The framework with its units.

    Returns
    -------
    list of LaidBack
        One for every fragment.

    Raises
    ------
    DecompositionError
        If a block does not fit, or if atoms or bonds of the crystal are missing
        or occur twice, with the reason.
    """
    part = framework.network.part
    numbers = {}
    for number, (i, j, image) in enumerate(crystal.graph.bonds):
        numbers[i, j, image] = numbers[j, i, subtract(HOME, image)] = number
    laid = [
        _lay_one(crystal, numbers, fragment, unit, member)
        for fragment, (unit, member) in zip(
            part.fragments, framework.units, strict=True
        )
    ]
    atoms = Counter(i for one in laid for i in one.atoms.tolist())
    if atoms != Counter(part.piece.cells.keys()):
        raise DecompositionError("atoms are missing or occur twice")
    bonds = Counter(bond for one in laid for bond in one.bonds)
    ends = Counter(end for one in laid for end in one.ends)
    cut = {bond for bond, _ in ends}
    expected = {
        bond
        for i in part.piece.cells
        for *_, bond in crystal.graph.neighbors[i]
    }
    if (
        bonds != Counter(expected - cut)
        or ends != Counter((bond, side) for bond in cut for side in (0, 1))
        or cut - expected
    ):
        raise DecompositionError("bonds are missing or occur twice")
    return laid


def _lay_one(
    crystal: Crystal,
    numbers: Mapping[Bond, int],
    fragment: Fragment,
    unit: Unit,
    member: Member,
) -> LaidBack:
    """Lay one block on its place in the crystal."""
    block = unit.block
    is_real = block.atoms.numbers != 0
    real, points = np.flatnonzero(is_real), np.flatnonzero(~is_real)
    places = shape_of(crystal, fragment)
    if (
        len(real) != len(fragment.atoms)
        or len(points) != len(fragment.ends)
        or sorted(member.points.tolist()) != list(range(len(points)))
        or (
            block.atoms.numbers[real] != crystal.atoms.numbers[member.atoms]
        ).any()
    ):
        raise DecompositionError(f"{unit.name} has other atoms")
    index = {i: k for k, i in enumerate(fragment.atoms)}
    # From the atoms of the block to those of the fragment.
    order = np.empty(len(is_real), dtype=int)
    order[real] = [index[i] for i in member.atoms.tolist()]
    order[points] = len(fragment.atoms) + member.points
    targets = places.positions[order]
    if unit.is_periodic:
        matrix, steps = fit_period(unit, member, targets, places.lattice)
        targets = targets + steps @ places.lattice
    else:
        matrix, _ = fit(
            block.atoms.positions, targets, mirrored=member.is_mirrored
        )
        steps = np.zeros((len(order), 0), dtype=int)
    offsets = block.atoms.positions @ matrix - targets
    offsets -= offsets.mean(axis=0)
    _judge(crystal, unit, member, offsets, real, points)

    lattice = np.array(fragment.lattice, dtype=int).reshape(-1, 3)
    cells = np.array(fragment.cells, dtype=int)
    held: list[int] = []
    ends: dict[int, tuple[int, int]] = {}
    end_of = dict(zip(points.tolist(), member.points.tolist(), strict=True))
    atom_of = dict(zip(real.tolist(), member.atoms.tolist(), strict=True))
    for (a, b), vector in zip(
        block.bonds.tolist(), _bond_vectors(unit), strict=True
    ):
        if b in atom_of and a in end_of:
            a, b = b, a
        if a not in atom_of:
            raise DecompositionError(f"{unit.name} has bonds between its ends")
        if b in end_of:
            end = fragment.ends[end_of[b]]
            if crystal.graph.bonds[end.bond][end.side] != atom_of[a]:
                raise DecompositionError(
                    f"a connection point of {unit.name} is at another atom"
                )
            if end_of[b] in ends:
                raise DecompositionError(
                    f"a connection point of {unit.name} has several bonds"
                )
            ends[end_of[b]] = end.bond, end.side
            continue
        # A bond of a rod can lead into its next period.
        ahead = steps[b] - steps[a]
        if len(lattice):
            gap = targets[a] + vector @ matrix - targets[b]
            ahead = ahead + np.rint(gap @ np.linalg.pinv(places.lattice))
        image = cells[order[b]] - cells[order[a]] + ahead.astype(int) @ lattice
        bond = numbers.get((atom_of[a], atom_of[b], tuple(image.tolist())))
        if bond is None:
            raise DecompositionError(
                f"{unit.name} has a bond that the crystal does not have"
            )
        held.append(bond)
    if len(ends) < len(points):
        raise DecompositionError(f"a connection point of {unit.name} is loose")
    return LaidBack(
        member.atoms,
        held,
        [ends[k] for k in range(len(points))],
        offsets[real],
        offsets[points][np.argsort(member.points)],
    )


def _bond_vectors(unit: Unit) -> NDArray[np.float64]:
    """Return the vectors of all bonds of a block."""
    if unit.is_periodic:
        return periodic(unit.block).bond_vectors
    first, second = unit.block.bonds.reshape(-1, 2).T
    positions = unit.block.atoms.positions
    vectors: NDArray[np.float64] = positions[second] - positions[first]
    return vectors


def fit_period(
    unit: Unit,
    member: Member,
    targets: NDArray[np.float64],
    lattice: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Turn one period of a rod or sheet onto its atoms in the crystal.

    Returns
    -------
    matrix : numpy.ndarray of shape (3, 3)
        The rotation, applied from the right.
    steps : numpy.ndarray of int, shape (n, rank)
        Periods by which each target has to be moved.
    """
    positions = unit.block.atoms.positions
    # Only a start, the atoms decide in the end.
    matrix = fit(positions, unit.shape.positions)[0] @ member.matrix
    inverse = np.linalg.pinv(lattice)
    steps = np.zeros((len(targets), len(lattice)), dtype=int)
    for _ in range(4):
        gaps = positions @ matrix - targets
        gaps -= gaps[0]
        before, steps = steps, np.rint(gaps @ inverse).astype(int)
        matrix, _ = fit(
            positions,
            targets + steps @ lattice,
            mirrored=np.linalg.det(matrix) < 0,
        )
        if (steps == before).all():
            break
    moved = periodic(unit.block).lattice @ matrix
    whole = np.rint(moved @ inverse)
    misfit = np.linalg.norm(moved - whole @ lattice, axis=1)
    if (
        moved.shape != lattice.shape
        or round(abs(np.linalg.det(whole))) != 1
        or (misfit > _PERIOD_ERROR * np.linalg.norm(moved, axis=1)).any()
    ):
        raise DecompositionError(f"{unit.name} has another period")
    return matrix, steps


def _judge(
    crystal: Crystal,
    unit: Unit,
    member: Member,
    offsets: NDArray[np.float64],
    real: NDArray[np.int64],
    points: NDArray[np.int64],
) -> None:
    """Refuse a block that has another shape than the crystal there."""
    distances = np.linalg.norm(offsets, axis=1)
    is_hydrogen = unit.block.atoms.numbers == HYDROGEN
    limits = np.where(is_hydrogen, FARTHEST_HYDROGEN, FARTHEST)
    if (distances <= limits).all():
        return
    atoms = np.argmax(distances[real] - limits[real])
    if distances[real][atoms] > limits[real][atoms]:
        raise DecompositionError(
            f"{unit.name} has another shape, its atom for "
            f"{crystal.labels[member.atoms[atoms]]} is "
            f"{distances[real][atoms]:.1f} Å from its place"
        )
    raise DecompositionError(
        f"a connection point of {unit.name} is {distances[points].max():.1f} Å "
        "from the middle of its bond"
    )


def follow_edges(
    crystal: Crystal,
    framework: FrameworkNet,
    laid: Sequence[LaidBack] | None = None,
) -> NDArray[np.float64]:
    """Compare the net of a framework with the bonds between its blocks.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    framework : FrameworkNet
        The framework with its net.
    laid : list of LaidBack, optional
        Its blocks at their places.

    Returns
    -------
    numpy.ndarray of shape (n,)
        For every bond along the edges, how far (angstrom) the connection points of
        the two blocks are from each other. Without ``laid`` all are zero.

    Raises
    ------
    DecompositionError
        If the edges are others than those of the crystal, with the reason.
    """
    network, part = framework.network, framework.network.part
    used: Counter[int] = Counter()
    visited, gaps = Counter(network.vertices), []
    for edge in network.edges:
        here, cell = network.vertices[edge.ends[0]], HOME
        stops = [(step.fragment, step.cell) for step in edge.steps]
        stops.append((network.vertices[edge.ends[1]], edge.cell))
        visited.update(step.fragment for step in edge.steps)
        if len(stops) != len(edge.bonds):
            raise DecompositionError("an edge of the net has a gap")
        for (there, place), pairs in zip(stops, edge.bonds, strict=True):
            for p, q in pairs:
                _follow(crystal, part, (here, cell, p), (there, place, q))
                used[part.fragments[here].ends[p].bond] += 1
                if laid is None:
                    gaps.append(0.0)
                    continue
                gap = laid[here].end_offsets[p] - laid[there].end_offsets[q]
                gaps.append(float(np.linalg.norm(gap)))
            here, cell = there, place
    cut = {end.bond for fragment in part.fragments for end in fragment.ends}
    if used != Counter(cut) or visited != Counter(range(len(part.fragments))):
        raise DecompositionError("connections are missing or occur twice")
    _check_lattice(network)
    return np.array(gaps)


def _follow(
    crystal: Crystal,
    part: Part,
    start: tuple[int, Cell, int],
    goal: tuple[int, Cell, int],
) -> None:
    """Check that a step of an edge is a bond between the two units."""
    (here, cell, p), (there, place, q) = start, goal
    one, other = part.fragments[here], part.fragments[there]
    if not (p < len(one.ends) and q < len(other.ends)):
        raise DecompositionError("an edge of the net has no connection point")
    a, b = one.ends[p], other.ends[q]
    if a.bond != b.bond or a.side == b.side:
        raise DecompositionError(
            "an edge of the net joins units without a bond"
        )
    i, j, image = crystal.graph.bonds[a.bond]
    if a.side:
        i, j, image = j, i, subtract(HOME, image)
    reached = subtract(add(add(cell, one.cell_of[i]), image), other.cell_of[j])
    lattice = lattice_basis([*one.lattice, *other.lattice])
    if reduce_cell(subtract(reached, place), lattice) != HOME:
        raise DecompositionError("an edge of the net leads into another cell")


def _check_lattice(network: Network) -> None:
    """Check that the net repeats as the framework does."""
    cells = np.array([edge.cell for edge in network.edges]).reshape(-1, 3)
    rows = [(a, b, c) for a, b, c in network.basis[: network.rank].tolist()]
    if (network.images @ network.basis != cells).any() or lattice_basis(
        rows
    ) != lattice_basis(network.part.piece.lattice):
        raise DecompositionError("the net repeats in another way")


def misnamed(framework: FrameworkNet) -> list[str]:
    """Return the names of a framework that belong to another net.

    Parameters
    ----------
    framework : FrameworkNet
        The framework with its net and the names that it was given.

    Returns
    -------
    list of str
        Empty if all are right, or if there are none.
    """
    names = framework.names
    graph = framework.graph if names else None
    if graph is None:
        return []
    if framework.is_stack:
        right = identify_as(graph, stack()).names
        return [name for name in names if name not in right]
    return [
        name for name in names if not is_net(graph, name, framework.database)
    ]
