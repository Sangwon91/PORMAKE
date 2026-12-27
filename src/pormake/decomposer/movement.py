"""Say what happened to the units of a crystal when it was built again.

The displacements of the atoms of a unit are split into a shift and a turn of the
whole unit. For linkers the turn about their own axis is looked at separately, because
neither the blocks nor the net say anything about it. The hydrogen atoms of methyl
groups are left out, since these turn freely on their unit.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..platform.ase_values import cell_of
from .comparison import Comparison
from .crystal import Crystal
from .framework_net import FrameworkNet
from .matching import fit
from .units import shape_of

# Smaller movements (angstrom, degrees) of a unit are not worth mentioning.
SMALL_SHIFT = 0.1
SMALL_TURN = 3.0

# A unit whose atoms are farther (angstrom) from those they were paired with after
# it was moved as a whole has not kept its atoms in place.
_RIGID = 0.5

# Atoms spread less than this (angstrom) across a line count as lying on it.
_ON_A_LINE = 0.1


@dataclass(frozen=True)
class Movement:
    """How far the copies of a unit are from their positions in the crystal.

    Attributes
    ----------
    unit : str
        Name of the unit.
    shift : float
        Largest displacement of the center of a copy (angstrom).
    turn : float
        Largest angle by which a copy is rotated (degrees).
    change : float
        Largest displacement of an atom that remains after moving and rotating
        the copy as a whole (angstrom). Blocks are rigid, so a large value means
        that a copy is rotated so far that its atoms are at the positions of
        others.
    """

    unit: str
    shift: float
    turn: float
    change: float

    def explain(self) -> str:
        """Return a sentence, or an empty string if the unit stayed in place."""
        found = []
        if self.shift > SMALL_SHIFT:
            found.append(f"moved by up to {self.shift:.1f} Å")
        if self.change > _RIGID:
            found.append(
                "turned so far that its atoms are in different positions"
            )
        elif self.turn > SMALL_TURN:
            found.append(f"turned by up to {self.turn:.0f}°")
        return f"{self.unit} is {' and '.join(found)}." if found else ""


def find_free_hydrogen(crystal: Crystal) -> NDArray[np.bool_]:
    """Return which atoms are the hydrogen atoms of a methyl group.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.

    Returns
    -------
    numpy.ndarray of bool
        For every atom whether it is one of three hydrogen atoms without
        another bond, on an atom with one more neighbor.
    """
    numbers = crystal.atoms.numbers
    bonded: list[list[int]] = [[] for _ in numbers]
    for i, j, _ in crystal.graph.bonds:
        bonded[i].append(j)
        bonded[j].append(i)
    is_free = np.zeros(len(numbers), dtype=bool)
    for others in bonded:
        light = [i for i in others if numbers[i] == 1 and len(bonded[i]) == 1]
        if len(light) == 3 and len(others) == 4:
            is_free[light] = True
    return is_free


def find_movements(
    crystal: Crystal,
    framework: FrameworkNet,
    order: NDArray[np.int64],
    result: Comparison,
    known: NDArray[np.int64] | None = None,
) -> tuple[tuple[Movement, ...], float]:
    """Split the displacements of the atoms into movements of the units.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    framework : FrameworkNet
        The framework that was built again.
    order : numpy.ndarray of int
        Its atoms in the order in which they were compared.
    result : Comparison
        Their displacements.
    known : numpy.ndarray of int, optional
        For every atom of the framework the one of the structure that stands for
        it, if that follows from the way it was built.

    Returns
    -------
    movements : tuple of Movement
        One for every unit.
    without_twist : float
        Largest displacement of an atom except hydrogen if every linker is
        turned about its axis as in the crystal (angstrom).
    """
    network = framework.network
    piece = network.part.piece
    cell = cell_of(crystal.atoms)
    inverse = np.linalg.inv(network.basis)
    index = {int(i): k for k, i in enumerate(order)}
    is_solid = ~find_free_hydrogen(crystal)
    joints = defaultdict(list)
    for joint in network.part.joints:
        for side, number in enumerate(joint.fragments):
            joints[number].append([pair[side] for pair in joint.bonds])
    found: dict[str, tuple[float, float, float]] = {}
    rests = []
    for number, (fragment, (unit, _)) in enumerate(
        zip(network.part.fragments, framework.units, strict=True)
    ):
        atoms = list(fragment.atoms)
        cells = np.array(fragment.cells)
        home = np.array([piece.cells[i] for i in atoms])
        steps = np.rint((cells - home) @ inverse).astype(int)
        steps = steps[:, : network.rank]
        numbers = [index[i] for i in atoms]
        shape = shape_of(crystal, fragment, per_bond=True)
        before, ends = np.split(shape.positions, [len(atoms)])
        after = before + result.offsets_at(numbers, steps)
        # A methyl group that turned does not mean that its unit did.
        solid = is_solid[atoms]
        before, after = before[solid], after[solid]
        moved = _movement(before, after)
        rest = after - before
        own = after if moved[2] <= _RIGID else None
        if known is not None:
            # The nearest atoms can be others than those of the same block.
            own = result.positions[known[numbers]][solid]
            if moved[2] > _RIGID:
                moved = (moved[0], *_movement(before, own)[1:])
            lattice = (network.basis @ cell)[: network.rank]
            own = own + _nearest_period(before - own, lattice)
        if own is not None and not unit.is_node and len(joints[number]) == 2:
            axis = [ends[joint].mean(axis=0) for joint in joints[number]]
            rest = _shorter(rest, _without_twist(before, own, np.array(axis)))
        rests.append(rest[crystal.atoms.numbers[atoms][solid] != 1])
        shift, turn, change = found.get(unit.name, (0.0, 0.0, 0.0))
        found[unit.name] = (
            max(shift, moved[0]),
            max(turn, moved[1]),
            max(change, moved[2]),
        )
    movements = tuple(Movement(name, *values) for name, values in found.items())
    offsets = np.vstack(rests)
    # The turned linkers had a part in how the whole was shifted.
    shifted = offsets - offsets.mean(axis=0)
    without_twist = min(
        np.linalg.norm(rest, axis=1).max(initial=0.0)
        for rest in (offsets, shifted)
    )
    return movements, float(without_twist)


def _shorter(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the shorter one of every pair of vectors."""
    is_first = np.linalg.norm(first, axis=1) < np.linalg.norm(second, axis=1)
    return np.where(is_first[:, np.newaxis], first, second)


def _movement(
    before: NDArray[np.float64], after: NDArray[np.float64]
) -> tuple[float, float, float]:
    """Return by how much a unit moved, turned (degrees) and changed."""
    matrix, shift = fit(before, after)
    rest = np.linalg.norm(before @ matrix + shift - after, axis=1).max()
    cosine = np.clip((np.trace(matrix) - 1) / 2, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine)) if len(before) > 1 else 0.0
    moved = np.linalg.norm((after - before).mean(axis=0))
    return float(moved), float(angle), float(rest)


def _nearest_period(
    offsets: NDArray[np.float64], lattice: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the lattice vector closest to the mean of some offsets."""
    steps = np.linalg.lstsq(lattice.T, offsets.mean(axis=0), rcond=None)[0]
    return np.rint(steps) @ lattice


def _without_twist(
    before: NDArray[np.float64],
    after: NDArray[np.float64],
    ends: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return how far atoms are from their places but for a turn.

    Parameters
    ----------
    before, after : numpy.ndarray of shape (n, 3)
        The atoms of a linker in the crystal and in the structure.
    ends : numpy.ndarray of shape (2, 3)
        The two points where it is joined to others in the crystal.

    Returns
    -------
    numpy.ndarray of shape (n, 3)
        Offsets after the best turn about the axis in the structure.
    """
    spread = before - before.mean(axis=0)
    if np.linalg.matrix_rank(spread, tol=_ON_A_LINE) > 1:
        matrix, shift = fit(before, after)
        ends = ends @ matrix + shift
    # Atoms on a line do not tell where the ends are now. It is not far away.
    first, last = ends
    axis = (last - first) / np.linalg.norm(last - first)
    one, other = before - first, after - first
    across = other - np.outer(other @ axis, axis)
    beside = np.cross(axis, other)
    # The turn by an angle t moves the atoms to cos(t) across + sin(t) beside.
    angle = np.arctan2(np.sum(beside * one), np.sum(across * one))
    turned = (
        np.outer(other @ axis, axis)
        + np.cos(angle) * across
        + np.sin(angle) * beside
    )
    offsets: NDArray[np.float64] = turned - one
    return offsets
