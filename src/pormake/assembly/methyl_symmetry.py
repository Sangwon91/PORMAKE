"""Turn methyl groups together, so that a structure keeps its symmetry.

If each methyl group turns to where its hydrogen atoms have room, equivalent
groups come out different, and the structure has no symmetry left. This module
starts from the operations that map all other atoms onto each other. Under a
group of them, the turn of one methyl group determines those of all its images,
so only one angle for each set of equivalent groups is left to choose.

A methyl group has a threefold axis and mirror planes along it, but no twofold
axis. If it lies on one, the operations with such axes have to go. What remains
are the subgroups, which are tried one after the other from the largest to
smaller ones. The first is taken in which atoms overlap no more than if every
group turned as it likes.

Angles are measured from a direction that the other atoms of the block give, and
never from the hydrogen atoms, since how these are drawn means nothing.
"""

import heapq
import itertools
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from ase.data import vdw_radii
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..nets.operations import NetGroup, subgroups_of
from ..platform.time_limit import check_time
from .atom_symmetry import PlacedAtoms, atom_kinds
from .choice import SAME_COST, nearly
from .contacts import CLASH_FRACTION, clash_radii, touching_pairs
from .edge_ends import Blocks, filled
from .joint_symmetry import _subset_elements
from .methyl import gather_methyls, moved_blocks
from .twist import CLASH_WEIGHT

# Angles (degrees) between the turns that are compared. Mirror planes ask for
# multiples of 30.
STEP = 5
N_STATES = 120 // STEP
# Then every set of groups that may turn freely tries these smaller turns. The
# first of equally good ones is taken, so they begin with none.
SMALL_STEPS = np.array([0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0])
# Where the opposite of each is.
OPPOSITE = np.array([0, 2, 1, 4, 3, 6, 5])
# Hydrogen atoms keep this much more distance than the least that is no overlap,
# as a fraction of the van der Waals distance. Otherwise many would lie right at
# the limit, and rounding would decide whether they overlap.
MARGIN = 0.005
# How much more an overlap counts with atoms of other blocks than within a block,
# which is not part of the closest contact that the user sees.
OTHER_BLOCK_WEIGHT = 4.0
# Where nothing overlaps, atoms still repel each other, with the inverse
# twelfth power of the distance. This is the weight against overlaps.
REPULSION_WEIGHT = 0.01
# Closest contacts that differ by no more than this are equally good.
SAME_CONTACT = 0.002

# How many groups of operations are tried at most.
MAX_GROUPS = 100
# With more operations times methyl groups, all copies in the smallest cell turn
# alike, to save memory.
MAX_IMAGES = 1_000_000
# If more sets of groups than this can turn, not every turn of the first is
# tried as the start of a search.
MAX_THOROUGH = 30
MAX_SWEEPS = 20
# Pairs that are rated at once, to save memory.
CHUNK = 256

# Atoms closer to the axis of a group than this (angstrom) give no direction, and
# others count less by a factor of e for every so many angstrom.
MIN_ARM = 0.3
FADING = 0.3
# The directions of the atoms around an axis may cancel each other to this
# fraction and still give one.
MIN_DIRECTION = 0.05
# In radians.
ODD_ANGLE = 0.271828
# Three hydrogen atoms seen along the axis are 120 degrees apart. If they are off by
# more than this, they are no methyl group, whatever else they are.
MAX_UNEVEN = 30.0
HYDROGEN = vdw_radii[1]


#: Takes states, hands and turns, and returns the states of the images.
type _Move = Callable[
    [NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]],
    NDArray[np.int64],
]


class _Groups(NamedTuple):
    """Methyl groups as perfect threefold rotors.

    Attributes
    ----------
    centers, axes : numpy.ndarray of shape (m, 3)
        Carbon atoms, and unit vectors that lead to them.
    starts : numpy.ndarray of shape (m, 3)
        The direction across the axis in which a hydrogen atom lies at 0
        degrees. Zero where the block does not give one.
    along, across : numpy.ndarray of shape (m,)
        How far the hydrogen atoms are from the carbon atom in the direction of
        the axis, and from the axis.
    """

    centers: NDArray[np.float64]
    axes: NDArray[np.float64]
    starts: NDArray[np.float64]
    along: NDArray[np.float64]
    across: NDArray[np.float64]

    def subset(self, rows: NDArray[np.int64]) -> "_Groups":
        """Return some of the groups."""
        return _Groups(*(values[rows] for values in self))

    @property
    def sides(self) -> NDArray[np.float64]:
        """The direction of a hydrogen atom at 90 degrees."""
        return np.cross(self.axes, self.starts)

    def hydrogen(self, angles: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the hydrogen atoms at some angles.

        Parameters
        ----------
        angles : numpy.ndarray of shape (m, k)
            In degrees, for each group.

        Returns
        -------
        numpy.ndarray of shape (m, k, 3, 3)
        """
        turns = np.radians(angles[..., None] + np.array([0.0, 120.0, 240.0]))
        arms = np.einsum("mkh,mi->mkhi", np.cos(turns), self.starts)
        arms += np.einsum("mkh,mi->mkhi", np.sin(turns), self.sides)
        arms *= self.across[:, None, None, None]
        tops = self.centers + self.along[:, None] * self.axes
        hydrogen: NDArray[np.float64] = tops[:, None, None] + arms
        return hydrogen


class _Images(NamedTuple):
    """What the operations of a group do to methyl groups.

    Attributes
    ----------
    groups : numpy.ndarray of int, shape (g, m)
        The methyl group that each one is mapped to.
    hands : numpy.ndarray of shape (g,)
        -1 for operations that turn a left hand into a right one, else 1.
    turns : numpy.ndarray of shape (g, m)
        A group at angle ``a`` is mapped to one at angle ``hand * a + turn``.
    """

    groups: NDArray[np.integer]
    hands: NDArray[np.float64]
    turns: NDArray[np.float64]

    def subset(self, members: NDArray[np.int64]) -> "_Images":
        """Return the images under some of the operations."""
        return _Images(
            self.groups[members], self.hands[members], self.turns[members]
        )


class _StillAtoms(NamedTuple):
    """Atoms that do not turn next to methyl groups.

    Attributes
    ----------
    groups : numpy.ndarray of int, shape (q,)
        The number of the methyl group.
    positions : numpy.ndarray of shape (q, 3)
        Where the atom is.
    radii : numpy.ndarray of shape (q,)
        Its radius.
    away : numpy.ndarray of bool, shape (q,)
        Whether it belongs to another block.
    """

    groups: NDArray[np.int64]
    positions: NDArray[np.float64]
    radii: NDArray[np.float64]
    away: NDArray[np.bool_]


class _GroupPairs(NamedTuple):
    """Methyl groups next to each other.

    Attributes
    ----------
    first, second : numpy.ndarray of int, shape (p,)
        Their numbers.
    shifts : numpy.ndarray of shape (p, 3)
        How far the second one is shifted from where it is listed.
    away : numpy.ndarray of bool, shape (p,)
        Whether they belong to different blocks.
    """

    first: NDArray[np.int64]
    second: NDArray[np.int64]
    shifts: NDArray[np.float64]
    away: NDArray[np.bool_]


class _Neighbors(NamedTuple):
    """What the hydrogen atoms of methyl groups may touch.

    Attributes
    ----------
    others : _StillAtoms
    pairs : _GroupPairs
    weight : float
        How much a pair counts, less than 1 if it is listed more than once.
    """

    others: _StillAtoms
    pairs: _GroupPairs
    weight: float = 1.0

    def reduced(
        self,
        own: NDArray[np.int64],
        copied: NDArray[np.int64],
        centers: NDArray[np.float64],
    ) -> "_Neighbors":
        """Return the same for a smaller cell.

        Parameters
        ----------
        own : numpy.ndarray of int
            The groups in it.
        copied : numpy.ndarray of int, shape (m,)
            Which of these each group is a copy of.
        centers : numpy.ndarray of shape (m, 3)
            Where the groups are.
        """
        is_own = np.zeros(len(copied), dtype=bool)
        is_own[own] = True
        number, positions, radii, away = self.others
        rows = is_own[number]
        others = _StillAtoms(
            copied[number[rows]], positions[rows], radii[rows], away[rows]
        )
        first, second, shifts, away = self.pairs
        # Each group of the smaller cell needs all of its neighbors.
        first, second = np.append(first, second), np.append(second, first)
        shifts, away = np.vstack([shifts, -shifts]), np.tile(away, 2)
        rows = is_own[first]
        first, second = first[rows], second[rows]
        shifts = shifts[rows] + centers[second] - centers[own[copied[second]]]
        pairs = _GroupPairs(copied[first], copied[second], shifts, away[rows])
        return _Neighbors(others, pairs, 0.5 * self.weight)


class _Ratings(NamedTuple):
    """What the states of single groups and of pairs cost.

    The first axis of both tables has three entries: the energy, how much atoms
    overlap, and the closest contact with another block.

    Attributes
    ----------
    own : numpy.ndarray of shape (3, m, k)
        For each group with the atoms that do not turn.
    first, second : numpy.ndarray of int, shape (p,)
        Pairs of groups that may touch.
    pairs : numpy.ndarray of shape (3, p, k, k)
        For these.
    """

    own: NDArray[np.float64]
    first: NDArray[np.int64]
    second: NDArray[np.int64]
    pairs: NDArray[np.float64]

    def of(self, states: NDArray[np.int64]) -> tuple[float, float, float]:
        """Return the three numbers for one state of every group."""
        own = self.own[:, np.arange(len(states)), states]
        rows = np.arange(len(self.first))
        pairs = self.pairs[:, rows, states[self.first], states[self.second]]
        return (
            float(own[0].sum() + pairs[0].sum()),
            float(own[1].sum() + pairs[1].sum()),
            float(min(own[2].min(), pairs[2].min(initial=1.0))),
        )


class _Choice(NamedTuple):
    """States of all groups that some operations keep, and what they cost."""

    states: NDArray[np.int64]
    energy: float
    overlap: float
    contact: float


def turn_together(
    bbs: Blocks, cell: NDArray[np.float64]
) -> dict[int, BuildingBlock]:
    """Turn methyl groups so that they follow the symmetry of a structure.

    Their hydrogen atoms also become equal: they get the mean bond length and
    angle that they have in groups of this kind.

    Parameters
    ----------
    bbs : list of BuildingBlock or None
        Placed blocks. They are not modified, and nothing else moves.
    cell : numpy.ndarray of shape (3, 3)
        Unit cell of the structure.

    Returns
    -------
    dict
        Maps the places in the list of all blocks with methyl groups to new
        ones.
    """
    found = gather_methyls(bbs)
    if found is None:
        return {}
    _, starts, positions, numbers = found
    methyls = [m for m in found.groups if _is_threefold(positions, *m[1:])]
    if not methyls:
        return {}
    slots, parents, atoms, light = map(np.array, zip(*methyls, strict=True))
    blocks = {slot: filled(bbs, slot) for slot in starts}
    kinds = _kinds_of_atoms([*blocks.values()])
    owners = np.repeat(
        np.arange(len(starts)), [len(bb.atoms) for bb in blocks.values()]
    )
    turning = np.zeros(len(numbers), dtype=bool)
    turning[light] = True
    solid = np.flatnonzero((numbers > 0) & ~turning)

    axes = positions[atoms] - positions[parents]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    directions = np.empty_like(axes)
    for n, (slot, atom) in enumerate(zip(slots, atoms, strict=True)):
        rows = slice(starts[slot], starts[slot] + len(blocks[slot].atoms))
        others = positions[rows][~turning[rows]]
        directions[n] = _direction(others - positions[atom], axes[n])
    groups = _Groups(
        positions[atoms],
        axes,
        directions,
        *_mean_arms(positions, atoms, light, axes, kinds),
    )
    around = _find_neighbors(
        groups, positions, numbers, cell, solid, atoms, parents, owners
    )
    placed = PlacedAtoms(positions[solid], cell, kinds[solid])
    angles = _follow_symmetry(
        placed, np.searchsorted(solid, atoms), groups, around
    )
    positions[light] = groups.hydrogen(angles[:, None])[:, 0]
    return moved_blocks(bbs, dict.fromkeys(slots.tolist()), starts, positions)


def _follow_symmetry(
    placed: PlacedAtoms,
    atoms: NDArray[np.int64],
    groups: _Groups,
    around: _Neighbors,
) -> NDArray[np.float64]:
    """Return the angles of all groups that keep the most operations.

    The smallest cell comes first. It is quick, and has operations that a
    larger one may not have, such as the threefold axes of a cube in a cell
    that is twice as long. But the groups may need more room than they have if
    all copies are to turn alike.

    Parameters
    ----------
    placed : PlacedAtoms
        All atoms that do not turn.
    atoms : numpy.ndarray of int, shape (m,)
        The numbers of the carbon atoms among them.
    groups : _Groups
    around : _Neighbors

    Returns
    -------
    numpy.ndarray of shape (m,)
    """
    cell, first = placed.primitive()
    kept = np.flatnonzero(first == np.arange(len(first)))
    n_cells = len(first) // len(kept)
    # The groups in the smallest cell, and which of these each group copies.
    own = np.flatnonzero(first[atoms] == atoms)
    copied = np.searchsorted(atoms[own], first[atoms])
    if n_cells > 1:
        smallest = PlacedAtoms(
            (placed.x @ placed.cell)[kept], cell, placed.kinds[kept]
        )
        group = smallest.symmetry(np.searchsorted(kept, atoms[own]))
        found = _turn_by(
            group,
            smallest,
            groups.subset(own),
            around.reduced(own, copied, groups.centers),
        )
        starts = found.starts[copied]
        angles = found.angles[copied] + _angles_from(groups, starts)
        if found.order == group.order and found.overlap <= SAME_COST:
            return angles
    group = placed.symmetry(atoms)
    if n_cells > 1 and group.order * len(atoms) > MAX_IMAGES:
        return angles
    whole = _turn_by(group, placed, groups, around)
    if n_cells > 1:
        order, energy, overlap = (
            n_cells * value
            for value in (found.order, found.energy, found.overlap)
        )
        # More operations, fewer different atoms, less energy.
        gains = order - whole.order, whole.different - found.different
        if overlap <= nearly(whole.overlap) and (
            gains > (0, 0)
            or (gains == (0, 0) and energy <= nearly(whole.energy))
        ):
            return angles
    result: NDArray[np.float64] = whole.angles + _angles_from(
        groups, whole.starts
    )
    return result


class _Turned(NamedTuple):
    """How methyl groups lie, and what that costs.

    Attributes
    ----------
    order : int
        The number of operations that they follow.
    different : int
        The number of atoms that these leave different.
    energy, overlap : float
        See :class:`_Ratings`.
    starts : numpy.ndarray of shape (m, 3)
        The directions from which their angles are measured.
    angles : numpy.ndarray of shape (m,)
        In degrees.
    """

    order: int
    different: int
    energy: float
    overlap: float
    starts: NDArray[np.float64]
    angles: NDArray[np.float64]


def _turn_by(
    group: NetGroup, placed: PlacedAtoms, groups: _Groups, around: _Neighbors
) -> _Turned:
    """Turn methyl groups by the largest possible part of a group.

    Parameters
    ----------
    group : pormake.nets.operations.NetGroup
        What the other atoms allow. Its slots are the methyl groups.
    placed : PlacedAtoms
        These atoms.
    groups : _Groups
    around : _Neighbors

    Returns
    -------
    _Turned
    """
    operations = _cartesian(group, placed.cell)
    groups = groups._replace(
        starts=_complete(groups, group.slot_permutations, operations)
    )
    images = _images_of(groups, group.slot_permutations, operations)
    m = len(groups.axes)
    angles: NDArray[np.float64] = np.tile(
        np.arange(N_STATES) * float(STEP), (m, 1)
    )

    def coarse(
        states: NDArray[np.int64],
        hands: NDArray[np.float64],
        turns: NDArray[np.float64],
    ) -> NDArray[np.int64]:
        """Return the states that operations make of states."""
        moved = np.rint(turns / STEP).astype(int)
        images: NDArray[np.int64] = hands.astype(int) * states + moved
        return images % N_STATES

    fixed = placed.count_fixed(group) + _count_fixed_hydrogen(images)
    members, choice = _best_choice(
        group, images, fixed, _rate(groups, angles, around), coarse
    )
    images = images.subset(members)
    lead, hands, turns = _leaders(images)
    chosen = angles[np.arange(m), choice.states]
    chosen = hands * chosen[lead] + turns

    def fine(
        states: NDArray[np.int64],
        hands: NDArray[np.float64],
        turns: NDArray[np.float64],
    ) -> NDArray[np.int64]:
        """Return the same for small turns."""
        return np.where(hands > 0, states, OPPOSITE[states])

    refined = _choose(
        _rate(groups, chosen[:, None] + SMALL_STEPS, around),
        images,
        fine,
        np.zeros(m, dtype=int),
    )
    # No turn at all is always possible.
    assert refined is not None
    return _Turned(
        len(members),
        _count_different(fixed, members),
        refined.energy,
        refined.overlap,
        groups.starts,
        chosen + SMALL_STEPS[refined.states],
    )


# --- Groups and their images ------------------------------------------------


def _kinds_of_atoms(bbs: Sequence[BuildingBlock]) -> NDArray[np.int64]:
    """Return a number for each atom of all blocks, see :func:`atom_kinds`."""
    keys = [
        (bb.atoms.numbers.tobytes(), np.asarray(bb.bonds).tobytes())
        for bb in bbs
    ]
    different = dict(zip(keys, bbs, strict=True))
    kinds = dict(zip(different, atom_kinds([*different.values()]), strict=True))
    return np.concatenate([kinds[key] for key in keys])


def _cartesian(
    group: NetGroup, cell: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return matrices for row vectors, one for every operation of a group."""
    rotations = np.swapaxes(group.operations.rotations, 1, 2)
    left, _, right = np.linalg.svd(np.linalg.inv(cell) @ rotations @ cell)
    return np.repeat(left @ right, group.n_t, axis=0)


def _least_along(axis: NDArray[np.float64]) -> int:
    """Return the first Cartesian axis that is as far from a vector as any."""
    size = np.abs(axis)
    return int(np.argmax(size <= size.min() + 1e-3))


def _direction(
    offsets: NDArray[np.float64], axis: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return a direction across an axis that the atoms around it give.

    It stays the same if these are turned by 60 degrees or mirrored, as a
    methyl group cannot tell a flat neighbor from its image. So operations
    turn it to where they turn the atoms, but for multiples of 60 degrees.

    Parameters
    ----------
    offsets : numpy.ndarray of shape (n, 3)
        The other atoms of the block, from the carbon atom.
    axis : numpy.ndarray of shape (3,)

    Returns
    -------
    numpy.ndarray of shape (3,)
        Zero if the atoms are all on the axis or as good as round.
    """
    start = np.cross(axis, np.eye(3)[_least_along(axis)])
    start /= np.linalg.norm(start)
    side = np.cross(axis, start)
    arms = offsets @ start + 1j * (offsets @ side)
    far = np.abs(arms) > MIN_ARM
    if not far.any():
        return np.zeros(3)
    distances = np.linalg.norm(offsets[far], axis=1)
    weights = np.exp((distances.min() - distances) / FADING)
    total = np.sum(weights * (arms[far] / np.abs(arms[far])) ** 6)
    if np.abs(total) < MIN_DIRECTION * weights.sum():
        return np.zeros(3)
    # Of the six directions the one next to an odd angle is taken. No symmetry
    # puts two of them equally far from it.
    angle = (np.angle(total * np.exp(-1j * ODD_ANGLE)) + ODD_ANGLE) / 6
    direction: NDArray[np.float64] = (
        np.cos(angle) * start + np.sin(angle) * side
    )
    return direction


def _complete(
    groups: _Groups,
    images: NDArray[np.integer],
    operations: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the directions of all groups, also of those without their own.

    One of several equivalent groups takes the direction of a mirror plane on
    which it lies, or any if there is none, and the others take its images.
    """
    starts, axes = groups.starts.copy(), groups.axes
    first = images.min(axis=0)
    for n in np.flatnonzero(~starts.any(axis=1)).tolist():
        if first[n] < n:
            operation = operations[np.argmax(images[:, first[n]] == n)]
            start = starts[first[n]] @ operation
        else:
            start = np.eye(3)[_least_along(axes[n])]
            for operation in operations[images[:, n] == n]:
                if np.linalg.det(operation) < 0:
                    # The normal of the plane is the one vector that changes
                    # its sign.
                    _, vectors = np.linalg.eigh(operation + operation.T)
                    start = np.cross(axes[n], vectors[:, 0])
                    break
        start = start - (start @ axes[n]) * axes[n]
        starts[n] = start / np.linalg.norm(start)
    return starts


def _angles_from(
    groups: _Groups, starts: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the angles (degrees) of some directions.

    Groups without a direction of their own take these.
    """
    missing = ~groups.starts.any(axis=1)
    groups.starts[missing] = starts[missing]
    angles: NDArray[np.float64] = np.degrees(
        np.arctan2(
            np.einsum("mi,mi->m", starts, groups.sides),
            np.einsum("mi,mi->m", starts, groups.starts),
        )
    )
    return angles


def _is_threefold(
    positions: NDArray[np.float64],
    parent: int,
    atom: int,
    light: NDArray[np.int64],
) -> bool:
    """Return whether hydrogen atoms are evenly spread around an axis."""
    axis = positions[atom] - positions[parent]
    axis /= np.linalg.norm(axis)
    arms = positions[light] - positions[atom]
    arms -= np.outer(arms @ axis, axis)
    lengths = np.linalg.norm(arms, axis=1)
    if lengths.min() < MIN_ARM:
        return False
    cosines = (arms @ arms.T / np.outer(lengths, lengths))[[0, 0, 1], [1, 2, 2]]
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    return bool(np.abs(angles - 120).max() <= MAX_UNEVEN)


def _mean_arms(
    positions: NDArray[np.float64],
    atoms: NDArray[np.int64],
    light: NDArray[np.int64],
    axes: NDArray[np.float64],
    kinds: NDArray[np.int64],
) -> list[NDArray[np.float64]]:
    """Return how far hydrogen atoms are along the axes and from them.

    These are means over all groups of one kind, whose images would not be
    equal otherwise.
    """
    arms = positions[light] - positions[atoms][:, None]
    along = np.einsum("mhi,mi->mh", arms, axes)
    across = np.linalg.norm(arms - along[..., None] * axes[:, None], axis=2)
    _, kind = np.unique(kinds[atoms], return_inverse=True)
    counts = np.bincount(kind)
    return [
        (np.bincount(kind, lengths.mean(axis=1)) / counts)[kind]
        for lengths in (along, across)
    ]


def _images_of(
    groups: _Groups,
    images: NDArray[np.integer],
    operations: NDArray[np.float64],
) -> _Images:
    """Return what operations do to methyl groups, as :class:`_Images`."""
    moved = np.einsum("mi,gij->gmj", groups.starts, operations)
    turns = np.arctan2(
        np.einsum("gmi,gmi->gm", moved, groups.sides[images]),
        np.einsum("gmi,gmi->gm", moved, groups.starts[images]),
    )
    hands = np.sign(np.linalg.det(operations))
    return _Images(images, hands, np.degrees(turns))


def _count_fixed_hydrogen(images: _Images) -> NDArray[np.int64]:
    """Return how many of their hydrogen atoms stay under each operation.

    A mirror plane along the axis of a group holds one of its atoms, and a
    threefold axis none.
    """
    stay = images.groups == np.arange(images.groups.shape[1])
    fixed: NDArray[np.int64] = np.count_nonzero(stay, axis=1)
    # The first operation is the identity.
    fixed[1:][images.hands[1:] > 0] = 0
    fixed[0] *= 3
    return fixed


def _count_different(
    fixed: NDArray[np.int64], members: NDArray[np.int64]
) -> int:
    """Return how many different atoms some operations leave."""
    return round(float(np.mean(fixed[members])))


def _leaders(
    images: _Images,
) -> tuple[NDArray[np.integer], NDArray[np.float64], NDArray[np.float64]]:
    """Return the first image of each methyl group and what leads back.

    Returns
    -------
    lead : numpy.ndarray of int, shape (m,)
        The equivalent group with the lowest number.
    hands, turns : numpy.ndarray of shape (m,)
        Those of an operation that maps this one to the group.
    """
    lead = images.groups.min(axis=0)
    everyone = np.arange(len(lead))
    element = np.argmax(images.groups[:, lead] == everyone, axis=0)
    return lead, images.hands[element], images.turns[element, lead]


# --- Costs ------------------------------------------------------------------


def _find_neighbors(
    groups: _Groups,
    positions: NDArray[np.float64],
    numbers: NDArray[np.int64],
    cell: NDArray[np.float64],
    solid: NDArray[np.int64],
    atoms: NDArray[np.int64],
    parents: NDArray[np.int64],
    owners: NDArray[np.int64],
) -> _Neighbors:
    """Return what the hydrogen atoms of each group may touch.

    Returns
    -------
    _Neighbors
    """
    reach = np.hypot(groups.along, groups.across) + HYDROGEN
    radii = clash_radii(numbers) / CLASH_FRACTION
    number = np.full(len(numbers), -1)
    number[atoms] = np.arange(len(atoms))
    wide = radii.copy()
    wide[atoms] = np.maximum(wide[atoms], reach)
    i, j, _, images = touching_pairs(positions[solid], cell, wide[solid])
    i, j = number[solid[i]], solid[j]
    away = images.any(axis=1)
    counts = (i >= 0) & (away | ((j != parents[i]) & (j != atoms[i])))
    i, j, images, away = i[counts], j[counts], images[counts], away[counts]
    others = _StillAtoms(
        i,
        positions[j] + images @ cell,
        radii[j],
        away | (owners[atoms[i]] != owners[j]),
    )
    i, j, _, images = touching_pairs(groups.centers, cell, reach, once=True)
    away = images.any(axis=1) | (owners[atoms[i]] != owners[atoms[j]])
    return _Neighbors(others, _GroupPairs(i, j, images @ cell, away))


def _rate(
    groups: _Groups, angles: NDArray[np.float64], around: _Neighbors
) -> _Ratings:
    """Rate the methyl groups at some angles each, as :class:`_Ratings`."""
    hydrogen = groups.hydrogen(angles)
    m, k = angles.shape
    number, there, radii, away = around.others
    own = np.zeros((3, m, k))
    own[2] = 1.0
    for start in range(0, len(number), CHUNK * k):
        part = slice(start, start + CHUNK * k)
        steps = hydrogen[number[part]] - there[part, None, None]
        limits = HYDROGEN + radii[part, None, None]
        rated = _costs(steps, limits, away[part, None], (-1,))
        for total, values, add in zip(
            own, rated, (np.add, np.add, np.minimum), strict=True
        ):
            add.at(total, number[part], values)
    first, second, shifts, away = around.pairs
    both = np.empty((3, len(first), k, k))
    for start in range(0, len(first), CHUNK):
        part = slice(start, start + CHUNK)
        steps = hydrogen[first[part]][:, :, None, :, None] - (
            hydrogen[second[part]][:, None, :, None]
            + shifts[part, None, None, None, None]
        )
        both[:, part] = _costs(
            steps, 2 * HYDROGEN, away[part, None, None], (-2, -1)
        )
    both[:2] *= around.weight
    return _Ratings(own, first, second, both)


def _costs(
    steps: NDArray[np.float64],
    limits: NDArray[np.float64] | float,
    away: NDArray[np.bool_],
    axes: tuple[int, ...],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the energy, the overlap and the closest contact of atoms.

    Parameters
    ----------
    steps : numpy.ndarray of shape (..., 3)
        Vectors between the atoms.
    limits : numpy.ndarray or float
        Sums of their van der Waals radii.
    away : numpy.ndarray of bool
        Whether they belong to different blocks. Contacts within a block are
        not reported.
    axes : tuple of int
        The axes to sum over.
    """
    # Atoms in the same place are as bad as they can be.
    ratios = np.sqrt(np.einsum("...i,...i->...", steps, steps)) / limits
    ratios = np.clip(ratios, 0.1, 1.0)
    weights = CLASH_WEIGHT * np.where(away, OTHER_BLOCK_WEIGHT, 1.0)
    overlap, wary = (
        weights * np.sum(np.maximum(1 - ratios / limit, 0.0) ** 2, axis=axes)
        for limit in (CLASH_FRACTION, CLASH_FRACTION + MARGIN)
    )
    repulsion = REPULSION_WEIGHT * np.sum(ratios**-12 - 1, axis=axes)
    contacts = np.where(away, ratios.min(axis=axes), 1.0)
    return wary + repulsion, overlap, contacts


# --- Choice -----------------------------------------------------------------


def _best_choice(
    group: NetGroup,
    images: _Images,
    fixed: NDArray[np.int64],
    ratings: _Ratings,
    move: _Move,
) -> tuple[NDArray[np.int64], _Choice]:
    """Return the largest group of operations that methyl groups can follow.

    Parameters
    ----------
    group : pormake.nets.operations.NetGroup
        All operations.
    images : _Images
        What they do.
    fixed : numpy.ndarray of int, shape (g,)
        How many atoms stay where they are under each of them.
    ratings : _Ratings
    move : callable
        See :func:`_choose`.

    Returns
    -------
    members : numpy.ndarray of int
        The operations.
    choice : _Choice
        The best states. Of several groups of that size, the one counts that
        leaves the fewest atoms different.
    """
    alone: _Choice | None = None
    found: list[tuple[NDArray[np.int64], _Choice]] = []
    size = 0
    count = itertools.count()
    queue = [(-group.order, next(count), group, np.arange(group.order))]
    seen: set[bytes] = set()
    for _ in range(MAX_GROUPS):
        if not queue or -queue[0][0] < size:
            break
        check_time()
        order, _, parent, members = heapq.heappop(queue)
        choice = _choose(ratings, images.subset(members), move)
        if choice is not None:
            if choice.overlap > SAME_COST and alone is None:
                # The groups may need to turn one by one.
                alone = _choose_alone(ratings, images, move, choice.states)
            if (
                alone is None
                or choice.overlap <= SAME_COST
                or order == -1
                or (
                    choice.overlap <= nearly(alone.overlap)
                    and choice.contact
                    >= min(alone.contact, CLASH_FRACTION) - SAME_CONTACT
                )
            ):
                size = -order
                found.append((members, choice))
                continue
        for _, elements, _ in subgroups_of(parent):
            smaller = members[_subset_elements(parent, elements)]
            key = np.sort(smaller).tobytes()
            if key not in seen:
                seen.add(key)
                child = parent.subgroup(np.asarray(elements))
                heapq.heappush(
                    queue, (-child.order, next(count), child, smaller)
                )
    if not found:
        choice = alone or _choose_alone(ratings, images, move)
        return np.zeros(1, dtype=int), choice
    different = [_count_different(fixed, members) for members, _ in found]
    found = [
        one
        for one, n in zip(found, different, strict=True)
        if n == min(different)
    ]
    return found[_first_low(np.array([c.energy for _, c in found]))]


def _choose(
    ratings: _Ratings,
    images: _Images,
    move: _Move,
    start: NDArray[np.int64] | None = None,
) -> _Choice | None:
    """Choose a state for every methyl group so that operations are kept.

    Parameters
    ----------
    ratings : _Ratings
    images : _Images
        What the operations do.
    move : callable
        Takes states, hands and turns, and returns the states of the images.
    start : numpy.ndarray of int, shape (m,), optional
        States to begin with.

    Returns
    -------
    _Choice or None
        None if some group cannot have the symmetry of its place.
    """
    m, k = ratings.own.shape[1:]
    lead, hands, turns = _leaders(images)
    leads, orbit = np.unique(lead, return_inverse=True)
    all_states = np.arange(k)
    stays = images.groups[:, leads] == leads
    kept = move(
        all_states,
        images.hands[:, None, None],
        images.turns[:, leads][..., None],
    )
    allowed = ((kept == all_states) | ~stays[..., None]).all(axis=0)
    if not allowed.any(axis=1).all():
        return None
    # The state of each group for every state of the first one of its set.
    states = move(all_states, hands[:, None], turns[:, None])
    states = np.broadcast_to(states, (m, k))
    problem = _Sets(ratings, orbit, states, allowed)
    chosen = problem.solve(None if start is None else start[leads])
    states = states[np.arange(m), chosen[orbit]]
    return _Choice(states, *ratings.of(states))


def _choose_alone(
    ratings: _Ratings,
    images: _Images,
    move: _Move,
    start: NDArray[np.int64] | None = None,
) -> _Choice:
    """Choose a state for every methyl group without any operation.

    The parameters are those of :func:`_choose`.
    """
    identity = images.subset(np.zeros(1, dtype=int))
    choice = _choose(ratings, identity, move, start)
    # Every group can have the symmetry of the identity.
    assert choice is not None
    return choice


def _first_low(costs: NDArray[np.float64]) -> int:
    """Return the first cost that is as low as any other."""
    return int(np.argmax(costs <= nearly(np.min(costs))))


class _Sets:
    """Choose one state for each set of equivalent methyl groups.

    Parameters
    ----------
    ratings : _Ratings
    orbit : numpy.ndarray of int, shape (m,)
        The number of the set of each group.
    states : numpy.ndarray of int, shape (m, k)
        The state of each group for every state of its set.
    allowed : numpy.ndarray of bool, shape (n, k)
        Which states each set can have.
    """

    def __init__(
        self,
        ratings: _Ratings,
        orbit: NDArray[np.int64],
        states: NDArray[np.int64],
        allowed: NDArray[np.bool_],
    ) -> None:
        """Add up what the states of the sets and of pairs of them cost."""
        n, k = allowed.shape
        self.allowed = allowed
        self.own = np.where(allowed, 0.0, np.inf)
        np.add.at(
            self.own, orbit, np.take_along_axis(ratings.own[0], states, axis=1)
        )
        i, j, energies = ratings.first, ratings.second, ratings.pairs[0]
        same = np.flatnonzero(orbit[i] == orbit[j])
        np.add.at(
            self.own,
            orbit[i[same]],
            energies[same[:, None], states[i[same]], states[j[same]]],
        )
        # Every pair counts for both sets.
        other = np.flatnonzero(orbit[i] != orbit[j])
        i, j, energies = i[other], j[other], energies[other]
        rows = np.arange(len(other))[:, None, None]
        tables = energies[rows, states[i][:, :, None], states[j][:, None]]
        codes = np.append(orbit[i] * n + orbit[j], orbit[j] * n + orbit[i])
        tables = np.concatenate([tables, np.swapaxes(tables, 1, 2)])
        codes, place = np.unique(codes, return_inverse=True)
        sums = np.zeros((len(codes), k, k))
        np.add.at(sums, place, tables)
        self.around: list[list[tuple[int, NDArray[np.float64]]]] = [
            [] for _ in range(n)
        ]
        for code, table in zip(codes.tolist(), sums, strict=True):
            self.around[code // n].append((code % n, table))

    def solve(
        self, start: NDArray[np.int64] | None = None
    ) -> NDArray[np.int64]:
        """Return the best states that are found, one for each set.

        The states are chosen one after the other, each to suit those before,
        and then improved one by one. This is repeated for every state of the
        first set.
        """
        order = self._order()
        states = np.flatnonzero(self.allowed[order[0]])
        if len(order) > MAX_THOROUGH:
            best = np.argsort(self.own[order[0], states], kind="stable")
            states = states[best[:2]]
        tried = [] if start is None else [self._improved(list(start))]
        for state in states.tolist():
            tried.append(self._improved(self._grown(order, state)))
        costs = np.array([self._cost(chosen) for chosen in tried])
        return np.array(tried[_first_low(costs)])

    def _order(self) -> list[int]:
        """Return all sets so that each is next to earlier ones if possible."""
        order: list[int] = []
        waiting: list[int] = []
        left = dict.fromkeys(range(len(self.own)))
        while left:
            one = waiting.pop(0) if waiting else next(iter(left))
            if one in left:
                del left[one]
                order.append(one)
                waiting += [other for other, _ in self.around[one]]
        return order

    def _grown(self, order: list[int], state: int) -> list[int]:
        """Return states that are chosen one after the other."""
        chosen = {order[0]: state}
        for one in order[1:]:
            chosen[one] = _first_low(self._costs(one, chosen))
        return [chosen[one] for one in range(len(order))]

    def _improved(self, chosen: list[int]) -> list[int]:
        """Return states of which no single one can be improved."""
        for _ in range(MAX_SWEEPS):
            before = list(chosen)
            for one in range(len(chosen)):
                costs = self._costs(one, chosen)
                best = _first_low(costs)
                if nearly(costs[best]) < costs[chosen[one]]:
                    chosen[one] = best
            if chosen == before:
                break
        return chosen

    def _costs(
        self, one: int, chosen: list[int] | dict[int, int]
    ) -> NDArray[np.float64]:
        """Return what each state of a set costs next to those of others."""
        costs: NDArray[np.float64] = self.own[one].copy()
        for other, table in self.around[one]:
            if isinstance(chosen, list) or other in chosen:
                costs += table[:, chosen[other]]
        return costs

    def _cost(self, chosen: list[int]) -> float:
        """Return what the states of all sets cost together."""
        total = 0.0
        for one, state in enumerate(chosen):
            total += self.own[one, state] + 0.5 * sum(
                table[state, chosen[other]] for other, table in self.around[one]
            )
        return total
