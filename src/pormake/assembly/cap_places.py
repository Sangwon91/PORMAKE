"""Put caps where a block was bonded to its neighbors."""

import itertools
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from ..blocks.building_block import BuildingBlock
from ..platform.ase_values import symbols_of
from .contacts import clash_radii
from .twist import REFERENCE, connection_normals, unit

# Distances (angstrom) between a connection point and its atom in the blocks of
# the database. Two of them add up to the usual length of a single bond: 1.50
# for C-C, 1.08 for C-H, 0.99 for O-H. Others have their covalent radius.
RADII = {"H": 0.33, "C": 0.75}

# A linker whose connection point is farther from its atom than usual by more than
# this (angstrom) was cut in the middle of a longer bond, one to a metal atom.
LONG_ARM = 0.1

# Step (degrees) in which a cap that is not flat is turned about its bond.
TURN_STEP = 10

# Two turns of a cap are equally good if its atoms are as close to those of the
# old block within this (angstrom).
SAME_MISFIT = 1e-3

# Added to the misfit (angstrom) of a cap that leaves the plane it belongs into. No
# misfit is as large.
OUT_OF_PLANE = 1e3

# Caps have equal room if it differs by less than this.
SAME_ROOM = 1e-6

# Caps are turned again so many times the number of caps until none changes any more.
N_ROUNDS = 5


class _Turned(NamedTuple):
    """A cap at its end in every turn that makes a difference.

    Attributes
    ----------
    positions : numpy.ndarray of shape (n_turns, n_atoms, 3)
    misfits : numpy.ndarray of shape (n_turns,)
        How far the atoms are from those of the block that they replace.
    radii : numpy.ndarray of shape (n_atoms,)
        Half of the smallest distances to other atoms, 0 for connection points.
    """

    positions: NDArray[np.float64]
    misfits: NDArray[np.float64]
    radii: NDArray[np.float64]


def place_caps(
    caps: Sequence[BuildingBlock],
    block: BuildingBlock,
    ends: Sequence[int],
    lattice: NDArray[np.float64],
) -> list[NDArray[np.float64]]:
    """Return the positions of the caps on some ends of a block.

    Each is turned to where its atoms lie closest to those of the block, as their
    place was free. Only if atoms of two caps overlap there, other turns are taken
    that give them room, or as much of it as there is.

    Parameters
    ----------
    caps : list of BuildingBlock
        One for each end.
    block : BuildingBlock
        The block that is missing.
    ends : list of int
        Its connection points.
    lattice : numpy.ndarray of shape (periodicity, 3)
        The vectors along which a rod or sheet repeats with its caps.
    """
    turned = [
        _turn(cap, block, end) for cap, end in zip(caps, ends, strict=True)
    ]
    steps = itertools.product((-1, 0, 1), repeat=len(lattice))
    shifts = np.array([*steps], dtype=float) @ lattice
    rooms = {
        (k, m): _room(turned[k], turned[m], shifts)
        for k, m in itertools.combinations(range(len(turned)), 2)
        if len(turned[k].misfits) > 1 or len(turned[m].misfits) > 1
    }
    rooms |= {(m, k): room.T for (k, m), room in rooms.items()}
    chosen = [_first_of_best(one.misfits) for one in turned]

    def room_beside(k: int, without: int) -> NDArray[np.float64]:
        """Return the room of each turn of a cap beside all others but one."""
        beside = [
            rooms[k, m][:, chosen[m]]
            for m in range(len(turned))
            if m != without and (k, m) in rooms
        ]
        return np.min([np.ones(len(turned[k].misfits)), *beside], axis=0)

    # The two caps that are closest to each other are turned until all have room.
    for _ in range(N_ROUNDS * len(turned)):
        now = {
            pair: room[chosen[pair[0]], chosen[pair[1]]]
            for pair, room in rooms.items()
        }
        k, m = min(
            now, key=lambda pair: (round(now[pair], 6), pair), default=(0, 0)
        )
        if k == m or now[k, m] >= 1:
            break
        room = np.minimum(
            rooms[k, m],
            np.minimum.outer(room_beside(k, m), room_beside(m, k)),
        )
        if room.max() <= now[k, m] + SAME_ROOM:
            break
        misfits = np.add.outer(turned[k].misfits, turned[m].misfits)
        misfits[room < room.max() - SAME_ROOM] = np.inf
        chosen[k], chosen[m] = divmod(_first_of_best(misfits), misfits.shape[1])
    return [
        one.positions[turn] for one, turn in zip(turned, chosen, strict=True)
    ]


def _first_of_best(misfits: NDArray[np.float64]) -> int:
    """Return the first of the turns that fit equally well, counted row by row."""
    return int(np.argmax(misfits <= misfits.min() + SAME_MISFIT))


def _room(
    one: _Turned, other: _Turned, shifts: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return how much room two caps have beside each other, 1 for enough.

    Parameters
    ----------
    one, other : _Turned
    shifts : numpy.ndarray of shape (n_copies, 3)
        Where the other cap is in all periods next to it.

    Returns
    -------
    numpy.ndarray
        One row for each turn of the first cap, one column for each of the other.
    """
    own, real = one.radii > 0, other.radii > 0
    reach = np.add.outer(one.radii[own], other.radii[real])
    room = np.ones((len(one.misfits), len(other.misfits)))
    first = one.positions[:, own].reshape(-1, 3)
    for shift in shifts:
        away = cdist(first, (other.positions[:, real] + shift).reshape(-1, 3))
        away = away.reshape(len(room), len(reach), -1, reach.shape[1])
        room = np.minimum(room, (away / reach[:, None]).min(axis=(1, 3)))
    return room


def _turn(cap: BuildingBlock, block: BuildingBlock, end: int) -> _Turned:
    """Return a cap in all turns on one end of a block.

    The bond fixes the axis of the cap. A flat cap belongs into the plane of a flat
    group, where it can be turned over. It leaves the plane only if it has no room
    there. The frames that the turns are counted from do not depend on rounding.

    Blocks from crystals are cut in the middle of a bond. If that was one to a
    metal atom, the cap has to be farther away as well, or its bond is too short.
    """
    [start], [normal] = _directions(cap), connection_normals(cap)
    target = connection_normals(block)[end]
    frame = _frame(start, normal)
    axis, up, side = _frame(_directions(block)[end], target)
    is_real = cap.atoms.numbers > 0
    old = block.atoms.positions[block.atoms.numbers > 0]
    body = (cap.atoms.positions - cap.connection_points[0]) @ frame.T
    if (more := _extra_arm(block, end)) > LONG_ARM:
        body[:, 0] += more

    is_flat = normal.any() and target.any()
    n_turns = 1 if np.count_nonzero(is_real) == 1 else 360 // TURN_STEP
    placed, misfits = [], []
    for degrees in range(0, n_turns * TURN_STEP, TURN_STEP):
        angle = np.radians(degrees)
        turned = [
            axis,
            np.cos(angle) * up + np.sin(angle) * side,
            np.cos(angle) * side - np.sin(angle) * up,
        ]
        placed.append(block.connection_points[end] + body @ turned)
        distances = cdist(placed[-1][is_real], old)
        misfits.append(np.sqrt(np.mean(distances.min(axis=1) ** 2)))
        if is_flat and degrees % 180:
            misfits[-1] += OUT_OF_PLANE
    return _Turned(
        np.array(placed),
        np.array(misfits),
        np.where(is_real, clash_radii(cap.atoms.numbers), 0.0),
    )


def _extra_arm(block: BuildingBlock, end: int) -> float:
    """Return how much farther than usual a connection point is from its atom."""
    anchor = block.anchors[end]
    if anchor < 0:
        return 0.0
    arm = np.linalg.norm(
        block.atoms.positions[anchor] - block.connection_points[end]
    )
    return float(arm) - usual_radius(symbols_of(block.atoms)[anchor])


def usual_radius(symbol: str) -> float:
    """Return the distance of an atom from its connection point in the database."""
    return RADII.get(symbol, float(covalent_radii[atomic_numbers[symbol]]))


def _directions(block: BuildingBlock) -> NDArray[np.float64]:
    """Return the direction from every connection point into the block."""
    anchors = block.anchors[:, np.newaxis]
    points = block.connection_points
    inner = np.where(
        anchors >= 0, block.atoms.positions[anchors[:, 0]], block.centroid
    )
    return unit(inner - points)


def _frame(
    direction: NDArray[np.float64], normal: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return a right-handed frame, as rows, that starts with a direction.

    The second row is as close to ``normal`` as possible, or to its opposite: a
    plane has no front, and the sign that comes with it is one of rounding. If
    the normal is parallel to the direction, or zero, an axis takes its place.
    """
    normal = normal - (normal @ direction) * direction
    if np.linalg.norm(normal) < 0.5:
        normal = np.eye(3)[np.argmin(np.abs(direction).round(6))]
        normal = normal - (normal @ direction) * direction
    normal = unit(normal)
    if normal @ REFERENCE < 0:
        normal = -normal
    return np.array([direction, normal, np.cross(direction, normal)])
