"""Lay linkers on the edges of a net, turned to suit both of their ends.

Every linker gets the twist that its joints prefer
(:mod:`pormake.assembly.twist`). Where atoms then overlap elsewhere, linkers are
turned away from each other, as little as possible.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from ase.neighborlist import primitive_neighbor_list
from numpy.typing import ArrayLike, NDArray

from ..blocks.building_block import BuildingBlock
from .choice import SAME_COST, nearly
from .contacts import clash_radii, has_room
from .edge_ends import Blocks, EdgeEnds, Image, Permutations, filled
from .several_bonds import atoms_behind
from .twist import (
    BEND_WEIGHT,
    CLASH_WEIGHT,
    REFERENCE,
    SAME_SIDE,
    TWISTS,
    Groups,
    Tips,
    axis_frame,
    bend,
    coplanar_twist,
    groups_by_slot,
    half_angle,
    hook,
    preferred_twist,
    turning_energy,
)

# If only the bonds of a bent linker have to bend to avoid the last bit of overlap,
# they may cost this much more. It is what one bond costs that is bent by 25
# degrees. Without a limit, a linker would turn to its wrong side for it.
MAX_BEND_FOR_ROOM = 3.0

# The rest of the energy, overlaps included, has to be as low as anywhere for that.
# From there to this much more, the allowance goes down to nothing. A sharp limit
# would let the smallest error decide.
MAX_REST = 0.05

# Step (degrees) of the scan for the best twist.
CLASH_SCAN_STEP = 5
MAX_CLASH_SWEEPS = 5

# The best twist of the scan is refined this often, each time with steps that are
# smaller by this factor, down to 0.001 degrees. If it were left on a grid, an
# error in the last digit could move it by a whole step, and the next linkers
# with it.
N_REFINEMENTS = 6
REFINEMENT = 4

# A linker that was turned by less than this (radians) changes nothing for others.
SAME_TWIST = np.radians(0.01)

# An overlap that costs less is none. It is what two atoms cost that are too close
# by about 0.001 angstrom.
NO_CLASH = 1e-4

# Weight (per square radian) that keeps a linker where it is if all twists nearby
# are the same. With it, a step of the scan has to gain about SAME_COST.
STAY_WEIGHT = 0.1

# A linker is the same after half a turn about its axis if one side is not heavier
# by more than this (angstrom). Rounding errors are smaller, those of files larger.
NO_SIDE = 1e-9


#: Energies at some twists, and the part of them that is due to bent bonds.
type Energies = tuple[NDArray[np.float64], NDArray[np.float64]]
type EnergyFunction = Callable[[NDArray[np.float64]], Energies]

#: Returns the overlap of a linker with others at each of some twists.
type Clash = Callable[[ArrayLike], NDArray[np.float64]]


def stand_up(linker: BuildingBlock) -> BuildingBlock:
    """Return a copy of a linker in a position that its atoms define.

    Its axis runs along x and the plane in which most of it lies has a fixed
    angle about the axis. So it does not matter how the linker lay in its file
    when it is turned in steps.
    """
    along, across = _split(linker)
    weights = linker.atoms.numbers / max(linker.atoms.numbers.sum(), 1)
    spread, side = weights @ across**2, _heavier_side(linker)
    turn = 0.0
    if abs(spread) > SAME_SIDE:
        turn = -half_angle(spread)
        if (side * np.exp(1j * turn)).real < -NO_SIDE:
            turn += np.pi
    elif abs(side) > SAME_SIDE:
        turn = -np.angle(side)
    across = across * np.exp(1j * turn)

    linker = linker.copy()
    linker.atoms.positions = np.column_stack(
        [along, across.real, across.imag]
    ) @ axis_frame([1, 0, 0])
    return linker


def _split(
    linker: BuildingBlock,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Return how far atoms are along the axis of a linker, and across it.

    The second number is complex, for the last two vectors of its frame.
    """
    first, second = linker.connection_points
    body = linker.atoms.positions - linker.centroid
    along, right, up = (body @ axis_frame(second - first).T).T
    return along, right + 1j * up


def _heavier_side(linker: BuildingBlock) -> complex:
    """Return in which direction most of a linker lies next to its axis.

    The complex number is zero if both sides are alike.
    """
    along, across = _split(linker)
    numbers = linker.atoms.numbers
    # Atoms count more towards the second end, or else a linker with the same
    # group on either side would have none.
    weights = numbers * (1 + along / max(np.ptp(along), 1e-6))
    side: complex = weights @ across / max(numbers.sum(), 1)
    return side


@dataclass(frozen=True, slots=True)
class Rod:
    """A linker mounted on its axis, free to turn about it.

    Attributes
    ----------
    slot : int
        Edge slot of the linker.
    is_straight : bool
        Whether all its atoms lie on the axis, so that turning it does nothing.
    center : numpy.ndarray of shape (3,)
        Midpoint of the edge.
    frame : numpy.ndarray of shape (3, 3)
        Axis of the edge and two directions across it, as rows.
    body : numpy.ndarray of shape (n, 3)
        Atoms of the untwisted linker relative to ``center``, in ``frame``.
    joints : tuple
        For both ends the :class:`Tips` of the node and of the untwisted
        linker.
    bonds : list of tuple of numpy.ndarray
        For both ends the directions, in ``frame``, in which the bond leaves
        the node and the untwisted linker. Ends that only touch have none.
    adjacent : list of tuple
        A linker atom, a node slot, the lattice translation of the node and
        one of its atoms, for all pairs of atoms at most two bonds apart.
        Their distance says nothing.
    side : complex
        Where most of the untwisted linker lies next to its axis, along the
        last two vectors of ``frame``.
    """

    slot: int
    is_straight: bool
    center: NDArray[np.float64]
    frame: NDArray[np.float64]
    body: NDArray[np.float64]
    joints: tuple[tuple[Tips, Tips], ...]
    bonds: list[tuple[NDArray[np.float64], NDArray[np.float64]]]
    adjacent: list[tuple[int, int, Image, int]]
    side: complex

    def positions(self, twist: float) -> NDArray[np.float64]:
        """Return the atoms after turning the linker by an angle (radians)."""
        cos, sin = np.cos(twist), np.sin(twist)
        turn = np.array([[1, 0, 0], [0, cos, sin], [0, -sin, cos]])
        atoms: NDArray[np.float64] = self.center + self.body @ turn @ self.frame
        return atoms

    def energies(self, twists: ArrayLike) -> Energies:
        """Return the energy of both joints for an array of angles.

        The second array is the part of it that is due to bent bonds.
        """
        return self.energy_function()(np.asarray(twists))

    def energy_function(self) -> EnergyFunction:
        """Return a function that does the same as :meth:`energies`.

        It is faster if the linker is turned more than once.
        """
        joints = [turning_energy(*joint) for joint in self.joints]
        # The bonds of a bent linker leave it at an angle to the axis, and only
        # one twist continues those of the nodes.
        bonds = [
            (
                linker[0] * node[0],
                complex(*linker[1:]) * complex(*node[1:]).conjugate(),
            )
            for node, linker in self.bonds
        ]

        def energies(twists: NDArray[np.float64]) -> Energies:
            """Return the energies at each twist."""
            turns = np.exp(1j * twists)
            bends = np.zeros(len(turns))
            for along, across in bonds:
                bends += BEND_WEIGHT * bend(along + (across * turns).real) ** 2
            total = bends + sum(joint(twists) for joint in joints)
            return total, bends

        return energies

    def best_twist(self) -> float:
        """Return the twist of lowest energy.

        Twists to both sides are often equally good. If the bonds are bent
        less on one side, it is taken, and otherwise the one that
        turns away from the plane of the first node in the same sense for
        all parallel linkers. They also turn the same side to ``REFERENCE``,
        however they lie in their files.
        """
        starts = [coplanar_twist(*joint) for joint in self.joints]
        start = next((twist for twist in starts if twist is not None), None)
        if start is None:
            start = -np.angle(self.side) if abs(self.side) > SAME_SIDE else 0
        elif (self.side * np.exp(1j * start)).real < -SAME_SIDE:
            # A plane is the same after half a turn, but the linker need not
            # be.
            start += np.pi
        sense = 1 if self.frame[0] @ REFERENCE > 0 else -1
        twists = start + sense * TWISTS
        return start + sense * preferred_twist(*self.energies(twists))


def lay_linkers(
    edges: Sequence[EdgeEnds],
    cell: NDArray[np.float64],
    bbs: Blocks,
    permutations: Permutations,
    groups: Sequence[Groups | None] | None = None,
) -> dict[int, BuildingBlock]:
    """Lay linkers between placed nodes and turn them to fit in.

    Every linker gets the twist that suits the groups it is bonded to best,
    see :func:`joint_energy`. Only if atoms then overlap elsewhere is it
    turned further, as little as is needed to avoid that.

    Parameters
    ----------
    edges : list of EdgeEnds
        Ends of all edge slots.
    cell : numpy.ndarray of shape (3, 3)
        Unit cell of the framework.
    bbs : list of BuildingBlock or None
        Placed blocks in the node slots, linkers in the edge slots.
    permutations : list
        Connection-point permutations by slot.
    groups : list of Groups or None, optional
        The groups of ``bbs`` if they are known.

    Returns
    -------
    dict
        Maps every edge slot with a linker to its placed copy.
    """
    if groups is None:
        groups = groups_by_slot(bbs)
    rods = mount(edges, cell, bbs, groups, permutations)
    twists = _avoid_clashes(rods, cell, bbs)

    laid = {}
    for rod, twist in zip(rods, twists, strict=True):
        laid[rod.slot] = filled(bbs, rod.slot).copy()
        laid[rod.slot].atoms.set_positions(rod.positions(twist))
    return laid


@dataclass(frozen=True, slots=True)
class _Lying:
    """A linker in the frame of its own axis, whatever edge it is laid on.

    Attributes
    ----------
    body : numpy.ndarray of shape (n, 3)
        Its atoms relative to the middle between its ends.
    tips : list of Tips
        For both ends.
    backs : list of numpy.ndarray or None
        For both ends the direction of the bond, if there is one.
    side : complex
        See :class:`Rod`.
    """

    body: NDArray[np.float64]
    tips: list[Tips]
    backs: list[NDArray[np.float64] | None]
    side: complex


def _lie(
    linker: BuildingBlock, own: Groups, order: NDArray[np.int64]
) -> _Lying:
    """Return a linker in the frame of its axis, from one end to the other."""
    first, second = linker.connection_points[order]
    frame = axis_frame(second - first)
    backs = [hook(linker, own, point)[1] for point in order]
    return _Lying(
        body=(linker.atoms.positions - linker.centroid) @ frame.T,
        tips=[
            own.tips(point, frame, side)
            for point, side in zip(order, (-1, 1), strict=True)
        ],
        backs=[None if back is None else frame @ back for back in backs],
        side=_heavier_side(linker),
    )


def mount(
    edges: Iterable[EdgeEnds],
    cell: NDArray[np.float64],
    bbs: Blocks,
    groups: Sequence[Groups | None],
    permutations: Permutations,
) -> list[Rod]:
    """Return the linkers of edges, ready to be turned about their axes.

    The arguments are those of :func:`lay_linkers`. Empty edges are left out.
    """
    # Many edges have the same linker.
    known: dict[tuple[int, ...], _Lying] = {}
    rods = []
    for edge in edges:
        if (linker := bbs[edge.slot]) is None:
            continue
        own, order = (
            filled(groups, edge.slot),
            np.asarray(permutations[edge.slot]),
        )
        key = id(linker), *order.tolist()
        if key not in known:
            known[key] = _lie(linker, own, order)
        rods.append(_mount(edge, cell, bbs, groups, permutations, known[key]))
    return rods


def _mount(
    edge: EdgeEnds,
    cell: NDArray[np.float64],
    bbs: Blocks,
    groups: Sequence[Groups | None],
    permutations: Permutations,
    lying: _Lying,
) -> Rod:
    """Return the linker of one edge."""
    own = filled(groups, edge.slot)
    ends = edge.points(permutations)
    start, stop = (
        filled(bbs, node).connection_points[point] for node, point in ends
    )
    stop = stop + np.array(edge.image) @ cell

    joints, bonds, adjacent = [], [], []
    frame = axis_frame(stop - start)
    for (node, point), image, side, own_point, tips, back in zip(
        ends,
        ((0, 0, 0), edge.image),
        (1, -1),
        np.asarray(permutations[edge.slot]),
        lying.tips,
        lying.backs,
        strict=True,
    ):
        there = filled(groups, node)
        joints.append((there.tips(point, frame, side), tips))
        atom, own_atom = there.attached[point], own.attached[own_point]
        if atom < 0 or own_atom < 0:
            continue
        _, out = hook(filled(bbs, node), there, point)
        if out is not None and back is not None:
            bonds.append((frame @ out, back))
        for a in atoms_behind(filled(bbs, node), point, atom):
            for b in atoms_behind(filled(bbs, edge.slot), own_point, own_atom):
                near = (a, *there.bonded[a])
                adjacent += [(b, node, image, k) for k in near]
                adjacent += [(k, node, image, a) for k in own.bonded[b]]

    return Rod(
        slot=edge.slot,
        is_straight=own.is_straight,
        center=(start + stop) / 2,
        frame=frame,
        body=lying.body,
        joints=tuple(joints),
        bonds=bonds,
        adjacent=adjacent,
        side=lying.side,
    )


@dataclass(frozen=True, slots=True)
class Crowd:
    """The real atoms of all placed blocks that have any, one after the other.

    Attributes
    ----------
    rows : dict
        Maps the slot of a block to the slice of the arrays with its atoms.
    atoms : dict
        Maps the slot to the indices that these atoms have in the block.
    radii : numpy.ndarray of shape (n,)
        See :func:`~pormake.assembly.contacts.clash_radii`.
    positions : numpy.ndarray of shape (n, 3)
        Where the atoms currently are.
    """

    rows: dict[int, slice]
    atoms: dict[int, NDArray[np.int64]]
    radii: NDArray[np.float64]
    positions: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Surroundings:
    """The atoms that a linker might touch in the course of a turn.

    Attributes
    ----------
    slots : set of int
        The blocks they belong to.
    rows : numpy.ndarray of int, shape (n,)
        Their places in the :class:`Crowd`.
    shifts : numpy.ndarray of shape (n, 3)
        Lattice translations (angstrom) of the copies that are close.
    bonded : numpy.ndarray of int, shape (2, m)
        Pairs of atoms that are at most two bonds apart: places among the
        real atoms of the linker and in ``rows``.
    """

    slots: set[int]
    rows: NDArray[np.int64]
    shifts: NDArray[np.float64]
    bonded: NDArray[np.int64]


def _avoid_clashes(
    rods: Sequence[Rod], cell: NDArray[np.float64], bbs: Blocks
) -> list[float]:
    """Return a twist for every linker that keeps its atoms clear of others.

    Linkers start with the best twist for their joints. Those that overlap
    with a node or another linker are turned one by one, until nothing
    improves any more. Twists without any overlap are preferred as long as
    only bonds have to bend for them, and not too much. In a cell without room
    all linkers stay as they are, since everything overlaps there.
    """
    twists = [0.0 if rod.is_straight else rod.best_twist() for rod in rods]
    turnable = [n for n, rod in enumerate(rods) if not rod.is_straight]
    crowd = gather_crowd(rods, twists, bbs)
    if not turnable or not has_room(len(crowd.radii), cell):
        return twists
    surroundings = find_surroundings(rods, crowd, cell)
    turnable = [n for n in turnable if surroundings[n] is not None]

    scan = np.radians(np.arange(0, 360, CLASH_SCAN_STEP))
    starts = list(twists)
    known = {}

    # A linker only needs another look after one beside it was turned.
    can_turn = {rods[n].slot for n in turnable}
    unsettled = set(can_turn)
    for _ in range(MAX_CLASH_SWEEPS):
        for n in turnable:
            rod = rods[n]
            if rod.slot not in unsettled:
                continue
            unsettled.remove(rod.slot)
            around = filled(surroundings, n)
            clash = _clash_function(rod, crowd, around)
            now = float(CLASH_WEIGHT * clash(twists[n]))
            if now <= NO_CLASH:
                continue
            if n not in known:
                rate = rod.energy_function()
                known[n] = rate, *rate(starts[n] + scan)
            before = twists[n]
            twists[n] = _turn_away(
                clash, before, now, starts[n] + scan, *known[n]
            )
            crowd.positions[crowd.rows[rod.slot]] = rod.positions(twists[n])[
                crowd.atoms[rod.slot]
            ]
            if abs(twists[n] - before) > SAME_TWIST:
                unsettled |= can_turn & around.slots
        if not unsettled:
            break
    return twists


def _turn_away(
    clash: Clash,
    twist: float,
    now: float,
    tried: NDArray[np.float64],
    energies_at: EnergyFunction,
    energies: NDArray[np.float64],
    bends: NDArray[np.float64],
) -> float:
    """Find the twist at which a linker has the most room.

    Parameters
    ----------
    clash : callable
        Result of :func:`_clash_function`.
    twist, now : float
        Its present twist, and what the overlap there costs.
    tried : numpy.ndarray of shape (n,)
        Twists in equal steps over a full turn.
    energies_at : callable
        Result of :meth:`Rod.energy_function`.
    energies, bends : numpy.ndarray of shape (n,)
        What it returns for ``tried``.

    Returns
    -------
    float
        The best twist. It is the bottom of the valley in which the linker is now,
        unless another one is clearly better.
    """
    clashes = CLASH_WEIGHT * clash(tried)
    others = energies - bends + clashes
    least = others.min()
    # Where atoms overlap at every twist, bending bonds does not help.
    left = np.min(clashes + others - least) / MAX_REST
    allowance = MAX_BEND_FOR_ROOM * max(1.0 - left, 0.0)

    def rate(
        energies: NDArray[np.float64],
        bends: NDArray[np.float64],
        clashes: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the costs of some twists."""
        rest = (energies - bends + clashes - least) / MAX_REST
        costs: NDArray[np.float64] = (
            energies + clashes + allowance * np.clip(rest, 0.0, 1.0)
        )
        return costs

    def rate_at(twists: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the costs of an array of twists."""
        return rate(*energies_at(twists), CLASH_WEIGHT * clash(twists))

    costs = rate(energies, bends, clashes)
    lowest = costs.min()
    # The less atoms overlap, the less reason there is to go elsewhere.
    pressure = min((now - NO_CLASH) / MAX_REST, 1.0)
    gain = pressure * (rate_at(np.array([twist]))[0] - lowest)
    found = twist
    if lowest + gain > nearly(lowest):
        ring = np.concatenate([costs[-1:], costs, costs[:1]])
        found = tried[_first_valley(ring, SAME_COST)]

    # The bottom of a valley moves by as little as the atoms do, but the best
    # twist of a scan jumps from one to the next.
    size = np.radians(CLASH_SCAN_STEP)
    ends = np.full(1, np.inf)
    for _ in range(N_REFINEMENTS):
        size /= REFINEMENT
        steps = size * np.arange(-REFINEMENT, REFINEMENT + 1)
        # Where there is no valley, the twist stays as it is.
        costs = rate_at(found + steps) + STAY_WEIGHT * steps**2
        found += steps[_first_valley(np.concatenate([ends, costs, ends]))]
    return found


def _first_valley(costs: NDArray[np.float64], same: float = 0.0) -> int:
    """Return the index of the first valley that is as deep as any other.

    If a linker can turn to either side of an atom, both valleys are the same but
    for rounding errors, which must not decide.

    Parameters
    ----------
    costs : numpy.ndarray of shape (n + 2,)
        The costs, with one neighbor at either end that cannot be chosen and is
        not counted.
    same : float, optional
        A cost may be higher than the next one by this much. Where everything is
        the same, the first one counts.
    """
    inner = costs[1:-1]
    is_valley = inner <= np.minimum(costs[:-2], costs[2:]) + same
    return int(np.argmax(is_valley & (inner <= nearly(inner.min()))))


def gather_crowd(
    rods: Sequence[Rod], twists: Sequence[float], bbs: Blocks
) -> Crowd:
    """Return the real atoms of all blocks with linkers at given twists."""
    placed = {
        rod.slot: rod.positions(twist)
        for rod, twist in zip(rods, twists, strict=True)
    }
    rows, atoms, radii, positions = {}, {}, [], []
    n_atoms = 0
    for slot, bb in enumerate(bbs):
        if bb is not None:
            real = np.flatnonzero(bb.atoms.numbers)
            if not real.size:
                continue
            rows[slot] = slice(n_atoms, n_atoms + len(real))
            n_atoms += len(real)
            atoms[slot] = real
            radii.append(clash_radii(bb.atoms.numbers[real]))
            positions.append(placed.get(slot, bb.atoms.positions)[real])
    return Crowd(rows, atoms, np.concatenate(radii), np.concatenate(positions))


def find_surroundings(
    rods: Sequence[Rod],
    crowd: Crowd,
    cell: NDArray[np.float64],
    with_own_images: bool = False,
) -> list[Surroundings | None]:
    """Return the :class:`Surroundings` of every rod, or None without any.

    The periodic images of the rod itself turn along with it. They are only
    listed if the caller can deal with that.
    """
    centers = {
        slot: np.mean(crowd.positions[rows], axis=0)
        for slot, rows in crowd.rows.items()
    }
    # Turning does not move the center of a linker.
    centers |= {rod.slot: rod.center for rod in rods if rod.slot in centers}
    slots = list(centers)
    reaches = [
        np.max(
            np.linalg.norm(crowd.positions[rows] - centers[slot], axis=1)
            + crowd.radii[rows]
        )
        for slot, rows in crowd.rows.items()
    ]
    first, second, shifts = primitive_neighbor_list(
        "ijS", (True,) * 3, cell, np.array(list(centers.values())), reaches
    )
    found: dict[int, list[tuple[int, Image]]] = {slot: [] for slot in slots}
    for i, j, shift in zip(first, second, shifts.tolist(), strict=True):
        if i != j or with_own_images:
            found[slots[i]].append((slots[j], tuple(shift)))
    return [
        _surround(rod, crowd, cell, found[rod.slot])
        if found.get(rod.slot)
        else None
        for rod in rods
    ]


def _surround(
    rod: Rod,
    crowd: Crowd,
    cell: NDArray[np.float64],
    near: list[tuple[int, Image]],
) -> Surroundings:
    """Return the :class:`Surroundings` of a rod.

    ``near`` lists the slot and the lattice translation of all blocks close by.
    """
    shifts = np.array([shift for _, shift in near]) @ cell
    sizes = [len(crowd.atoms[slot]) for slot, _ in near]
    starts = dict(zip(near, np.cumsum([0, *sizes]).tolist(), strict=False))
    own_atoms = crowd.atoms[rod.slot].tolist()
    bonded = [
        (own_atoms.index(own), starts[node, image] + int(place))
        for own, node, image, atom in rod.adjacent
        if own in own_atoms and (node, image) in starts
        for place in np.flatnonzero(crowd.atoms[node] == atom)
    ]
    rows = np.arange(len(crowd.radii))
    return Surroundings(
        {slot for slot, _ in near},
        np.concatenate([rows[crowd.rows[slot]] for slot, _ in near]),
        np.repeat(shifts, sizes, axis=0),
        np.array(bonded, dtype=int).reshape(-1, 2).T,
    )


def _clash_function(rod: Rod, crowd: Crowd, around: Surroundings) -> Clash:
    """Return a function from twists of a linker to its overlap with others.

    On a full turn, most atoms never come near any other. Only the pairs that
    do are kept, with the terms of their squared distance
    ``base - 2 * (cosine * cos(twist) + sine * sin(twist))``.
    """
    own_radii = crowd.radii[crowd.rows[rod.slot]]
    along, right, up = rod.body[crowd.atoms[rod.slot]].T[:, :, np.newaxis]
    distance = np.hypot(right, up)

    radii = crowd.radii[around.rows]
    others = crowd.positions[around.rows] + around.shifts - rod.center
    other_along, other_right, other_up = (others @ rod.frame.T).T
    other_distance = np.hypot(other_right, other_up)
    # Most atoms are outside of the cylinder in which the linker turns.
    reach = own_radii.max() + radii
    inside = (
        (other_along > along.min() - reach)
        & (other_along < along.max() + reach)
        & (other_distance < distance.max() + reach)
    )
    radii, other_distance = radii[inside], other_distance[inside]
    other_along = other_along[inside]
    other_right, other_up = other_right[inside], other_up[inside]

    limits = own_radii[:, np.newaxis] + radii
    apart = (along - other_along) ** 2
    close = apart + (distance - other_distance) ** 2 < limits**2
    own, other = around.bonded[:, inside[around.bonded[1]]]
    close[own, (np.cumsum(inside) - 1)[other]] = False

    limits = limits[close]
    base = (apart + distance**2 + other_distance**2)[close]
    cosine = (right * other_right + up * other_up)[close]
    sine = (right * other_up - up * other_right)[close]

    def clash(twists: ArrayLike) -> NDArray[np.float64]:
        """Return the overlap at each twist."""
        twists = np.asarray(twists)[..., np.newaxis]
        squares = base - 2 * (cosine * np.cos(twists) + sine * np.sin(twists))
        distances = np.sqrt(np.maximum(squares, 0.0))
        return np.sum(np.maximum(1 - distances / limits, 0.0) ** 2, axis=-1)

    return clash
