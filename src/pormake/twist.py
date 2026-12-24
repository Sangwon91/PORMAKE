"""Turn linkers about their axis so that they fit their neighbors.

A linker has two connection points. They fix its axis; the rotation about
that axis, its *twist*, does not move them at all, so no fit of connection
points can decide it. What decides it are the joints between the blocks. The
atoms next to a connection point usually lie in a plane (a carboxylate, the
edge of an aromatic ring), and two such groups joined by a single bond prefer
to be coplanar, because that keeps them conjugated.

Twists are handled as complex numbers. A plane containing the axis of a joint
is described by the angle ``t`` of its normal about that axis. A plane has no
front or back, so ``t`` and ``t`` + 180 degrees are the same plane, and the
number ``exp(2j * t)`` captures exactly that: turning a group by ``phi``
multiplies it by ``exp(2j * phi)``, and the best twist for several joints is
found by adding their numbers up. A joint without a plane has the value 0 and
drops out of every sum.
"""

from dataclasses import dataclass

import numpy as np
from ase.neighborlist import primitive_neighbor_list

from .contacts import clash_radii, has_room

# A group counts as planar when its bonds spread out of their best plane by
# less than this fraction of their spread within it. Among the bundled blocks
# this separates sp2 atoms from sp3 atoms and metal centers.
MAX_OUT_OF_PLANE_SPREAD = 0.25

# Bonds bent by less than this (degrees) continue a straight chain.
MAX_CHAIN_BEND = 15.0

# A linker is straight when no atom is farther than this (angstrom) from its
# axis. It then has no twist of its own and passes on that of the next node.
STRAIGHT_LINKER_RADIUS = 0.5

# Weight of the overlap between atoms against the mismatch of planes. It is
# so large that overlaps are always avoided first.
CLASH_WEIGHT = 1000.0
CLASH_SCAN_STEP = 5
MAX_CLASH_SWEEPS = 5


def connection_normals(bb):
    """Return the normal of the planar group at each connection point.

    The group consists of the atom a connection point is attached to and the
    neighbors of that atom. Straight chains such as an alkyne are followed
    to their end first, since they are conjugated with what comes after.

    Parameters
    ----------
    bb : BuildingBlock
        Building block to analyze.

    Returns
    -------
    numpy.ndarray of shape (n_connection_points, 3)
        Unit normals in the frame of the block, in the order of
        ``bb.connection_point_indices``. The sign is arbitrary. The row is
        zero where the group is not planar, like a CH2 group or a metal.
    """
    bonded = _bonded(bb)
    return np.array(
        [
            _group_normal(bb.atoms.positions, bonded, point, atom)
            for point, atom in zip(
                bb.connection_point_indices, bb.attached_atoms, strict=True
            )
        ]
    )


def _bonded(bb):
    """Return, for every atom of a block, the atoms it is bonded to."""
    bonded = [[] for _ in range(bb.n_atoms)]
    for i, j in bb.bonds:
        bonded[i].append(int(j))
        bonded[j].append(int(i))
    return bonded


def _group_normal(positions, bonded, point, atom):
    """Return the unit normal of the group next to a connection point.

    ``atom`` is the one that ``point`` is attached to.
    """
    previous = point
    others = [k for k in bonded[atom] if k != previous]
    while others:
        bonds = positions[[previous, *others]] - positions[atom]
        bonds /= np.linalg.norm(bonds, axis=1, keepdims=True)
        if len(others) == 1 and bonds[0] @ bonds[1] < -np.cos(
            np.radians(MAX_CHAIN_BEND)
        ):
            previous, atom = atom, others[0]
            others = [k for k in bonded[atom] if k != previous]
            continue

        spread, directions = np.linalg.eigh(bonds.T @ bonds)
        if spread[0] > MAX_OUT_OF_PLANE_SPREAD * spread[1]:
            break
        return directions[:, 0]
    return np.zeros(3)


def twist_about(axis, normals):
    """Return planes given by their normals as twists about an axis.

    Parameters
    ----------
    axis : numpy.ndarray of shape (3,)
        Direction of the joint. Twists about the same axis are comparable.
    normals : numpy.ndarray of shape (..., 3)
        Unit normals, or zero for no plane.

    Returns
    -------
    numpy.ndarray of complex, shape (...)
        The absolute value is 1 if the plane contains the axis and decreases
        to 0 as it tilts away, because its twist then loses its meaning.
    """
    _, right, up = _axis_frame(axis)
    return (normals @ right + 1j * (normals @ up)) ** 2


def linker_twists(bb, permutation):
    """Return the twists of both ends of a linker about its own axis.

    Parameters
    ----------
    bb : BuildingBlock or None
        The linker.
    permutation : array_like of int
        Which connection point is the first end and which the second.

    Returns
    -------
    tuple of complex or None
        ``None`` if the nodes at both ends face each other directly, because
        there is no linker or only a straight one between them.
    """
    if bb is None or _is_straight(bb):
        return None
    order = np.asarray(permutation)
    first, second = bb.connection_points[order]
    return tuple(twist_about(second - first, connection_normals(bb)[order]))


def _is_straight(bb):
    """Return whether all atoms of a linker lie on its axis."""
    first, second = bb.connection_points
    offsets = np.cross(bb.atoms.positions - first, unit(second - first))
    return np.linalg.norm(offsets, axis=1).max() < STRAIGHT_LINKER_RADIUS


def mismatch(first, second, linker):
    """Return how badly the planes at the ends of an edge fit together.

    Parameters
    ----------
    first, second : numpy.ndarray of complex
        Twists of the nodes at both ends.
    linker : tuple of complex or None
        Result of :func:`linker_twists`.

    Returns
    -------
    numpy.ndarray
        Sum of ``1 - cos(2 * angle)`` over the joints of the edge, once the
        linker has been turned to its best twist.
    """
    if linker is None:
        return np.abs(first * second) - np.real(np.conj(first) * second)
    first = np.conj(linker[0]) * first
    second = np.conj(linker[1]) * second
    return np.abs(first) + np.abs(second) - np.abs(first + second)


@dataclass(frozen=True, slots=True)
class _Rod:
    """A linker mounted on its axis, free to turn about it.

    Attributes
    ----------
    slot : int
        Edge slot of the linker.
    center : numpy.ndarray of shape (3,)
        Midpoint of the edge.
    frame : numpy.ndarray of shape (3, 3)
        Axis of the edge and two directions across it, as rows.
    body : numpy.ndarray of shape (n, 3)
        Atoms of the untwisted linker relative to ``center``, in ``frame``.
    pulls : tuple of complex
        For both ends, the twist that would make linker and node coplanar.
        Zero where one of them has no plane.
    adjacent : list of tuple
        A linker atom, a node slot, the lattice translation of the node and
        one of its atoms, for all pairs of atoms at most two bonds apart.
        Their distance says nothing.
    """

    slot: int
    center: np.ndarray
    frame: np.ndarray
    body: np.ndarray
    pulls: tuple[complex, complex]
    adjacent: list

    def positions(self, twists):
        """Return the atoms after turning the linker by angles (radians)."""
        cos = np.cos(twists)[..., np.newaxis]
        sin = np.sin(twists)[..., np.newaxis]
        along, right, up = self.body.T
        turned = [
            np.broadcast_to(along, (cos * right).shape),
            cos * right - sin * up,
            sin * right + cos * up,
        ]
        return self.center + np.stack(turned, axis=-1) @ self.frame

    def coplanar_twist(self):
        """Return the best compromise between both ends, within 90 degrees.

        If they pull with equal strength in opposite ways, every angle is
        equally good in total, and the first end gets its way.
        """
        pull = sum(self.pulls)
        if np.abs(pull) <= 1e-3 * sum(np.abs(self.pulls)):
            pull = self.pulls[0]
        if pull == 0:
            return 0.0
        # Turning by 90 or -90 degrees is the same; noise must not choose.
        twist = np.angle(pull) / 2
        return twist + np.pi if twist < -np.pi / 2 + 1e-6 else twist

    def mismatch(self, twists):
        """Return the sum of ``1 - cos(2 * angle)`` over both joints."""
        turn = np.exp(-2j * twists)
        return sum(np.abs(p) - np.real(p * turn) for p in self.pulls)


def lay_linkers(edges, cell, bbs, permutations):
    """Lay linkers between placed nodes and turn them to fit in.

    Every linker is made as coplanar with the groups it is bonded to as its
    two ends allow. Only if atoms then overlap is it turned further, as
    little as is needed to avoid that.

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

    Returns
    -------
    dict
        Maps every edge slot with a linker to its placed copy.
    """
    bonded = [None if bb is None else _bonded(bb) for bb in bbs]
    rods = [
        _mount(edge, cell, bbs, bonded, permutations)
        for edge in edges
        if bbs[edge.slot] is not None
    ]
    twists = _avoid_clashes(rods, cell, bbs)

    laid = {}
    for rod, twist in zip(rods, twists, strict=True):
        laid[rod.slot] = bbs[rod.slot].copy()
        laid[rod.slot].atoms.set_positions(rod.positions(twist))
    return laid


def _mount(edge, cell, bbs, bonded, permutations):
    """Return the linker of an edge, ready to be turned about its axis."""
    linker = bbs[edge.slot]
    order = np.asarray(permutations[edge.slot])

    ends, planes, adjacent = [], [], []
    for node, connection, image, own_atom in zip(
        edge.nodes,
        edge.connections,
        ((0, 0, 0), edge.image),
        linker.attached_atoms[order],
        strict=True,
    ):
        bb = bbs[node]
        k = permutations[node][connection]
        point, atom = bb.connection_point_indices[k], bb.attached_atoms[k]
        positions = bb.atoms.positions
        ends.append(positions[point])
        planes.append(_group_normal(positions, bonded[node], point, atom))

        near = (atom, *bonded[node][atom])
        adjacent += [(own_atom, node, image, k) for k in near]
        adjacent += [
            (k, node, image, atom) for k in bonded[edge.slot][own_atom]
        ]

    start, stop = ends
    stop = stop + np.array(edge.image) @ cell
    first, second = linker.connection_points[order]
    pulls = (0.0, 0.0)
    own_twists = linker_twists(linker, order)
    if own_twists is not None:
        pulls = tuple(
            np.conj(own) * twist_about(stop - start, plane)
            for own, plane in zip(own_twists, planes, strict=True)
        )
    return _Rod(
        slot=edge.slot,
        center=(start + stop) / 2,
        frame=_axis_frame(stop - start),
        body=(linker.atoms.positions - linker.centroid)
        @ _axis_frame(second - first).T,
        pulls=pulls,
        adjacent=adjacent,
    )


@dataclass(frozen=True, slots=True)
class _Crowd:
    """The real atoms of all placed blocks.

    ``atoms``, ``radii`` and ``positions`` map the slot of a block to the
    indices of its real atoms, their radii and where they currently are.
    """

    atoms: dict
    radii: dict
    positions: dict


def _avoid_clashes(rods, cell, bbs):
    """Return a twist for every linker that keeps its atoms clear of others.

    Linkers start coplanar. Those that overlap with a node or another linker
    are turned one by one, until nothing improves any more. In a cell without
    room they stay coplanar, since everything overlaps there.
    """
    twists = [rod.coplanar_twist() for rod in rods]
    turnable = [
        n for n, rod in enumerate(rods) if not _is_straight(bbs[rod.slot])
    ]
    crowd = _gather(rods, twists, bbs)
    if not turnable or not has_room(
        sum(len(atoms) for atoms in crowd.atoms.values()), cell
    ):
        return twists
    neighbors = _find_neighbors(rods, crowd, cell)
    turnable = [n for n in turnable if neighbors[n]]

    steps = np.radians(np.arange(0, 360, CLASH_SCAN_STEP))

    for _ in range(MAX_CLASH_SWEEPS):
        turned = False
        for n in turnable:
            rod = rods[n]
            clash = _clash_function(rod, crowd, neighbors[n], cell)
            now = clash(twists[n])
            if now == 0:
                continue
            trials = rod.coplanar_twist() + steps
            costs = rod.mismatch(trials) + CLASH_WEIGHT * clash(trials)
            best = int(np.argmin(costs.round(6)))
            if costs[best] < (
                rod.mismatch(twists[n]) + CLASH_WEIGHT * now - 1e-3
            ):
                twists[n] = trials[best]
                crowd.positions[rod.slot] = rod.positions(trials[best])[
                    crowd.atoms[rod.slot]
                ]
                turned = True
        if not turned:
            break
    return twists


def _gather(rods, twists, bbs):
    """Return the real atoms of all blocks with linkers at given twists."""
    placed = {
        rod.slot: rod.positions(twist)
        for rod, twist in zip(rods, twists, strict=True)
    }
    crowd = _Crowd({}, {}, {})
    for slot, bb in enumerate(bbs):
        if bb is not None:
            real = np.flatnonzero(~(bb.atoms.symbols == "X"))
            crowd.atoms[slot] = real
            crowd.radii[slot] = clash_radii(bb.atoms.numbers[real])
            crowd.positions[slot] = placed.get(slot, bb.atoms.positions)[real]
    return crowd


def _find_neighbors(rods, crowd, cell):
    """Return the blocks that each linker might touch in the course of a turn.

    Returns
    -------
    list of list
        For every rod, slots and lattice translations of the blocks that are
        close.
    """
    centers = {slot: np.mean(p, axis=0) for slot, p in crowd.positions.items()}
    # Turning does not move the center of a linker.
    centers |= {rod.slot: rod.center for rod in rods}
    slots = list(centers)
    reaches = [
        np.max(
            np.linalg.norm(crowd.positions[slot] - centers[slot], axis=1)
            + crowd.radii[slot]
        )
        for slot in slots
    ]
    first, second, shifts = primitive_neighbor_list(
        "ijS", (True,) * 3, cell, np.array(list(centers.values())), reaches
    )
    found = {slot: [] for slot in slots}
    for i, j, shift in zip(first, second, shifts.tolist(), strict=True):
        if i != j:
            found[slots[i]].append((slots[j], tuple(shift)))
    return [found[rod.slot] for rod in rods]


def _clash_function(rod, crowd, neighbors, cell):
    """Return a function from twists of a linker to its overlap with others.

    On a full turn, most atoms never come near any other. Only the pairs that
    do are kept, with the terms of their squared distance
    ``base - 2 * (cosine * cos(twist) + sine * sin(twist))``.
    """
    own_atoms, own_radii = crowd.atoms[rod.slot], crowd.radii[rod.slot]
    along, right, up = rod.body[own_atoms].T[:, :, np.newaxis]
    others = np.concatenate(
        [crowd.positions[slot] + shift @ cell for slot, shift in neighbors]
    )
    other_along, other_right, other_up = ((others - rod.center) @ rod.frame.T).T
    limits = own_radii[:, np.newaxis] + np.concatenate(
        [crowd.radii[slot] for slot, _ in neighbors]
    )

    apart = (along - other_along) ** 2
    distance = np.hypot(right, up)
    other_distance = np.hypot(other_right, other_up)
    close = apart + (distance - other_distance) ** 2 < limits**2
    for own_atom, *block, atom in rod.adjacent:
        close[own_atoms == own_atom] &= ~np.concatenate(
            [
                (crowd.atoms[near[0]] == atom) & (near == tuple(block))
                for near in neighbors
            ]
        )

    limits = limits[close]
    base = (apart + distance**2 + other_distance**2)[close]
    cosine = (right * other_right + up * other_up)[close]
    sine = (right * other_up - up * other_right)[close]

    def clash(twists):
        """Return the overlap at each twist."""
        twists = np.asarray(twists)[..., np.newaxis]
        squares = base - 2 * (cosine * np.cos(twists) + sine * np.sin(twists))
        distances = np.sqrt(np.maximum(squares, 0.0))
        return np.sum(np.maximum(1 - distances / limits, 0.0) ** 2, axis=-1)

    return clash


def measure_twists(topology, edges, bbs, permutations):
    """Measure how far the groups at both ends of each edge are from coplanar.

    Parameters
    ----------
    topology : Topology
        The scaled net the blocks were placed on.
    edges : list of EdgeEnds
        Ends of all edge slots.
    bbs : list of BuildingBlock or None
        Placed building blocks by slot.
    permutations : list
        Connection-point permutations by slot.

    Returns
    -------
    numpy.ndarray of shape (n_slots, 2)
        Angles between 0 and 90 degrees. Row ``e`` belongs to edge slot
        ``e``: the angle, about the axis of the edge, between the planes of
        linker and node at the first and at the second end. Without a
        linker, or with a straight one, both are the angle between the two
        nodes. Entries are NaN for node slots and where a plane is missing.
    """
    normals = {
        int(i): connection_normals(bbs[i])[np.asarray(permutations[i])]
        for i in topology.node_indices
    }

    angles = np.full((topology.n_slots, 2), np.nan)
    for edge in edges:
        (i, j), (a, b) = edge.nodes, edge.connections
        nodes = np.array([normals[i][a], normals[j][b]])
        linker = bbs[edge.slot]
        if linker is None or _is_straight(linker):
            axis = topology.neighbor_list[i][a].distance_vector
            facing = nodes[::-1]
        else:
            order = np.asarray(permutations[edge.slot])
            first, second = linker.connection_points[order]
            axis = second - first
            facing = connection_normals(linker)[order]
        turns = np.conj(twist_about(axis, nodes)) * twist_about(axis, facing)
        angles[edge.slot] = np.where(
            np.abs(turns) > 1e-6,
            np.degrees(np.abs(np.angle(turns))) / 2,
            np.nan,
        )
    return angles


def _axis_frame(axis):
    """Return a right-handed frame, as rows, whose first vector is an axis.

    The other two follow from a fixed direction in space, so parallel axes
    get the same frame whatever the numerical noise in them.
    """
    axis = unit(axis)
    # No axis of a regular net is parallel to this direction.
    reference = np.array([1.0, np.sqrt(2.0), np.pi])
    up = cross(axis, reference)
    if up @ up < 1e-6:
        up = cross(axis, reference[::-1])
    up = unit(up)
    return np.array([axis, cross(up, axis), up])


def unit(vectors):
    """Return vectors scaled to length one."""
    vectors = np.asarray(vectors, dtype=float)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def cross(a, b):
    """Return the cross product of two vectors.

    Many times faster than :func:`numpy.cross` for a single pair.
    """
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )
