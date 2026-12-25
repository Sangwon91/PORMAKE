"""Pack finished frameworks: stack layers, and put nets into each other.

A builder returns one framework in one arrangement. Layers lie right above each
other, and a net that repeats in all directions stands alone in its cell. Many
materials consist of the same pieces, packed in another way:

* :func:`stack_layers` slips, staggers or slants the layers of a
  two-dimensional framework;
* :func:`interpenetrate` puts several copies of a three-dimensional framework
  into each other, and :func:`max_interpenetration` tells how many have room.

All of them take a finished :class:`~pormake.framework.Framework` and return a
new one, so they work with both builders and with structures that were relaxed or
edited. The pieces stay rigid.

The rules are geometric. They say what has room, not which packing a material
adopts. *Room* is the smallest distance between atoms of different pieces, divided
by the sum of their van der Waals radii. Below ``CLASH_FRACTION`` of
:mod:`~pormake.contacts` the pieces overlap.

If ``info`` of the given framework has ``min_contact``, that of the result is
measured anew. It is left out if atoms were added or removed, because then nobody
knows which of them are blocks.

What was asked for and what was chosen is in ``info["packing"]``, a dictionary
with these entries:

``kind``
    ``"layers"`` or ``"interpenetration"``.
``summary``
    One line of text, which CIF files repeat.
``copies``
    Number of layers per cell, or of copies of the given framework.
``copy_of_atom``
    For each atom the layer or copy it belongs to, from 0.
``room``
    See above; infinite for a single copy.
``stacking``, ``offsets``, ``spacing``, ``slip``, ``direction``
    Only for layers. ``offsets`` can be passed to :func:`stack_layers` as
    ``stacking`` to repeat the result. ``slip`` and ``direction`` are ``None``
    where they do not apply.
``inverted``, ``shifts``
    Only for copies. ``shifts`` can be passed to :func:`interpenetrate` as
    ``shift`` to repeat the result.
"""

import dataclasses
import itertools
import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import Voronoi, cKDTree

from .contacts import CLASH_FRACTION, clash_radii, closest_contact, number_parts
from .fits import is_achiral
from .framework import Framework
from .log import logger
from .neighbor_list import NeighborList
from .net_identity import graph_from_topology
from .periodic_block import PeriodicBlock
from .periodic_graph import (
    PeriodicGraph,
    components,
    lattice_basis,
    reduce_modulo,
)
from .subgroups import _INFO_KEY as _SYMMETRY_KEY

STACKINGS = ("eclipsed", "inclined", "serrated", "staggered", "abc")

# Arrangements are equally good if their room differs by less than this, or
# their contact by less than this fraction. Both are well above the noise in the
# coordinates of a built framework. Among equal ones a fixed rule decides.
SAME_ROOM = 2e-3
SAME_CONTACT = 1e-2

# Contact of two layers: the sum of (radii / distance) to this power over all
# pairs of atoms that are closer than this (angstrom).
CONTACT_POWER = 12
CONTACT_REACH = 9.0
# Directions of a slip that are compared, first in steps of this (degrees) and
# then, around the best one, in steps of 1.
DIRECTION_STEP = 5

# Layers of one cell are equal if a translation brings every atom this close to
# one of the other layer (angstrom).
SAME_LAYER = 0.1
# Slots of a net are equivalent by translation if they match within this fraction
# of the shortest edge. Scaling and turning blocks deforms a net a little.
SAME_NET = 0.1
# An atom belongs to the block that the builder says as long as it has moved less
# than this relative to the other atoms of the block (angstrom).
MAX_DISPLACEMENT = 2.5
# If the atoms are listed in another order, each is taken for the one of the
# blocks that it is this close to. No two atoms are closer than twice this.
SAME_ATOM = 0.45
# The net describes a relaxed framework if no cell vector has changed by more.
MAX_CELL_CHANGE = 0.15

# Atoms with which arrangements are compared before all atoms are.
_SAMPLE_SIZES = (1, 4, 12, 48)
# Translations compared at most for one number of copies.
_MAX_TRANSLATIONS = 200_000
# Points at which the space that one copy fills is measured.
_N_POINTS = 20_000
# For the search of inverted copies: how many families of translations are tried,
# points of the first grid, places kept after a comparison with so many atoms,
# places from which a better one is looked for, and pairs of atoms regarded there.
_N_FAMILIES = 3
_N_GRID = 5000
_PLACES_KEPT = {12: 1500, 48: 80}
_N_STARTS = 8
_N_PAIRS = 300


def stack_layers(
    framework, stacking, *, slip=1.7, direction=None, spacing=None
):
    """Stack the layers of a two-dimensional framework in another way.

    =============  =================  ========================================
    ``stacking``   Layers per cell    Offset from one layer to the next
    =============  =================  ========================================
    ``eclipsed``   1                  none
    ``inclined``   1, slanted cell    ``slip``, always the same way
    ``serrated``   2                  ``slip``, back and forth
    ``staggered``  2                  a node lies above the middle of the
                                      largest pore, and back
    ``abc``        1, slanted cell    the same offset, always the same way
    =============  =================  ========================================

    The middle of the pore is the point of the layer plane that is farthest from
    all atoms seen from above. The node is one with the most connections. This
    gives an offset of (1/3, 2/3) in ``hcb``, (1/2, 1/2) in ``sql`` and (1/2, 0)
    in ``kgm``. If there are several such offsets, the one with the least contact
    between the layers is taken.

    Parameters
    ----------
    framework : Framework
        A framework that repeats in two directions. It is not changed. Several
        layers in one cell that differ by a translation only are taken apart and
        stacked anew. Different, interlocked or unevenly spaced layers are
        stacked together as one unit, and "layer" means this unit below.
    stacking : str or sequence of (float, float)
        A name from the table, or the offset from each layer to the next in
        fractions of the two repeating cell vectors, which are the first two of
        the result. The cell gets as many layers as there are offsets, and the
        last one leads to the first layer of the next cell: ``[(0.1, 0)]``
        slants the cell, ``[(0.1, 0), (-0.1, 0)]`` goes back and forth.
    slip : float, optional
        Length of the offset in angstrom for ``inclined`` and ``serrated``.
    direction : float, optional
        Direction of this offset, in degrees from the first cell vector towards
        the second one. By default the one with the least contact between the
        layers, i.e. where atoms avoid to lie on top of each other the most.
    spacing : float, optional
        Distance from one layer to the next in angstrom, measured at right angles
        to the layers. This is what papers report: 3.46 for COF-5, and half of the
        cell length of 6.7 for the two layers of COF-1. By default it stays what
        it is. A corrugated layer needs more than a flat one.

    Returns
    -------
    Framework
        The new framework, with its atoms folded into the cell. All bonds are as
        long as before. ``info`` describes the new cell, and ``info["packing"]``
        what was chosen, see the description of this module.

    Raises
    ------
    ValueError
        If the framework does not consist of parallel layers, or an argument makes
        no sense.

    Notes
    -----
    A warning tells if atoms of different layers overlap, and which spacing would
    give them room.
    """
    steps = _given_steps(stacking)
    if direction is not None and stacking not in ("inclined", "serrated"):
        raise ValueError(
            "direction applies to 'inclined' and 'serrated' only; to move the "
            "layers in another way, pass their offsets as stacking"
        )
    if direction is not None and not math.isfinite(direction):
        raise ValueError(f"direction must be a finite angle: {direction}")
    if not (slip >= 0 and math.isfinite(slip)):
        raise ValueError(f"slip must be a length in angstrom: {slip}")
    if spacing is not None and not (spacing > 0 and math.isfinite(spacing)):
        raise ValueError(f"spacing must be positive: {spacing}")

    layer = _find_layer(framework)
    spacing = layer.spacing if spacing is None else float(spacing)
    slipped = stacking in ("inclined", "serrated") if steps is None else False
    if steps is None:
        if stacking == "eclipsed":
            steps = np.zeros((1, 2))
        elif slipped:
            signs = [1] if stacking == "inclined" else [1, -1]
            if direction is None:
                direction = _best_direction(layer, slip, signs, spacing)
            steps = np.outer(signs, layer.slipped(slip, direction))
        else:
            signs = [1] if stacking == "abc" else [1, -1]
            steps = np.outer(signs, _pore_offset(layer, signs, spacing))
    name = stacking if isinstance(stacking, str) else "custom"

    n = len(steps)
    room = layer.room(steps, spacing)
    cell = np.vstack(
        [
            layer.plane,
            _centered(steps.sum(axis=0)) @ layer.plane
            + n * spacing * layer.normal,
        ]
    )
    # The middle of the first layer comes to lie at half the spacing, as the
    # builder places it, so that the face of the cell cuts no flat layer.
    start = spacing / 2 - (layer.bottom + layer.top) / 2
    shifts = [
        steps[:k].sum(axis=0) @ layer.plane
        + (start + k * spacing) * layer.normal
        for k in range(n)
    ]
    summary = f"{name}, {n} layer{'s' * (n > 1)} per cell, {spacing:.2f} angstrom apart"
    packing = {
        "kind": "layers",
        "summary": summary,
        "stacking": name,
        "copies": n,
        "offsets": steps,
        "spacing": spacing,
        "slip": float(slip) if slipped else None,
        "direction": float(direction) if slipped else None,
        "room": room,
    }
    if room < CLASH_FRACTION:
        logger.warning("%s", _explain_overlap(layer, steps, spacing, room))
    return _assemble(
        framework, layer.unit, [(1, s) for s in shifts], cell, packing
    )


def interpenetrate(framework, copies=2, *, shift=None, inverted=False):
    """Put several copies of a three-dimensional framework into each other.

    Without ``shift``, one translation relates each copy to the next. All those are
    tried that lead back to the net after ``copies`` steps, and the one that leaves
    the most room between the copies is taken. This is the usual kind of
    interpenetration.

    Parameters
    ----------
    framework : Framework
        A framework that repeats in three directions. It is not changed. If it
        consists of several nets already, all of them are copied together.
    copies : int, optional
        Number of copies of the framework in the result, the given one included.
    shift : array_like, optional
        Where the copies go, in fractions of the cell vectors: one vector that
        leads from each copy to the next, or a list with one vector for each
        further copy, which leads there from the first one.
    inverted : bool, optional
        Whether every second copy is the inversion image of the framework, so that
        a chiral framework comes with its mirror image. Its position is then not
        bound to fractions of the net, and the best one is searched for. With
        ``shift``, these copies are inverted through the origin of the cell first
        and moved afterwards.

    Returns
    -------
    Framework
        The new framework in the same cell, with its atoms folded into it. The
        atoms of the copies follow each other. ``info`` describes all copies, and
        ``info["packing"]`` what was chosen, see the description of this module.

    Raises
    ------
    ValueError
        If the framework does not repeat in three directions, or if there is no
        room for that many copies. The message then says how many have room.

    Notes
    -----
    Real nets may be deformed or shifted against each other to make room or to
    touch. Here they are rigid, so the answer is about the framework as it is.
    Copies that overlap because of a given ``shift`` cause a warning.
    """
    copies = _count(copies, "copies")
    nets = _Nets(framework)
    if shift is not None:
        shifts = _given_shifts(shift, copies)
        room = nets.room(shifts, inverted)
        if room < CLASH_FRACTION:
            logger.warning(
                "The copies overlap: atoms of different ones come as close as "
                "%.0f%% of their van der Waals distance, and less than %.0f%% "
                "is too close. Without shift, the best position is searched for.",
                100 * room,
                100 * CLASH_FRACTION,
            )
    elif copies == 1:
        shifts, room = np.zeros((1, 3)), np.inf
    else:
        found = nets.arrange(copies, inverted)
        if found is None:
            raise ValueError(_explain_no_room(nets, copies, inverted))
        shifts, room = found

    cell = framework.atoms.cell.array
    signs = [-1 if inverted and k % 2 else 1 for k in range(copies)]
    summary = f"{copies} interpenetrating cop{'ies' if copies > 1 else 'y'}"
    if copies == 1:
        summary = "1 copy"
    elif inverted:
        summary += ", every second one inverted"
    packing = {
        "kind": "interpenetration",
        "summary": summary,
        "copies": copies,
        "inverted": bool(inverted),
        "shifts": shifts[1:],
        "room": room,
    }
    placements = list(zip(signs, shifts @ cell, strict=True))
    return _assemble(framework, _whole(framework), placements, cell, packing)


def max_interpenetration(framework, limit=20):
    """Return how many copies of a framework have room in each other.

    Parameters
    ----------
    framework : Framework
        A framework that repeats in three directions.
    limit : int, optional
        Largest number that is tried.

    Returns
    -------
    int
        The largest number of copies, the given one included, for which
        ``interpenetrate(framework, copies)`` finds room; 1 if there is none.
        Smaller numbers need not have room: three copies may collide where four
        do not.

    Raises
    ------
    ValueError
        If the framework does not repeat in three directions.

    Notes
    -----
    This is an upper bound from the size of the atoms, not a prediction. Materials
    often have fewer nets, because guests fill the space.
    """
    limit = _count(limit, "limit")
    return _Nets(framework).largest(limit)


# --- What the user gave ------------------------------------------------------


def _count(value, name):
    """Return a positive integer."""
    if isinstance(value, bool) or value != int(value) or value < 1:
        raise ValueError(f"{name} must be a positive integer, not {value!r}")
    return int(value)


def _given_steps(stacking):
    """Return the offsets that the user listed, ``None`` for a name."""
    if isinstance(stacking, str):
        if stacking not in STACKINGS:
            raise ValueError(
                f"unknown stacking {stacking!r}; choose one of "
                f"{', '.join(STACKINGS)}, or list the offset from each layer to "
                "the next, for example [(0.5, 0), (-0.5, 0)]"
            )
        return None
    steps = np.array(stacking, dtype=float)
    if steps.ndim != 2 or steps.shape[1] != 2 or not len(steps):
        raise ValueError(
            "stacking must be a name or a list with one pair of numbers for "
            f"each layer, like [(0.5, 0), (-0.5, 0)], not {stacking!r}"
        )
    if not np.isfinite(steps).all():
        raise ValueError("the offsets of the layers must be finite numbers")
    return steps


def _given_shifts(shift, copies):
    """Return the position of every copy, the first one at 0."""
    shift = np.array(shift, dtype=float)
    if not np.isfinite(shift).all():
        raise ValueError("shift must consist of finite numbers")
    if shift.shape == (3,):
        return np.arange(copies)[:, np.newaxis] * shift
    if shift.size == 0 and copies == 1:
        return np.zeros((1, 3))
    if shift.shape != (copies - 1, 3):
        raise ValueError(
            f"shift must be one vector of three numbers, or a list of "
            f"{copies - 1} such vectors for {copies} copies, not an array of "
            f"shape {shift.shape}"
        )
    return np.vstack([np.zeros(3), shift])


# --- Atoms, blocks and connected pieces --------------------------------------


def _bond_images(framework):
    """Return the images of all bonds, guessed if none were given."""
    fractional = framework.atoms.get_scaled_positions(wrap=False)
    return framework._images(fractional)


def _blocks_of(entry):
    """Return the blocks on a slot: none, one, or a tuple between rods."""
    if entry is None:
        return ()
    return entry if isinstance(entry, tuple) else (entry,)


@dataclass(frozen=True)
class _Owners:
    """Which slot each atom of a framework belongs to.

    Attributes
    ----------
    slots : numpy.ndarray of int, shape (n_atoms,)
        The slot of each atom.
    places : numpy.ndarray of shape (n_atoms, 3)
        Where the atom is in the placed block, in fractions of the cell of the
        net. This differs from its place in the framework by lattice vectors, and
        by whatever the user has done to the atoms since.
    parts : numpy.ndarray of int, shape (n_atoms,)
        A number for the block of each atom. Every cap has its own.
    lattices : dict
        Maps the numbers of rods and sheets to the vectors along which they
        repeat, in fractions of the same cell.
    """

    slots: np.ndarray
    places: np.ndarray
    parts: np.ndarray
    lattices: dict

    def joined(self, framework, cells):
        """Return cells from which every block is taken in one piece.

        Parameters
        ----------
        framework : Framework
        cells : numpy.ndarray of int, shape (n_atoms, 3)
            The cell from which each atom is taken so far. It stays the same
            for the first atom of every block.
        """
        _, first, group = np.unique(
            self.slots, return_index=True, return_inverse=True
        )
        first = first[group.ravel()]
        moves = self.places - framework.atoms.get_scaled_positions(wrap=False)
        return cells[first] + np.rint(moves - moves[first]).astype(int)


def _slot_order(info):
    """Return the slots in the order in which a builder lists their atoms."""
    net = info["topology"]
    # PeriodicBuilder puts the blocks of the nodes first.
    if "junctions" in info:
        return np.concatenate([net.node_indices, net.edge_indices])
    return np.arange(net.n_slots)


def _find_owners(framework):
    """Match the atoms of a framework with those of its blocks.

    Returns
    -------
    _Owners or None
        ``None`` if there are no blocks, or if atoms were added, removed or moved
        so much that nobody can tell.
    """
    info = framework.info
    if info.get("topology") is None or info.get("located_bbs") is None:
        return None
    slots, numbers, positions, blocks = [], [], [], []
    for slot in _slot_order(info).tolist():
        for block in _blocks_of(info["located_bbs"][slot]):
            blocks.append(block)
            real = block.atoms.numbers != 0
            numbers.append(block.atoms.numbers[real])
            positions.append(block.atoms.positions[real])
            slots += [slot] * np.count_nonzero(real)
    if len(slots) != len(framework.atoms) or not slots:
        return None
    slots, numbers = np.array(slots), np.concatenate(numbers)
    inverse = np.linalg.inv(info["topology"].atoms.cell.array)
    places = np.concatenate(positions) @ inverse
    actual = framework.atoms.get_scaled_positions(wrap=False)
    cell = framework.atoms.cell.array
    order = np.arange(len(slots))
    in_order = np.array_equal(numbers, framework.atoms.numbers)
    if not in_order or _displacement(actual - places, cell) > SAME_LAYER:
        # The atoms may have been listed in another order. Equal blocks that
        # changed places look right, unless all blocks are compared.
        found = next(
            _translations(
                framework.atoms.numbers,
                actual @ cell,
                numbers,
                places @ cell,
                cell,
                SAME_ATOM,
            ),
            None,
        )
        if found is not None:
            order = found[1]
        elif not in_order:
            return None
        else:
            # Whole layers or nets may have slipped, but no block falls apart.
            _, first, group = np.unique(
                slots, return_index=True, return_inverse=True
            )
            moves = actual - places
            moves = moves - moves[first][group.ravel()]
            if _displacement(moves, cell) > MAX_DISPLACEMENT:
                return None
    parts = number_parts(blocks)
    lattices = {
        int(parts[start]): block.lattice @ inverse
        for start, block in zip(
            np.cumsum([0] + [block.n_atoms for block in blocks]),
            blocks,
            strict=False,
        )
        if isinstance(block, PeriodicBlock)
    }
    parts = parts[np.concatenate([b.atoms.numbers for b in blocks]) != 0]
    return _Owners(slots[order], places[order], parts[order], lattices)


def _displacement(moves, cell):
    """Return how far an atom has moved at most, apart from what all have.

    Parameters
    ----------
    moves : numpy.ndarray of shape (n, 3)
        In fractions of the cell. Whole numbers do not count.
    cell : numpy.ndarray of shape (3, 3)
    """
    moves = moves - moves[0]
    moves = moves - np.rint(moves)
    moves = moves - np.median(moves, axis=0)
    return np.linalg.norm(moves @ cell, axis=1).max()


def _translations(numbers, points, others, places, lattice, tolerance):
    """Find the translations that map atoms onto others of the same element.

    Those that move the atoms least come first.

    Parameters
    ----------
    numbers, others : numpy.ndarray of int, shape (n,)
        Atomic numbers, or any other labels.
    points, places : numpy.ndarray of shape (n, 3)
        Positions of both sets.
    lattice : numpy.ndarray of shape (k, 3)
        The vectors along which they repeat.
    tolerance : float
        Largest mismatch of a pair.

    Yields
    ------
    shift : numpy.ndarray of shape (3,)
        ``points + shift`` lie on ``places[partners] + images @ lattice``.
    partners : numpy.ndarray of int, shape (n,)
    images : numpy.ndarray of int, shape (n, k)
    """
    if sorted(numbers) != sorted(others):
        return
    kinds, counts = np.unique(numbers, return_counts=True)
    rare = kinds[np.argmin(counts)]
    origin = points[np.flatnonzero(numbers == rare)[0]]
    inverse = np.linalg.pinv(lattice)
    home = np.floor(places @ inverse)
    copies, cells = _padded(places - home @ lattice, lattice, 2 * tolerance)
    tree = cKDTree((places - home @ lattice)[copies] + cells @ lattice)
    shifts = places[others == rare] - origin
    for shift in shifts[np.argsort(_shortest(shifts, lattice), kind="stable")]:
        moved = points + shift
        cell_of = np.floor(moved @ inverse)
        distances, found = tree.query(moved - cell_of @ lattice)
        if distances.max() > tolerance:
            continue
        partners = copies[found]
        if (others[partners] != numbers).any():
            continue
        if len(np.unique(partners)) < len(partners):
            continue
        images = cells[found] - home[partners] + cell_of
        yield shift, partners, images.astype(int)


def _shortest(vectors, lattice):
    """Return the lengths of vectors, up to translations of a lattice."""
    vectors = vectors - np.rint(vectors @ np.linalg.pinv(lattice)) @ lattice
    steps = [*itertools.product((-1, 0, 1), repeat=len(lattice))]
    images = vectors[:, np.newaxis] + np.array(steps) @ lattice
    # Rounded, so that noise does not decide which of equal ones comes first.
    return np.round(np.linalg.norm(images, axis=2).min(axis=1), 3)


def _padded(points, lattice, margin):
    """List the images of points in a cell and within a margin around it.

    Returns
    -------
    indices : numpy.ndarray of int, shape (m,)
    cells : numpy.ndarray of int, shape (m, k)
    """
    inverse = np.linalg.pinv(lattice)
    fractional = points @ inverse
    margins = margin * np.linalg.norm(inverse, axis=0)
    indices, cells = [], []
    for cell in itertools.product(
        *(range(-n, n + 1) for n in np.ceil(margins).astype(int))
    ):
        moved = fractional + cell
        near = np.all((moved >= -margins) & (moved <= 1 + margins), axis=1)
        indices.append(np.flatnonzero(near))
        cells.append(np.tile(cell, (len(indices[-1]), 1)))
    return np.concatenate(indices), np.concatenate(cells)


def _find_pieces(framework, owners):
    """Take a framework apart into what its bonds and blocks hold together.

    A block is one piece even where no bond is listed, for example between two
    parts that a hydrogen bond joins.
    """
    images = _bond_images(framework)
    bonds = np.reshape(framework.bonds, (-1, 2)).astype(int)
    if owners is not None:
        _, first, group = np.unique(
            owners.slots, return_index=True, return_inverse=True
        )
        links = np.column_stack([first[group.ravel()], np.arange(len(group))])
        bonds = np.vstack([bonds, links])
        still = np.zeros((len(group), 3), dtype=int)
        images = np.vstack([images, owners.joined(framework, still)])
    real = (bonds[:, 0] != bonds[:, 1]) | images.any(axis=1)
    return components(
        PeriodicGraph(len(framework.atoms), bonds[real], images[real])
    )


_DIRECTIONS = {
    0: "in no direction",
    1: "in one direction only, so it consists of rods",
    2: "in two directions only, so it consists of layers",
    3: "in three directions",
}


# --- Room between pieces -----------------------------------------------------


class _Surroundings:
    """The atoms of a piece with all its images, asked for its nearest atoms.

    Parameters
    ----------
    numbers : numpy.ndarray of int
        Atomic numbers.
    positions : numpy.ndarray of shape (n, 3)
        Cartesian positions.
    lattice : numpy.ndarray of shape (k, 3)
        The vectors along which the piece repeats.
    """

    def __init__(self, numbers, positions, lattice):
        self.positions = positions
        self.radii = clash_radii(numbers) / CLASH_FRACTION
        self.lattice = lattice
        self.inverse = np.linalg.pinv(lattice)
        self.home = self._folded(positions)
        # No point is farther from the nearest image of an atom, measured along
        # the lattice, than half the diagonal of a box with these edges.
        edges = np.diagonal(np.linalg.qr(lattice.T)[1])
        self.reach = np.linalg.norm(edges) / 2 + 1e-6
        self.trees = self._trees(self.reach)

    def _folded(self, points):
        """Move points into the cell."""
        return points - np.floor(points @ self.inverse) @ self.lattice

    def _trees(self, margin):
        """Return a search tree for the atoms of every radius."""
        trees = []
        for radius in np.unique(self.radii):
            own = self.home[self.radii == radius]
            indices, cells = _padded(own, self.lattice, margin)
            points = own[indices] + cells @ self.lattice
            trees.append((float(radius), cKDTree(points)))
        return trees

    def ratios(self, points, radii, limit=np.inf):
        """Return the distance of points to the nearest atoms over the radii.

        It is infinite where it exceeds ``limit``, which saves time.
        """
        folded = self._folded(points)
        best = np.full(len(points), np.inf)
        for radius, tree in self.trees:
            bound = limit * (np.max(radii) + radius)
            distances, _ = tree.query(folded, distance_upper_bound=bound)
            np.minimum(best, distances / (radii + radius), out=best)
        return best

    def room(self, shifts, atoms=None, sign=1, limit=np.inf):
        """Return the room between the piece and moved copies of it.

        Parameters
        ----------
        shifts : numpy.ndarray of shape (m, 3)
            Where the copies go.
        atoms : numpy.ndarray of int, optional
            Look at these atoms of the copy only, which gives an upper bound.
        sign : int, optional
            -1 for copies that are inverted through the origin first.
        limit : float, optional
            Room above this need not be known, and is returned as infinite.

        Returns
        -------
        numpy.ndarray of shape (m,)
        """
        atoms = slice(None) if atoms is None else atoms
        own, radii = sign * self.positions[atoms], self.radii[atoms]
        at_once = max(1, 200_000 // len(own))
        rooms = [np.empty(0)]
        for k in range(0, len(shifts), at_once):
            part = shifts[k : k + at_once]
            points = (part[:, np.newaxis] + own).reshape(-1, 3)
            ratios = self.ratios(points, np.tile(radii, len(part)), limit)
            rooms.append(ratios.reshape(len(part), -1).min(axis=1))
        return np.concatenate(rooms)

    def samples(self):
        """Yield a few atoms, then more, to sort out what has no room."""
        n = len(self.positions)
        for size in _SAMPLE_SIZES:
            if size < n:
                yield np.linspace(0, n - 1, size).astype(int)

    @cached_property
    def _all(self):
        """Tree of all atoms, whatever their radius, and the radii."""
        indices, cells = _padded(self.home, self.lattice, CONTACT_REACH)
        points = self.home[indices] + cells @ self.lattice
        return cKDTree(points), self.radii[indices]

    def contact(self, shift):
        """Return how much a moved copy presses against the piece.

        It grows steeply when atoms come closer and says more than the room, which
        depends on a single pair.
        """
        tree, radii = self._all
        pairs = cKDTree(
            self._folded(self.positions + shift)
        ).sparse_distance_matrix(tree, CONTACT_REACH, output_type="ndarray")
        distances = np.maximum(pairs["v"], 0.5)
        sums = self.radii[pairs["i"]] + radii[pairs["j"]]
        return float(np.sum((sums / distances) ** CONTACT_POWER))

    def pushes(self, points, radii, limit):
        """Return the vectors to points from all atoms that are close to them.

        Returns
        -------
        vectors : numpy.ndarray of shape (m, 3)
        sums : numpy.ndarray of shape (m,)
            Sums of the radii. Pairs farther apart than ``limit`` times the sum
            are left out.
        """
        folded = self._folded(points)
        # The trees hold images up to ``reach`` around the cell, and pairs
        # beyond the nearest image may be farther away.
        reach = limit * (radii.max() + self.radii.max())
        trees = self.trees if reach <= self.reach else self._trees(reach)
        vectors, sums = [], []
        for radius, tree in trees:
            near = tree.query_ball_point(folded, limit * (radii + radius))
            counts = np.array([len(found) for found in near])
            rows = np.repeat(np.arange(len(points)), counts)
            found = np.array(list(itertools.chain(*near)), dtype=int)
            vectors.append(folded[rows] - tree.data[found])
            sums.append(radii[rows] + radius)
        return np.vstack(vectors), np.concatenate(sums)


def _centered(fractions):
    """Move fractions by integers to -0.5 < x <= 0.5, 0.5 +- noise to 0.5."""
    return fractions - np.ceil(fractions - 0.5 - 1e-6)


def _simplest(fractions):
    """Return the index of the vector that a fixed rule prefers.

    It is the one with the smallest components, and among those the one that goes
    along the first cell vector first.
    """
    centered = _centered(np.asarray(fractions))
    # Simple fractions such as 1/16 end in a 5. The small number keeps noise from
    # deciding how they are rounded.
    size = np.round(np.abs(centered).sum(axis=1) + 1.7e-4, 3)
    keys = np.round(centered + 1.7e-4, 3)
    return int(np.lexsort([*-keys.T[::-1], size])[0])


# --- Layers ------------------------------------------------------------------


@dataclass(frozen=True)
class _Unit:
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
    owners : _Owners or None
        See there.
    slots : numpy.ndarray of int, or None
        Slots of the net that belong to it. ``None`` if nobody can tell.
    slot_cells, block_cells : numpy.ndarray of int, shape (n_all_slots, 3)
        The cells from which slots and their blocks are taken.
    """

    atoms: np.ndarray
    cells: np.ndarray
    basis: np.ndarray
    owners: _Owners | None
    slots: np.ndarray | None
    slot_cells: np.ndarray | None
    block_cells: np.ndarray | None

    @property
    def keeps_axes(self):
        """Whether the cell vectors have not been exchanged."""
        return bool((self.basis == np.eye(3)).all())


def _whole(framework):
    """Return a framework as a unit, with every block in one piece."""
    net = framework.info.get("topology")
    n_slots = 0 if net is None else net.n_slots
    still = np.zeros((n_slots, 3), dtype=int)
    owners = _find_owners(framework)
    cells = np.zeros((len(framework.atoms), 3), dtype=int)
    return _Unit(
        atoms=np.arange(len(framework.atoms)),
        cells=cells if owners is None else owners.joined(framework, cells),
        basis=np.eye(3, dtype=int),
        owners=owners,
        slots=None if net is None else np.arange(n_slots),
        slot_cells=still,
        block_cells=still,
    )


@dataclass(frozen=True)
class _Layer:
    """One layer, or several that are stacked together.

    Attributes
    ----------
    unit : _Unit
        What belongs to it.
    around : _Surroundings
        Its atoms, repeated in the plane.
    plane : numpy.ndarray of shape (2, 3)
        The two repeating vectors.
    normal : numpy.ndarray of shape (3,)
        Unit vector at right angles to them, towards the next layer.
    spacing : float
        Distance to the next layer in the given framework.
    nodes : numpy.ndarray of shape (n, 3)
        Positions of the nodes with the most connections.
    """

    unit: _Unit
    around: _Surroundings
    plane: np.ndarray
    normal: np.ndarray
    spacing: float
    nodes: np.ndarray

    @cached_property
    def heights(self):
        """Heights of the atoms."""
        return self.around.positions @ self.normal

    @property
    def bottom(self):
        """Height of the lowest atom."""
        return float(self.heights.min())

    @property
    def top(self):
        """Height of the highest atom."""
        return float(self.heights.max())

    def slipped(self, slip, direction):
        """Return a slip in fractions of the repeating vectors."""
        first = self.plane[0] / np.linalg.norm(self.plane[0])
        second = np.cross(np.cross(*self.plane), first)
        second /= np.linalg.norm(second)
        angle = math.radians(direction)
        vector = math.cos(angle) * first + math.sin(angle) * second
        return slip * vector @ np.linalg.pinv(self.plane)

    def contact(self, steps, spacing):
        """Return the contact of neighboring layers, summed over the steps."""
        return sum(
            self.around.contact(step @ self.plane + spacing * self.normal)
            for step in steps
        )

    def room(self, steps, spacing):
        """Return the room between all layers of a stack."""
        best = np.inf
        largest = 2 * self.around.radii.max()
        for m in itertools.count(1):
            gap = m * spacing - (self.top - self.bottom)
            if gap > best * largest:
                return best
            shifts = [
                sum(steps[(k + i) % len(steps)] for i in range(m)) @ self.plane
                + m * spacing * self.normal
                for k in range(len(steps))
            ]
            best = min(best, float(self.around.room(np.array(shifts)).min()))


def _find_layer(framework):
    """Find the layer that repeats in a two-dimensional framework.

    Raises
    ------
    ValueError
        If there is none.
    """
    owners = _find_owners(framework)
    pieces = _find_pieces(framework, owners)
    periodicity = max((piece.periodicity for piece in pieces), default=0)
    if periodicity != 2 or any(piece.periodicity == 1 for piece in pieces):
        advice = {
            3: "Use interpenetrate() to put copies of it into each other.",
            2: "It holds rods besides its layers.",
        }.get(periodicity, "")
        raise ValueError(
            "only frameworks that repeat in two directions have layers to stack, "
            f"but this one repeats {_DIRECTIONS[periodicity]}. {advice}".strip()
        )
    normals = {
        _primitive(np.cross(*piece.lattice))
        for piece in pieces
        if piece.periodicity == 2
    }
    if len(normals) > 1:
        raise ValueError(
            "the layers of this framework lie in different planes and pass "
            "through each other, so they cannot be stacked"
        )

    cell = framework.atoms.cell.array
    basis = _layer_basis(normals.pop(), cell)
    cell = basis @ cell
    plane = cell[:2]
    normal = np.cross(*plane)
    normal /= np.linalg.norm(normal) * np.sign(normal @ cell[2])
    period = cell[2] @ normal

    # Put every piece together, and all of them into one period.
    cells = np.empty((len(framework.atoms), 3), dtype=int)
    for piece in pieces:
        cells[piece.vertices] = piece.cells
    if owners is not None:
        # The bonds lead to an atom on several ways, and to several images.
        cells = owners.joined(framework, cells)
    fractional = framework.atoms.get_scaled_positions(wrap=False)
    lowest = []
    for piece in pieces:
        own = piece.vertices
        heights = (fractional[own] + cells[own]) @ framework.atoms.cell.array
        heights = heights @ normal
        down = math.floor(heights.mean() / period + 1e-6)
        cells[own] -= down * basis[2]
        heights -= down * period
        lowest.append((heights.mean(), heights.min(), heights.max(), piece))
    lowest.sort(key=lambda entry: entry[:3])
    lowest = _cut_between(lowest, period, cells, basis[2])

    positions = (fractional + cells) @ framework.atoms.cell.array
    layers = [entry[3] for entry in lowest]
    net = framework.info.get("topology")
    if net is None or owners is not None:
        spacing = _spacing_of_equal(
            framework, layers, cells, positions, basis, plane, normal, period
        )
        if spacing is not None:
            layers, period = layers[:1], spacing
    atoms = np.sort(np.concatenate([piece.vertices for piece in layers]))

    unit = _with_slots(framework, atoms, cells, basis, owners, len(pieces))
    return _Layer(
        unit=unit,
        around=_Surroundings(
            framework.atoms.numbers[atoms], positions[atoms], plane
        ),
        plane=plane,
        normal=normal,
        spacing=float(period),
        nodes=_node_positions(framework, unit, positions),
    )


def _primitive(vector):
    """Return the shortest integer vector along a line, one of the two."""
    vector = vector // np.gcd.reduce(vector)
    first = vector[np.flatnonzero(vector)[0]]
    return tuple((vector * np.sign(first)).tolist())


def _layer_basis(normal, cell):
    """Choose cell vectors, two of which lie in the layers.

    Parameters
    ----------
    normal : tuple of int
        Miller indices of the plane of the layers.
    cell : numpy.ndarray of shape (3, 3)
        The given cell, which is kept if it is suitable.

    Returns
    -------
    numpy.ndarray of int, shape (3, 3)
        The new vectors in terms of the old ones.
    """
    if normal == (0, 0, 1):
        return np.eye(3, dtype=int)
    reach = max(2, *map(abs, normal))
    vectors = np.array(
        list(itertools.product(range(-reach, reach + 1), repeat=3))
    )
    lengths = np.linalg.norm(vectors @ cell, axis=1).round(3)
    # Of equally short ones, those with positive components come first.
    order = np.lexsort([*-vectors.T[::-1], lengths])
    vectors = vectors[order]
    levels = vectors @ normal
    flat = vectors[(levels == 0) & vectors.any(axis=1)]
    first = flat[0]
    second = next(v for v in flat if _primitive_pair(first, v, normal))
    # An angle above 90 degrees is the custom, and puts the middle of hexagonal
    # pores at (1/3, 2/3).
    if (first @ cell) @ (second @ cell) > 1e-3:
        second = -second
    third = vectors[levels == 1][0]
    if np.linalg.det([first, second, third]) < 0:
        third = -third
    return np.array([first, second, third])


def _primitive_pair(first, second, normal):
    """Return whether two vectors generate all lattice points of a plane."""
    product = np.cross(first, second)
    return bool((np.abs(product) == np.abs(normal)).all() and product.any())


def _cut_between(entries, period, cells, up):
    """Begin the period above the widest gap between two pieces.

    ``entries`` holds the mean, lowest and highest height of every piece and the
    piece, by height. ``cells`` is changed when pieces move up by a period.
    """
    n = len(entries)
    if n == 1:
        return entries
    gaps = [
        entries[(k + 1) % n][1] + period * (k + 1 == n) - entries[k][2]
        for k in range(n)
    ]
    # Cut at the end of the period unless another gap is clearly wider.
    widest = max(range(n), key=lambda k: (gaps[k] > max(gaps) - 0.01, k))
    moved = entries[: widest + 1] if widest < n - 1 else []
    for *_, piece in moved:
        cells[piece.vertices] += up
    return entries[len(moved) :] + [
        (mean + period, low + period, high + period, piece)
        for mean, low, high, piece in moved
    ]


def _spacing_of_equal(
    framework, layers, cells, positions, basis, plane, normal, period
):
    """Return the spacing of layers that differ by translations only.

    Returns
    -------
    float or None
        ``None`` if there is only one layer, if they differ or are not equally far
        apart, or if they reach into each other. Those may be interlocked.
    """
    n = len(layers)
    if n == 1 or any(p.periodicity != 2 or p.copies > 1 for p in layers):
        return None
    spacing = period / n
    first = layers[0].vertices
    heights = positions[first] @ normal
    if np.ptp(heights) > spacing:
        return None
    numbers = framework.atoms.numbers
    known = _bond_rows(framework, layers[0], cells, basis)
    for k, layer in enumerate(layers[1:], start=1):
        own = layer.vertices
        if len(own) != len(first):
            return None
        for shift, partners, images in _translations(
            numbers[first],
            positions[first],
            numbers[own],
            positions[own],
            plane,
            SAME_LAYER,
        ):
            if abs(shift @ normal - k * spacing) > SAME_LAYER:
                continue
            if _moved_rows(known, partners, images) == {
                *map(tuple, _bond_rows(framework, layer, cells, basis).tolist())
            }:
                break
        else:
            return None
    return spacing


def _bond_rows(framework, layer, cells, basis):
    """Return the bonds of a layer: two atoms, numbered in it, and an image."""
    bonds = np.reshape(framework.bonds, (-1, 2)).astype(int)
    inside = np.isin(bonds[:, 0], layer.vertices)
    images = _bond_images(framework)[inside]
    bonds = bonds[inside]
    i, j = bonds.T
    images = images + cells[i] - cells[j]
    images = np.rint(images @ np.linalg.inv(basis)).astype(int)
    ends = np.searchsorted(layer.vertices, bonds)
    return _sorted_ends(np.hstack([ends, images]))


def _sorted_ends(rows):
    """Read every bond from the end that comes first."""
    backward = np.hstack([rows[:, 1::-1], -rows[:, 2:]])
    swap = [
        tuple(b) < tuple(a)
        for a, b in zip(rows.tolist(), backward.tolist(), strict=True)
    ]
    return np.where(np.reshape(swap, (-1, 1)), backward, rows)


def _moved_rows(rows, partners, images):
    """Return the bonds between the partners of bonded atoms.

    ``images`` are cells along the two repeating vectors, and those of the bonds
    of a layer that is in one piece have no component along the third.
    """
    i, j, across = rows[:, 0], rows[:, 1], rows[:, 2:].copy()
    across[:, :2] += images[j] - images[i]
    moved = np.column_stack([partners[i], partners[j], across])
    return {*map(tuple, _sorted_ends(moved).tolist())}


def _with_slots(framework, atoms, cells, basis, owners, n_pieces):
    """Find the slots of a layer, and the cells that put them together."""
    info = framework.info
    net = info.get("topology")
    unit = _Unit(atoms, cells, basis, owners, None, None, None)
    if net is None or (owners is None and n_pieces > 1):
        return unit
    cell = net.atoms.cell.array
    inverse = np.linalg.inv(cell)

    # Put each part of the net together.
    parts, slot_cells = [], np.zeros((net.n_slots, 3), dtype=int)
    fractional = net.atoms.positions @ inverse
    for part in components(graph_from_topology(net)):
        nodes = net.node_indices[part.vertices]
        edges = net.edge_indices[part.edges]
        slot_cells[nodes] = part.cells
        for edge in edges:
            end = net.neighbor_list[edge][0]
            place = fractional[end.index] + slot_cells[end.index]
            place = place - end.distance_vector @ inverse
            slot_cells[edge] = np.rint(place - fractional[edge])
        parts.append(np.concatenate([nodes, edges]))

    # Then follow the atoms with the blocks, and the blocks with the net.
    placed = info.get("located_bbs") or [None] * net.n_slots
    centers = np.full((net.n_slots, 3), np.nan)
    for slot, entry in enumerate(placed):
        if blocks := _blocks_of(entry):
            centers[slot] = np.mean(
                [block.connection_points.mean(axis=0) for block in blocks],
                axis=0,
            )
    centers = centers @ inverse
    block_cells = np.zeros((net.n_slots, 3), dtype=int)
    kept = []
    for part in parts:
        if owners is None:
            kept.append(part)
            offsets = fractional[part] + slot_cells[part] - centers[part]
            known = ~np.isnan(offsets[:, 0])
            block_cells[part[known]] = np.rint(offsets[known])
            continue
        own = atoms[np.isin(owners.slots[atoms], part)]
        if not len(own):
            continue
        kept.append(part)
        moves = framework.atoms.get_scaled_positions(wrap=False)[own]
        moves = moves + cells[own] - owners.places[own]
        # All atoms of the part moved by about the same, apart from whole cells.
        offset = np.rint(moves[0]) + np.rint(moves - moves[0])
        block_cells[owners.slots[own]] = offset
        node = owners.slots[own][
            np.argmax(np.isin(owners.slots[own], net.node_indices))
        ]
        slot_cells[part] += np.rint(
            centers[node]
            + block_cells[node]
            - fractional[node]
            - slot_cells[node]
        ).astype(int)
    return dataclasses.replace(
        unit,
        slots=np.sort(np.concatenate(kept)),
        slot_cells=slot_cells,
        block_cells=block_cells,
    )


def _node_positions(framework, unit, positions):
    """Return where the nodes with the most connections are in a layer."""
    net, owners = framework.info.get("topology"), unit.owners
    if owners is None or unit.slots is None:
        return np.empty((0, 3))
    degrees = {
        int(slot): len(net.neighbor_list[slot])
        for slot in unit.slots
        if slot in net.node_indices
    }
    most = max(degrees.values())
    inverse = np.linalg.inv(net.atoms.cell.array)
    cell = framework.atoms.cell.array
    outward = np.linalg.inv(cell)
    nodes = []
    for slot, degree in degrees.items():
        own = unit.atoms[owners.slots[unit.atoms] == slot]
        if degree < most or not len(own):
            continue
        (block,) = _blocks_of(framework.info["located_bbs"][slot])
        center = block.connection_points.mean(axis=0) @ inverse
        # Atoms may have been moved since the block was placed, and each by whole
        # cells besides.
        moves = positions[own] @ outward - owners.places[own]
        moves -= np.rint(moves - moves[0])
        nodes.append((center + moves.mean(axis=0)) @ cell)
    return np.array(nodes).reshape(-1, 3)


def _best_direction(layer, slip, signs, spacing):
    """Return the direction of a slip with the least contact, in degrees."""

    def best(angles):
        contacts = np.array(
            [
                layer.contact(
                    np.outer(signs, layer.slipped(slip, angle)), spacing
                )
                for angle in angles
            ]
        )
        limit = contacts.min() * (1 + SAME_CONTACT)
        return angles[int(np.argmax(contacts <= limit))]

    coarse = best(range(0, 360, DIRECTION_STEP))
    # The coarse angle comes first, so that it is kept unless another is better.
    near = sorted(range(1 - DIRECTION_STEP, DIRECTION_STEP), key=abs)
    return best([coarse + step for step in near]) % 360


def _pore_offset(layer, signs, spacing):
    """Return the offset that puts a node above the middle of a pore."""
    if not len(layer.nodes):
        raise ValueError(
            "nobody can tell where the nodes of this framework are, because its "
            "atoms were not placed by a builder or were changed too much since. "
            "Pass the offsets of the layers instead of a name, for example "
            "[(1/3, 2/3), (-1/3, -2/3)] for hexagonal layers"
        )
    inverse = np.linalg.pinv(layer.plane)
    offsets = [
        _centered((pore - node) @ inverse)
        for pore in _pore_centers(layer)
        for node in layer.nodes
    ]
    contacts = np.array(
        [layer.contact(np.outer(signs, offset), spacing) for offset in offsets]
    )
    limit = contacts.min() * (1 + SAME_CONTACT)
    offsets = np.array(offsets)[contacts <= limit]
    offset = offsets[_simplest(offsets)]
    # Fractions from 0 to 1 are what papers use. Noise must not turn 0 into 1.
    return offset - np.floor(offset + 1e-3)


def _pore_centers(layer):
    """Return the points of the plane that are farthest from all atoms."""
    first = layer.plane[0] / np.linalg.norm(layer.plane[0])
    axes = np.array([first, np.cross(layer.normal, first)])
    plane = layer.plane @ axes.T
    points = layer.around.home @ axes.T
    # Atoms right above each other are one point.
    points = np.unique(points.round(4), axis=0)
    diagonal = np.diagonal(np.linalg.qr(plane.T)[1])
    indices, cells = _padded(points, plane, np.linalg.norm(diagonal))
    crowd = points[indices] + cells @ plane
    vertices = Voronoi(crowd).vertices
    fractional = vertices @ np.linalg.inv(plane)
    inside = np.all((fractional > -0.01) & (fractional < 1.01), axis=1)
    vertices = vertices[inside]
    distances, _ = cKDTree(crowd).query(vertices)
    return vertices[distances > distances.max() - 0.02] @ axes


def _explain_overlap(layer, steps, spacing, room):
    """Say that layers overlap and what would give them room."""
    text = (
        "The layers overlap: atoms of different ones come as close as "
        f"{100 * room:.0f}% of their van der Waals distance, and less than "
        f"{100 * CLASH_FRACTION:.0f}% is too close."
    )
    enough = layer.top - layer.bottom + 2 * layer.around.radii.max()
    for wider in np.arange(math.floor(10 * spacing) + 1, 10 * enough + 2) / 10:
        if layer.room(steps, wider) >= CLASH_FRACTION:
            return f"{text} They have room with spacing={wider:.1f}."
    return text


# --- Interpenetration --------------------------------------------------------


class _Nets:
    """Copies of a three-dimensional framework and the room between them.

    Raises
    ------
    ValueError
        If the framework does not repeat in three directions.
    """

    def __init__(self, framework):
        owners = _find_owners(framework)
        found = [p.periodicity for p in _find_pieces(framework, owners)]
        # Molecules in the pores go along with their framework.
        periodicity = max(found, default=0)
        if periodicity != 3 or not set(found) <= {0, 3}:
            advice = {
                2: "Use stack_layers() to arrange them.",
                3: "It holds layers or rods besides its net.",
            }.get(periodicity, "")
            raise ValueError(
                "only frameworks that repeat in three directions can "
                "interpenetrate here, but this one repeats "
                f"{_DIRECTIONS[periodicity]}. {advice}".strip()
            )
        self.framework = framework
        self.cell = framework.atoms.cell.array
        self.around = _Surroundings(
            framework.atoms.numbers, framework.atoms.positions, self.cell
        )

    @cached_property
    def lattice(self):
        """Translations of the net, which can be finer than the cell.

        Neighboring nodes of MOF-5 are mirror images, so its atoms repeat after
        two nodes, but its net after one. Copies are related by fractions of the
        net.

        Returns
        -------
        basis : numpy.ndarray of int, shape (3, 3)
            Its vectors times ``denominator``, in fractions of the cell.
        denominator : int
        """
        labels, points, tolerance, known = self._sites()
        # Without a net, half of the cell is a guess that suits MOF-5 and other
        # frameworks in which every second node is turned.
        rows = [(np.eye(3, dtype=int), 1 if known else 2)]
        for _, partners, images in _translations(
            labels, points, labels, points, self.cell, tolerance
        ):
            # Repeating the translation leads back to the first site, some cells
            # away. This tells its exact value.
            site, total, order = 0, np.zeros(3, dtype=int), 0
            while order == 0 or site != 0:
                total += images[site]
                site, order = partners[site], order + 1
            rows.append((total[np.newaxis], order))
        denominator = math.lcm(*(order for _, order in rows))
        vectors = [row * (denominator // order) for row, order in rows]
        return lattice_basis(np.vstack(vectors)), denominator

    def _sites(self):
        """Return what tells the translations: the net, or else the atoms.

        Returns
        -------
        labels, points, tolerance
            See :func:`_translations`.
        known : bool
            Whether these are the slots of the net.
        """
        net = self.framework.info.get("topology")
        if net is not None and net.periodicity == 3:
            change = np.linalg.inv(self.cell) @ net.atoms.cell.array
            # Turning the whole crystal is no change of its cell.
            stretches = np.linalg.svd(change, compute_uv=False)
            if np.abs(stretches - 1).max() < MAX_CELL_CHANGE:
                degrees = np.array([len(n) for n in net.neighbor_list])
                # An edge has two ends, and so has a node with two neighbors.
                degrees[net.edge_indices] = 0
                points = net.atoms.get_scaled_positions(wrap=False) @ self.cell
                shortest = min(map(net.get_edge_length, net.edge_indices))
                return degrees, points, SAME_NET * shortest, True
        atoms = self.framework.atoms
        return atoms.numbers, atoms.positions, SAME_LAYER, False

    def largest(self, limit):
        """Return the largest number of copies with room, at most ``limit``."""
        for copies in range(min(limit, self._most()), 1, -1):
            if self._translations(copies, any_one=True) is not None:
                return copies
        return 1

    def _most(self):
        """Return a number of copies that certainly has no more room.

        Copies have room if spheres around their atoms do not overlap. So each
        takes up its own part of the cell.
        """
        volume = abs(np.linalg.det(self.cell))
        points = self._grid((volume / _N_POINTS) ** (1 / 3)) @ self.cell
        ratios = self.around.ratios(points, np.zeros(len(points)))
        filled = np.mean(ratios < CLASH_FRACTION)
        # The points are too few to know this volume exactly.
        return int(1.05 / max(filled, 1e-3))

    def _grid(self, spacing):
        """Return fractional coordinates of evenly spaced points."""
        lengths = np.linalg.norm(self.cell, axis=1)
        counts = np.maximum(np.ceil(lengths / spacing).astype(int), 1)
        axes = [np.arange(n) / n for n in counts]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

    def room(self, shifts, inverted):
        """Return the room between copies at given fractional positions."""
        rooms = [np.inf]
        for (i, first), (j, second) in itertools.combinations(
            enumerate(shifts), 2
        ):
            # Two inverted copies are related like two others.
            sign = -1 if inverted and (i + j) % 2 else 1
            vector = second - first if j % 2 or sign > 0 else first - second
            # The inverted one of a mixed pair is measured from the other.
            rooms.append(
                self.around.room((vector @ self.cell)[None], None, sign)[0]
            )
        return float(min(rooms))

    def arrange(self, copies, inverted):
        """Find the positions of copies with the most room.

        Returns
        -------
        shifts : numpy.ndarray of shape (copies, 3)
            Fractional, the first one 0.
        room : float
            ``None`` instead of both if there is no room.
        """
        if not inverted:
            found = self._translations(copies)
            if found is None:
                return None
            vectors, rooms = found
            best = np.flatnonzero(rooms >= rooms.max() - SAME_ROOM)
            chosen = best[_simplest(vectors[best])]
            vector = _centered(vectors[chosen])
            return np.arange(copies)[:, None] * vector, float(rooms[chosen])
        return self._arrange_inverted(copies)

    def _translations(self, copies, any_one=False, wanted=1):
        """Compare all translations that relate ``copies`` nets in a circle.

        Parameters
        ----------
        copies : int
            Number of nets.
        any_one : bool, optional
            Whether it is enough to find one that has room.
        wanted : int, optional
            How many of the best to find, besides others that are as good.

        Returns
        -------
        vectors : numpy.ndarray of shape (n, 3)
            Fractional translations that have room.
        rooms : numpy.ndarray of shape (n,)
            ``None`` instead of both if there are none.
        """
        fine, denominator = self.lattice
        if copies**3 * denominator**3 > _MAX_TRANSLATIONS * round(
            abs(np.linalg.det(fine))
        ):
            fine, denominator = np.eye(3, dtype=int), 1
        # Numbers count steps along a copies-th of the vectors of the net. The
        # cell is a lattice in these terms.
        scale = denominator * copies
        cell = np.rint(scale * np.linalg.inv(fine)).astype(int)
        basis = lattice_basis(cell)
        sizes = basis.diagonal()
        numbers = np.stack(
            np.meshgrid(*map(np.arange, sizes), indexing="ij"), -1
        ).reshape(-1, 3)
        strides = np.array([sizes[1] * sizes[2], sizes[2], 1])

        def index(steps):
            """Return the row of steps in ``numbers``, whatever the cell."""
            return reduce_modulo(steps, basis)[0] @ strides

        vectors = numbers @ fine / scale
        multiples = np.array([index(k * numbers) for k in range(1, copies)])
        opposite = index(-numbers)
        # A translation and its opposite leave the same room.
        single = np.arange(len(numbers)) <= opposite

        # Upper bounds from a few atoms sort out most of the translations.
        bounds = np.full(len(numbers), np.inf)
        bounds[0] = 0.0
        exact = np.zeros(len(numbers), dtype=bool)
        exact[0] = True

        def measure(rows, atoms=None):
            """Compare atoms of copies moved by some of the vectors."""
            rooms = self.around.room(vectors[rows] @ self.cell, atoms)
            bounds[rows] = np.minimum(bounds[rows], rooms)
            bounds[opposite[rows]] = bounds[rows]
            if atoms is None:
                exact[rows] = exact[opposite[rows]] = True

        for sample in self.around.samples():
            alive = bounds[multiples].min(axis=0) >= CLASH_FRACTION
            needed = np.zeros(len(numbers), dtype=bool)
            needed[multiples[:, alive]] = True
            measure(
                np.flatnonzero((needed | needed[opposite]) & single), sample
            )

        while True:
            rooms = bounds[multiples].min(axis=0)
            known = exact[multiples].all(axis=0)
            good = known & (rooms >= CLASH_FRACTION)
            if any_one and good.any():
                break
            limit = CLASH_FRACTION
            if np.count_nonzero(good) >= wanted:
                limit = np.sort(rooms[good])[-wanted] - SAME_ROOM
            left = np.flatnonzero(
                ~known & (rooms >= max(limit, CLASH_FRACTION))
            )
            if not len(left):
                break
            # The most promising ones first; they may rule out the others.
            left = left[np.argsort(-rooms[left], kind="stable")[:8]]
            rows = np.unique(multiples[:, left])
            rows = np.unique(np.minimum(rows, opposite[rows]))
            measure(rows[~exact[rows]])
        if not good.any():
            return None
        return vectors[good], rooms[good]

    def _arrange_inverted(self, copies):
        """Find the positions if every second copy is inverted."""
        n_even, n_odd = (copies + 1) // 2, copies // 2
        families = [(np.zeros(3), np.inf)]
        if n_even > 1:
            found = self._translations(n_even, wanted=_N_FAMILIES)
            if found is None:
                return None
            vectors, rooms = found
            # Going the other way round, or in larger steps, gives the same nets.
            families, seen = [], []
            order = np.lexsort(
                [np.abs(_centered(vectors)).sum(1).round(6), -rooms.round(3)]
            )
            for k in order[: 20 * _N_FAMILIES]:
                nets = np.arange(n_even)[:, None] * vectors[k]
                nets = {tuple(row) for row in np.mod(nets.round(6), 1).tolist()}
                if nets in seen or len(families) == _N_FAMILIES:
                    continue
                seen.append(nets)
                families.append((_centered(vectors[k]), rooms[k]))
        results = []
        for step, room in families:
            between = np.arange(1 - n_even, n_odd)[:, None] * step
            for place, own in self._inverted_places(between):
                results.append((min(room, own), step, place))
        if not results:
            return None
        rooms = np.array([entry[0] for entry in results])
        if rooms.max() < CLASH_FRACTION:
            return None
        best = np.flatnonzero(rooms >= rooms.max() - SAME_ROOM)
        # Families come in a fixed order.
        step = results[best[0]][1]
        best = [k for k in best if results[k][1] is step]
        chosen = best[_simplest([results[k][2] for k in best])]
        place = _centered(results[chosen][2])
        shifts = np.array(
            [k // 2 * step + (place if k % 2 else 0) for k in range(copies)]
        )
        return shifts, float(rooms[chosen])

    def _inverted_places(self, between):
        """Search the best positions of an inverted copy.

        Parameters
        ----------
        between : numpy.ndarray of shape (m, 3)
            Fractional shifts between straight and inverted copies, besides the
            position that is looked for.

        Returns
        -------
        list of (numpy.ndarray, float)
            Fractional positions, each better than those around it, and the room.
        """
        volume = abs(np.linalg.det(self.cell))
        spacing = max(0.8, (volume / _N_GRID) ** (1 / 3))
        places = self._grid(spacing)
        # The best place can be this much better than the nearest grid point.
        smallest = 2 * self.around.radii.min()
        slack = spacing * math.sqrt(3) / 2 / smallest

        def measure(places, atoms=None):
            return np.min(
                [
                    self.around.room((places + step) @ self.cell, atoms, -1)
                    for step in between
                ],
                axis=0,
            )

        needed = CLASH_FRACTION - slack
        for sample in self.around.samples():
            for step in between:
                shifts = (places + step) @ self.cell
                rooms = self.around.room(shifts, sample, -1, needed)
                places = places[rooms >= needed]
                if not len(places):
                    return []
            # A bound from a few atoms is rough, but it finds places in every gap.
            kept = _PLACES_KEPT.get(len(sample), len(places))
            if len(places) > kept:
                rooms = measure(places, sample).round(3)
                places = places[np.argsort(-rooms, kind="stable")[:kept]]
        rooms = measure(places)
        places, rooms = places[rooms >= needed], rooms[rooms >= needed]
        starts = []
        for k in np.argsort(-rooms.round(3), kind="stable"):
            offsets = _centered(places[k] - np.reshape(starts, (-1, 3)))
            apart = np.linalg.norm(offsets @ self.cell, axis=1)
            if len(starts) < _N_STARTS and (apart > 2 * spacing).all():
                starts.append(places[k])
        return [self._climb(start, between) for start in starts]

    def _climb(self, place, between):
        """Move an inverted copy until it has the most room nearby."""
        own = -self.around.positions
        radii = np.tile(self.around.radii, len(between))
        corners = ((between @ self.cell)[:, None] + own).reshape(-1, 3)
        position = place @ self.cell
        room = float(self.around.ratios(corners + position, radii).min())
        stride = 0.4
        # Usually, less than 20 steps are enough. The limit is on the work and not
        # on the time, so that every computer gives the same result.
        for _ in range(40):
            # Atoms with more room than this cannot get in the way of this step.
            limit = room + 2 * math.sqrt(3) * stride / (2 * radii.min())
            vectors, sums = self.around.pushes(corners + position, radii, limit)
            distances = np.linalg.norm(vectors, axis=1)
            nearest = np.argsort(distances / sums, kind="stable")[:_N_PAIRS]
            vectors, sums = vectors[nearest], sums[nearest]
            distances = distances[nearest]
            # A copy may start right on top of the framework.
            units = vectors / np.maximum(distances, 1e-9)[:, None]
            # Distances grow at least as much as this linear estimate says.
            solution = linprog(
                [0, 0, 0, -1],
                A_ub=np.column_stack(
                    [-units / sums[:, None], np.ones(len(sums))]
                ),
                b_ub=distances / sums,
                bounds=[(-stride, stride)] * 3 + [(0, None)],
            )
            now = 0.0
            if solution.success:
                moved = position + solution.x[:3]
                now = float(self.around.ratios(corners + moved, radii).min())
            if now > room + SAME_ROOM / 20:
                position, room = moved, now
            elif stride > 1e-3:
                stride /= 4
            else:
                break
        return position @ np.linalg.inv(self.cell), room


def _explain_no_room(nets, copies, inverted):
    """Say that copies overlap and how many would not."""
    most = nets.largest(20)
    text = f"there is no room for {copies} copies of this framework"
    if inverted:
        text += " if every second one is inverted"
    if most > 1:
        text += f". The largest number with room is {most}"
        if inverted:
            text += ", without inversion"
        text += "."
    else:
        text += ", nor for any other number"
        text += (
            " related by a translation."
            if inverted
            else ". A position between "
            "the usual ones may exist for an inverted copy (inverted=True)."
        )
    return (
        f"{text} Longer linkers often make more room, and shift=(x, y, z) puts the "
        "copies where you want them even if they overlap."
    )


# --- The result --------------------------------------------------------------


def _assemble(framework, unit, placements, cell, packing):
    """Make a framework of moved copies of a part of another one.

    Parameters
    ----------
    framework : Framework
        The given framework.
    unit : _Unit
        What is copied.
    placements : list of (int, numpy.ndarray)
        For each copy 1, or -1 to invert it through the origin, and the Cartesian
        vector by which it is moved afterwards.
    cell : numpy.ndarray of shape (3, 3)
        The new cell.
    packing : dict
        What to tell about it.
    """
    old = framework.atoms.cell.array
    n, n_copies = len(unit.atoms), len(placements)
    positions = framework.atoms.positions + unit.cells @ old
    bonds = np.reshape(framework.bonds, (-1, 2)).astype(int)
    inside = np.flatnonzero(np.isin(bonds[:, 0], unit.atoms))
    i, j = bonds[inside].T
    images = _bond_images(framework)[inside] + unit.cells[i] - unit.cells[j]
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

    info = _carry_info(framework, unit, placements, cell)
    if "min_contact" in framework.info and unit.owners is not None:
        info["min_contact"] = _closest_contact(
            atoms, bonds, images, unit, copy_of_atom, old
        )
    if unit.owners is not None and "junctions" in info:
        # Atoms are listed by slot as PeriodicBuilder does it.
        ranks = np.argsort(_slot_order(info))
        slots = np.searchsorted(unit.slots, unit.owners.slots[unit.atoms])
        slots = slots + len(unit.slots) * np.arange(n_copies)[:, None]
        order = np.argsort(ranks[slots.ravel()], kind="stable")
        atoms, copy_of_atom = atoms[order], copy_of_atom[order]
        bonds = np.argsort(order)[bonds]
    info["packing"] = {**packing, "copy_of_atom": copy_of_atom}
    return Framework(
        atoms, bonds, bond_types, info=info, wrap=True, bond_images=images
    )


def _closest_contact(atoms, bonds, images, unit, copy_of_atom, old):
    """Return the closest contact between the blocks of a new structure.

    That of the given one does not tell: its layers had other neighbors.

    Parameters
    ----------
    atoms, bonds, images
        The structure, with every block in one piece.
    unit : _Unit
        What was copied, with its owners.
    copy_of_atom : numpy.ndarray of int
        The number of the copy.
    old : numpy.ndarray of shape (3, 3)
        The given cell.
    """
    owners = unit.owners
    n = owners.parts.max() + 1
    parts = np.tile(owners.parts[unit.atoms], copy_of_atom[-1] + 1)
    lattices = {
        part + k * n: lattice @ old
        for k in range(copy_of_atom[-1] + 1)
        for part, lattice in owners.lattices.items()
    }
    return closest_contact(
        atoms, bonds, images, parts + n * copy_of_atom, lattices
    )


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
)


def _carry_info(framework, unit, placements, cell):
    """Return the entries of ``info`` that are known for the new structure."""
    info = framework.info
    carried = {key: info[key] for key in _SAME_FOR_ALL if key in info}
    if unit.keeps_axes:
        for key in ("supercell", "better_supercell"):
            if key in info:
                carried[key] = info[key]
    net = info.get("topology")
    n_slots = 0 if unit.slots is None else len(unit.slots) * len(placements)
    if "relax_obj" in info:
        # Builder returns an average over the net, PeriodicBuilder a sum.
        share = n_slots / net.n_slots if "junctions" in info and n_slots else 1
        carried["relax_obj"] = info["relax_obj"] * share
    if not n_slots:
        return carried

    # The net follows the atoms, even if its cell was changed since it was built.
    old = framework.atoms.cell.array
    change = np.linalg.inv(old) @ net.atoms.cell.array
    placements = [(sign, shift @ change) for sign, shift in placements]
    carried["topology"] = _copy_net(net, unit, placements, cell @ change)

    slots, n = unit.slots, len(unit.slots)
    number = np.full(net.n_slots, -1)
    number[slots] = np.arange(n)
    copies = range(len(placements))
    if info.get("located_bbs") is not None:
        moves = unit.block_cells @ net.atoms.cell.array
        carried["located_bbs"] = [
            _move_blocks(info["located_bbs"][slot], sign, moves[slot], shift)
            for sign, shift in placements
            for slot in slots
        ]
    if info.get("permutations") is not None:
        carried["permutations"] = [
            info["permutations"][slot] for _ in copies for slot in slots
        ]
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


def _is_chiral(block):
    """Return whether a block of any kind differs from its mirror image."""
    if isinstance(block, PeriodicBlock):
        return block.is_chiral
    return not is_achiral(block)


def _count_mirrored(info, placements, number, n):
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


def _copy_net(net, unit, placements, cell):
    """Return a net of moved copies of some slots of another."""
    slots, n = unit.slots, len(unit.slots)
    number = np.full(net.n_slots, -1)
    number[slots] = np.arange(n)
    positions = net.atoms.positions + unit.slot_cells @ net.atoms.cell.array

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


def _move_blocks(entry, sign, move, shift):
    """Return moved copies of what lies on a slot."""
    if entry is None:
        return None
    moved = []
    for block in _blocks_of(entry):
        copy = block.copy()
        copy.atoms.set_positions(sign * (block.atoms.positions + move) + shift)
        if sign < 0 and hasattr(block, "bond_vectors"):
            copy.bond_vectors = -block.bond_vectors
        moved.append(copy)
    return tuple(moved) if isinstance(entry, tuple) else moved[0]
