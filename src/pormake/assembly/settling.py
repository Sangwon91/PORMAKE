"""Let all blocks of a structure settle, together with its cell.

A builder that puts every linker on the straight line between two nodes bends
the joints of linkers that are themselves bent, like an imidazolate or the
oxygen of a zeolite. In the crystal the nodes turn, the linkers move off the
line and nothing is strained. :func:`settle` finds such an arrangement: it
moves and turns rigid blocks, and strains the cell, until the joints are as
good as they can be (:mod:`pormake.assembly.rigid_blocks`). Joints, bonds and their
lattice translations stay as they are, and so does the hand of every block.

Four things make the result more than the nearest minimum.

Symmetry
    The joints alone tell which operations could map the structure onto
    itself (:mod:`pormake.assembly.joint_symmetry`). An arrangement that obeys a group
    of them is relaxed with motions that keep the group. Forces cannot break
    a symmetry, so a minimum among these motions is a stationary point for
    all others, too. Blocks that were cut out of crystals are not quite
    symmetric. They are replaced by their mean over the group meanwhile, and
    find their own place in the symmetric cell at the end.

Starts
    A bent linker may point to several sides of the line, and so may a
    stepped one, whose connections run side by side. Which sides are
    equivalent is again a matter of symmetry: a group leaves each linker only
    those directions that the operations keep that map it onto itself. So
    the groups are tried downwards from all operations that the shapes of the
    blocks allow, and in each of them the linkers start towards the other arms
    of the neighboring nodes, away from them, and to either side. If several
    linkers can choose independently, all combinations are tried as long as
    they are few. Atoms in the way can hold a linker back that would fit
    behind them. So every start is relaxed for some steps with and without
    contacts, and goes on from the better of the two arrangements. Where
    contacts change nothing, one way is enough, and what several starts lead
    to is followed once.

Ridges
    The least strain that a symmetry allows can be a ridge between two better
    arrangements without this symmetry. All forces along the ridge are in
    balance, and only rounding errors would decide whether a relaxation falls
    off. So the strain of the best arrangement is examined for directions
    that break its symmetry and lead down, and the blocks are pushed there.

Choice
    The least strain wins, but a symmetry may cost what ``SAME_STRAIN`` can
    explain, because blocks are not known better than that. Of two equally
    symmetric arrangements with the same strain, the one with the larger cell
    is taken, and of equally large ones the one that keeps the symmetry of
    the given arrangement. Blocks that are not quite symmetric can suit one
    place of a symmetry in the net better than another, so all are compared.
    If the best one nearly has more symmetry than it was relaxed with, it is
    relaxed with that, too, so that it does not matter which groups were
    tried. The given arrangement is kept if the gain over it is that small,
    unless its cell or the turns of its linkers are not as symmetric. A block
    that is not quite symmetric itself, like a paddle wheel from a crystal,
    strains a lopsided cell a little less than the symmetric one, which says
    something about the block and not about the framework. For the same reason
    the cell keeps the symmetry that it has when linkers without symmetry pull
    it a little askew.

Atoms that are pushed against each other end a little closer than what counts
as overlap, where the forces are in balance. So they are moved apart in the
end, as far as that costs no noticeable strain, and without a loss of symmetry
if that is possible. An arrangement whose atoms overlap more than in the given
one is never taken, and neither is one whose nets would be linked in another
way (:mod:`pormake.assembly.strands`).

Some nets fold up like a scissor lift when their linkers are bent, and lose
their pores without any strain. The positions at the mean of the neighbors
tell the largest volume that the joints allow, and less than half of it is not
taken for a framework any more.
"""

import itertools
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.sparse
from numpy.typing import ArrayLike, NDArray

from ..blocks.building_block import BuildingBlock
from .joint_net import Frame, standard_frame
from .joint_symmetry import (
    NEARLY_EXACT,
    Action,
    Comparison,
    Shapes,
    Symmetry,
    best_rotations,
    breaking_motions,
    cell_operations,
    kept_directions,
    kept_strains,
    skew,
    symmetric_motions,
    symmetrized,
)
from .rigid_blocks import MAX_STEPS, Arrangement, Path, RigidBlocks
from .strands import is_relinked
from .twist import REFERENCE, unit

# Strain per joint that the shapes of blocks can cause alone, since they are
# not known better: that of a gap of 0.01 angstrom or a bend of 1.5 degrees.
SAME_STRAIN = 0.01

# An arrangement is made symmetric if no block has to turn farther than one
# of these limits (degrees). The first that gives a group is used, and the
# next ones as alternatives.
TURN_LIMITS = (20.0, 5.0, 1.0)

# A cell is symmetric if its lattice vectors deviate from it by less than this
# fraction, which corresponds to 0.06 degrees.
SAME_CELL = 1e-3

# Atoms that overlap are kept apart by these factors more than necessary, one
# after the other, until the balance of forces leaves them clear.
CLEARANCES = (1.01, 1.02, 1.04, 1.08)

# Bounds of the search over groups: groups looked at, steps down from the
# full group, and blocks relaxed, counted once for each start. The first one
# also bounds how many arrangements are found below ridges.
MAX_GROUPS = 40
MAX_DEPTH = 3
MAX_RELAXED_BLOCKS = 3000

# Linkers that no operation connects can lean to their sides independently. If
# there are no more combinations than this in a group, all of them are tried.
MAX_COMBINATIONS = 16

# A symmetry can be kept in several places of a net, such as along each diagonal
# of a cube. At most this many are compared. Two of them are the same for the
# blocks if the roots of their strains differ by less than a fraction of what
# is noticeable.
MAX_PLACES = 48
SAME_PLACE = 0.01

# How far (angstrom or radians) the block that moves farthest is pushed from a
# ridge, and how many motions may lead down from it.
PUSHES = (0.05, 0.1, 0.2, 0.4, 0.8)
MAX_BREAKING_MOTIONS = 200

# The two ways to begin with a start are compared after this many steps, and
# only the better one goes on.
FIRST_STEPS = 10

# Atoms are not in each other's way if they add no more than this fraction of a
# strain that is noticeable, and if the last two steps lowered the strain by less
# than the second fraction. Then there is only one way to begin.
NO_HINDRANCE = 0.1
STEADY = 1e-3

# Two ways are the same if their strains differ by less than this fraction.
SAME_WAY = 1e-4

# The arrangement that is chosen in the end gets as many steps as it needs, up
# to this number. Most need none, but atoms without any symmetry that slide
# along each other take some hundred.
LAST_STEPS = 500

# Two starts are the same if no bend differs by more than this (radians).
SAME_BEND = 1e-2

# Directions of a bend, as angles about the line between the neighbors that
# are counted from the other arms of these neighbors.
BEND_ANGLES = (0, 180, 90, 270)


@dataclass(frozen=True, slots=True)
class Settled:
    """Result of :func:`settle`.

    Attributes
    ----------
    blocks : list of BuildingBlock
        Placed copies of the blocks.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    changed : bool
        False if the given arrangement was kept.
    strain_before, strain : float
        Strain of all joints and contacts, before and after. It may rise by
        what the shapes of blocks are not known better, if the cell becomes
        symmetric thereby.
    space_group : str
        Symbol of the symmetry that was kept while the blocks moved.
    folded : bool
        Whether the net had to be kept from folding up, so that the blocks do
        not determine its volume.
    """

    blocks: Sequence[BuildingBlock]
    cell: NDArray[np.float64]
    changed: bool
    strain_before: float
    strain: float
    space_group: str
    folded: bool


class _Candidate(NamedTuple):
    """An arrangement, its strain and the symmetry it was relaxed with.

    Attributes
    ----------
    arrangement : Arrangement
    strain : float
        With blocks that are made symmetric.
    strains : numpy.ndarray of shape (k, 6)
        What the cell may do without losing the symmetry.
    members : numpy.ndarray of int
        Numbers of the operations in the full group.
    skew, turn : float
        How far the given cell is from having the symmetry, and how far
        (degrees) a given block has to turn for it.
    space_group : str
    """

    arrangement: Arrangement
    strain: float
    strains: NDArray[np.float64]
    members: NDArray[np.int64]
    skew: float
    turn: float
    space_group: str

    @property
    def order(self) -> int:
        """Number of operations."""
        return len(self.members)


class _Relaxed(NamedTuple):
    """An arrangement with the blocks at hand.

    Attributes
    ----------
    arrangement : Arrangement
    strain : float
    motions : list of scipy.sparse.csr_matrix
        How it may move, the narrower choice first.
    """

    arrangement: Arrangement
    strain: float
    motions: list[scipy.sparse.csr_matrix]


class _Limits(NamedTuple):
    """What is accepted of an arrangement in which atoms still overlap.

    Attributes
    ----------
    closest : float
        How close atoms may be if they cannot be cleared.
    accepted : float
        How much strain is accepted then.
    same : float
        How much of it is not noticeable.
    """

    closest: float
    accepted: float
    same: float


def unsettled(
    blocks: Sequence[BuildingBlock],
    joints: ArrayLike,
    cell: NDArray[np.float64],
) -> Settled:
    """Measure the strain of blocks that stay where they are.

    Parameters
    ----------
    blocks, joints, cell
        As for :func:`settle`.

    Returns
    -------
    Settled
        With the given blocks and cell.
    """
    _, model = _in_standard_frame(blocks, joints, cell)
    return _unchanged(blocks, model, cell)


def _in_standard_frame(
    blocks: Sequence[BuildingBlock],
    joints: ArrayLike,
    cell: NDArray[np.float64],
) -> tuple[Frame, RigidBlocks]:
    """Return the standard frame of joined blocks and a model in it."""
    frame = standard_frame(blocks, joints, cell)
    turned = []
    for i in frame.order:
        block = blocks[i].copy()
        block.atoms.positions = block.atoms.positions @ frame.turn
        turned.append(block)
    cell = frame.basis @ cell @ frame.turn
    return frame, RigidBlocks(turned, frame.joints, cell)


def _unchanged(
    blocks: Sequence[BuildingBlock],
    model: RigidBlocks,
    cell: NDArray[np.float64],
) -> Settled:
    """Return the given blocks and cell as the result."""
    strain = model.strain(model.placed)
    return Settled(blocks, cell, False, strain, strain, "", False)


def settle(
    blocks: Sequence[BuildingBlock],
    joints: ArrayLike,
    cell: ArrayLike,
    *,
    keep_volume: bool = False,
) -> Settled:
    """Move rigid blocks and the cell until the joints fit best.

    Parameters
    ----------
    blocks : list of BuildingBlock
        Placed blocks. They are not modified.
    joints : array_like of int, shape (m, 7)
        Per joint a block, the number of its connection point, the other
        block and its connection point, and the lattice translation of the
        other block.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    keep_volume : bool, optional
        Whether the cell must not shrink. This is for a net whose volume is
        known to be arbitrary, so that the given one was a choice. By default
        it may lose up to half of the largest volume that the joints allow.

    Returns
    -------
    Settled
        Has the given blocks and cell if they cannot be improved noticeably.
    """
    cell = np.array(cell, dtype=float)
    frame, model = _in_standard_frame(blocks, joints, cell)
    unchanged = _unchanged(blocks, model, cell)
    before = unchanged.strain
    same = SAME_STRAIN * len(model.first)
    if before <= same:
        return unchanged

    given = _Given(model)
    model.min_volume = (
        abs(np.linalg.det(model.placed.cell))
        if keep_volume
        else given.symmetry.min_volume(model.placed.cell)
    )
    leaning = (model.bent | model.stepped).any()
    candidates = _settle_bends(given, same) if leaning else []
    if not any(c.strain <= same for c in candidates):
        candidates += _settle_as_placed(given, freely=not candidates)
        candidates = _leave_ridges(given, candidates, same)
    candidates += _with_hidden_symmetry(given, candidates, same)
    chosen = _choose_improvement(given, candidates, before, same)
    if chosen is None:
        return unchanged
    best, arrangement, strain = chosen
    arrangement = model.lay_hinges(arrangement)
    placed = model.placed_blocks(arrangement)
    for block in placed:
        block.atoms.positions = block.atoms.positions @ frame.turn.T
    return Settled(
        [placed[i] for i in np.argsort(frame.order)],
        np.linalg.solve(frame.basis, arrangement.cell @ frame.turn.T),
        True,
        before,
        strain,
        best.space_group,
        bool(abs(np.linalg.det(arrangement.cell)) < model.min_volume),
    )


def _choose_improvement(
    given: "_Given", candidates: list[_Candidate], before: float, same: float
) -> tuple[_Candidate, Arrangement, float] | None:
    """Return the best candidate that improves the given arrangement.

    Candidates are compared with symmetric blocks, and the best one is judged
    by what it is worth with the blocks at hand. If they are too irregular
    for it, or if its strands were pulled through each other, the next one is
    tried.

    Parameters
    ----------
    given : _Given
        The given arrangement.
    candidates : list of _Candidate
        What was found.
    before : float
        Strain of the given arrangement.
    same : float
        Strain that is not noticeable.

    Returns
    -------
    tuple of (_Candidate, Arrangement, float) or None
        The candidate, and arrangement and strain with the blocks at hand.
    """
    # Order is worth a little strain if there would be none to pay with
    # symmetric blocks.
    model = given.model
    limit = _tolerated(before, same)
    closest = min(1.0, model.closest(model.placed))
    while candidates:
        found = _choose(candidates, same)
        best = _in_best_place(given, _finished(given, found), same)
        motions = _motions_of(given, best)
        moved = _Relaxed(
            *_with_own_shapes(model, best, motions[-1], same), motions
        )
        if best.skew <= SAME_CELL:
            moved = _in_given_lattice(given, best, moved, same)
        arrangement, strain, motions = moved
        accepted = before - same
        if best.strain < before + same:
            if best.skew > SAME_CELL or best.turn > TURN_LIMITS[0]:
                accepted = limit
            elif accepted <= strain < limit:
                # The given arrangement is as good and as symmetric.
                return None
        if strain < accepted:
            arrangement, strain = _clear(
                model,
                arrangement,
                strain,
                motions,
                _Limits(closest, accepted, same),
            )
            if not (
                _is_worse(model, arrangement, closest)
                or is_relinked(model, arrangement)
            ):
                return best, arrangement, strain
        candidates = [
            c for c in candidates if c is not found and c.strain < before - same
        ]
    return None


def _finished(given: "_Given", candidate: _Candidate) -> _Candidate:
    """Relax a candidate with its symmetry until nothing changes any more."""
    start = candidate.arrangement
    action = given.symmetry.action(candidate.members, start.cell)
    arrangement, strain = given.relax(action, start, LAST_STEPS)
    return candidate._replace(arrangement=arrangement, strain=strain)


def _in_best_place(
    given: "_Given", candidate: _Candidate, same: float
) -> _Candidate:
    """Return the best of all places in the net where a symmetry can be kept.

    For symmetric blocks they are the same structure. A paddle wheel from a
    crystal is no exact square, though, and suits one diagonal of a cubic net
    better than another. Which of them the search came across depends on how
    the net is described.
    """
    model, symmetry = given.model, given.symmetry
    possible = np.isfinite(given.comparison.turns)
    places = [candidate]
    for element, members in itertools.islice(
        symmetry.images(candidate.members), MAX_PLACES - 1
    ):
        if not possible[element]:
            continue
        start = symmetry.image(given.shapes, element, candidate.arrangement)
        action = symmetry.action(members, start.cell)
        with given.symmetric_shapes(action, start):
            strain = model.strain(start)
        if all(
            abs(strain**0.5 - place.strain**0.5) > SAME_PLACE * same**0.5
            for place in places
        ):
            places.append(_candidate(given, members, action, (start, strain)))
    if len(places) == 1:
        return candidate
    others = [_finished(given, place) for place in places[1:]]
    return _choose([candidate, *others], same)


def _motions_of(
    given: "_Given", candidate: _Candidate
) -> list[scipy.sparse.csr_matrix]:
    """Return the motions that keep all of a symmetry, or that of the cell.

    Returns
    -------
    list of scipy.sparse.csr_matrix
        The narrower choice first.
    """
    action = given.symmetry.action(
        candidate.members, candidate.arrangement.cell
    )
    return _motions(given, action, candidate.strains)


def _motions(
    given: "_Given", action: Action, strains: NDArray[np.float64]
) -> list[scipy.sparse.csr_matrix]:
    """Return motions of blocks with a symmetry or without, in the same cells.

    Parameters
    ----------
    given : _Given
        The blocks and their symmetry.
    action : Action
        The operations that the blocks may keep.
    strains : numpy.ndarray of shape (k, 6)
        What the cell may do. The operations keep it.

    Returns
    -------
    list of scipy.sparse.csr_matrix
        The narrower choice first.
    """
    n_turns = 6 * given.model.n
    layers = given.symmetry.layers
    symmetric = symmetric_motions(action, layers)[:n_turns]
    # The last columns are the strains that the operations allow.
    symmetric = symmetric[:, : -len(kept_strains(action, layers)) or None]
    return [
        scipy.sparse.block_diag([blocks, strains.T], "csr")
        for blocks in (symmetric, scipy.sparse.identity(n_turns))
    ]


def _tolerated(strain: float, same: float) -> float:
    """Return how much strain is as good as another one.

    Strain is a sum of squares, so the unknown part of the shapes, which alone
    would strain the joints by ``same``, adds to the root.
    """
    return float((strain**0.5 + same**0.5) ** 2)


def _in_given_lattice(
    given: "_Given", candidate: _Candidate, found: _Relaxed, same: float
) -> _Relaxed:
    """Keep the symmetry of the given cell if that costs little strain.

    Linkers without symmetry, like a ring with one substituent, are turned at
    random, and every such arrangement pulls the cell a little askew. In a
    crystal this averages out.

    The blocks keep the symmetry that was found for them. Without it, they
    would slide off a ridge by chance, to a side that depends on how the net
    is described.

    Parameters
    ----------
    given : _Given
        The given arrangement.
    candidate : _Candidate
        A better arrangement with symmetric blocks.
    found : _Relaxed
        The same with the blocks at hand.
    same : float
        Strain that is not noticeable.

    Returns
    -------
    _Relaxed
    """
    model, symmetry = given.model, given.symmetry
    arrangement, strain, _ = found
    rotations = given.action.rotations
    members = cell_operations(model.placed.cell, rotations, SAME_CELL)
    if skew(arrangement.cell, rotations[members]) <= SAME_CELL or not [
        *symmetry.closed_groups([members])
    ]:
        return found
    start = candidate.arrangement
    lattice = symmetry.action(members, start.cell)
    fractional = start.centers @ np.linalg.inv(start.cell)
    start = start._replace(centers=fractional @ lattice.cell, cell=lattice.cell)
    action = symmetry.action(candidate.members, start.cell)
    motions = _motions(given, action, kept_strains(lattice, symmetry.layers))
    with given.symmetric_shapes(action, start):
        start, cost = model.relax(start, motions[0], LAST_STEPS)
    held = candidate._replace(arrangement=start, strain=cost)
    own = _Relaxed(*_with_own_shapes(model, held, motions[-1], same), motions)
    return own if own.strain < _tolerated(strain, same) else found


def _is_worse(
    model: RigidBlocks, arrangement: Arrangement, closest: float
) -> bool:
    """Return whether atoms overlap more than they did."""
    return model.closest(arrangement) < closest


def _clear(
    model: RigidBlocks,
    arrangement: Arrangement,
    strain: float,
    motions: list[scipy.sparse.csr_matrix],
    limits: _Limits,
) -> tuple[Arrangement, float]:
    """Move atoms apart that overlap a little.

    Parameters
    ----------
    model : RigidBlocks
        The joined blocks.
    arrangement : Arrangement
        Where they are.
    strain : float
        Their strain.
    motions : list of scipy.sparse.csr_matrix
        How they may move. The first choice that helps is taken: without a
        symmetry, blocks on a ridge would slide off it by chance.
    limits : _Limits
        What is accepted of it.

    Returns
    -------
    arrangement : Arrangement
        The given one if nothing better is found.
    strain : float
    """
    closest, accepted, same = limits
    found = model.closest(arrangement)
    if found >= 1.0:
        return arrangement, strain
    best = arrangement, strain
    for allowed, clearance in itertools.product(motions, CLEARANCES):
        model.clearance = clearance
        moved, _ = model.relax(arrangement, allowed, FIRST_STEPS)
        model.clearance = 1.0
        cost = model.strain(moved)
        apart = model.closest(moved)
        if apart >= 1.0 and cost < min(accepted, strain + same):
            return moved, cost
        if found < closest <= apart and cost < accepted:
            best, found = (moved, cost), apart
    return best


def _with_own_shapes(
    model: RigidBlocks,
    candidate: _Candidate,
    motions: scipy.sparse.csr_matrix,
    same: float,
) -> tuple[Arrangement, float]:
    """Let the blocks find their own place in a cell that stays symmetric.

    Returns
    -------
    arrangement : Arrangement
    strain : float
    """
    strain = model.strain(candidate.arrangement)
    if strain <= candidate.strain + same:
        return candidate.arrangement, strain
    return model.relax(candidate.arrangement, motions, LAST_STEPS)


def _choose(candidates: list[_Candidate], same: float) -> _Candidate:
    """Return the most symmetric of the candidates with the least strain.

    A symmetry may cost as much strain as the shapes of blocks can explain,
    since blocks are never quite symmetric, but crystals are. Among equally
    symmetric ones the least strain wins. If that differs by no more than
    the shapes alone would strain perfect joints, the largest cell does, since
    the pores of a crystal are filled when it grows. What is left differs in
    nothing but its orientation, so one with a symmetry that the given
    arrangement has already is preferred.
    """
    limit = _tolerated(min(c.strain for c in candidates), same)
    good = [c for c in candidates if c.strain <= limit]
    order = max(c.order for c in good)
    good = [c for c in good if c.order == order]
    limit = min(c.strain for c in good) + same
    good = [c for c in good if c.strain <= limit]
    volumes = np.array([abs(np.linalg.det(c.arrangement.cell)) for c in good])
    good = [good[i] for i in np.flatnonzero(volumes > volumes.max() * 0.9999)]
    return next((c for c in good if c.turn <= TURN_LIMITS[0]), good[0])


# --- Candidates -------------------------------------------------------------


class _Given:
    """The given arrangement, its symmetry and how well it obeys it.

    Attributes
    ----------
    model : RigidBlocks
        The joined blocks.
    symmetry : Symmetry
        Symmetry of the joints.
    shapes : Shapes
        Compares the blocks.
    action : Action
        All operations of the joints.
    comparison : Comparison
        The arrangement compared with its images under them.
    """

    def __init__(self, model: RigidBlocks) -> None:
        """Compare the given arrangement with all its images."""
        self.model = model
        self.symmetry = Symmetry(model)
        self.shapes = Shapes(model)
        self.action = self.symmetry.action(
            self.symmetry.full.members, model.placed.cell
        )
        self.comparison = self.shapes.compare(self.action, model.placed)

    @contextmanager
    def symmetric_shapes(
        self, action: Action, arrangement: Arrangement
    ) -> Iterator[None]:
        """Give the blocks shapes that have a symmetry, for a while."""
        model = self.model
        model.set_shapes(*self.shapes.average(action, arrangement))
        try:
            yield
        finally:
            model.set_shapes(model.points, model.directions)

    def relax(
        self, action: Action, arrangement: Arrangement, steps: int
    ) -> tuple[Arrangement, float]:
        """Relax a symmetric arrangement with symmetric motions and shapes."""
        motions = symmetric_motions(action, self.symmetry.layers)
        with self.symmetric_shapes(action, arrangement):
            return self.model.relax(arrangement, motions, steps)


def _settle_as_placed(given: _Given, freely: bool) -> list[_Candidate]:
    """Relax the given arrangement with the symmetry that it nearly has.

    Parameters
    ----------
    given : _Given
        The arrangement to start from.
    freely : bool
        Whether to relax it without any symmetry, too.

    Returns
    -------
    list of _Candidate
    """
    found = _near_symmetries(given.symmetry, given.comparison)
    if freely:
        found.append(np.array([0]))
    return _settle_from(given, given.model.placed, found)


def _with_hidden_symmetry(
    given: _Given, candidates: list[_Candidate], same: float
) -> list[_Candidate]:
    """Relax the best candidate with more symmetry if it nearly has that.

    A symmetry may only show once the worst strain is gone. It may also have
    been left out of the search, which cannot try all groups.

    Parameters
    ----------
    given : _Given
        The blocks and their symmetry.
    candidates : list of _Candidate
        What was found.
    same : float
        Strain that is not noticeable.

    Returns
    -------
    list of _Candidate
    """
    n_operations = len(given.action.bodies)
    if not candidates or n_operations == 1:
        return []
    best = _choose(candidates, same)
    if best.order == n_operations:
        return []
    symmetry, arrangement = given.symmetry, best.arrangement
    action = symmetry.action(symmetry.full.members, arrangement.cell)
    found = _near_symmetries(
        symmetry, given.shapes.compare(action, arrangement, NEARLY_EXACT)
    )
    return _settle_from(
        given, arrangement, [m for m in found if len(m) > best.order]
    )


def _near_symmetries(
    symmetry: Symmetry, comparison: Comparison
) -> list[NDArray[np.int64]]:
    """Return the groups that an arrangement nearly has, without repeats."""
    chosen = [
        np.flatnonzero(comparison.turns <= limit) for limit in TURN_LIMITS
    ]
    found = {m.tobytes(): m for m in symmetry.closed_groups(chosen)}
    return [*found.values()]


def _settle_from(
    given: _Given, arrangement: Arrangement, groups: list[NDArray[np.int64]]
) -> list[_Candidate]:
    """Relax an arrangement once with each of some groups.

    Parameters
    ----------
    given : _Given
        The blocks and their symmetry.
    arrangement : Arrangement
        Where to start. It nearly has the symmetry of the groups.
    groups : list of numpy.ndarray of int
        Numbers of their operations in the full group.

    Returns
    -------
    list of _Candidate
    """
    symmetry = given.symmetry
    candidates = []
    for members in groups:
        action = symmetry.action(members, arrangement.cell)
        comparison = given.shapes.compare(action, arrangement)
        start = symmetrized(symmetry, action, comparison, arrangement)
        relaxed = given.relax(action, start, MAX_STEPS)
        candidates.append(_candidate(given, members, action, relaxed))
    return candidates


def _leave_ridges(
    given: _Given, candidates: list[_Candidate], same: float
) -> list[_Candidate]:
    """Follow motions that break the symmetry and lower the strain.

    An arrangement that was relaxed with a symmetry can lie on a ridge: any
    step to its side leads down, but the symmetry forbids it. Rounding errors
    would decide whether a relaxation with less symmetry leaves the ridge,
    so it is pushed.

    Parameters
    ----------
    given : _Given
        The blocks and their symmetry.
    candidates : list of _Candidate
        What was found.
    same : float
        Strain that is not noticeable.

    Returns
    -------
    list of _Candidate
        The same ones, the best of them relaxed to its end, and those found
        below it.
    """
    found, latest = [*candidates], candidates
    while latest and len(found) < len(candidates) + MAX_GROUPS:
        best = _choose(latest, same)
        if best.strain <= same or best.order == 1:
            break
        finished = _finished(given, best)
        found = [finished if c is best else c for c in found]
        latest = _pushed(given, finished)
        found += latest
        if not any(
            _tolerated(c.strain, same) < finished.strain for c in latest
        ):
            break
    return found


def _pushed(given: _Given, candidate: _Candidate) -> list[_Candidate]:
    """Relax a candidate with less symmetry where that lowers its strain.

    Parameters
    ----------
    given : _Given
        The blocks and their symmetry.
    candidate : _Candidate
        Has the least strain that its symmetry allows.

    Returns
    -------
    list of _Candidate
        None if it is a minimum.
    """
    model, symmetry = given.model, given.symmetry
    arrangement = candidate.arrangement
    group = symmetry.subgroup(candidate.members)
    whole = symmetry.action(group.members, arrangement.cell)
    found = []
    for subgroup in symmetry.subgroups(group, set()):
        action = symmetry.action(subgroup.members, arrangement.cell)
        motions = breaking_motions(whole, action, symmetry.layers)
        if not 0 < motions.shape[1] <= MAX_BREAKING_MOTIONS:
            continue
        # The operations that a subgroup of half the size lacks turn the
        # motion around.
        halved = 2 * len(subgroup.members) == len(group.members)
        with given.symmetric_shapes(whole, arrangement):
            starts = _below(model, arrangement, motions, both_ways=not halved)
        for start in starts:
            relaxed = given.relax(action, start, MAX_STEPS)
            found.append(_candidate(given, subgroup.members, action, relaxed))
    return found


def _below(
    model: RigidBlocks,
    arrangement: Arrangement,
    motions: scipy.sparse.csr_matrix,
    both_ways: bool,
) -> list[Arrangement]:
    """Return arrangements of less strain beside one that is on a ridge.

    Parameters
    ----------
    model : RigidBlocks
        The joined blocks.
    arrangement : Arrangement
        No motion changes its strain at first.
    motions : scipy.sparse.csr_matrix
        The motions that may lead down.
    both_ways : bool
        Whether the opposite motion leads to another structure.

    Returns
    -------
    list of Arrangement
        One for each way, none if the arrangement is a minimum.
    """
    motion, curvature = model.softest_motion(arrangement, motions)
    if curvature >= 0:
        return []
    level, found = model.strain(arrangement), []
    for sense in (1, -1) if both_ways else (1,):
        starts = [
            model.moved(arrangement, sense * push * motion) for push in PUSHES
        ]
        strains = [model.strain(start) for start in starts]
        if min(strains) < level:
            found.append(starts[int(np.argmin(strains))])
    return found


def _candidate(
    given: _Given,
    members: NDArray[np.int64],
    action: Action,
    relaxed: tuple[Arrangement, float],
) -> _Candidate:
    """Describe a relaxed arrangement and the group it was relaxed with."""
    return _Candidate(
        *relaxed,
        kept_strains(action, given.symmetry.layers),
        members,
        skew(given.model.placed.cell, action.rotations),
        given.comparison.turns[members].max(),
        given.symmetry.symbol(members),
    )


def _settle_bends(given: _Given, same: float) -> list[_Candidate]:
    """Lay bent and stepped linkers anew in every way that is worth trying.

    The groups are visited downwards from that of all operations that the
    shapes of the blocks allow. An arrangement without noticeable strain ends
    the search after the groups of the same size, as no smaller one can do
    better. Otherwise it goes on below the best group of a step, as long as
    that is noticeably better than those above it, and below all groups that
    the blocks cannot have.

    Parameters
    ----------
    given : _Given
        The arrangement to start from.
    same : float
        Strain that is not noticeable.

    Returns
    -------
    list of _Candidate
    """
    bends = _Bends(given)
    symmetry = given.symmetry
    candidates: list[_Candidate] = []
    best = np.inf
    budget = MAX_RELAXED_BLOCKS
    fitting = 0  # Size of the groups that leave no noticeable strain.
    seen: set[bytes] = set()
    level = [symmetry.common(given.comparison)]
    n_groups = 1
    for _ in range(MAX_DEPTH + 1):
        impossible, possible = [], []
        for group in level:
            if len(group.members) < fitting:
                return candidates
            attempt = bends.settle(group.members, same)
            budget -= attempt.n_relaxed * given.model.n
            if attempt.strain is None:
                impossible.append(group)
                continue
            possible.append((attempt.strain, group))
            candidates += attempt.candidates
            if attempt.strain <= same:
                fitting = len(group.members)
            if budget < 0:
                return candidates
        if fitting:
            return candidates
        parents = impossible
        if possible:
            strain, group = min(possible, key=lambda pair: pair[0])
            if strain < best - same:
                best = strain
                parents = [*impossible, group]
        level = []
        for parent in parents:
            level += symmetry.subgroups(parent, seen)
        level.sort(key=lambda group: -len(group.members))
        level = level[: MAX_GROUPS - n_groups]
        n_groups += len(level)
    return candidates


class _Attempt(NamedTuple):
    """What came out of the starts that a group allows.

    Attributes
    ----------
    strain : float or None
        The least strain, or None if the blocks cannot have the symmetry.
    candidates : list of _Candidate
        Those arrangements that a larger group did not lead to already.
    n_relaxed : int
        How many arrangements were relaxed.
    """

    strain: float | None
    candidates: list[_Candidate]
    n_relaxed: int


@dataclass(slots=True)
class _Way:
    """What comes out of a start if atoms have no size in the first steps.

    Attributes
    ----------
    least : float
        The strain when they get their size back, without that of the atoms.
    path : Path
        The first steps with it.
    end : Path or None
        Those after them, if they were taken already.
    """

    least: float
    path: Path
    end: Path | None = None


class _Bends:
    """Starts of the search for the sides that linkers lean to.

    The bend of a bent linker lies on one side of the line between its
    neighbors. A stepped linker leaves this line to one side at its start and
    to the opposite one at its end. The start is where its axis begins.

    Parameters
    ----------
    given : _Given
        The arrangement to start from.
    """

    def __init__(self, given: _Given) -> None:
        """Find the line and the sides of every bent or stepped linker."""
        self.given = given
        self.model = model = given.model
        self.action = given.action
        self.linkers = np.flatnonzero(model.bent | model.stepped)
        self.number = {int(k): i for i, k in enumerate(self.linkers)}
        self.own_axes = self._find_own_axes()
        self.tried: list[tuple[NDArray[np.float64], float]] = []
        self.best: float = np.inf
        self.back = np.swapaxes(self.action.turns, 1, 2)
        cell = self.action.cell
        self.reference = unit(REFERENCE @ cell)
        self.axes, self.leans = self._sides(given.symmetry.net.vectors() @ cell)
        self.senses = self._find_senses()

    def _sides(
        self, vectors: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], dict[int, NDArray[np.float64]]]:
        """Return the line of every linker and to which side it may lean.

        Parameters
        ----------
        vectors : numpy.ndarray of shape (m, 3)
            Vectors of the joints when every block is at the mean of its
            neighbors.

        Returns
        -------
        axes : numpy.ndarray of shape (n, 3)
            Direction of the line between the neighbors, zero for nodes.
        leans : dict of int to numpy.ndarray
            Direction across it towards the other joints of the neighbors,
            for a stepped linker those of the neighbor at its start. It is
            zero if they cancel each other.
        """
        model = self.model
        arms = unit(vectors)
        total = np.zeros((model.n, 3))
        np.add.at(total, model.first[:, 0], arms)
        np.add.at(total, model.second[:, 0], -arms)
        outward: dict[
            int, dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]]
        ] = {int(k): {} for k in self.linkers}
        for sides, others, sign in (
            (model.first, model.second, 1),
            (model.second, model.first, -1),
        ):
            for (body, point), (other, _), arm in zip(
                sides.tolist(), others.tolist(), sign * arms, strict=True
            ):
                if body in outward:
                    outward[body][point] = arm, total[other] + arm
        axes, leans = np.zeros((model.n, 3)), {}
        for body, ends in outward.items():
            (start, near), (stop, far) = ends[0], ends[1]
            axis = unit(stop - start)
            sense = 1 if axis @ self.reference > 0 else -1
            axes[body] = sense * axis
            lean = sense * (near - far) if model.stepped[body] else near + far
            leans[body] = lean - (lean @ axis) * axis
        return axes, leans

    def _find_senses(self) -> NDArray[np.int64]:
        """Return the sign that each operation gives to the side of a block.

        It is -1 for a stepped linker whose image has its start where the
        linker has its end.

        Returns
        -------
        numpy.ndarray of shape (g, n)
        """
        turned = np.einsum("bi,gij->gbj", self.axes, self.action.turns)
        along = np.einsum("gbj,gbj->gb", turned, self.axes[self.action.bodies])
        return np.where(self.model.stepped & (along < 0), -1, 1)

    def _choices(
        self, members: NDArray[np.int64], action: Action, body: int
    ) -> list[NDArray[np.float64]]:
        """Return the sides that a linker may lean to, best guess first.

        Only a direction that all operations keep that leave the linker in
        place is possible.
        """
        axis, lean = self.axes[body], self.leans[body]
        across = np.eye(3) - np.outer(axis, axis)
        fixed = action.bodies[:, body] == body
        senses = self.senses[members[fixed], body, None, None]
        kept = kept_directions(across @ (senses * action.turns[fixed]) @ across)
        if not len(kept):
            return []
        clear = np.linalg.norm(lean) > 1e-3
        toward = lean if clear else across @ self.reference
        if len(kept) == 1:
            side = kept[0] @ toward
            if abs(side) < 1e-3:
                side = kept[0] @ self.reference
            return [
                kept[0] * sign * (1 if side > 0 else -1) for sign in (1, -1)
            ]
        toward = unit(toward)
        beside = np.cross(axis, toward)
        return [
            np.cos(angle) * toward + np.sin(angle) * beside
            for angle in np.radians(BEND_ANGLES)
        ]

    def settle(self, members: NDArray[np.int64], same: float) -> _Attempt:
        """Relax the starts that a group allows.

        Parameters
        ----------
        members : numpy.ndarray of int
            Its elements in the full group.
        same : float
            Strain that is not noticeable.

        Returns
        -------
        _Attempt
        """
        given = self.given
        action = self.action.subset(members)
        first, element = action.orbits()
        bodies = [int(k) for k in self.linkers if first[k] == k]
        choices = [self._choices(members, action, body) for body in bodies]
        if not all(choices):
            return _Attempt(None, [], 0)

        placed = symmetrized(
            given.symmetry,
            action,
            given.comparison.subset(members),
            self.model.placed,
        )
        motions = symmetric_motions(action, given.symmetry.layers)
        found: list[_Candidate] = []
        ways: list[_Way] = []
        least, n_relaxed = np.inf, 0
        for sides in _combinations(choices):
            start = self._laid(
                action, element, placed, dict(zip(bodies, sides, strict=True))
            )
            if least == np.inf and not self._obeys(action, start):
                return _Attempt(None, [], 0)
            bends = self._bends_of(start)
            strain = self._known(bends)
            if strain is None:
                n_relaxed += 1
                with given.symmetric_shapes(action, start):
                    path, is_new = self._try(motions, start, same, ways)
                strain = path.strains[-1]
                self.tried.append((bends, strain))
                self.best = min(self.best, strain)
                if is_new:
                    relaxed = path.arrangement, strain
                    found.append(_candidate(given, members, action, relaxed))
            least = min(least, strain)
        return _Attempt(least, found, n_relaxed)

    def _bends_of(self, arrangement: Arrangement) -> NDArray[np.float64]:
        """Return to which side each linker leans, zero for nodes."""
        rotations = arrangement.rotations[self.linkers]
        sides = self._turned_axes(arrangement)[:, 1]
        bends = np.zeros((self.model.n, 3))
        bends[self.linkers] = np.einsum("mi,mij->mj", sides, rotations)
        return bends

    def _known(self, bends: NDArray[np.float64]) -> float | None:
        """Return the strain that an equivalent start has led to, or None.

        A start that a larger group has led to keeps the symmetry of that
        group while it relaxes, so nothing new can come out of it. The same
        holds for the image of a start under any operation of the joints.
        """
        if not self.tried:
            return None
        # Operation g maps block b onto bodies[g, b]. Few linkers tell most of
        # the operations apart.
        bodies = self.action.bodies
        some = self.linkers[:: max(1, len(self.linkers) // 4)]
        known = np.array([bends for bends, _ in self.tried])
        images = np.einsum(
            "kgbi,gij->kgbj", known[:, bodies[:, some]], self.back
        )
        images *= self.senses[:, some, None]
        far = np.abs(images - bends[some]).max(axis=(2, 3))
        for k, g in np.argwhere(far < SAME_BEND):
            image = known[k, bodies[g]] @ self.back[g]
            image *= self.senses[g, :, None]
            if np.abs(image - bends).max() < SAME_BEND:
                _, strain = self.tried[int(k)]
                return strain
        return None

    def _try(
        self,
        motions: scipy.sparse.csr_matrix,
        start: Arrangement,
        same: float,
        ways: list[_Way],
    ) -> tuple[Path, bool]:
        """Relax a start.

        In many drafts the linkers are in each other's way, and a relaxation
        that never lets them pass gets stuck. So the first steps are taken as
        if atoms had no size. Where the atoms add strain after that, they are
        also taken with it, and the better way is followed.

        Parameters
        ----------
        motions : scipy.sparse.csr_matrix
            Motions that keep the symmetry.
        start : Arrangement
            Where the linkers lean to the sides that are tried.
        same : float
            Strain that is not noticeable.
        ways : list of _Way
            Those that other starts with this symmetry took. Many starts are
            the same one as soon as the linkers have passed each other.

        Returns
        -------
        path : Path
        is_new : bool
            Whether no other start has led there.
        """
        model = self.model
        goal = _tolerated(self.best, same)
        model.clearance = 0.0
        free = model.descend(start, motions, FIRST_STEPS, goal)
        model.clearance = 1.0
        least = free.strains[-1]
        after = model.strain(free.arrangement)
        for way in ways:
            if (
                abs(way.least - least) < SAME_WAY * max(least, same)
                and abs(way.path.strains[0] - after) < SAME_WAY * after
            ):
                break
        else:
            way = _Way(
                least,
                model.descend(free.arrangement, motions, FIRST_STEPS, goal),
            )
            ways.append(way)
        strain = way.path.strains[-1]
        if (
            strain > least + NO_HINDRANCE * same
            or _is_falling(free, same)
            or _is_falling(way.path, same)
        ):
            straight = model.descend(start, motions, FIRST_STEPS, goal)
            if straight.strains[-1] < strain:
                return self._followed(straight, motions, goal), True
        if way.end is not None:
            return way.end, False
        way.end = self._followed(way.path, motions, goal)
        return way.end, True

    def _followed(
        self, path: Path, motions: scipy.sparse.csr_matrix, goal: float
    ) -> Path:
        """Go on with the first steps unless they led to a minimum."""
        if path.is_done:
            return path
        return self.model.descend(path.arrangement, motions, MAX_STEPS, goal)

    def _obeys(self, action: Action, arrangement: Arrangement) -> bool:
        """Return whether all blocks have the symmetry of a group."""
        comparison = self.given.shapes.compare(
            action, arrangement, NEARLY_EXACT
        )
        return bool(comparison.turns.max() < TURN_LIMITS[-1])

    def _laid(
        self,
        action: Action,
        element: NDArray[np.int64],
        arrangement: Arrangement,
        sides: dict[int, NDArray[np.float64]],
    ) -> Arrangement:
        """Turn linkers so that they lean to the given sides.

        Parameters
        ----------
        action : Action
            Operations of the group.
        element : numpy.ndarray of int, shape (n,)
            What leads to each block from the first of its equivalents.
        arrangement : Arrangement
            A symmetric arrangement.
        sides : dict of int to numpy.ndarray
            Direction for the first linker of each set of equivalents.
        """
        model = self.model
        centers = arrangement.centers.copy()
        rotations = arrangement.rotations.copy()
        first = action.bodies.min(axis=0)
        own_axes = self._turned_axes(arrangement)
        for body, side in sides.items():
            local = own_axes[self.number[body]]
            rotation = local.T @ _axes_of(self.axes[body], side)
            # The center of the connection points stays on the line. That of
            # a hinge is its atom.
            shift = -model.points[body].mean(axis=0) @ rotation
            images = np.flatnonzero(first == body)
            chosen = element[images]
            rotations[images] = self._images(
                action, chosen, body, images, rotation
            )
            centers[images] += shift @ action.turns[chosen]
        return Arrangement(centers, rotations, arrangement.cell)

    def _find_own_axes(self) -> NDArray[np.float64]:
        """Return the line of each linker and its side in the axes of the block.

        Returns
        -------
        numpy.ndarray of shape (k, 3, 3)
            The direction from the first connection point to the second one,
            the side, and the normal of both.
        """
        axes = []
        for body in self.linkers:
            points = self.model.points[body]
            directions = self.model.directions[body]
            if self.model.stepped[body]:
                side = directions[0] - directions[1]
            else:
                # The atoms are on the side that the connections point away
                # from.
                side = -directions.sum(axis=0)
            axes.append(_axes_of(unit(points[1] - points[0]), side))
        return np.reshape(axes, (-1, 3, 3))

    def _turned_axes(self, arrangement: Arrangement) -> NDArray[np.float64]:
        """Return the same with the direction from start to end.

        How a linker is turned tells the end that is at its start. The side of
        a stepped one belongs to the direction, so both change together.
        """
        rotations = arrangement.rotations[self.linkers]
        along = np.einsum(
            "mi,mij,mj->m",
            self.own_axes[:, 0],
            rotations,
            self.axes[self.linkers],
        )
        sense = np.where(along > 0, 1, -1)
        stepped = self.model.stepped[self.linkers]
        signs = np.column_stack(
            [sense, np.where(stepped, sense, 1), np.where(stepped, 1, sense)]
        )
        turned: NDArray[np.float64] = signs[:, :, None] * self.own_axes
        return turned

    def _images(
        self,
        action: Action,
        chosen: NDArray[np.int64],
        body: int,
        images: NDArray[np.int64],
        rotation: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the rotations of blocks that are images of another one.

        Parameters
        ----------
        action : Action
            Operations of the group.
        chosen : numpy.ndarray of int, shape (k,)
            Those that lead to the images.
        body : int
            The other block.
        images : numpy.ndarray of int, shape (k,)
            The images. The block itself may be one of them.
        rotation : numpy.ndarray of shape (3, 3)
            How the block is turned.
        """
        shapes = self.given.shapes
        source = np.flatnonzero(shapes.owners == body)
        targets = action.points[chosen][:, source]
        products = np.zeros((len(chosen), 3, 3))
        for v in (shapes.points, shapes.directions):
            products += np.einsum("kpi,pj->kij", v[targets], v[source])
        turned = best_rotations(products @ (rotation @ action.turns[chosen]))
        turned[images == body] = rotation
        return turned


def _is_falling(path: Path, same: float) -> bool:
    """Return whether the strain still changes when a path ends."""
    strains = path.strains
    if path.is_done or len(strains) < 3:
        return False
    return strains[-3] - strains[-1] > STEADY * max(strains[-1], same)


def _combinations(
    choices: list[list[NDArray[np.float64]]],
) -> list[tuple[NDArray[np.float64], ...]]:
    """Return which sides are tried together, one for each linker.

    Parameters
    ----------
    choices : list of list of numpy.ndarray
        The sides of each linker, best guess first.

    Returns
    -------
    list of tuple of numpy.ndarray
        All combinations if they are few. Otherwise all linkers go on to
        their next side at the same time.
    """
    if math.prod(map(len, choices)) <= MAX_COMBINATIONS:
        return [*itertools.product(*choices)]
    return [
        tuple(directions[k % len(directions)] for directions in choices)
        for k in range(max(map(len, choices)))
    ]


def _axes_of(
    along: NDArray[np.float64], towards: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return a right-handed set of axes from a direction and a side."""
    across = unit(towards - (towards @ along) * along)
    return np.array([along, across, np.cross(along, across)])
