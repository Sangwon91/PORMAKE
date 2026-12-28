"""Let all blocks of a structure settle, together with its cell.

A builder that puts every linker on the straight line between two nodes bends
the joints of linkers that are themselves bent, like an imidazolate or the
oxygen of a zeolite. In the crystal the nodes turn, the linkers move off the
line and nothing is strained. :func:`settle` finds such an arrangement: it
moves and turns rigid blocks, and strains the cell, until the joints are as
good as they can be (:mod:`pormake.assembly.rigid_blocks`). Joints, bonds and their
lattice translations stay as they are, and so does the hand of every block.

Blocks that were cut from one crystal, each bond at its midpoint, fit together
without any gap or bend. If this fit leaves no block and no cell vector free to
move, it is the result, because the directions of the bonds say more than the
angles that neighboring planes prefer.

Otherwise four things make the result more than the nearest minimum.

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
    to is followed once. A start that is worse than another one even without
    contacts is given up.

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
    tried. So is the one with the least strain. The given arrangement is kept if the gain over it is that small,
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
tell the largest volume that the joints allow. The search keeps at least
half of it unless the directions of the bonds fix a smaller cell.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, override

import numpy as np
import scipy.sparse
from numpy.typing import ArrayLike, NDArray

from ..blocks.building_block import BuildingBlock
from .block_images import Action, Comparison
from .candidates import (
    TURN_LIMITS,
    Candidate,
    Given,
    choose_candidate,
    last_steps,
    make_candidate,
    relaxed_to_the_end,
    tolerated,
)
from .joint_net import Frame, standard_frame
from .joint_symmetry import (
    NEARLY_EXACT,
    Symmetry,
    breaking_motions,
    cell_operations,
    kept_strains,
    skew,
    symmetric_motions,
    symmetrized,
)
from .leaning_linkers import FIRST_STEPS, MAX_GROUPS, settle_bends
from .moving_vectors import Arrangement, Residuals
from .relaxation import MAX_DENSE, MAX_STEPS
from .rigid_blocks import RigidBlocks
from .strands import is_relinked
from .twist import STRETCH_WEIGHT

# Strain per joint that the shapes of blocks can cause alone, since they are
# not known better: that of a gap of 0.01 angstrom or a bend of 1.5 degrees.
SAME_STRAIN = 0.01

# A cell is symmetric if its lattice vectors deviate from it by less than this
# fraction, which corresponds to 0.06 degrees.
SAME_CELL = 1e-3

# Norm of weighted gaps, half-length differences and bends. A motion of one
# angstrom or radian must change them by more than this to count as fixed.
JOINT_PRECISION = 1e-3

# Atoms that overlap are kept apart by these factors more than necessary, one
# after the other, until the balance of forces leaves them clear.
CLEARANCES = (1.01, 1.02, 1.04, 1.08)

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

# At this size following an arrangement to convergence can cost more than
# finding all the candidates. Check the linking of strands before doing so.
MIN_BLOCKS_FOR_EARLY_CHECK = 600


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
    fixed_by_joints : bool
        Whether the joints fit exactly and leave no freedom to move.
    """

    blocks: Sequence[BuildingBlock]
    cell: NDArray[np.float64]
    changed: bool
    strain_before: float
    strain: float
    space_group: str
    folded: bool
    fixed_by_joints: bool = False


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
    keep_cell: bool = False,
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
        Keep the chosen volume if the joints leave it free. By default
        it may lose up to half of the largest volume that the joints allow.
    keep_cell : bool, optional
        Return the blocks to the given cell and let them settle there.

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

    given = Given(model)
    fit, rigid = _join_halves(given, keep_cell, model.placed)
    model.min_volume = (
        abs(np.linalg.det(model.placed.cell))
        if keep_volume
        else given.symmetry.min_volume(model.placed.cell)
    )
    chosen = _search(given, before, same, None if rigid else fit)
    if rigid and fit is not None:
        exact = _best_fit(given, fit, chosen, before - same)
        if exact is not None:
            arrangement, strain = exact
            return _result(
                frame,
                model,
                arrangement,
                before,
                strain,
                "P1",
                fixed_by_joints=True,
            )
    if chosen is None:
        return unchanged
    best, arrangement, strain = chosen
    if keep_cell:
        # First find which way the linkers lean. Then keep the measured
        # lattice while the blocks find their places in it.
        arrangement, strain = _in_fixed_cell(model, arrangement)
        if strain > before or is_relinked(model, arrangement):
            return unchanged
    symbol = "" if keep_cell else best.space_group
    return _result(frame, model, arrangement, before, strain, symbol)


def _search(
    given: Given, before: float, same: float, fit: Arrangement | None
) -> tuple[Candidate, Arrangement, float] | None:
    """Compare the ways linkers can lean and the minima they lead to."""
    model = given.model
    leaning = (model.bent | model.stepped).any()
    candidates = settle_bends(given, same) if leaning else []
    if not any(c.strain <= same for c in candidates):
        candidates += _settle_as_placed(given, freely=not candidates)
        candidates = _leave_ridges(given, candidates, same)
        # The starts of bent and stepped linkers already try moving
        # through obstacles before turning on contacts.
        if not leaning and fit is not None:
            candidates += _from_joints(given, fit, candidates, same)
    candidates += _with_hidden_symmetry(given, candidates, same)
    return _choose_improvement(given, candidates, before, same)


def _result(
    frame: Frame,
    model: RigidBlocks,
    arrangement: Arrangement,
    before: float,
    strain: float,
    symbol: str,
    *,
    fixed_by_joints: bool = False,
) -> Settled:
    """Return the blocks and lattice in their original order and axes."""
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
        symbol,
        not fixed_by_joints
        and bool(abs(np.linalg.det(arrangement.cell)) < model.min_volume),
        fixed_by_joints,
    )


class _Halves(RigidBlocks):
    """Close each gap and make the two halves of each bond collinear."""

    @override
    def _rows(self, arrangement: Arrangement) -> Residuals:
        rows = Residuals(self.n_motions)
        self._add_joints(rows, arrangement, self._turning.turned(arrangement))
        return rows


def _length_error(model: RigidBlocks) -> float:
    """Count each difference of half lengths as a gap of that size."""
    lengths = [
        np.linalg.norm(
            b.connection_points - b.atoms.positions[g.attached], axis=1
        )
        for b, g in zip(model.blocks, model.groups, strict=True)
    ]
    return STRETCH_WEIGHT * sum(
        (lengths[a][i] - lengths[b][j]) ** 2
        for (a, i), (b, j) in zip(model.first, model.second, strict=True)
    )


def _join_halves(
    given: Given, keep_cell: bool, start: Arrangement
) -> tuple[Arrangement | None, bool]:
    """Fit just the joints and tell whether they fix the whole structure.

    A joint fixes three coordinates and two angles. Three common translations
    are free. The cell moves by symmetric strains, so a common rotation is
    already excluded. Check the rank only for small dense systems.
    """
    model = given.model
    if (
        keep_cell
        or len(given.symmetry.layers)
        or model.n_motions > MAX_DENSE
        or model.hinges.any()
    ):
        return None, False
    joints = np.column_stack([model.first, model.second, model.images])
    halves = _Halves(model.blocks, joints, model.placed.cell)
    halves.clearance = 0.0
    fit, cost = halves.relax(start)
    if model.closest(fit) < 1:
        return None, False
    free = model.n_motions - 3
    if (
        cost > JOINT_PRECISION**2
        or 5 * len(model.first) < free
        or any(b.has_several_bonds for b in model.blocks)
        or cost + _length_error(model) > JOINT_PRECISION**2
    ):
        return fit, False
    # Fix the first centre. Any remaining freedom, including a free twist
    # about two collinear bonds, leaves the choice to the ordinary search.
    _, jacobian = halves.residuals(fit)
    fixed = np.linalg.matrix_rank(
        jacobian[:, 3:].toarray(), tol=JOINT_PRECISION
    )
    return fit, bool(fixed == free)


def _best_fit(
    given: Given,
    fit: Arrangement,
    chosen: tuple[Candidate, Arrangement, float] | None,
    limit: float,
) -> tuple[Arrangement, float] | None:
    """The joints can close in more than one isolated arrangement.

    Try closing them from the best turn of the linkers too. Compare
    contacts and twists without a volume penalty for either rigid fit.
    """
    model = given.model
    fits = [fit]
    if chosen is not None:
        other, rigid = _join_halves(given, False, chosen[1])
        if rigid and other is not None:
            fits.append(other)
    minimum, model.min_volume = model.min_volume, 0.0
    best = None
    for arrangement in fits:
        strain = model.strain(arrangement)
        if strain < limit and not is_relinked(model, arrangement):
            best = arrangement, strain
            limit = strain
    model.min_volume = minimum
    return best


def _from_joints(
    given: Given, fit: Arrangement, candidates: list[Candidate], same: float
) -> list[Candidate]:
    """Try the far side of an obstacle, with the full strain restored.

    A contact or a preference for flat groups can hold the structure in
    another minimum. Keep the new start only if it saves more than errors
    in the blocks can explain, even against the best existing candidate.
    """
    least = min((c.strain for c in candidates), default=np.inf)
    if least <= same or abs(np.linalg.det(fit.cell)) < given.model.min_volume:
        return []
    relaxed = given.model.relax(fit)
    if tolerated(relaxed[1], same) >= least:
        return []
    identity = np.array([0], dtype=np.int64)
    action = given.symmetry.action(identity, fit.cell)
    return [make_candidate(given, identity, action, relaxed)]


def _in_fixed_cell(
    model: RigidBlocks, start: Arrangement
) -> tuple[Arrangement, float]:
    """Keep the fractional centers and allow only shifts and turns."""
    cell = model.placed.cell
    centers = start.centers @ np.linalg.solve(start.cell, cell)
    start = start._replace(cell=cell, centers=centers)
    moves = model.n_motions - 6
    motions = scipy.sparse.eye(model.n_motions, moves, format="csr")
    return model.relax(start, motions)


def _choose_improvement(
    given: "Given", candidates: list[Candidate], before: float, same: float
) -> tuple[Candidate, Arrangement, float] | None:
    """Return the best candidate that improves the given arrangement.

    Rank candidates with symmetric blocks. Return the winner together with
    its arrangement and strain using the actual blocks. Try the next one
    if those blocks are too irregular or the strands passed through each
    other. For large nets check the strands before the final relaxation too.
    Keep the given arrangement if the gain over ``before`` is within ``same``
    and the symmetry has not improved.
    """
    # Order is worth a little strain if there would be none to pay with
    # symmetric blocks.
    model = given.model
    limit = tolerated(before, same)
    closest = min(1.0, model.closest(model.placed))
    while candidates:
        found = choose_candidate(candidates, same)
        candidates = [
            c for c in candidates if c is not found and c.strain < before - same
        ]
        if model.n >= MIN_BLOCKS_FOR_EARLY_CHECK and is_relinked(
            model, found.arrangement
        ):
            continue
        best = _in_best_place(given, relaxed_to_the_end(given, found), same)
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
    return None


def _in_best_place(
    given: "Given", candidate: Candidate, same: float
) -> Candidate:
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
            places.append(
                make_candidate(given, members, action, (start, strain))
            )
    if len(places) == 1:
        return candidate
    others = [relaxed_to_the_end(given, place) for place in places[1:]]
    return choose_candidate([candidate, *others], same)


def _motions_of(
    given: "Given", candidate: Candidate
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
    given: "Given", action: Action, strains: NDArray[np.float64]
) -> list[scipy.sparse.csr_matrix]:
    """Return motions of blocks with a symmetry or without, in the same cells.

    Parameters
    ----------
    given : Given
        The blocks and their symmetry.
    action : Action
        The operations that the blocks may keep.
    strains : numpy.ndarray of shape (k, 6)
        What the cell may do. The operations keep it.

    Returns
    -------
    list of scipy.sparse.csr_matrix
        The narrower choice first, or only one if there is no symmetry.
    """
    n_turns = 6 * given.model.n
    layers = given.symmetry.layers
    symmetric = symmetric_motions(action, layers)[:n_turns]
    # The last columns are the strains that the operations allow.
    symmetric = symmetric[:, : -len(kept_strains(action, layers)) or None]
    free = scipy.sparse.identity(n_turns)
    # Without a symmetry both are the same.
    choices = [symmetric, free] if symmetric.shape[1] < n_turns else [free]
    return [
        scipy.sparse.csr_matrix(
            scipy.sparse.block_diag([blocks, strains.T], "csr")
        )
        for blocks in choices
    ]


def _in_given_lattice(
    given: "Given", candidate: Candidate, found: _Relaxed, same: float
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
    given : Given
        The given arrangement.
    candidate : Candidate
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
        start, cost = model.relax(start, motions[0], last_steps(motions[0]))
    held = candidate._replace(arrangement=start, strain=cost)
    own = _Relaxed(*_with_own_shapes(model, held, motions[-1], same), motions)
    return own if own.strain < tolerated(strain, same) else found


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
    candidate: Candidate,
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
    return model.relax(candidate.arrangement, motions, last_steps(motions))


def _settle_as_placed(given: Given, freely: bool) -> list[Candidate]:
    """Relax the given arrangement with the symmetry that it nearly has.

    Parameters
    ----------
    given : Given
        The arrangement to start from.
    freely : bool
        Whether to relax it without any symmetry, too.

    Returns
    -------
    list of Candidate
    """
    found = _near_symmetries(given.symmetry, given.comparison)
    if freely:
        found.append(np.array([0]))
    return _settle_from(given, given.model.placed, found)


def _with_hidden_symmetry(
    given: Given, candidates: list[Candidate], same: float
) -> list[Candidate]:
    """Relax the best candidates with more symmetry if they nearly have that.

    A symmetry may only show once the worst strain is gone. It may also have
    been left out of the search, which cannot try all groups, or have led to
    another arrangement there. So the candidate with the least strain is looked
    at as well: it must not lose to a worse one for a symmetry that it has.

    Parameters
    ----------
    given : Given
        The blocks and their symmetry.
    candidates : list of Candidate
        What was found.
    same : float
        Strain that is not noticeable.

    Returns
    -------
    list of Candidate
    """
    if not candidates:
        return []
    best = choose_candidate(candidates, same)
    least = min(candidates, key=lambda c: c.strain)
    found = _with_more_symmetry(given, best)
    if least.strain < best.strain - same:
        found += _with_more_symmetry(given, least)
    return found


def _with_more_symmetry(given: Given, candidate: Candidate) -> list[Candidate]:
    """Relax a candidate with each larger group that it nearly has."""
    if candidate.order == len(given.action.bodies):
        return []
    symmetry, arrangement = given.symmetry, candidate.arrangement
    action = symmetry.action(symmetry.full.members, arrangement.cell)
    found = _near_symmetries(
        symmetry, given.shapes.compare(action, arrangement, NEARLY_EXACT)
    )
    return _settle_from(
        given, arrangement, [m for m in found if len(m) > candidate.order]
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
    given: Given, arrangement: Arrangement, groups: list[NDArray[np.int64]]
) -> list[Candidate]:
    """Relax an arrangement once with each of some groups.

    Parameters
    ----------
    given : Given
        The blocks and their symmetry.
    arrangement : Arrangement
        Where to start. It nearly has the symmetry of the groups.
    groups : list of numpy.ndarray of int
        Numbers of their operations in the full group.

    Returns
    -------
    list of Candidate
    """
    symmetry = given.symmetry
    candidates = []
    for members in groups:
        action = symmetry.action(members, arrangement.cell)
        comparison = given.shapes.compare(action, arrangement)
        start = symmetrized(symmetry, action, comparison, arrangement)
        relaxed = given.relax(action, start, MAX_STEPS)
        candidates.append(make_candidate(given, members, action, relaxed))
    return candidates


def _leave_ridges(
    given: Given, candidates: list[Candidate], same: float
) -> list[Candidate]:
    """Follow motions that break the symmetry and lower the strain.

    An arrangement that was relaxed with a symmetry can lie on a ridge: any
    step to its side leads down, but the symmetry forbids it. Rounding errors
    would decide whether a relaxation with less symmetry leaves the ridge,
    so it is pushed.

    Parameters
    ----------
    given : Given
        The blocks and their symmetry.
    candidates : list of Candidate
        What was found.
    same : float
        Strain that is not noticeable.

    Returns
    -------
    list of Candidate
        The same ones, the best of them relaxed to its end, and those found
        below it.
    """
    found, latest = [*candidates], candidates
    while latest and len(found) < len(candidates) + MAX_GROUPS:
        best = choose_candidate(latest, same)
        if best.strain <= same or best.order == 1:
            break
        finished = relaxed_to_the_end(given, best)
        found = [finished if c is best else c for c in found]
        latest = _pushed(given, finished)
        found += latest
        if not any(tolerated(c.strain, same) < finished.strain for c in latest):
            break
    return found


def _pushed(given: Given, candidate: Candidate) -> list[Candidate]:
    """Relax a candidate with less symmetry where that lowers its strain.

    Parameters
    ----------
    given : Given
        The blocks and their symmetry.
    candidate : Candidate
        Has the least strain that its symmetry allows.

    Returns
    -------
    list of Candidate
        None if it is a minimum.
    """
    model, symmetry = given.model, given.symmetry
    arrangement = candidate.arrangement
    group = symmetry.subgroup(candidate.members)
    whole = symmetry.action(group.members, arrangement.cell)
    found = []
    for subgroup in symmetry.subgroups(group, set()):
        action = symmetry.action(subgroup.members, arrangement.cell)
        motions = breaking_motions(
            whole, action, symmetry.layers, max_motions=MAX_BREAKING_MOTIONS
        )
        if not 0 < motions.shape[1] <= MAX_BREAKING_MOTIONS:
            continue
        # The operations that a subgroup of half the size lacks turn the
        # motion around.
        halved = 2 * len(subgroup.members) == len(group.members)
        with given.symmetric_shapes(whole, arrangement):
            starts = _below(model, arrangement, motions, both_ways=not halved)
        for start in starts:
            relaxed = given.relax(action, start, MAX_STEPS)
            found.append(
                make_candidate(given, subgroup.members, action, relaxed)
            )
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
