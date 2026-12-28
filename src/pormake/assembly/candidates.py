"""Arrangements that the search for the least strain finds, and how they compare.

An arrangement is relaxed with a group of operations that the joints allow
(:mod:`pormake.assembly.joint_symmetry`). It is worth the more, the less strain is
left and the larger that group is.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
import scipy.sparse
from numpy.typing import NDArray

from .block_images import Action, Shapes
from .joint_symmetry import Symmetry, kept_strains, skew, symmetric_motions
from .moving_vectors import Arrangement
from .relaxation import MAX_STEPS
from .rigid_blocks import RigidBlocks

# An arrangement is made symmetric if no block has to turn farther than one
# of these limits (degrees). The first that gives a group is used, and the
# next ones as alternatives.
TURN_LIMITS = (20.0, 5.0, 1.0)

# The arrangement that is chosen in the end gets as many steps as it needs, up
# to this number. Most need none, but atoms without any symmetry that slide
# along each other take some hundred.
LAST_STEPS = 500

# In a large cell without symmetry one step takes a third of a second. There the
# number of steps times the number of motions stays below this.
MAX_LAST_MOTIONS = 3_000_000


class Candidate(NamedTuple):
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


def last_steps(motions: scipy.sparse.csr_matrix) -> int:
    """Return how many steps the arrangement chosen in the end gets at most.

    Parameters
    ----------
    motions : scipy.sparse.csr_matrix of shape (6 n + 6, m)
        How it may move.
    """
    affordable = MAX_LAST_MOTIONS // max(motions.shape[1], 1)
    return min(LAST_STEPS, max(MAX_STEPS, affordable))


def relaxed_to_the_end(given: "Given", candidate: Candidate) -> Candidate:
    """Relax a candidate with its symmetry until nothing changes any more."""
    start = candidate.arrangement
    action = given.symmetry.action(candidate.members, start.cell)
    arrangement, strain = given.relax(action, start)
    return candidate._replace(arrangement=arrangement, strain=strain)


def tolerated(strain: float, same: float) -> float:
    """Return how much strain is as good as another one.

    Strain is a sum of squares, so the unknown part of the shapes, which alone
    would strain the joints by ``same``, adds to the root.
    """
    return float((strain**0.5 + same**0.5) ** 2)


def choose_candidate(candidates: list[Candidate], same: float) -> Candidate:
    """Return the most symmetric of the candidates with the least strain.

    A symmetry may cost as much strain as the shapes of blocks can explain,
    since blocks are never quite symmetric, but crystals are. Among equally
    symmetric ones the least strain wins. If that differs by no more than
    the shapes alone would strain perfect joints, the largest cell does, since
    the pores of a crystal are filled when it grows. What is left differs in
    nothing but its orientation, so one with a symmetry that the given
    arrangement has already is preferred.
    """
    limit = tolerated(min(c.strain for c in candidates), same)
    good = [c for c in candidates if c.strain <= limit]
    order = max(c.order for c in good)
    good = [c for c in good if c.order == order]
    limit = min(c.strain for c in good) + same
    good = [c for c in good if c.strain <= limit]
    volumes = np.array([abs(np.linalg.det(c.arrangement.cell)) for c in good])
    good = [good[i] for i in np.flatnonzero(volumes > volumes.max() * 0.9999)]
    return next((c for c in good if c.turn <= TURN_LIMITS[0]), good[0])


class Given:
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
    ) -> Generator[None]:
        """Give the blocks shapes that have a symmetry, for a while."""
        model = self.model
        model.set_shapes(*self.shapes.average(action, arrangement))
        try:
            yield
        finally:
            model.set_shapes(model.points, model.directions)

    def relax(
        self,
        action: Action,
        arrangement: Arrangement,
        steps: int | None = None,
    ) -> tuple[Arrangement, float]:
        """Relax a symmetric arrangement with symmetric motions and shapes.

        Without a number of steps it gets those of the last relaxation.
        """
        motions = symmetric_motions(action, self.symmetry.layers)
        steps = steps or last_steps(motions)
        with self.symmetric_shapes(action, arrangement):
            return self.model.relax(arrangement, motions, steps)


def make_candidate(
    given: Given,
    members: NDArray[np.int64],
    action: Action,
    relaxed: tuple[Arrangement, float],
) -> Candidate:
    """Describe a relaxed arrangement and the group it was relaxed with."""
    return Candidate(
        *relaxed,
        kept_strains(action, given.symmetry.layers),
        members,
        skew(given.model.placed.cell, action.rotations),
        given.comparison.turns[members].max(),
        given.symmetry.symbol(members),
    )
