"""Move something along the slope of its strain until nothing pulls any more.

The strain is a sum of squares, so the Levenberg-Marquardt method finds a minimum
in a few steps. A step can be restricted to certain motions, for example to those
that keep a symmetry. What is strained says a subclass, see
:mod:`pormake.assembly.rigid_blocks`.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from ..platform.time_limit import check_time
from .moving_vectors import Arrangement, Residuals, lengths_of

# Bounds of the search for a minimum: steps, attempts to shorten a step,
# enough to get from the least damping to the most, and the longest step of a
# block (angstrom or radians).
MAX_STEPS = 60

MAX_ATTEMPTS = 20

MAX_MOVE = 0.6

# The search ends when a step lowers the strain by less than this fraction.
CONVERGED = 1e-10

# Where many arrangements are compared, a search also ends when two steps in a row
# lower the strain by less than the first fraction, and when it would take more
# than 20 times as many steps as the last 10 to become as good as another one.
NEARLY_CONVERGED = 1e-6

PACE_STEPS = 10

MAX_PACES = 20

# Step (angstrom, radians) for the differences that tell a curvature.
CURVATURE_STEP = 1e-3

# Curvatures closer to 0 than this are rounding errors.
NO_CURVATURE = 1e-6

# Two motions are equally soft if their curvatures differ by less than this.
SAME_CURVATURE = 1e-4

# Equations with more unknowns than this are solved as sparse ones.
MAX_DENSE = 400

# Up to this many motions are kept as a full matrix. A symmetry leaves some ten.
MAX_FULL = 200

# For large systems find an elimination order on the graph of blocks.
MIN_BLOCKS_FOR_ORDER = 600

#: Motions, or how something changes with them, as a full matrix or a sparse one.
type _Matrix = NDArray[np.float64] | scipy.sparse.csr_matrix


class Path(NamedTuple):
    """The way from an arrangement to one of less strain.

    Attributes
    ----------
    arrangement : Arrangement
        Where it ends.
    strains : list of float
        The strain at first and after every step.
    is_done : bool
        Whether more steps would change nothing worth it.
    """

    arrangement: Arrangement
    strains: list[float]
    is_done: bool


class Relaxable(ABC):
    """Blocks that can move, and whose arrangements are strained.

    Attributes
    ----------
    n_motions : int
        Six for each block, and those of the cell.
    """

    n_motions: int
    _can_reorder: bool = True

    @abstractmethod
    def _rows(self, arrangement: Arrangement) -> Residuals:
        """Collect the residuals of all interactions."""

    @abstractmethod
    def find_pairs(self, arrangement: Arrangement) -> bool:
        """List the atoms that touch or nearly do.

        Returns
        -------
        bool
            Whether the cell has room for the atoms at all.
        """

    @abstractmethod
    def _is_outdated(self, arrangement: Arrangement) -> bool:
        """Return whether atoms may touch that are not in the list of pairs."""

    @abstractmethod
    def moved(
        self, arrangement: Arrangement, step: NDArray[np.float64]
    ) -> Arrangement:
        """Return an arrangement after a step.

        Parameters
        ----------
        arrangement : Arrangement
            Where the blocks are.
        step : numpy.ndarray of shape (6 n + 6,)
            Amount of every motion, in the order of :meth:`residuals`.
        """

    def strain(self, arrangement: Arrangement) -> float:
        """Return the strain of an arrangement, infinite without room."""
        if not self.find_pairs(arrangement):
            return np.inf
        return self._rows(arrangement).strain()

    def residuals(
        self, arrangement: Arrangement
    ) -> tuple[NDArray[np.float64], scipy.sparse.csr_matrix]:
        """Return the numbers whose squares add up to the strain.

        Parameters
        ----------
        arrangement : Arrangement
            Where the blocks are.

        Returns
        -------
        residuals : numpy.ndarray of shape (r,)
        jacobian : scipy.sparse.csr_matrix of shape (r, 6 n + 6)
            Derivatives with respect to the shifts of all blocks, their
            rotation vectors and the six ``STRAINS``.
        """
        rows = self._rows(arrangement)
        return rows.vector(), rows.jacobian()

    def relax(
        self,
        arrangement: Arrangement,
        motions: scipy.sparse.csr_matrix | None = None,
        steps: int = MAX_STEPS,
        goal: float | None = None,
    ) -> tuple[Arrangement, float]:
        """Return the nearest arrangement of least strain.

        Parameters
        ----------
        arrangement : Arrangement
            Where to start.
        motions : scipy.sparse.csr_matrix of shape (6 n + 6, m), optional
            Orthonormal motions (columns) that are allowed. By default every
            block and the cell move freely.
        steps : int, optional
            Upper bound for the number of steps.
        goal : float, optional
            See :meth:`descend`.

        Returns
        -------
        arrangement : Arrangement
        strain : float

        Raises
        ------
        TimeIsOver
            If a limit was set with :func:`pormake.platform.time_limit.until`.
        """
        path = self.descend(arrangement, motions, steps, goal)
        return path.arrangement, path.strains[-1]

    def descend(
        self,
        arrangement: Arrangement,
        motions: scipy.sparse.csr_matrix | None,
        steps: int,
        goal: float | None = None,
    ) -> Path:
        """Lower the strain of an arrangement, exactly or as far as worth it.

        Parameters
        ----------
        arrangement, motions, steps
            As for :meth:`relax`.
        goal : float, optional
            Strain that another arrangement has already. If it is given, the
            search ends where little changes any more, or where it will not
            come down to this strain.

        Returns
        -------
        Path
        """
        if motions is None:
            # Every motion by itself.
            sparse = prepared = scipy.sparse.identity(
                self.n_motions, format="csr"
            )
        else:
            sparse, prepared = motions, _prepared(motions)
        is_full = isinstance(prepared, np.ndarray)
        order = _BlockOrder(self.n_motions) if self._can_reorder else None
        damping = 1e-2
        self.find_pairs(arrangement)
        rows = self._rows(arrangement)
        strains = [rows.strain()]
        for _ in range(steps):
            strain = strains[-1]
            # Most motions only move a few blocks. In web browsers this is much
            # faster than a product with a full matrix.
            product = rows.jacobian() @ sparse
            reduced: _Matrix = product.toarray() if is_full else product
            gradient = reduced.T @ rows.vector()
            if np.abs(gradient).max() < 1e-9:
                return Path(arrangement, strains, True)
            solve = _damped_solver(_normal(reduced), gradient, order)
            # What is worse than another arrangement need not be known well.
            hopeless = goal is not None and strain > goal
            least = NEARLY_CONVERGED if hopeless else CONVERGED
            least *= max(1.0, strain)
            for _ in range(MAX_ATTEMPTS):
                check_time()
                amounts = solve(damping)
                # By how much the strain would fall if it were a parabola. At a
                # minimum no shorter step is worth trying.
                if amounts @ (gradient + damping * amounts) < least:
                    return Path(arrangement, strains, True)
                step = -(prepared @ amounts)
                size = lengths_of(step.reshape(-1, 3)).max()
                step *= min(1.0, MAX_MOVE / size)
                trial = self.moved(arrangement, step)
                rows = self._rows(trial)
                strain = rows.strain()
                if strain < strains[-1]:
                    break
                damping *= 6
            else:
                return Path(arrangement, strains, True)
            gain = strains[-1] - strain
            arrangement = trial
            damping = max(damping / 5, 1e-9)
            if self._is_outdated(arrangement):
                self.find_pairs(arrangement)
                rows = self._rows(arrangement)
                strain = rows.strain()
            strains.append(strain)
            if gain < least and size < 1e-4:
                return Path(arrangement, strains, True)
            if goal is not None and _is_enough(strains, goal):
                return Path(arrangement, strains, True)
        return Path(arrangement, strains, False)

    def softest_motion(
        self, arrangement: Arrangement, motions: scipy.sparse.csr_matrix
    ) -> tuple[NDArray[np.float64], float]:
        """Return the motion along which the strain curves upwards least.

        Parameters
        ----------
        arrangement : Arrangement
            Where no motion changes the strain at first.
        motions : scipy.sparse.csr_matrix of shape (6 n + 6, m)
            Orthonormal motions (columns) to combine.

        Returns
        -------
        motion : numpy.ndarray of shape (6 n + 6,)
            The step in which the block that moves farthest does so by 1
            angstrom or radian.
        curvature : float
            Second derivative of the strain, for a step of length 1, or 0 if
            it cannot be told from that. The arrangement is no minimum if it is
            negative.

        Raises
        ------
        TimeIsOver
            If a limit was set with :func:`pormake.platform.time_limit.until`.
        """
        self.find_pairs(arrangement)
        prepared = _prepared(motions)

        def slope(motion: NDArray[np.float64]) -> NDArray[np.float64]:
            check_time()
            residuals, jacobian = self.residuals(
                self.moved(arrangement, motion)
            )
            slopes: NDArray[np.float64] = 2 * (
                prepared.T @ (jacobian.T @ residuals)
            )
            return slopes

        match prepared:
            case np.ndarray():
                steps = CURVATURE_STEP * prepared.T
            case scipy.sparse.csr_matrix():
                steps = (CURVATURE_STEP * prepared).T.toarray()
        curvatures = np.array([slope(s) - slope(-s) for s in steps])
        curvatures /= 2 * CURVATURE_STEP
        values, vectors = np.linalg.eigh((curvatures + curvatures.T) / 2)
        # Of several such motions, or of both ways, rounding would choose one.
        softest = vectors[:, values < values[0] + SAME_CURVATURE]
        motion = prepared @ basis_of(softest @ softest.T)[0]
        farthest = np.linalg.norm(motion.reshape(-1, 3), axis=1).max()
        lowest = float(values[0])
        return motion / farthest, lowest if abs(lowest) > NO_CURVATURE else 0.0


def basis_of(projector: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return orthonormal vectors, as rows, that span what a projector keeps.

    All its eigenvalues are 0 or 1. So it has many bases of eigenvectors, and
    rounding errors would choose one, on which later steps of a search depend.
    """
    whole = (projector + projector.T) / 2
    sizes = np.diag(whole).copy()
    basis = np.zeros((round(float(sizes.sum())), len(whole)))
    for i, vector in enumerate(basis):
        # The first long column, and not the longest, since many are equal.
        k = int(np.argmax(sizes > 0.7 * sizes.max()))
        # What is left of it without its parts along the vectors so far.
        vector[:] = whole[k] - basis[:i, k] @ basis[:i]
        vector /= np.sqrt(vector[k])
        sizes -= vector**2
    return basis


def _prepared(motions: scipy.sparse.csr_matrix) -> _Matrix:
    """Return motions as a full matrix if they are few, else as sparse."""
    if motions.shape[1] <= MAX_FULL:
        return motions.toarray()
    return scipy.sparse.csr_matrix(motions)


def _is_enough(strains: list[float], goal: float) -> bool:
    """Return whether a search that is one of many should end.

    Parameters
    ----------
    strains : list of float
        The strain at first and after every step.
    goal : float
        What another arrangement has.
    """
    strain = strains[-1]
    if len(strains) > 2 and strains[-3] - strain < NEARLY_CONVERGED * strain:
        return True
    # The first step often gains more than all others.
    if len(strains) < PACE_STEPS + 2:
        return False
    gain = strains[-1 - PACE_STEPS] - strain
    return strain - goal > MAX_PACES * gain


def _normal(
    jacobian: _Matrix,
) -> NDArray[np.float64] | scipy.sparse.csc_matrix:
    """Return the product of a Jacobian with itself, of full ones the upper half.

    NumPy has no fast BLAS in web browsers, but SciPy has.
    """
    match jacobian:
        case np.ndarray():
            return scipy.linalg.blas.dsyrk(1.0, jacobian.T)
        case scipy.sparse.csr_matrix():
            return jacobian.T @ jacobian


class _BlockOrder:
    """Reuse the ordering while the normal equations have the same pattern."""

    def __init__(self, n_motions: int) -> None:
        self.body = n_motions - 6
        self._last: scipy.sparse.csc_matrix | None = None
        self._entries: scipy.sparse.csc_matrix
        self._columns: NDArray[np.int64]

    def ordered(
        self, normal: scipy.sparse.csc_matrix
    ) -> tuple[NDArray[np.int64], scipy.sparse.csc_matrix]:
        """Permute the current values, rebuilding the map when contacts change."""
        last = self._last
        if (
            last is None
            or not np.array_equal(last.indptr, normal.indptr)
            or not np.array_equal(last.indices, normal.indices)
        ):
            self._last = normal
            columns = _block_order(normal, self.body)
            self._columns = columns
            # Permute entry numbers once, so later steps need only a gather.
            indices = scipy.sparse.csc_matrix(
                (np.arange(normal.nnz), normal.indices, normal.indptr),
                shape=normal.shape,
            )
            self._entries = indices[:, columns][columns].tocsc()
            self._entries.sort_indices()
        entries = self._entries
        matrix = scipy.sparse.csc_matrix(
            (normal.data[entries.data], entries.indices, entries.indptr),
            shape=normal.shape,
        )
        return self._columns, matrix


def _damped_solver(
    normal: NDArray[np.float64] | scipy.sparse.csc_matrix,
    gradient: NDArray[np.float64],
    order: _BlockOrder | None,
) -> Callable[[float], NDArray[np.float64]]:
    """Return a function that solves the damped normal equations.

    Parameters
    ----------
    normal : numpy.ndarray or scipy.sparse.csc_matrix of shape (m, m)
        Product of the Jacobian with itself. Of a full matrix, only the upper
        half is used.
    gradient : numpy.ndarray of shape (m,)
        Right-hand side.
    order : _BlockOrder or None
        Ordering for this descent, or None to order individual motions.

    Returns
    -------
    callable
        Maps the damping to the solution.
    """
    size = len(gradient)
    match normal:
        case np.ndarray():
            return _dense_solver(normal, gradient)
        case scipy.sparse.csc_matrix():
            if size <= MAX_DENSE:
                return _dense_solver(normal.toarray(), gradient)
            if (
                order is not None
                and size >= order.body >= 6 * MIN_BLOCKS_FOR_ORDER
            ):
                return _block_solver(normal, gradient, order)
            ones = scipy.sparse.identity(size, format="csc")
            return lambda damping: scipy.sparse.linalg.splu(
                (normal + damping * ones).tocsc(),
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            ).solve(gradient)


def _block_order(
    normal: scipy.sparse.csc_matrix, body: int
) -> NDArray[np.int64]:
    """Order three motions at a time.

    Shifts and turns each come in threes whether interleaved or separate.
    The cell couples all blocks, so eliminate its remaining strains last.
    Only the ordering uses the smaller graph, with a dominant diagonal
    to keep the factorization stable. The equations themselves stay full.
    """
    blocks = normal[:body, :body].tobsr(blocksize=(3, 3))
    n = len(blocks.indptr) - 1
    graph = scipy.sparse.csc_matrix(
        (np.ones(len(blocks.indices)), blocks.indices, blocks.indptr),
        shape=(n, n),
    )
    graph.setdiag(n + 1.0)
    order = scipy.sparse.linalg.splu(
        graph,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    ).perm_c
    columns: NDArray[np.int64] = np.append(
        3 * np.argsort(order)[:, None] + np.arange(3),
        np.arange(body, normal.shape[0]),
    )
    return columns


def _block_solver(
    normal: scipy.sparse.csc_matrix,
    gradient: NDArray[np.float64],
    order: _BlockOrder,
) -> Callable[[float], NDArray[np.float64]]:
    """Solve in block order for any damping."""
    columns, matrix = order.ordered(normal)
    rhs = gradient[columns]
    ones = scipy.sparse.identity(len(gradient), format="csc")

    def solve(damping: float) -> NDArray[np.float64]:
        """Solve the same damped system in block order."""
        solution = np.empty_like(gradient)
        solution[columns] = scipy.sparse.linalg.splu(
            (matrix + damping * ones).tocsc(),
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        ).solve(rhs)
        return solution

    return solve


def _dense_solver(
    normal: NDArray[np.float64], gradient: NDArray[np.float64]
) -> Callable[[float], NDArray[np.float64]]:
    """Return the function of :func:`_damped_solver` for a full matrix."""

    def solve(damping: float) -> NDArray[np.float64]:
        damped = normal.copy()
        damped.flat[:: len(gradient) + 1] += damping
        # The checks of scipy.linalg.solve take longer than the solution.
        solution: NDArray[np.float64]
        _, solution, failed = scipy.linalg.lapack.dposv(damped, gradient)
        if failed:
            full = np.triu(damped) + np.triu(damped, 1).T
            solution = scipy.linalg.lstsq(full, gradient)[0]
        return solution

    return solve
