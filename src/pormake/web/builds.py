"""Run builds for the web page: bounded, observable and cancellable."""

import logging
import queue
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..builder import Builder
from ..building_block import BuildingBlock
from ..framework import Framework
from ..log import logger
from ..topology import Topology
from . import selection as s

MAX_CONCURRENT_BUILDS = 2
MAX_SLOTS = 5000
MAX_ATOMS = 30000
#: Pause between signs of life, without which browsers give up waiting.
_HEARTBEAT_SECONDS = 1.0


class TooManyBuildsError(Exception):
    """Every place for a build is taken."""


class _CancelledError(BaseException):
    """Unwinds a build nobody waits for; no ``except Exception`` stops it."""


class _BuildLog(logging.Handler):
    """Collect the warnings of one thread and let it be stopped.

    The builder reports each step to the ``pormake`` logger, which makes
    logging the one place where a running build can be interrupted.
    """

    def __init__(self, cancelled: threading.Event):
        super().__init__()
        self.warnings: list[str] = []
        self._cancelled = cancelled
        self._thread = threading.get_ident()

    def emit(self, record: logging.LogRecord) -> None:
        """Handle a record of the thread that created this handler."""
        if record.thread != self._thread:
            return
        if self._cancelled.is_set():
            raise _CancelledError
        if record.levelno >= logging.WARNING:
            self.warnings.append(record.getMessage())


@contextmanager
def collect_warnings(
    cancelled: threading.Event | None = None,
) -> Iterator[list[str]]:
    """Collect what PORMAKE warns about in this thread."""
    handler = _BuildLog(cancelled or threading.Event())
    logger.addHandler(handler)
    try:
        yield handler.warnings
    finally:
        logger.removeHandler(handler)


def check_size(
    topology: Topology,
    supercell: tuple[int, int, int],
    node_bbs: dict[int, BuildingBlock],
    edge_bbs: dict[s.EdgeType, BuildingBlock],
) -> None:
    """Refuse structures that would keep the server busy for too long.

    Raises
    ------
    pormake.web.selection.SelectionError
        If the structure has too many slots or atoms.
    """
    repeats = int(np.prod(supercell))
    n_slots = topology.n_slots * repeats
    if n_slots > MAX_SLOTS:
        raise s.SelectionError(
            f"This net has {n_slots} nodes and edges per cell. The web page "
            f"builds at most {MAX_SLOTS}; use the Python code instead."
        )
    n_atoms = sum(
        node_bbs[int(topology.node_types[i])].n_atoms
        for i in topology.node_indices
    )
    for i in topology.edge_indices:
        a, b = topology.edge_types[i]
        if block := edge_bbs.get((int(a), int(b))):
            n_atoms += block.n_atoms
    if n_atoms * repeats > MAX_ATOMS:
        raise s.SelectionError(
            f"This structure would have about {n_atoms * repeats} atoms. The "
            f"web page builds at most {MAX_ATOMS}; use the Python code "
            "instead."
        )


class BuildRunner:
    """Run a limited number of builds, each in a thread of its own."""

    def __init__(self, limit: int = MAX_CONCURRENT_BUILDS):
        """Allow ``limit`` builds at the same time."""
        self._places = threading.BoundedSemaphore(limit)

    def start(
        self,
        title: str,
        topology: Topology,
        supercell: tuple[int, int, int],
        node_bbs: dict[int, BuildingBlock],
        edge_bbs: dict[s.EdgeType, BuildingBlock],
    ) -> Iterator[dict | None]:
        """Start a build and return its events.

        Returns
        -------
        iterator
            Yields ``None`` as a sign of life about once a second, then one
            dictionary: the result, or ``{"error": message}``. Closing the
            iterator cancels the build at its next step.

        Raises
        ------
        TooManyBuildsError
            If the limit is reached.
        """
        if not self._places.acquire(blocking=False):
            raise TooManyBuildsError
        cancelled = threading.Event()
        outcome: queue.Queue[dict] = queue.Queue()

        def work():
            try:
                with collect_warnings(cancelled) as warnings:
                    net = topology
                    if supercell != (1, 1, 1):
                        net = topology * supercell
                    framework = Builder().build_by_type(net, node_bbs, edge_bbs)
                    result = describe_framework(framework, title)
                result["warnings"] += dict.fromkeys(warnings)
                outcome.put(result)
            except _CancelledError:
                pass
            except Exception as error:
                logger.exception("A build for the web page failed")
                outcome.put({"error": f"The build failed: {error}"})
            finally:
                self._places.release()

        threading.Thread(target=work, daemon=True).start()
        events = _watch(outcome, cancelled)
        # Closing a generator that never ran would skip its ``finally``.
        next(events)
        return events


def _watch(
    outcome: queue.Queue[dict], cancelled: threading.Event
) -> Iterator[dict | None]:
    """Yield signs of life until there is an outcome."""
    try:
        yield None
        while True:
            try:
                yield outcome.get(timeout=_HEARTBEAT_SECONDS)
                return
            except queue.Empty:
                yield None
    finally:
        cancelled.set()


def describe_framework(framework: Framework, title: str) -> dict:
    """Return the CIF text of a structure and the facts to judge it by."""
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        path = Path(directory) / f"{title}.cif"
        framework.write_cif(path)
        cif = path.read_text(encoding="utf-8")
    worst = float(framework.info["max_rmsd"])
    warnings = []
    if worst > s.GOOD_FIT:
        warnings.append(
            f"At least one node fits its building block poorly (RMSD "
            f"{worst:.2f}). Above {s.GOOD_FIT} structures are often "
            "distorted. Choose a block with a better fit."
        )
    return {
        "title": title,
        "cif": cif,
        "n_atoms": len(framework.atoms),
        "formula": framework.atoms.get_chemical_formula(),
        "cell": framework.atoms.cell.cellpar().round(3).tolist(),
        "max_rmsd": round(worst, 4),
        "mean_rmsd": round(float(framework.info["mean_rmsd"]), 4),
        "warnings": warnings,
    }
