"""Run builds for the web page: bounded, observable and cancellable.

Each build has a process of its own. Unlike a thread, it can be stopped at any
moment, and whatever goes wrong in it leaves the page running.
"""

import ctypes
import logging
import multiprocessing
import os
import signal
import sys
import tempfile
import threading
import time
import warnings as python_warnings
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path

import numpy as np

from ..builder import Builder
from ..building_block import BuildingBlock
from ..contacts import CLASH_FRACTION
from ..framework import Framework
from ..log import console_log_handler, logger
from ..periodic_builder import (
    N_REFINED,
    PeriodicBuilder,
    PeriodicBuildError,
    find_doubts,
)
from ..topology import Topology
from . import selection as s

MAX_CONCURRENT_BUILDS = 2
MAX_SLOTS = 5000
MAX_ATOMS = 30000
#: Limits for a build that goes wrong. The largest structures that the limits
#: above allow take about 0.5 GB and 10 seconds.
MAX_BUILD_BYTES = 2 * 2**30
MAX_BUILD_SECONDS = 300
#: Pause between signs of life, at each of which the limits are checked. A
#: visitor who left is noticed at the second one.
_HEARTBEAT_SECONDS = 0.1
#: Wait for a place, long enough for a build that was just cancelled to end.
_PATIENCE_SECONDS = 1.5

# Copying this process instead would copy its threads' locks as they are.
_PROCESSES = multiprocessing.get_context("spawn")


class TooManyBuildsError(Exception):
    """Every place for a build is taken."""


class _WarningCollector(logging.Handler):
    """Collect the warnings of the thread that creates it."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []
        self._thread = threading.get_ident()

    def emit(self, record: logging.LogRecord) -> None:
        """Keep a record of the own thread."""
        if record.thread == self._thread:
            self.messages.append(record.getMessage())


@contextmanager
def collect_warnings() -> Iterator[list[str]]:
    """Collect what PORMAKE warns about in this thread."""
    handler = _WarningCollector()
    logger.addHandler(handler)
    try:
        yield handler.messages
    finally:
        logger.removeHandler(handler)


def check_size(
    topology: Topology,
    supercell: tuple[int, int, int],
    node_bbs: dict[int, s.Block],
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
    coordination = s.node_coordination(topology)
    n_atoms = sum(
        node_bbs[int(topology.node_types[i])].n_atoms
        for i in topology.node_indices
    )
    for i in topology.edge_indices:
        a, b = topology.edge_types[i].tolist()
        if block := edge_bbs.get((a, b)):
            n_atoms += block.n_atoms * _count_linkers(
                node_bbs[a], coordination[a], block
            )
    if n_atoms * repeats > MAX_ATOMS:
        raise s.SelectionError(
            f"This structure would have about {n_atoms * repeats} atoms. The "
            f"web page builds at most {MAX_ATOMS}; use the Python code "
            "instead."
        )


def _count_linkers(node: s.Block, neighbors: int, linker: s.Block) -> int:
    """Return how many linkers one edge takes, one if the node is finite."""
    points = node.n_connection_points / neighbors
    return max(1, round(points / (linker.n_connection_points / 2)))


class BuildRunner:
    """Run a limited number of builds, each in a process of its own."""

    def __init__(self, limit: int = MAX_CONCURRENT_BUILDS):
        """Allow ``limit`` builds at the same time."""
        self._places = threading.BoundedSemaphore(limit)

    def start(
        self,
        selection: s.Selection,
        topology: Topology,
        node_bbs: dict[int, s.Block],
        edge_bbs: dict[s.EdgeType, BuildingBlock],
    ) -> Iterator[dict | None]:
        """Start a build and return its events.

        Returns
        -------
        iterator
            Yields ``None`` as a sign of life several times a second, then one
            dictionary: the result, or ``{"error": message}``. Closing the
            iterator stops the build at once.

        Raises
        ------
        TooManyBuildsError
            If the limit is reached.
        """
        if not self._places.acquire(timeout=_PATIENCE_SECONDS):
            raise TooManyBuildsError
        try:
            receiver, sender = _PROCESSES.Pipe(duplex=False)
            process = _PROCESSES.Process(
                target=_work,
                args=(
                    sender,
                    build,
                    (selection, topology, node_bbs, edge_bbs),
                ),
                daemon=True,
            )
            process.start()
            # The build now holds the only one, so its end is noticed.
            sender.close()
        except BaseException:
            self._places.release()
            raise
        events = self._watch(process, receiver)
        # Closing a generator that never ran would skip its ``finally``.
        next(events)
        return events

    def _watch(
        self, process: BaseProcess, receiver: Connection
    ) -> Iterator[dict | None]:
        """Yield signs of life until there is an outcome or a limit is hit.

        The limits are enforced from here, because no thread of the build can
        run while a library holds its interpreter lock.
        """
        deadline = time.monotonic() + MAX_BUILD_SECONDS
        try:
            yield None
            while not receiver.poll(_HEARTBEAT_SECONDS):
                if _memory_of(process.pid) > MAX_BUILD_BYTES:
                    size = MAX_BUILD_BYTES / 2**30
                    outcome = _failure(
                        f"was stopped at {size:.0f} GB of memory"
                    )
                    break
                if time.monotonic() > deadline:
                    outcome = _failure(
                        f"was stopped after {MAX_BUILD_SECONDS} seconds"
                    )
                    break
                yield None
            else:
                outcome = _receive(process, receiver)
        finally:
            process.kill()
            process.join()
            receiver.close()
            self._places.release()
        yield outcome


def _receive(process: BaseProcess, receiver: Connection) -> dict:
    """Return what a build sent, or how it ended without a word."""
    try:
        return receiver.recv()
    except EOFError:
        # Usually a crash of a library, or the system ran out of memory.
        process.join()
        return _failure(f"crashed (exit code {process.exitcode})")


def _failure(what: str) -> dict:
    """Make the outcome of a build that did not end by itself."""
    return {
        "error": f"The build {what}. Check the fit of the blocks, or use the "
        "Python code instead."
    }


def _memory_of(pid: int) -> int:
    """Return the bytes of memory that a process occupies, 0 if unknown.

    Only Linux and macOS tell it without a further package. Elsewhere a build
    is limited in time alone.
    """
    if sys.platform == "linux":
        try:
            pages = Path(f"/proc/{pid}/statm").read_text().split()[1]
        except OSError:  # it has ended
            return 0
        return int(pages) * os.sysconf("SC_PAGE_SIZE")
    if sys.platform == "darwin":
        # struct rusage_info_v0: a 16-byte identifier, then ten numbers. The
        # eighth, the footprint, includes what was compressed or swapped out.
        usage = (ctypes.c_uint64 * 12)()
        failed = ctypes.CDLL(None).proc_pid_rusage(pid, 0, usage)
        return 0 if failed else usage[9]
    return 0


def _work(sender: Connection, task, arguments: tuple) -> None:
    """Run ``task`` in this new process and send what comes out of it."""
    # Ctrl+C in the terminal reaches this process, too. The page ends it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    console_log_handler.setLevel(logging.WARNING)
    python_warnings.simplefilter("ignore")
    threading.Thread(target=_end_with_page, daemon=True).start()
    try:
        outcome = task(*arguments)
    except Exception as error:
        logger.exception("A build for the web page failed")
        outcome = {"error": f"The build failed: {error}"}
    sender.send(outcome)


def _end_with_page() -> None:
    """End this process when the page is gone, however that ended."""
    multiprocessing.parent_process().join()
    os._exit(0)


def build(
    selection: s.Selection,
    topology: Topology,
    node_bbs: dict[int, s.Block],
    edge_bbs: dict[s.EdgeType, BuildingBlock],
) -> dict:
    """Build a structure and describe it for the page."""
    with collect_warnings() as warnings:
        if selection.supercell != (1, 1, 1):
            topology = topology * selection.supercell
        if s.is_periodic(node_bbs):
            result = _build_periodic(selection, topology, node_bbs, edge_bbs)
        else:
            framework = Builder().build_by_type(topology, node_bbs, edge_bbs)
            result = describe_framework(framework, selection.title())
            result["larger_cell"] = s.larger_cell(
                selection, framework.info["better_supercell"]
            )
    if "error" not in result:
        # What the builder says of the best arrangement stands there already.
        arrangements = result.get("arrangements", [])
        told = {w for each in arrangements for w in each["warnings"]}
        result["warnings"] += [
            w for w in dict.fromkeys(warnings) if w not in told
        ]
    return result


def _build_periodic(
    selection: s.Selection,
    topology: Topology,
    node_bbs: dict[int, s.Block],
    edge_bbs: dict[s.EdgeType, BuildingBlock],
) -> dict:
    """Join rods or sheets in every way that fits."""
    bbs = Builder().make_bbs_by_type(topology, node_bbs, edge_bbs)
    try:
        frameworks = PeriodicBuilder().build_all(
            topology, bbs, mirror=s.MIRROR[selection.mirror]
        )
    except PeriodicBuildError as error:
        return {"error": f"The build found no structure: {error}."}
    # Together they are no larger than the largest single structure.
    n_atoms = len(frameworks[0].atoms)
    shown = frameworks[: max(1, MAX_ATOMS // n_atoms)]
    return {
        "title": selection.title(),
        "n_atoms": n_atoms,
        "formula": frameworks[0].atoms.get_chemical_formula(),
        "warnings": [],
        "n_arrangements": len(frameworks),
        # The builder follows up no more than this many.
        "may_have_more": len(frameworks) >= N_REFINED,
        "arrangements": [
            describe_arrangement(framework, selection.title(i))
            for i, framework in enumerate(shown, 1)
        ],
    }


def describe_arrangement(framework: Framework, title: str) -> dict:
    """Return the CIF text and the fit of one way to join rods or sheets."""
    info = framework.info
    contact = float(info["min_contact"])
    return {
        "title": title,
        "cif": _cif_text(framework, title),
        "cell": framework.atoms.cell.cellpar().round(3).tolist(),
        "max_gap": round(float(info["max_gap"]), 4),
        "max_bend": round(float(info["max_bend"]), 2),
        "min_contact": round(contact, 4),
        "overlaps": contact < CLASH_FRACTION,
        "mirrored": sorted(
            {info["located_bbs"][i].name for i in info["mirrored"]}
        ),
        "warnings": find_doubts(framework),
    }


def describe_framework(framework: Framework, title: str) -> dict:
    """Return the CIF text of a structure and the facts to judge it by."""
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
        "cif": _cif_text(framework, title),
        "n_atoms": len(framework.atoms),
        "formula": framework.atoms.get_chemical_formula(),
        "cell": framework.atoms.cell.cellpar().round(3).tolist(),
        "max_rmsd": round(worst, 4),
        "mean_rmsd": round(float(framework.info["mean_rmsd"]), 4),
        "max_joint_length": round(float(framework.info["max_joint_length"]), 3),
        "warnings": warnings,
    }


def _cif_text(framework: Framework, title: str) -> str:
    """Return what the CIF file of a structure contains."""
    with tempfile.TemporaryDirectory(prefix="pormake-") as directory:
        path = Path(directory) / f"{title}.cif"
        framework.write_cif(path)
        return path.read_text(encoding="utf-8")
