"""Build many structures in the background, whoever is looking.

A batch goes on when the page is closed or loaded again. Its structures are
kept in files, as together they may be larger than the memory.
"""

import csv
import io
import json
import secrets
import tempfile
import threading
import zipfile
from collections import OrderedDict
from collections.abc import Buffer, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from ase.cell import Cell

from ..nets.topology import Topology
from ..platform.log import logger
from . import builds
from .blocks import Block
from .combinations import Combinations
from .messages import BusyError, Failure, SelectionError
from .nets import EdgeType
from .processes import Runner
from .selection import Selection, resolve_blocks

#: Combinations in one batch.
MAX_COMBINATIONS = 2000
#: Batches whose results are kept; the oldest goes first.
_KEPT_BATCHES = 3
#: Structures that are built by one process, so that memory which a library
#: does not give back cannot add up.
_PER_PROCESS = 100
#: Room on the disk for the structures of one batch.
_MAX_BATCH_BYTES = 4 * 2**30
#: How long to wait at the end for a build that is being stopped.
_LAST_SECONDS = 5.0
#: How often somebody who watches gets a sign of life.
_HEARTBEAT_SECONDS = 1.0

#: What is told of every structure, in the order of the columns.
NUMBERS = [
    "n_atoms",
    "volume",
    "density",
    "max_rmsd",
    "mean_rmsd",
    "max_joint_length",
    "joint_strain",
    "max_gap",
    "max_bend",
    "min_contact",
    "room",
    "n_arrangements",
    "charge",
]
_CELL = ["a", "b", "c", "alpha", "beta", "gamma"]
#: Atomic mass unit per cubic angstrom, in grams per cubic centimeter.
_DENSITY = 1.66053907


#: What is told of a structure, which is read back from its JSON. Any, because every
#: fact has a type of its own.
type Row = dict[str, Any]


def build_each(
    jobs: Iterable[tuple[int, Selection]],
    topology: Topology,
    blocks: Mapping[str, Block],
    max_atoms: int,
    directory: Path,
) -> Iterator[Row]:
    """Build one structure after the other and yield what came out.

    What goes wrong with one of them does not stop the others.

    Parameters
    ----------
    jobs : iterable of (int, Selection)
        What to build, with its number.
    topology : Topology
        The net of all of them.
    blocks : dict
        Blocks by their names.
    max_atoms : int
        Largest structure to build.
    directory : pathlib.Path
        Where the structures are written.
    """
    for number, selection in jobs:
        try:
            chosen = resolve_blocks(selection, topology, blocks.__getitem__)
            builds.check_size(
                topology, chosen, max_atoms, selection.packing.most_copies
            )
            result = builds.build(
                selection, topology, chosen, max_atoms, max_arrangements=1
            )
        except SelectionError as error:
            result = {"error": str(error)}
        except Exception as error:  # noqa: BLE001 - the others are still built
            result = {"error": f"The build failed: {error}"}
        text = json.dumps(result, allow_nan=False)
        _path_of(directory, number).write_text(
            text, encoding="utf-8", newline="\n"
        )
        yield {"number": number, "bytes": len(text), **summarize(result)}


def summarize(result: Row) -> Row:
    """Return what the table shows of a result, without the structure."""
    if "error" in result:
        return {"error": result["error"]}
    # Of rods and sheets, the best way to join them.
    [best] = result.get("arrangements", [result])
    facts = {**result, **best}
    if packing := facts["packing"]:
        facts["room"] = packing["room"]
    cell = Cell.fromcellpar(facts["cell"])
    summary = {name: facts[name] for name in NUMBERS if name in facts}
    warnings = dict.fromkeys([*best["warnings"], *result["warnings"]])
    return summary | {
        "formula": facts["formula"],
        "cell": facts["cell"],
        "volume": round(cell.volume, 2),
        "density": round(facts["mass"] / cell.volume * _DENSITY, 4),
        "overlaps": facts.get("overlaps", False),
        "warnings": list(warnings),
    }


def _path_of(directory: Path, number: int) -> Path:
    """Return the file of a structure."""
    return Path(directory) / f"{number}.json"


class Batch:
    """A batch and what has come out of it so far.

    Parameters
    ----------
    combinations : Combinations
        What to build.
    order : dict
        The request as it came, for a page that is loaded again.
    """

    def __init__(
        self, combinations: Combinations, order: Mapping[str, object]
    ) -> None:
        """Make room for the results."""
        self.id = secrets.token_urlsafe(12)
        self.combinations = combinations
        self._order = order
        self._rows: list[Row] = []
        self._changed = threading.Condition()
        self._end: Row | None = None
        self.is_stopping = False
        self._directory = tempfile.TemporaryDirectory(prefix="pormake-")
        self._n_bytes = 0

    @property
    def directory(self) -> Path:
        """pathlib.Path: Where the structures are."""
        return Path(self._directory.name)

    @property
    def is_running(self) -> bool:
        """bool: Whether more results will come."""
        return self._end is None

    @property
    def is_full(self) -> bool:
        """bool: Whether the structures take all room there is for them."""
        return self._n_bytes > _MAX_BATCH_BYTES

    def add(self, row: Row) -> None:
        """Take in the outcome of one combination."""
        with self._changed:
            self._n_bytes += row.pop("bytes", 0)
            self._rows.append(row)
            self._changed.notify_all()

    def finish(self, reason: str = "") -> None:
        """Tell everyone who watches that nothing more will come."""
        with self._changed:
            self._end = {"end": reason}
            self._changed.notify_all()

    def discard(self) -> None:
        """Remove the structures."""
        self.is_stopping = True
        self._directory.cleanup()

    def watch(self) -> Iterator[Row | None]:
        """Yield a description, every outcome so far, and new ones.

        ``None`` is a sign of life. The last one has the key ``end`` with the
        reason if the batch ended early.
        """
        combinations = self.combinations
        yield {
            "id": self.id,
            "order": self._order,
            "places": [
                [group, _key_text(key)] for group, key in combinations.places
            ],
            "labels": combinations.labels,
            "combinations": [
                [combinations.title(number, references), *references]
                for number, references in enumerate(
                    combinations.iter_references(), 1
                )
            ],
        }
        n_sent = 0
        while True:
            with self._changed:
                if n_sent == len(self._rows) and self._end is None:
                    self._changed.wait(_HEARTBEAT_SECONDS)
                rows = self._rows[n_sent:]
                end = self._end
            if rows:
                yield from rows
            else:
                yield None
            n_sent += len(rows)
            if end is not None:
                yield end
                return

    def result(self, number: int) -> Row | None:
        """Return the structure of a combination, if there is one."""
        try:
            text = _path_of(self.directory, number).read_text("utf-8")
        except FileNotFoundError:
            return None
        result: Row = json.loads(text)
        return result

    def _finished(self, numbers: list[int] | None) -> list[Row]:
        """Return the outcomes with these numbers, in this order."""
        rows = {row["number"]: row for row in list(self._rows)}
        wanted = sorted(rows) if numbers is None else numbers
        return [rows[number] for number in wanted if number in rows]

    def table(self, numbers: list[int] | None = None) -> str:
        """Write outcomes as comma-separated values.

        Parameters
        ----------
        numbers : list of int, optional
            Which ones, all by default.
        """
        combinations = self.combinations
        all_references = list(combinations.iter_references())
        file = io.StringIO()
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "name",
                *(
                    f"{group.removesuffix('s')} {_key_text(key)}"
                    for group, key in combinations.places
                ),
                "formula",
                *_CELL,
                *NUMBERS,
                "problem",
            ]
        )
        for row in self._finished(numbers):
            references = all_references[row["number"] - 1]
            writer.writerow(
                [
                    combinations.title(row["number"], references),
                    *(combinations.labels[r] for r in references),
                    row.get("formula", ""),
                    *row.get("cell", [""] * 6),
                    *(row.get(name, "") for name in NUMBERS),
                    _harmless(row.get("error") or " ".join(row["warnings"])),
                ]
            )
        return file.getvalue()

    def archive(self, numbers: list[int] | None = None) -> Iterator[bytes]:
        """Yield the parts of a ZIP file with CIF files and the table."""
        sink = _Sink()
        with zipfile.ZipFile(sink, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("structures.csv", self.table(numbers))
            for row in self._finished(numbers):
                result = self.result(row["number"])
                if result is None or "error" in result:
                    continue
                [best] = result.get("arrangements", [result])
                archive.writestr(f"{best['title']}.cif", best["cif"])
                yield sink.take()
        yield sink.take()


class _Sink(io.RawIOBase):
    """Hand on what is written to it, so that nothing piles up."""

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[bytes] = []

    def writable(self) -> bool:
        """Return that one can write here."""
        return True

    def write(self, data: Buffer) -> int:
        """Keep a part until it is taken."""
        part = bytes(data)
        self._parts.append(part)
        return len(part)

    def take(self) -> bytes:
        """Return what was written since the last time."""
        parts, self._parts = self._parts, []
        return b"".join(parts)


def _key_text(key: EdgeType | int) -> str:
    """Write the key of a place the way the page does."""
    if isinstance(key, tuple):
        return "-".join(map(str, key))
    return str(key)


def _harmless(text: str) -> str:
    """Keep a spreadsheet from taking a text for a formula."""
    return f"'{text}" if text.startswith(("=", "+", "-", "@")) else text


class Batches:
    """Run one batch at a time and keep the results of the last ones.

    Parameters
    ----------
    max_bytes, max_seconds : float
        Limits for every structure.
    max_atoms : int
        Largest structure.
    """

    def __init__(
        self, max_bytes: float, max_seconds: float, max_atoms: int
    ) -> None:
        """Start without any."""
        self._runner = Runner(1, max_bytes, max_seconds)
        self._max_atoms = max_atoms
        self._batches: OrderedDict[str, Batch] = OrderedDict()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(
        self,
        combinations: Combinations,
        order: Mapping[str, object],
        topology: Topology,
        blocks: Mapping[str, Block],
    ) -> Batch:
        """Start a batch.

        Raises
        ------
        BusyError
            If another one is running.
        """
        with self._lock:
            if any(batch.is_running for batch in self._batches.values()):
                raise BusyError
            while len(self._batches) >= _KEPT_BATCHES:
                self._batches.popitem(last=False)[1].discard()
            batch = Batch(combinations, order)
            self._batches[batch.id] = batch
            self._thread = threading.Thread(
                target=self._work, args=(batch, topology, blocks), daemon=True
            )
            self._thread.start()
        return batch

    def close(self) -> None:
        """Stop what is running and remove all structures from the disk."""
        with self._lock:
            for batch in self._batches.values():
                batch.is_stopping = True
            if self._thread:
                # Whoever still writes to a directory would keep it.
                self._thread.join(_LAST_SECONDS)
            while self._batches:
                self._batches.popitem()[1].discard()

    def get(self, batch_id: str) -> Batch | None:
        """Return a batch by its identifier."""
        return self._batches.get(batch_id)

    def _work(
        self, batch: Batch, topology: Topology, blocks: Mapping[str, Block]
    ) -> None:
        """Build all structures of a batch."""
        reason = "The batch ended because of an error in PORMAKE."
        try:
            reason = self._build_all(batch, topology, blocks)
        except Exception:  # noqa: BLE001 - the page goes on, the terminal shows it
            logger.exception("A batch of the web page failed")
        finally:
            batch.finish(reason)

    def _build_all(
        self, batch: Batch, topology: Topology, blocks: Mapping[str, Block]
    ) -> str:
        """Go through the combinations; return why it ended early, or ''."""
        jobs = list(enumerate(batch.combinations.iter_selections(), 1))
        n_done = 0
        while n_done < len(jobs):
            # One process for many structures, as starting one takes time. If
            # it had to be stopped, the next one goes on after the culprit.
            events = self._runner.start(
                build_each,
                jobs[n_done : n_done + _PER_PROCESS],
                topology,
                blocks,
                self._max_atoms,
                batch.directory,
                in_parts=True,
            )
            try:
                for event in events:
                    if batch.is_stopping:
                        return "stopped"
                    if event is None:
                        continue
                    if isinstance(event, Failure):
                        number, _ = jobs[n_done]
                        event = {
                            "number": number,
                            "error": f"The build {event.what}.{event.advice}",
                        }
                    batch.add(event)
                    n_done += 1
                    if batch.is_full:
                        return (
                            "The structures take more than "
                            f"{_MAX_BATCH_BYTES // 2**30} GB. Build the rest "
                            "in another batch."
                        )
            finally:
                events.close()
        return ""
