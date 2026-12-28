"""Collect the building blocks of many crystals.

A :class:`Library` is a folder. It holds every distinct block once, and an index
with one line for each file that was read: what came out, which blocks were in it,
or why there is no result. Work that was interrupted continues where it stopped.
"""

import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Unpack, override

from ..blocks.building_block import BuildingBlock
from ..blocks.periodic_block import Block, PeriodicBlock
from ..blocks.periodic_index import load_periodic_block, periodic_block_names
from ..database import Database
from ..platform.bounded import BoundedWorker, TaskError
from ..platform.log import logger
from ..platform.version import package_version
from .decomposition import decompose
from .elements import formula
from .library_index import Entry, is_done, read_index
from .matching import Colors, Shape
from .options import DecomposeOptions, check_names, check_options
from .recognition import shape_of_block
from .units import lay_on

# Units of different crystals whose atoms are within this distance (angstrom) are
# one block.
_SAME_BLOCK = 1.0

# The part of the time for one file after which no further check begins.
_SHARE_OF_TIME = 0.7

_INDEX = "index.jsonl"
_FOLDERS: dict[type[BuildingBlock] | type[PeriodicBlock], str] = {
    BuildingBlock: "blocks",
    PeriodicBlock: "periodic_blocks",
}


@dataclass(frozen=True)
class Source:
    """Where a block was found.

    Attributes
    ----------
    file : str
        Name of the file in the index.
    unit : str
        Name of the unit in that crystal.
    count : int
        Copies per unit cell.
    distance : float
        Largest distance of its atoms from those of the block in the library
        (angstrom).
    """

    file: str
    unit: str
    count: int
    distance: float


@dataclass(eq=False)
class LibraryBlock:
    """A distinct block of a library.

    Attributes
    ----------
    name : str
        Name of the bundled block that it equals; otherwise its formula and a
        number.
    path : pathlib.Path or None
        Path of its file; ``None`` for bundled blocks.
    sources : list of Source
        All units that this block represents.
    """

    name: str
    path: Path | None
    sources: list[Source] = field(default_factory=list)

    @cached_property
    def block(self) -> Block:
        """BuildingBlock or PeriodicBlock: The block."""
        if self.path is None:
            if self.name in periodic_block_names():
                return load_periodic_block(self.name)
            return Database(download=False).get_bb(self.name)
        kinds = {folder: kind for kind, folder in _FOLDERS.items()}
        return kinds[self.path.parent.name](self.path)

    @cached_property
    def shape(self) -> Shape:
        """Shape: Its atoms with their bonds."""
        return shape_of_block(self.block)

    @property
    def is_bundled(self) -> bool:
        """bool: Whether it is a block that comes with PORMAKE."""
        return self.path is None

    @property
    def files(self) -> list[str]:
        """list of str: The files in which it was found."""
        return sorted({source.file for source in self.sources})

    @override
    def __repr__(self) -> str:
        """Return the name and how often it was found."""
        return f"LibraryBlock: {self.name}, in {len(self.files)} files"


class Library:
    """A folder with the building blocks of many crystals.

    Only one program at a time may add files to it.

    Parameters
    ----------
    folder : str or pathlib.Path
        Where the library is or will be. Its folder ``blocks`` has the finite
        blocks that do not come with PORMAKE, and ``Database(bb_dir=...)`` can
        read it. Rods and sheets are in ``periodic_blocks``. A block that
        comes with PORMAKE has no file, and ``Database()`` has it by its name.

    Attributes
    ----------
    folder : pathlib.Path
        The folder.
    entries : dict
        Maps each file name to its entry dictionary. ``status`` is ``"done"``,
        ``"refused"``, or ``"failed"``. Refused and failed entries include a
        ``reason``; completed entries contain the output of
        :meth:`Decomposition.as_dict`, with each unit naming its block in the
        library.

    Examples
    --------
    >>> from pormake.decomposer import Library
    >>> library = Library("my-library")
    >>> added = library.add("MOF-5.cif")  # or a folder of such files
    >>> print(library.summary())
    1 files: 1 done
    1 of 1 were rebuilt with all atoms in place
    Nets: 1 pcu
    2 distinct blocks
      E14: 1 files
      N16: 1 files
    >>> library["E14"].files
    ['MOF-5.cif']
    """

    def __init__(self, folder: str | Path) -> None:
        """Read the index if there is one."""
        self.folder = Path(folder)
        self.entries: dict[str, Entry] = {}
        self._blocks: dict[str, LibraryBlock] = {}
        # In lower case, since many file systems take Co-1 and CO-1 for the same.
        self._taken: set[str] = set()
        self._colors = Colors()
        self._by_signature: defaultdict[
            tuple[tuple[int, int], ...], list[LibraryBlock]
        ] = defaultdict(list)
        path = self.folder / _INDEX
        if path.exists():
            self.entries, n_damaged = read_index(path)
            if n_damaged:
                logger.warning(
                    "%d lines of %s are damaged and were skipped. Files "
                    "without another entry are read again when they are added.",
                    n_damaged,
                    path,
                )
        for name in _FOLDERS.values():
            for path in sorted((self.folder / name).glob("*.xyz")):
                self._remember(LibraryBlock(path.stem, path))
        for name, entry in list(self.entries.items()):
            if self._has_blocks_of(entry):
                self._note_sources(entry)
                continue
            del self.entries[name]
            logger.warning(
                "%s is skipped until it is added again, because one of its "
                "block files is missing.",
                name,
            )

    @property
    def blocks(self) -> list[LibraryBlock]:
        """list of LibraryBlock: All blocks, the most common ones first."""
        found = [block for block in self._blocks.values() if block.sources]
        return sorted(found, key=lambda b: (-len(b.files), b.name))

    def __getitem__(self, name: str) -> LibraryBlock:
        """Return the block with a name."""
        return self._blocks[name]

    def __len__(self) -> int:
        """Return the number of distinct blocks."""
        return len(self.blocks)

    def add(
        self,
        files: str | Path | Iterable[str | Path],
        *,
        seconds: float = 120.0,
        gigabytes: float = 2.0,
        verify: bool = True,
        again: bool = False,
        **options: Unpack[DecomposeOptions],
    ) -> dict[str, Entry]:
        """Take crystals apart and keep their blocks.

        One file is read after the other, in a separate process that is stopped
        if it takes too long. A file that is in the index with the same content,
        options and version of PORMAKE is skipped, so an interrupted run
        continues. Files that failed, or that could not be built again in time,
        are read again if they get more time or memory than before. A file that
        cannot be opened is entered as failed.

        Parameters
        ----------
        files : str, pathlib.Path or iterable of them
            A folder, whose files ending in ``.cif`` are read including those of
            its subfolders, or single files. The index names them as they are
            given here.
        seconds : float, optional
            Time limit in seconds per file.
        gigabytes : float, optional
            Memory limit in gigabytes per file.
        verify : bool, optional
            Whether to rebuild and verify each framework; see
            :meth:`Decomposition.verify`.
        again : bool, optional
            Whether to reprocess files that are already in the index.
        **options
            Forwarded to :func:`decompose`. All options except ``database`` are
            accepted.

        Returns
        -------
        dict
            The new entries by file name.

        Raises
        ------
        TypeError, ValueError
            If an option does not exist or has a wrong value.
        """
        settings = {"verify": verify, **options}
        check_names(options, decompose)
        check_options(options)
        try:
            json.dumps(settings)
        except TypeError as error:
            raise TypeError(
                f"only options that the index can store are possible: {error}"
            ) from error
        new: dict[str, Entry] = {}
        version = package_version()
        paths = list(_all_files(files))
        given = {path.as_posix() for path in paths}
        if outdated := given.intersection(self._outdated):
            logger.info(
                "%d files will be read again, because they were processed "
                "with a different version of PORMAKE.",
                len(outdated),
            )
        with BoundedWorker(
            _analyze, seconds=seconds, gigabytes=gigabytes
        ) as worker:
            for path in paths:
                name = path.as_posix()
                digest, problem = _fingerprint(path)
                known = self.entries.get(name)
                if (
                    known is not None
                    and not again
                    and (
                        known["sha256"],
                        known["options"],
                        known.get("version"),
                    )
                    == (digest, settings, version)
                    and not _deserves_more(known, seconds, gigabytes)
                ):
                    continue
                start = time.monotonic()
                blocks: list[Block] = []
                entry: Entry
                if problem:
                    entry = {"status": "failed", "reason": problem}
                else:
                    try:
                        entry, blocks = worker.run(
                            str(path), verify, options, seconds
                        )
                    except TaskError as error:
                        entry = {
                            "status": "failed",
                            "reason": str(error),
                            "limits": [seconds, gigabytes],
                        }
                entry = {
                    "file": name,
                    "sha256": digest,
                    "version": version,
                    "options": settings,
                    "seconds": round(time.monotonic() - start, 2),
                    **entry,
                }
                for unit, block in zip(
                    entry.get("units", ()), blocks, strict=True
                ):
                    unit["block"], unit["distance"] = self._keep(
                        block, unit["known_as"]
                    )
                if verify and entry.get("reproduced", True) is None:
                    entry["limits"] = [seconds, gigabytes]
                self._write(entry)
                new[name] = entry
                logger.info(
                    "%s: %s",
                    name,
                    entry.get("reason") or f"{len(blocks)} building units",
                )
        return new

    def merge(self, other: "Library | str | Path") -> dict[str, Entry]:
        """Merge entries and blocks from another library into this one.

        Several processes can populate separate libraries in parallel and merge
        them afterward. Identical blocks are combined into one.

        Parameters
        ----------
        other : Library, str or pathlib.Path
            The other library or its folder, which is not modified.

        Returns
        -------
        dict
            Newly added entries by file name. Existing entries in this library
            are kept unchanged. For a unit whose block was merged with another
            block, ``distance`` is an upper bound.

        Raises
        ------
        FileNotFoundError
            If the folder holds no library.
        """
        other = _opened(other)
        new: dict[str, Entry] = {}
        places: dict[str, tuple[str, float]] = {}
        for name, entry in other.entries.items():
            if name in self.entries:
                continue
            units = []
            for unit in entry.get("units", ()):
                if unit["block"] not in places:
                    known = other[unit["block"]]
                    places[unit["block"]] = self._keep(
                        known.block, known.name if known.is_bundled else None
                    )
                block, moved = places[unit["block"]]
                distance = round(unit["distance"] + moved, 4)
                units.append({**unit, "block": block, "distance": distance})
            if units:
                entry = {**entry, "units": units}
            self._write(entry)
            new[name] = entry
        return new

    def summary(self) -> str:
        """Return the content as text.

        Returns
        -------
        str
            Return the numbers of files, the nets, the blocks, and why files
            failed.
        """
        states = Counter(entry["status"] for entry in self.entries.values())
        done = [entry for entry in self.entries.values() if is_done(entry)]
        nets = Counter(
            (net["names"] or ["without a known name"])[0]
            for entry in done
            for net in entry["nets"]
        )
        rebuilt = sum(entry["reproduced"] is True for entry in done)
        open_ones = sum(
            entry["reproduced"] is None and entry["options"]["verify"]
            for entry in done
        )
        n_skipped = sum(not entry["options"]["verify"] for entry in done)
        lines = [
            f"{len(self.entries)} files: "
            + ", ".join(f"{n} {state}" for state, n in states.most_common()),
            f"{rebuilt} of {len(done)} were rebuilt with all atoms in place"
            + (f", {open_ones} reached the time limit" if open_ones else "")
            + (f", {n_skipped} not verified" if n_skipped else ""),
            "Nets: " + ", ".join(f"{n} {net}" for net, n in nets.most_common()),
            f"{len(self)} distinct blocks",
        ]
        if n_outdated := len(self._outdated):
            lines.insert(
                1,
                f"{n_outdated} files were processed with a different version "
                "of PORMAKE; add them again so all use the same version",
            )
        lines += [
            f"  {block.name}: {len(block.files)} files" for block in self.blocks
        ]
        lines += [
            f"{entry['file']}, {entry['status']}: {entry['reason']}"
            for entry in self.entries.values()
            if not is_done(entry)
        ]
        return "\n".join(lines)

    @property
    def _outdated(self) -> list[str]:
        """list of str: Files that another version of PORMAKE has read."""
        version = package_version()
        return [
            name
            for name, entry in self.entries.items()
            if entry.get("version") != version
        ]

    def _has_blocks_of(self, entry: Entry) -> bool:
        """Return whether all blocks that an entry names can be loaded."""
        return all(
            unit["block"] in self._blocks or unit["block"] in _bundled_names()
            for unit in entry.get("units", ())
        )

    def _remember(self, block: LibraryBlock) -> None:
        """Make a block known, so that equal ones are found."""
        shape = self._colors.paint(block.shape)
        self._blocks[block.name] = block
        self._taken.add(block.name.lower())
        self._by_signature[shape.signature].append(block)

    def _keep(self, block: Block, known_as: str | None) -> tuple[str, float]:
        """Return the name of an equal block, after adding it if necessary.

        Returns
        -------
        name : str
            Name of the block in the library.
        distance : float
            Largest distance of corresponding atoms (angstrom).
        """
        shape = self._colors.paint(shape_of_block(block))
        if block.has_several_bonds:
            # Keep the measured midpoints, even for a known chelate.
            known_as = None
        if known_as is not None and known_as not in self._blocks:
            self._remember(LibraryBlock(known_as, None))
        for known in self._by_signature[shape.signature]:
            placement = lay_on(known.shape, shape, _SAME_BLOCK)
            if placement is not None:
                return known.name, round(float(placement.distances.max()), 4)
        text, number = formula(block.atoms.numbers), 1
        while f"{text}-{number}".lower() in self._taken:
            number += 1
        name = f"{text}-{number}"
        path = self.folder / _FOLDERS[type(block)] / f"{name}.xyz"
        self._write_block(block, path)
        self._remember(LibraryBlock(name, path))
        return name, 0.0

    @staticmethod
    def _write_block(block: Block, path: Path) -> None:
        """Write a block so that an interruption leaves no half of it."""
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".part")
        block.write(unfinished)
        unfinished.replace(path)

    def _write(self, entry: Entry) -> None:
        """Add a line to the index."""
        for name in _FOLDERS.values():
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        path = self.folder / _INDEX
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with path.open("ab+") as file:
            # An interruption may have cut off the last line.
            if file.tell():
                file.seek(-1, os.SEEK_END)
                if file.read() != b"\n":
                    file.write(b"\n")
            file.write(line.encode())
        if entry["file"] in self.entries:
            for block in self._blocks.values():
                block.sources = [
                    s for s in block.sources if s.file != entry["file"]
                ]
        self.entries[entry["file"]] = entry
        self._note_sources(entry)

    def _note_sources(self, entry: Entry) -> None:
        """Tell the blocks of a file where they come from."""
        for unit in entry.get("units", ()):
            name = unit["block"]
            if name not in self._blocks:
                self._remember(LibraryBlock(name, None))
            self._blocks[name].sources.append(
                Source(
                    entry["file"], unit["name"], unit["count"], unit["distance"]
                )
            )

    @override
    def __repr__(self) -> str:
        """Return the size of the library."""
        return (
            f"Library: {len(self.entries)} files, {len(self)} distinct blocks"
        )


def _opened(library: Library | str | Path) -> Library:
    """Return a library, which can be given by its folder."""
    match library:
        case Library():
            return library
        case str() | Path():
            pass
    if not (Path(library) / _INDEX).exists():
        raise FileNotFoundError(f"there is no library in {library}")
    return Library(library)


@lru_cache(maxsize=1)
def _bundled_names() -> set[str]:
    """Return the names of the blocks that come with PORMAKE."""
    return {*periodic_block_names(), *Database(download=False).bb_list}


def _fingerprint(path: Path) -> tuple[str, None] | tuple[None, str]:
    """Return a hash of the content of a file, or why it cannot be read."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest(), None
    except OSError as error:
        return None, f"the file cannot be read: {error.strerror or error}"


def _deserves_more(entry: Entry, seconds: float, gigabytes: float) -> bool:
    """Return whether less time or memory than this was not enough for a file."""
    if "limits" not in entry:
        return False
    time_then, memory_then = map(float, entry["limits"])
    return seconds > time_then or gigabytes > memory_then


def _all_files(files: str | Path | Iterable[str | Path]) -> Iterator[Path]:
    """Yield single files and those in folders."""
    match files:
        case str() | Path():
            files = [files]
        case Iterable():
            pass
    for path in map(Path, files):
        if path.is_dir():
            for inner in sorted(path.rglob("*")):
                if inner.suffix.lower() == ".cif" and inner.is_file():
                    yield inner
        else:
            yield path


def _analyze(
    path: str, verify: bool, options: DecomposeOptions, seconds: float
) -> tuple[Entry, list[Block]]:
    """Take one crystal apart, in the process of the worker.

    The check ends before the process is stopped after `seconds`, so that the
    blocks are not lost with it.

    Returns
    -------
    entry : dict
        What belongs into the index.
    blocks : list of BuildingBlock or PeriodicBlock
        The block of every unit.
    """
    end = time.monotonic() + _SHARE_OF_TIME * seconds
    try:
        parts = decompose(path, **options)
    except ValueError as error:
        return {"status": "refused", "reason": str(error)}, []
    reproduced = None
    if verify:
        proof = parts.verify(max(0.0, end - time.monotonic()))
        if proof.is_reproduced or not proof.worst("own net").is_cut:
            reproduced = proof.is_reproduced
    return (
        {"status": "done", **parts.as_dict(), "reproduced": reproduced},
        [unit.block for unit in parts.units],
    )
