"""The bundled rods and sheets: find one without reading the files, and load it.

There are many of them, and nobody knows them by name. The file ``index.tsv`` next to
them has a line for each with its composition, its connection points and the crystals in
which it was found. The file ``removed.tsv`` says why some names are gone.
``.github/scripts/add_periodic_blocks.py`` writes both.
"""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

from ase.data import atomic_numbers

from .building_block import BuildingBlock
from .metals import METAL_LIKE, is_element
from .periodic_block import PeriodicBlock, is_periodic_file

# Bundled rods and sheets, and the linkers that belong to them.
BLOCK_DIR = Path(__file__).parents[1] / "database" / "periodic_bbs"

INDEX = BLOCK_DIR / "index.tsv"
REMOVED = BLOCK_DIR / "removed.tsv"

COLUMNS = (
    "name",
    "kind",
    "formula",
    "connection_points",
    "periods",
    "nets",
    "linkers",
    "crystals",
    "refcode",
    "doi",
    "source",
    "hydrogen",
    "twins",
    "combinations",
)

type BlockKind = Literal["linker", "rod", "sheet"]
KINDS: tuple[BlockKind, ...] = get_args(BlockKind.__value__)

#: What the index says about the hydrogen of a block, see :class:`PeriodicBlockEntry`.
type HydrogenNote = Literal["", "complete", "incomplete", "unknown"]
HYDROGEN_NOTES: tuple[HydrogenNote, ...] = get_args(HydrogenNote.__value__)


@dataclass(frozen=True)
class PeriodicBlockEntry:
    """What the index knows about a bundled rod, sheet, or linker of one.

    Attributes
    ----------
    name : str
        Its name for :func:`load_periodic_block` and :meth:`Database.get_bb`.
    kind : str
        ``"rod"``, ``"sheet"``, or ``"linker"`` for a finite block between them.
    formula : str
        The atoms of one period, without connection points.
    n_connection_points : int
        Connection points of one period.
    periods : tuple of float
        Lengths of the lattice vectors (angstrom): one of a rod, two of a sheet.
    nets : tuple of str
        Nets in which its copies are joined in crystals, the most common one first.
        That of parallel rods is the flat net that one sees along them.
    linkers : tuple of str
        Bundled building blocks that join it to others in crystals.
    n_crystals : int
        In how many of the crystals that were searched it was found.
    refcode : str
        Name of the crystal from which it was cut in the Cambridge Structural
        Database, empty if it comes from elsewhere.
    doi : str
        Of the article about that crystal, empty if unknown.
    source : str
        Name of that crystal in the collection it comes from: a refcode, a number of the
        Crystallography Open Database, or the name of the file from the article.
    hydrogen : str
        Empty for most blocks. If others have the same atoms apart from hydrogen,
        ``"complete"``, ``"incomplete"`` or ``"unknown"``. The first two follow from the
        charge that the metal atoms would have. Several can be complete: vanadium is in
        some rods V(IV) with oxide, in others V(III) with hydroxide.
    twins : tuple of str
        Those others. One period of a block can be several of its twin.
    combinations : tuple of tuple of str
        Which of ``nets`` go with which of ``linkers``, as ``(net, linker)``. All pairs were
        built, and these gave a structure without doubts. The crystals behind the others
        have a second linker, another form of the block, or a linker that is bent.
    """

    name: str
    kind: BlockKind
    formula: str
    n_connection_points: int
    periods: tuple[float, ...]
    nets: tuple[str, ...]
    linkers: tuple[str, ...]
    n_crystals: int
    refcode: str
    doi: str
    source: str
    hydrogen: HydrogenNote = ""
    twins: tuple[str, ...] = ()
    combinations: tuple[tuple[str, str], ...] = ()

    @property
    def composition(self) -> dict[str, int]:
        """dict: The number of atoms of each element in one period."""
        found = re.findall(r"([A-Z][a-z]?)(\d*)", self.formula)
        return {symbol: int(number or 1) for symbol, number in found}

    @property
    def n_atoms(self) -> int:
        """int: Atoms of one period without connection points."""
        return sum(self.composition.values())

    @property
    def metals(self) -> tuple[str, ...]:
        """tuple of str: Its metals, in alphabetical order."""
        return tuple(sorted(set(self.composition) & set(METAL_LIKE)))

    @property
    def atom_counts(self) -> dict[int, int]:
        """dict: The number of atoms by atomic number, 0 for connection points."""
        counts = Counter(
            {atomic_numbers[s]: n for s, n in self.composition.items()}
        )
        counts[0] = self.n_connection_points
        return dict(+counts)

    @property
    def hydrogen_note(self) -> str:
        """str: What to know about its hydrogen, empty if there is nothing to say."""
        match self.hydrogen:
            case "" | "complete":
                return ""
            case "incomplete":
                index = periodic_block_index()
                right = [
                    t for t in self.twins if index[t].hydrogen == "complete"
                ]
                return f"lacks the H atoms of {', '.join(right)}"
            case "unknown":
                others = ", ".join(self.twins)
                return (
                    f"has other H atoms than {others}, nobody knows which are "
                    "right"
                )

    def goes_with(
        self, net: str | None = None, linker: str | None = None
    ) -> bool:
        """Tell whether the block makes a structure without doubts.

        Parameters
        ----------
        net : str, optional
            On this net. On any one without a name.
        linker : str, optional
            With this linker. With any one without a name.

        Returns
        -------
        bool
            ``True`` if this is one of the ``combinations``. Otherwise it may still be
            possible: only the nets and linkers of crystals were tried.
        """
        return any(
            net in (None, each) and linker in (None, other)
            for each, other in self.combinations
        )

    def load(self) -> PeriodicBlock | BuildingBlock:
        """Return the block itself.

        Returns
        -------
        PeriodicBlock or BuildingBlock
            A finite linker is an ordinary ``BuildingBlock``.
        """
        return load_periodic_block(self.name)


@dataclass(frozen=True)
class RemovedBlock:
    """Why a block does not come with PORMAKE any more.

    Attributes
    ----------
    name : str
        Its name, which no other block gets.
    reason : str
        What was wrong with it.
    instead : str
        The block that it should have been, empty if there is none.
    """

    name: str
    reason: str
    instead: str


@lru_cache(maxsize=1)
def periodic_block_index() -> dict[str, PeriodicBlockEntry]:
    """Return what is known about every bundled rod, sheet and linker of one.

    Returns
    -------
    dict
        A :class:`PeriodicBlockEntry` by name, in the order of the names.
    """
    header, *lines = INDEX.read_text(encoding="utf-8").splitlines()
    if tuple(header.split("\t")) != COLUMNS:
        raise ValueError(f"{INDEX} has other columns than expected")
    entries = {}
    for line in lines:
        *start, source, hydrogen, twins, combinations = line.split("\t")
        name, kind, formula, points, periods, nets, linkers, n, *origin = start
        refcode, doi = origin
        if kind not in KINDS or hydrogen not in HYDROGEN_NOTES:
            raise ValueError(
                f"{INDEX} has an unknown kind or note on hydrogen for {name}"
            )
        entries[name] = PeriodicBlockEntry(
            name,
            kind,
            formula,
            int(points),
            tuple(map(float, periods.split())),
            tuple(nets.split()),
            tuple(linkers.split()),
            int(n),
            refcode,
            doi,
            source,
            hydrogen,
            tuple(twins.split()),
            tuple(_pair(each) for each in combinations.split()),
        )
    return entries


def _pair(text: str) -> tuple[str, str]:
    """Return the net and the linker of a combination in the index."""
    net, linker = text.split(":")
    return net, linker


def removed_blocks() -> dict[str, RemovedBlock]:
    """Return the blocks that were taken out because their atoms cannot be.

    Returns
    -------
    dict
        A :class:`RemovedBlock` by name.
    """
    _, *lines = REMOVED.read_text(encoding="utf-8").splitlines()
    removed = (RemovedBlock(*line.split("\t")) for line in lines)
    return {block.name: block for block in removed}


def why_removed(name: str) -> str:
    """Return a sentence about a block that was taken out, empty for other names."""
    block = removed_blocks().get(name)
    if block is None:
        return ""
    advice = f" Use {block.instead!r} instead." if block.instead else ""
    return f"It was taken out because it was wrong: {block.reason}.{advice}"


def periodic_block_names() -> list[str]:
    """Return the names of the bundled rods, sheets and their linkers.

    Returns
    -------
    list of str
        Names to use with :func:`load_periodic_block`. ``R`` and a number is a rod,
        ``S`` and a number a sheet;
        :func:`find_periodic_blocks` says what they
        are made of.
    """
    return list(periodic_block_index())


def load_periodic_block(name: str) -> PeriodicBlock | BuildingBlock:
    """Load a bundled rod or sheet, or a linker that belongs to one.

    Parameters
    ----------
    name : str
        One of :func:`periodic_block_names`.

    Returns
    -------
    PeriodicBlock or BuildingBlock
        The block; a finite linker is an ordinary ``BuildingBlock``.

    Raises
    ------
    KeyError
        If there is no such block. If it was removed from PORMAKE, the message
        says why.
    """
    if name not in periodic_block_index():
        why = (
            why_removed(name)
            or "find_periodic_blocks lists those that there are."
        )
        raise KeyError(f"There is no periodic block {name!r}. {why}")
    path = BLOCK_DIR / f"{name}.xyz"
    if is_periodic_file(path):
        return PeriodicBlock(path)
    return BuildingBlock(path)


def find_periodic_blocks(
    *,
    kind: BlockKind | None = None,
    metals: str | Iterable[str] | None = None,
    n_connection_points: int | None = None,
    net: str | None = None,
    linker: str | None = None,
) -> list[PeriodicBlockEntry]:
    """Find bundled rods and sheets by what they are made of and where they occur.

    Parameters
    ----------
    kind : str, optional
        ``"rod"``, ``"sheet"`` or ``"linker"``. Rods and sheets by default.
    metals : str or iterable of str, optional
        Symbols of elements. Each has to be in the block; others can be, too.
    n_connection_points : int, optional
        Connection points of one period.
    net : str, optional
        A net in which the block occurs in a crystal.
    linker : str, optional
        A bundled building block that joins it to others in a crystal.

    Returns
    -------
    list of PeriodicBlockEntry
        Those that occur in the most crystals first. If a block lacks hydrogen,
        the complete version is listed before it; see
        :class:`PeriodicBlockEntry`. When ``net`` or ``linker`` is given, blocks
        that can be built with it are listed first; see
        :meth:`PeriodicBlockEntry.goes_with`.

    Raises
    ------
    ValueError
        If a kind or an element does not exist.

    Examples
    --------
    >>> import pormake as pm
    >>> for entry in pm.find_periodic_blocks(kind="rod", metals="Al"):
    ...     print(entry.name, entry.formula, entry.nets, entry.doi)
    >>> rod = pm.find_periodic_blocks(metals="Al", linker="E14")[0].load()
    """
    if kind is not None and kind not in KINDS:
        raise ValueError(
            f"kind has to be one of {', '.join(KINDS)}, not {kind!r}"
        )
    match metals:
        case str():
            metals = [metals]
        case Iterable() | None:
            pass
    metals = list(metals or ())
    for symbol in metals:
        if not is_element(symbol):
            raise ValueError(f"there is no element {symbol!r}")
    found = [
        entry
        for entry in periodic_block_index().values()
        if (entry.kind == kind if kind else entry.kind != "linker")
        and set(metals) <= set(entry.composition)
        and n_connection_points in (None, entry.n_connection_points)
        and (net is None or net in entry.nets)
        and (linker is None or linker in entry.linkers)
    ]
    # A block without its hydrogen lends its place to the most common complete one.
    rank = {entry.name: entry.n_crystals for entry in found}
    complete = {e.name: e for e in found if e.hydrogen == "complete"}
    for entry in [e for e in found if e.hydrogen == "incomplete"]:
        twins = [complete[name] for name in entry.twins if name in complete]
        if twins:
            first = max(twins, key=lambda twin: twin.n_crystals).name
            rank[first] = max(rank[first], entry.n_crystals)
    return sorted(
        found,
        key=lambda entry: (
            bool(net or linker) and not entry.goes_with(net, linker),
            -rank[entry.name],
            entry.hydrogen == "incomplete",
        ),
    )
