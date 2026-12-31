"""Read what a CIF file says about the atoms of a crystal.

CIF files differ in what they contain. Symmetry comes as a list of operations
or only as the name of a space group, elements as symbols, as ions (``"Cu2+"``)
or only in the labels of the atoms, and occupancies may be missing. All this is
turned into one list of :class:`Site` for the asymmetric unit. Nothing is
decided here about atoms that cannot exist at the same time.
"""

import io
import re
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers
from ase.geometry import cellpar_to_cell
from ase.io.cif import CIFBlock, parse_cif, parse_loop, parse_multiline_string
from ase.io.cif_unicode import format_unicode
from ase.spacegroup.spacegroup import parse_sitesym
from numpy.typing import NDArray

from ..nets.space_groups import (
    Setting,
    space_group_settings,
    symmetry_operations,
)
from .errors import DecompositionError
from .graph import Cell, subtract

_UNKNOWN = ("", ".", "?")

_OPERATIONS = (
    "_space_group_symop_operation_xyz",
    "_space_group_symop.operation_xyz",
    "_symmetry_equiv_pos_as_xyz",
)
_HALL_NAMES = (
    "_space_group_name_hall",
    "_symmetry_space_group_name_hall",
)
_NAMES = (
    "_space_group_name_h-m_alt",
    "_symmetry_space_group_name_h-m",
    "_space_group_name_h-m",
    "_space_group.name_h-m_alt",
)
_NUMBERS = (
    "_space_group_it_number",
    "_symmetry_int_tables_number",
    "_space_group.it_number",
)

# Elements that a crystal can consist of. The names of those with a half-life of
# seconds occur in files, but mean something else ("CN1" is a carbon atom).
_ELEMENTS = {s: z for s, z in atomic_numbers.items() if 0 < z <= 103}
# Names of water and hydroxyl atoms and of groups that begin like an element or
# another one.
_NOT_ELEMENTS = {
    "Ow": "O",
    "Hw": "H",
    "Oh": "O",
    "Ho": "H",
    "Ch": "C",
    "Nh": "N",
}
# Names of points that are no atoms: dummies and centers of rings.
_NOT_ATOMS = {"Du", "Dum", "Cg", "X", "Xx"}

# No space group has more operations in its usual cell than F m -3 m.
_MAX_OPERATIONS = 192
# More positions than this in a unit cell are refused. The largest crystals of
# frameworks have some ten thousand atoms.
_MAX_POSITIONS = 200_000
# A place can hold no more than one atom. A little more is an error of refinement.
_MAX_OCCUPANCY = 1.01

# What the parser says about a line that it leaves out.
_DAMAGED_LINE = re.compile(
    r"Wrong number (\d+) of tokens, expected (\d+): (.*)", re.DOTALL
)
# A number of a CIF file, such as 0.1234(5).
_MEASURED = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?(\(\d*\)?)?")


# Rotations of shape (n, 3, 3) and translations of shape (n, 3), for fractional
# coordinates as columns.
type SymmetryOperations = tuple[NDArray[np.int64], NDArray[np.float64]]


@dataclass(frozen=True)
class Site:
    """One line of the atom list of a CIF file.

    Attributes
    ----------
    label : str
        Name of the atom in the file.
    number : int
        Atomic number. Deuterium counts as hydrogen.
    position : tuple of float
        Fractional coordinates.
    occupancy : float
        Share of the unit cells that hold the atom, 1 if not given.
    group : (str, int) or None
        Disorder assembly and group.
    multiplicity : int
        Number of copies in the unit cell according to the file, 0 if not
        given. Some programs write the order of the site symmetry instead.
    """

    label: str
    number: int
    position: tuple[float, float, float]
    occupancy: float = 1.0
    group: tuple[str, int] | None = None
    multiplicity: int = 0


@dataclass(frozen=True)
class CifStructure:
    """The content of one data block.

    Attributes
    ----------
    name : str
        Name of the data block.
    cell : numpy.ndarray of shape (3, 3)
        Lattice vectors as rows.
    sites : list of Site
        Atoms of the asymmetric unit, sorted by their labels.
    operations : list of (rotations, translations)
        Symmetry operations. There are several candidates if the file only
        names a space group that has several settings.
    bonds : list of (str, str, tuple, float, str)
        Bonds with a bond type as two labels, the image of the second atom,
        the length and the type. Empty if there are none or if they refer to
        symmetry copies.
    skipped : list of (str, str)
        Labels of the entries that are no atoms, with the reason.
    notes : list of str
        What had to be assumed.
    """

    name: str
    cell: NDArray[np.float64]
    sites: list[Site]
    operations: list[SymmetryOperations]
    bonds: list[tuple[str, str, Cell, float, str]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def read_cif(path: str | Path, block: str | int | None = None) -> CifStructure:
    """Read one crystal structure from a CIF file.

    Parameters
    ----------
    path : str or pathlib.Path
        The file.
    block : str or int, optional
        Name or number of the data block. By default the first one that has
        atoms.

    Returns
    -------
    CifStructure
        What the file says.

    Raises
    ------
    DecompositionError
        If the file holds no crystal structure that can be read.
    OSError
        If the file cannot be opened.
    """
    path = Path(path)
    data = path.read_bytes()
    try:
        with warnings.catch_warnings(record=True) as remarks:
            warnings.simplefilter("always")
            blocks = list(parse_cif(io.BytesIO(data), reader="ase"))
    except Exception as error:
        raise DecompositionError(
            f"{path.name} is not a CIF file that can be read: "
            + _why_unreadable(data, error)
        ) from error

    notes: list[str] = []
    chosen = _choose_block(blocks, block, path.name, notes)
    if any(_DAMAGED_LINE.match(str(r.message)) for r in remarks):
        index = next(i for i, item in enumerate(blocks) if item is chosen)
        _refuse_damaged_lines(data, index, path.name)
    name = chosen.name or path.stem
    cell = _cell(chosen, path.name)
    sites, skipped = _sites(chosen, path.name, notes)
    if not sites:
        raise DecompositionError(f"{path.name} lists no atoms with coordinates")
    # Where nothing else decides between positions, the first one is taken.
    # That must not depend on the order of the lines.
    sites.sort(key=_place_in_order)
    skipped.sort()
    operations = _operations(chosen, cell, notes)
    n_positions = len(sites) * max(
        len(rotations) for rotations, _ in operations
    )
    if n_positions > _MAX_POSITIONS:
        raise DecompositionError(
            f"the {len(sites)} atoms and the symmetry of {path.name} generate "
            f"{n_positions} positions in the unit cell. At most "
            f"{_MAX_POSITIONS} are supported"
        )
    bonds = []
    if len(operations) == 1 and len(operations[0][0]) == 1:
        bonds = _typed_bonds(chosen)
    return CifStructure(name, cell, sites, operations, bonds, skipped, notes)


def _why_unreadable(data: bytes, error: Exception) -> str:
    """Say what is wrong with a file that the parser does not understand."""
    if not re.search(rb"^\s*data_", data, re.IGNORECASE | re.MULTILINE):
        return (
            "it has no line that begins with data_, as every crystal "
            "structure in a CIF file does"
        )
    if isinstance(error, (RuntimeError, ValueError)) and str(error):
        return str(error)
    # The parser stumbled over something that it did not expect.
    return "its lines do not follow the rules of the format"


def _refuse_damaged_lines(data: bytes, index: int, filename: str) -> None:
    """Identify the table of a row that ASE skipped in a readable CIF file.

    ASE reports the number of columns but not the table. Only on that warning,
    read the loops of the chosen block separately with the same parser. A
    damaged row in an unused table of the same width need not stop the build.
    """
    text = format_unicode(data.decode("latin1"))
    lines = [line for line in reversed(text.split("\n")) if line]
    number = -1
    with warnings.catch_warnings(record=True) as remarks:
        warnings.simplefilter("always")
        while lines:
            line = lines.pop().strip()
            if line.startswith(";"):
                parse_multiline_string(lines, line)
            elif line.lower().startswith("data_"):
                number += 1
                if number > index:
                    break
            elif number == index and line.lower().startswith("loop_"):
                remarks.clear()
                tags = parse_loop(lines)
                if (
                    "_atom_site_fract_x" not in tags
                    and "_ccdc_geom_bond_type" not in tags
                ):
                    continue
                for remark in remarks:
                    if found := _DAMAGED_LINE.match(str(remark.message)):
                        raise DecompositionError(
                            f"a table in {filename} has {found[2]} columns, but "
                            f"{found[1]} values at {found[3]}. Check that line "
                            "and the one before it"
                        )


def _place_in_order(
    site: Site,
) -> tuple[list[str | int], int, float, tuple[float, float, float]]:
    """Return a key that sorts sites by label, with C2 before C10."""
    parts = re.split(r"(\d{1,9})", site.label)
    parts[1::2] = map(int, parts[1::2])
    return parts, site.number, -site.occupancy, site.position


def _choose_block(
    blocks: Sequence[CIFBlock],
    wanted: str | int | None,
    filename: str,
    notes: list[str],
) -> CIFBlock:
    """Return the data block to read."""
    usable = [b for b in blocks if _column(b, "_atom_site_fract_x")]
    if not usable:
        raise DecompositionError(
            f"{filename} lists no atoms with fractional coordinates"
        )
    names = [b.name for b in usable]
    match wanted:
        case None:
            if len(usable) > 1:
                notes.append(
                    f"The file holds {len(usable)} structures "
                    f"({', '.join(names)}). The first one was read."
                )
            return usable[0]
        case int():
            if not 0 <= wanted < len(usable):
                raise DecompositionError(
                    f"{filename} has {len(usable)} structures, so there is no "
                    f"structure {wanted}"
                )
            return usable[wanted]
        case str():
            pass
    # Whatever else a caller may give is refused here, too.
    if wanted not in names:
        raise DecompositionError(
            f"{filename} has no structure {wanted!r}; it has "
            + ", ".join(map(repr, names))
        )
    return usable[names.index(wanted)]


def _column(block: CIFBlock, tag: str) -> list[object]:
    """Return the values of a tag as a list, which is empty without any."""
    values = block.get(tag)
    if values is None:
        return []
    return [*values] if isinstance(values, list) else [values]


def _first(block: CIFBlock, tags: Iterable[str]) -> str | None:
    """Return the first value that is given for one of several tags."""
    for tag in tags:
        for value in _column(block, tag)[:1]:
            if str(value).strip() not in _UNKNOWN:
                return str(value).strip()
    return None


def _cell(block: CIFBlock, filename: str) -> NDArray[np.float64]:
    """Return the lattice vectors."""
    tags = [f"_cell_length_{x}" for x in "abc"]
    tags += [f"_cell_angle_{x}" for x in ("alpha", "beta", "gamma")]
    raw = [_first(block, [tag]) for tag in tags]
    values = [_measured(value) for value in raw]
    for tag, given, value in zip(tags, raw, values, strict=True):
        if given is not None and value is None:
            raise DecompositionError(
                f"{filename} gives {given!r} as {tag}, which is not a finite number"
            )
    # Right angles are sometimes left out.
    values[3:] = [90.0 if v is None else v for v in values[3:]]
    if None in values:
        raise DecompositionError(f"{filename} does not give the unit cell")
    flat = f"the unit cell {values} in {filename} has no volume"
    # ASE stops at three angles between which no cell fits.
    a, b, c = np.cos(np.radians(np.array(values[3:], dtype=float)))
    if not 1 + 2 * a * b * c - a * a - b * b - c * c > 0:
        raise DecompositionError(flat)
    cell: NDArray[np.float64] = cellpar_to_cell(values)
    # In a hexagonal cell the projection is exactly half an edge. A last
    # bit from cosine can decide which of two equal clusters comes first.
    if values[3:5] == [90.0, 90.0] and values[5] in (60.0, 120.0):
        length = values[1]
        assert length is not None
        half = length / 2
        cell[1] = [half if values[5] == 60.0 else -half, np.sqrt(3) * half, 0]
    if not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1.0:
        raise DecompositionError(flat)
    return cell


def _number(value: object) -> float | None:
    """Return a number, or None where the file does not give one."""
    if isinstance(value, (int, float)):
        return float(value)
    match = re.match(r"\s*([-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?)", str(value))
    return float(match.group(1)) if match else None


def _measured(value: object) -> float | None:
    """Return a finite number with or without its uncertainty, or None for other text.

    Unlike :func:`_number`, this does not take the 1 of ``"1/3"`` for the number.
    """
    if isinstance(value, str) and not _MEASURED.fullmatch(value.strip()):
        return None
    number = _number(value)
    return number if number is not None and np.isfinite(number) else None


# Atoms.


def _occupancies(
    labels: Sequence[object], shares: Sequence[object], filename: str
) -> list[float]:
    """Return the occupancy of every site. A site without one is full."""
    occupancies: list[float] = []
    for label, share in zip(labels, shares, strict=True):
        value = _measured(share)
        if value is None and not _is_missing(share):
            raise DecompositionError(
                f"{filename} gives {share!r} as the occupancy of {label}, "
                "which is not a finite number"
            )
        if value is not None and value < 0:
            raise DecompositionError(
                f"{filename} gives {share!r} as the occupancy of {label}, "
                "which is below zero. Correct it, or use 0 for a site that "
                "is to be left out"
            )
        occupancies.append(1.0 if value is None else value)
    return occupancies


def _sites(
    block: CIFBlock, filename: str, notes: list[str]
) -> tuple[list[Site], list[tuple[str, str]]]:
    """Return the atoms of the file and the entries that are none."""
    xyz = [_column(block, f"_atom_site_fract_{x}") for x in "xyz"]
    n = len(xyz[0])
    symbols = _column(block, "_atom_site_type_symbol") or [None] * n
    labels = _column(block, "_atom_site_label") or [
        f"{symbol}{k + 1}" for k, symbol in enumerate(symbols)
    ]
    shares = _column(block, "_atom_site_occupancy") or [None] * n
    for what, column in (
        ("y coordinates", xyz[1]),
        ("z coordinates", xyz[2]),
        ("type symbols", symbols),
        ("labels", labels),
        ("occupancies", shares),
    ):
        if len(column) != n:
            raise DecompositionError(
                f"{filename} lists {n} x coordinates of atoms but "
                f"{len(column)} {what}"
            )
    formula = _elements_of_formula(
        _first(block, ("_chemical_formula_sum", "_chemical_formula_moiety"))
    )

    def optional(tag: str) -> list[object]:
        values = _column(block, tag)
        return values if len(values) == n else [None] * n

    occupancies = _occupancies(labels, shares, filename)
    _note_excess(labels, occupancies, notes)
    sites, skipped, unknown = [], [], []
    for (
        label,
        symbol,
        *place,
        occupancy,
        flag,
        assembly,
        group,
        times,
    ) in zip(
        labels,
        symbols,
        *xyz,
        occupancies,
        optional("_atom_site_calc_flag"),
        optional("_atom_site_disorder_assembly"),
        optional("_atom_site_disorder_group"),
        optional("_atom_site_symmetry_multiplicity"),
        strict=True,
    ):
        label = str(label)
        x, y, z = (_measured(value) for value in place)
        if x is None or y is None or z is None:
            _refuse_other_text(place, label, filename)
            skipped.append((label, "the file gives no coordinates"))
            continue
        if str(flag).strip().lower() == "dum":
            skipped.append((label, "marked as a dummy site in the file"))
            continue
        if occupancy == 0:
            skipped.append((label, "its occupancy is zero"))
            continue
        number = _element(symbol, label, formula)
        if number is None:
            name = label if _is_missing(symbol) else str(symbol).strip()
            skipped.append((label, f"{name} is not an element"))
            unknown.append(label)
            continue
        sites.append(
            Site(
                label,
                number,
                (x, y, z),
                min(occupancy, 1.0),
                _group(assembly, group),
                int(_number(times) or 0),
            )
        )
    if unknown:
        names = list(dict.fromkeys(unknown))
        more = f" and {len(names) - 8} more" if len(names) > 8 else ""
        notes.append(
            "These entries of the file name no element and were left out: "
            f"{', '.join(names[:8])}{more}."
        )
    return sites, skipped


def _refuse_other_text(
    place: Iterable[object], label: str, filename: str
) -> None:
    """Refuse coordinates that are given, but are no numbers."""
    for value in place:
        if _measured(value) is None and not _is_missing(value):
            raise DecompositionError(
                f"{filename} gives {value!r} as a coordinate of {label}, which "
                "is not a number"
            )


def _note_excess(
    labels: Sequence[object], shares: Sequence[float], notes: list[str]
) -> None:
    """Say which atoms the file has more than once at the same place."""
    above = [
        f"{label} ({value:g})"
        for label, value in zip(labels, shares, strict=True)
        if value > _MAX_OCCUPANCY
    ]
    if above:
        more = f" and {len(above) - 8} more" if len(above) > 8 else ""
        notes.append(
            "These atoms have an occupancy above 1 in the file, which was "
            f"taken as 1: {', '.join(above[:8])}{more}."
        )


def _is_missing(value: object) -> bool:
    """Return whether a file gives no value."""
    return value is None or str(value).strip() in _UNKNOWN


def _group(assembly: object, group: object) -> tuple[str, int] | None:
    """Return the disorder group, or None for atoms that are ordered."""
    number = _number(group)
    if number is None or number == 0:
        return None
    assembly = "" if assembly is None else str(assembly).strip()
    return ("" if assembly in _UNKNOWN else assembly, int(number))


def _elements_of_formula(formula: str | None) -> set[str]:
    """Return the symbols in a chemical formula."""
    symbols = re.findall(r"[A-Z][a-z]?", formula or "")
    return {s for s in symbols if s in _ELEMENTS}


def _element(symbol: object, label: str, formula: set[str]) -> int | None:
    """Return the atomic number that a type symbol or a label stands for.

    ``None`` if it stands for none. A type symbol may carry a charge or a number,
    but its letters have to be a symbol. The letters of a label can go on after it.
    """
    letters = _letters(symbol)
    if letters:
        name = letters.capitalize()
        if name in ("D", "T"):
            return _ELEMENTS["H"]
        return _ELEMENTS.get(name) or _ELEMENTS.get(
            _NOT_ELEMENTS.get(name, name)
        )

    letters = _letters(label)
    two, one = letters[:2].capitalize(), letters[:1].upper()
    if letters.capitalize() in _NOT_ATOMS:
        return None
    if one == "D" and two not in formula and two not in _ELEMENTS:
        return _ELEMENTS["H"]
    if two in _NOT_ELEMENTS and two not in formula:
        return _ELEMENTS[_NOT_ELEMENTS[two]]
    # "CA1" is a carbon atom unless the crystal contains calcium.
    known = [s for s in (two, one) if s in _ELEMENTS]
    for candidate in known:
        if candidate in formula:
            return _ELEMENTS[candidate]
    # A small letter belongs to the symbol, so "Wat1" is not tungsten.
    if two not in _ELEMENTS and letters[1:2].islower():
        return None
    return _ELEMENTS[known[0]] if known else None


def _letters(text: object) -> str:
    """Return the letters at the start of a text."""
    match = re.match(r"\s*([A-Za-z]+)", str(text or ""))
    return match.group(1) if match else ""


# Symmetry.


def _operations(
    block: CIFBlock, cell: NDArray[np.float64], notes: list[str]
) -> list[SymmetryOperations]:
    """Return the symmetry operations, or the candidates for them."""
    for tag in _OPERATIONS:
        lines = [str(line) for line in _column(block, tag)]
        lines = [
            re.sub(r"[\s'\"]", "", line).lower()
            for line in lines
            if line.strip() not in _UNKNOWN
        ]
        if not lines:
            continue
        lines = list(dict.fromkeys(lines))
        if len(lines) > _MAX_OPERATIONS:
            raise DecompositionError(
                f"the file lists {len(lines)} symmetry operations, more than "
                f"the {_MAX_OPERATIONS} of any space group"
            )
        try:
            rotations, translations = parse_sitesym(lines)
        except Exception as error:
            raise DecompositionError(
                f"the symmetry operations cannot be read: {error}"
            ) from error
        if not (np.abs(np.linalg.det(rotations)).round(6) == 1).all():
            raise DecompositionError(
                "the symmetry operations of the file are damaged: "
                + "; ".join(lines[:4])
            )
        return [(rotations, translations)]

    halls = [name for tag in _HALL_NAMES if (name := _first(block, [tag]))]
    names = [name for tag in _NAMES if (name := _first(block, [tag]))]
    number = _number(_first(block, _NUMBERS))
    if not halls and not names and number is None:
        notes.append(
            "The file says nothing about symmetry. It was assumed to list all "
            "atoms of the unit cell."
        )
        return [(np.eye(3, dtype=int)[np.newaxis], np.zeros((1, 3)))]
    settings = _settings(halls, names, number, cell)
    if not settings:
        raise DecompositionError(
            "the file gives its symmetry only by name, and there is no space "
            f"group {' / '.join(halls + names) or int(number or 0)!r} for this "
            "unit cell"
        )
    return settings


def _plain(name: str) -> str:
    """Return the name of a space group without spaces and marks."""
    return re.sub(r"[\s_'\"]", "", name).lower()


def _plain_hall(symbol: str) -> str:
    """Return a Hall symbol in small letters with single spaces.

    They matter, and so do quotation marks: ``P 32`` is P3_2, ``P 3 2`` is P312, and
    ``P 3 2"`` is P321.
    """
    return " ".join(symbol.replace("_", " ").split()).lower()


@lru_cache(maxsize=1)
def _known_settings() -> list[tuple[Setting, str, frozenset[str]]]:
    """Return every setting with its Hall symbol and its other names, made plain."""
    return [
        (
            setting,
            _plain_hall(setting.hall_symbol),
            frozenset(map(_plain, setting.names)),
        )
        for setting in space_group_settings()
    ]


def _settings(
    hall_symbols: Iterable[str],
    names: Iterable[str],
    number: float | None,
    cell: NDArray[np.float64],
) -> list[SymmetryOperations]:
    """Return the operations of all settings that the names can stand for."""
    halls = set(map(_plain_hall, hall_symbols))
    # Some files have a Hermann-Mauguin symbol in the place of the Hall symbol.
    marked = {_split_mark(_plain(name)) for name in (*names, *hall_symbols)}
    marked |= {(_without_axes(name), mark) for name, mark in marked}
    known = _known_settings()
    for found in (
        [setting for setting, hall, _ in known if hall in halls],
        [
            setting
            for setting, _, symbols in known
            if any(
                name in symbols and mark == setting.mark.lower()
                for name, mark in marked
            )
        ],
        # The mark is missing, or no setting has it.
        [
            setting
            for setting, _, symbols in known
            if any(name in symbols for name, _ in marked)
        ],
        [
            setting
            for setting, _, _ in known
            if setting.number == number and setting.is_usual
        ],
    ):
        candidates = [_operations_of(setting) for setting in found]
        candidates = [
            operations
            for operations in candidates
            if _fits_cell(operations[0], cell)
        ]
        if candidates:
            return candidates
    return []


def _operations_of(setting: Setting) -> SymmetryOperations:
    """Return the operations of a setting, the identity in front."""
    rotations, translations = symmetry_operations(setting.symbol)
    # Atoms then come out where the file has them, followed by their copies.
    moves = np.abs(rotations - np.eye(3)).sum(axis=(1, 2)) + np.abs(
        translations
    ).sum(axis=1)
    order = np.argsort(moves > 0, kind="stable")
    return rotations[order].astype(int), translations[order]


def _split_mark(name: str) -> tuple[str, str]:
    """Return the name of a space group and the mark of the setting behind it.

    The mark is the origin or the kind of axes, as in "R-3m:H", "R-3mH", "Fd-3m:2" and
    "Fd-3mZ". Some programs add other axes, as in "2cab".
    """
    name, _, mark = name.partition(":")
    # No symbol itself ends with one of these letters.
    if not mark and name[-1:] in ("s", "z", "h", "r"):
        name, mark = name[:-1], {"s": "1", "z": "2"}.get(name[-1], name[-1])
    return name, mark[:1]


def _without_axes(name: str) -> str:
    """Return ``"pnma"`` for ``"p21/n21/m21/a"``.

    The table has such long symbols only for one setting of every group. A name with one
    axis and one plane, such as ``"p21/c"``, is a short symbol already.
    """
    if name.count("/") < 2:
        return name
    return re.sub(r"(?<=[a-z])21?/(?=[a-z])", "", name)


def _fits_cell(
    rotations: NDArray[np.integer], cell: NDArray[np.float64]
) -> bool:
    """Return whether rotations leave the lengths and angles unchanged."""
    metric = cell @ cell.T
    # The rotations act on columns of fractional coordinates.
    turned = np.einsum("nji,jk,nkl->nil", rotations, metric, rotations)
    return bool(np.abs(turned - metric).max() < 0.02 * np.abs(metric).max())


# Bonds.


def _typed_bonds(block: CIFBlock) -> list[tuple[str, str, Cell, float, str]]:
    """Return the bonds that the file lists together with their types."""
    kinds = _column(block, "_ccdc_geom_bond_type")
    first = _column(block, "_geom_bond_atom_site_label_1")
    second = _column(block, "_geom_bond_atom_site_label_2")
    if not kinds or not len(kinds) == len(first) == len(second):
        return []
    n = len(kinds)
    lengths = _column(block, "_geom_bond_distance") or [None] * n
    ends = _column(block, "_geom_bond_site_symmetry_2") or ["."] * n
    starts = _column(block, "_geom_bond_site_symmetry_1") or ["."] * n
    bonds = []
    for i, j, start, end, length, kind in zip(
        first, second, starts, ends, lengths, kinds, strict=True
    ):
        a, b, length = _image(start), _image(end), _number(length)
        if a is None or b is None or length is None:
            return []
        # A block file has one word for the type.
        word = "_".join(str(kind).split()) or "S"
        if not (word.isascii() and word.isprintable()):
            raise DecompositionError(
                f"the bond between {i} and {j} has a type that is not written "
                "in printable ASCII characters. Replace it in the file, for "
                "example by S, D, T or A"
            )
        bonds.append((str(i), str(j), subtract(b, a), length, word))
    return bonds


def _image(code: object) -> Cell | None:
    """Return the cell in a site symmetry code, None if there is no such."""
    code = str(code).strip()
    if code in _UNKNOWN or code == "1":
        return (0, 0, 0)
    match = re.fullmatch(r"1_(\d)(\d)(\d)", code)
    if match is None:
        return None
    a, b, c = (int(digit) - 5 for digit in match.groups())
    return a, b, c
