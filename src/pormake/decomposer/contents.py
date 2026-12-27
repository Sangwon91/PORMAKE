"""What a crystal consists of besides its framework.

Every atom belongs to one entry: to a framework, to a ligand that ends on one metal
atom, to a molecule or an ion in the pores, or to the positions that were left out on
reading. The charges of all of them are added up, because a sum that no metal atom
can balance tells that something is missing in the file.
"""

from collections import Counter, defaultdict
from collections.abc import Collection, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal, override

import numpy as np
from ase.data import atomic_numbers, chemical_symbols
from numpy.typing import NDArray

from ..platform.ase_values import symbols_of
from .bonding import Contact
from .crystal import Crystal, SetAside
from .elements import CARBON, HYDROGEN, formula, is_metal
from .errors import DecompositionError
from .graph import BondGraph, Copy, Piece, add, copies_per_cell
from .hydrogen_bonds import find_hydrogen_bonds, with_hydrogen_bonds
from .valence import (
    OXYGEN,
    Charge,
    MissingHydrogen,
    find_missing_hydrogen,
    formal_charge,
)

# Bonds from metal atoms to oxygen that are longer than this (angstrom) are no
# double bonds, so that the oxygen atom carries hydrogen.
_SINGLE_METAL_OXYGEN = 1.9

# Names by formula and charge.
_NAMES: dict[tuple[str, int | None], str] = {
    ("H2O", 0): "water",
    ("HO", -1): "hydroxide",
    ("H3O", 1): "hydronium",
    ("H3N", 0): "ammonia",
    ("CH4O", 0): "methanol",
    ("C2H6O", 0): "ethanol",
    ("C3H7NO", 0): "N,N-dimethylformamide",
    ("C4H9NO", 0): "N,N-dimethylacetamide",
    ("C5H11NO", 0): "N,N-diethylformamide",
    ("C2H6OS", 0): "dimethyl sulfoxide",
    ("C2H3N", 0): "acetonitrile",
    ("C5H5N", 0): "pyridine",
    ("C4H8O", 0): "tetrahydrofuran",
    ("C4H8O2", 0): "dioxane",
    ("C3H6O", 0): "acetone",
    ("CHCl3", 0): "chloroform",
    ("CH2Cl2", 0): "dichloromethane",
    ("C6H6", 0): "benzene",
    ("C7H8", 0): "toluene",
    ("CO", 0): "carbon monoxide",
    ("CO2", 0): "carbon dioxide",
    ("N2", 0): "nitrogen",
    ("O2", 0): "oxygen",
    ("NO3", -1): "nitrate",
    ("ClO4", -1): "perchlorate",
    ("BF4", -1): "tetrafluoroborate",
    ("F6P", -1): "hexafluorophosphate",
    ("F6Si", -2): "hexafluorosilicate",
    ("O4S", -2): "sulfate",
    ("CHO2", -1): "formate",
    ("C2H3O2", -1): "acetate",
    ("CNS", -1): "thiocyanate",
    ("CN", -1): "cyanide",
    ("N3", -1): "azide",
    ("F", -1): "fluoride",
    ("Cl", -1): "chloride",
    ("Br", -1): "bromide",
    ("I", -1): "iodide",
    ("H4N", 1): "ammonium",
    ("C2H8N", 1): "dimethylammonium",
    ("CH6N", 1): "methylammonium",
    ("C4H12N", 1): "tetramethylammonium or diethylammonium",
    ("C6H16N", 1): "triethylammonium",
}

# Lowest and highest usual charge of a metal ion in frameworks.
_SYMBOLS_BY_STATES = {
    (1, 1): "Li Na K Rb Cs Ag",
    (2, 2): "Be Mg Ca Sr Ba Zn Cd",
    (3, 3): "Al Ga Sc Y La Pr Nd Pm Gd Tb Dy Ho Er Tm Lu",
    (4, 4): "Zr Hf Th",
    (1, 2): "Cu Hg",
    (1, 3): "Tl Au In Rh Ir",
    (2, 3): "Fe Co Ni Sm Eu Yb",
    (3, 4): "Ti Ce",
    (2, 4): "Mn Pd Pt Sn Pb Ge Ru Os",
    (3, 5): "Sb Bi Nb Ta",
    (2, 5): "V",
    (2, 6): "Cr",
    (0, 6): "Mo W Re",
    (3, 6): "U Np Pu",
}
_OXIDATION_STATES = {
    atomic_numbers[symbol]: states
    for states, symbols in _SYMBOLS_BY_STATES.items()
    for symbol in symbols.split()
}


#: What a part of a crystal can be, see :class:`Content`.
type ContentKind = Literal["framework", "ligand", "guest", "ion", "left out"]


@dataclass(frozen=True, eq=False)
class Content:
    """One kind of component of the crystal.

    Attributes
    ----------
    kind : str
        ``"framework"``, ``"ligand"`` for a terminal ligand on a single metal
        atom, ``"guest"``, ``"ion"``, or ``"left out"`` for positions in the
        file that are not atoms of the crystal.
    formula : str
        Its chemical formula; for a framework, that of one unit cell.
    name : str
        Its common name; empty if none is known.
    count : int
        How many there are in the unit cell.
    charge : int or None
        Its charge, or ``None`` if the valences do not determine it.
    atoms : tuple of int
        Indices of all its atoms in the crystal. Ligands are listed again in
        their framework, unless they were removed.
    note : str
        Further remarks, if any.
    """

    kind: ContentKind
    formula: str
    name: str
    count: int
    charge: int | None
    atoms: tuple[int, ...]
    note: str = ""

    @override
    def __str__(self) -> str:
        """Return one line for a summary."""
        text = f"{self.count} {self.formula}"
        if self.name:
            text += f" ({self.name})"
        if self.charge:
            text += f", charge {self.charge:+d}"
        return f"{text}: {self.note}" if self.note else text


@dataclass(eq=False)
class Inventory:
    """The contents of a crystal.

    Attributes
    ----------
    contents : list of Content
        Everything in it.
    frameworks : list of Piece
        The parts that repeat.
    solvent : tuple of int
        Atoms of neutral ligands that end on one metal atom.
    missing_hydrogen : list of MissingHydrogen
        Carbon atoms that lack hydrogen.
    warnings : list of str
        What is doubtful, in sentences.
    """

    contents: list[Content]
    frameworks: list[Piece]
    solvent: tuple[int, ...] = ()
    missing_hydrogen: list[MissingHydrogen] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def take_stock(crystal: Crystal, *, certain: bool = True) -> Inventory:
    """Sort all atoms of a crystal.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    certain : bool, optional
        Whether the file tells the atoms of the framework. Their charges are
        not compared otherwise.

    Returns
    -------
    Inventory
        What the crystal contains.

    Raises
    ------
    DecompositionError
        If nothing in it repeats.
    """
    graph, numbers = crystal.graph, crystal.atoms.numbers
    frameworks = [piece for piece in graph.whole if piece.rank]
    others = [piece for piece in graph.whole if not piece.rank]
    missing = find_missing_hydrogen(
        crystal.atoms.numbers, crystal.bonds, crystal.bond_vectors
    )
    judge = _Judge(crystal, missing)
    guests = _group(judge.free(piece) for piece in others)
    if not frameworks:
        found = ", ".join(str(guest) for guest in guests[:6])
        more = f" and {len(guests) - 6} more" if len(guests) > 6 else ""
        text = (
            f"{crystal.name} has no framework. No part of it repeats; it "
            f"consists of molecules: {found}{more}."
        )
        if crystal.contacts:
            i, j, _, distance = min(crystal.contacts, key=lambda c: c[3])
            text += (
                " The shortest contact that was not taken as a bond is "
                f"{crystal.labels[i]}-{crystal.labels[j]} at {distance:.2f} Å."
            )
        text += _hint_at_disorder(crystal)
        if hint := _hint_at_hydrogen_bonds(crystal):
            raise DecompositionError(
                text + hint,
                options={"hydrogen_bonds": True},
                purpose="to take them as connections",
            )
        raise DecompositionError(text)

    ligands: list[Content] = []
    solvent: list[int] = []
    charges: list[NDArray[np.int64] | None] = []
    contents = []
    for piece in frameworks:
        ends, charge = _ligands(crystal, piece, judge)
        charges.append(charge)
        ligands += ends
        for content in ends:
            if content.charge == 0 or content.note:
                solvent += content.atoms
        n = copies_per_cell(piece.lattice)
        repeats = {1: "a chain", 2: "a layer", 3: ""}[piece.rank]
        if n > 1:
            repeats += (", " if repeats else "") + (
                f"{n} separate copies, shifted by a lattice vector"
            )
        contents.append(
            Content(
                "framework",
                formula(numbers[list(piece.cells)]),
                "",
                1,
                None,
                tuple(piece.cells),
                repeats,
            )
        )
    contents += _group(ligands) + guests + _left_out(crystal)
    warnings = _hydrogen_warnings(crystal, frameworks, missing)
    warnings += _contact_warnings(crystal, frameworks)
    charges += [
        None if guest.charge is None else np.full(2, guest.count * guest.charge)
        for guest in guests
    ]
    known = [charge for charge in charges if charge is not None]
    if certain and not warnings and len(known) == len(charges):
        likely, highest = np.sum(known, axis=0).tolist()
        warnings += _balance(crystal, frameworks, likely, highest)
    return Inventory(contents, frameworks, tuple(solvent), missing, warnings)


def _hint_at_disorder(crystal: Crystal) -> str:
    """Name the atoms that were left out, which can take a framework apart."""
    if crystal.conflicts:
        return f" That is probably due to disorder. {crystal.conflicts[0][1]}"
    left: Counter[tuple[str, str]] = Counter()
    labels = defaultdict(list)
    for each in crystal.set_aside:
        if each.symbol and each.symbol != "H" and each.count:
            # The atom that took the place is another one every time.
            reason = each.reason.split(" as ")[0].split(" with ")[0]
            left[each.symbol, reason] += each.count
            labels[each.symbol, reason].append(each.label)
    if not left:
        return ""
    # Metal atoms first, a cluster falls apart without them.
    order = sorted(
        left, key=lambda k: (not is_metal(atomic_numbers[k[0]]), -left[k])
    )
    named = "; ".join(
        f"{left[key]} {key[0]} ({labels[key][0]}"
        f"{' and others' * (len(labels[key]) > 1)}, {key[1]})"
        for key in order[:4]
    )
    more = "; and others" if len(order) > 4 else ""
    return (
        " That may be due to disorder. These positions in the file were "
        f"omitted: {named}{more}."
    )


def _hint_at_hydrogen_bonds(crystal: Crystal) -> str:
    """Say whether hydrogen bonds join the molecules to a framework."""
    found = find_hydrogen_bonds(crystal)
    if not found:
        return ""
    rank = max(
        piece.rank for piece in with_hydrogen_bonds(crystal, found).graph.whole
    )
    if not rank:
        return ""
    shortest = min(found, key=lambda bond: bond.length)
    donor, hydrogen, acceptor = (crystal.labels[i] for i in shortest[:3])
    return (
        f" The molecules are linked in {rank} direction{'s' * (rank > 1)} by "
        f"hydrogen bonds; the shortest is {donor}-{hydrogen}...{acceptor} at "
        f"{shortest.length:.2f} Å."
    )


class _Judge:
    """Names and charges of molecules and ligands."""

    def __init__(
        self, crystal: Crystal, missing: Sequence[MissingHydrogen]
    ) -> None:
        self.crystal = crystal
        self.incomplete = {m.atom for m in missing}
        self._known: dict[tuple[int, ...], Charge | None] = {}
        self._names: dict[Hashable, int] = {}

    def charge(self, atoms: tuple[int, ...]) -> Charge | None:
        """Return the ``Charge`` of a part without metal atoms, or None."""
        if self.incomplete.intersection(atoms):
            return None
        index = {i: k for k, i in enumerate(atoms)}
        numbers = self.crystal.atoms.numbers[list(atoms)].tolist()
        graph = self.crystal.graph
        inner = sorted(
            {
                bond
                for i in atoms
                for j, _, bond in graph.neighbors[i]
                if j in index
            }
        )
        bonds = [
            (index[graph.bonds[bond][0]], index[graph.bonds[bond][1]])
            for bond in inner
        ]
        lengths = np.linalg.norm(self.crystal.bond_vectors[inner], axis=1)
        bound = [
            k
            for i, k in index.items()
            if any(
                is_metal(self.crystal.atoms.numbers[j])
                for j, *_ in graph.neighbors[i]
            )
        ]
        # An atom on a metal atom differs from others of its element.
        marked = np.array(numbers)
        marked[bound] += 1000
        key = _fingerprint(
            marked.tolist(), bonds, lengths.round(1).tolist(), self._names
        )
        if key not in self._known:
            result = formal_charge(numbers, bonds, lengths, bound)
            # Cyanide and carbonyl ligands lack no hydrogen.
            small = len(numbers) == 2
            if result is not None and result.n_open_carbon and not small:
                result = None
            self._known[key] = result
        return self._known[key]

    def free(self, piece: Piece) -> Content:
        """Describe a part of the crystal that is bonded to nothing else."""
        atoms = tuple(piece.cells)
        numbers = self.crystal.atoms.numbers[list(atoms)]
        text = formula(numbers)
        if any(is_metal(n) for n in numbers):
            if len(atoms) == 1:
                low, high = _OXIDATION_STATES.get(int(numbers[0]), (0, 0))
                charge = low if low == high and low else None
                return Content("ion", text, "", 1, charge, atoms)
            return Content(
                "guest", text, "", 1, None, atoms, "a complex, charge unknown"
            )
        if len(atoms) == 1 and numbers[0] == OXYGEN:
            note = "probably water without its hydrogen atoms"
            return Content("guest", text, "", 1, None, atoms, note)
        if len(atoms) == 1 and numbers[0] in (HYDROGEN, CARBON, 7):
            note = "single atoms of molecules that the file does not resolve"
            return Content("guest", text, "", 1, None, atoms, note)
        found = self.charge(atoms)
        note, charge = "", None
        if self.incomplete.intersection(atoms) or (
            found and found.n_open_nitrogen
        ):
            note = "without all its hydrogen atoms, charge unknown"
        elif found is None:
            note = "charge unknown"
        else:
            charge = found.value
        name = _NAMES.get((text, charge), "")
        kind: ContentKind = "ion" if charge else "guest"
        return Content(kind, text, name, 1, charge, atoms, note)


def _fingerprint(
    numbers: Sequence[int],
    bonds: Sequence[tuple[int, int]],
    lengths: Sequence[float],
    names: dict[Hashable, int],
) -> tuple[int, ...]:
    """Return a value that is equal for equal molecules.

    `names` numbers the surroundings of atoms. Fingerprints with the same `names`
    can be compared, which grows with new surroundings.
    """
    near: list[list[tuple[int, float]]] = [[] for _ in numbers]
    for (i, j), length in zip(bonds, lengths, strict=True):
        near[i].append((j, length))
        near[j].append((i, length))
    colors = [names.setdefault(n, len(names)) for n in numbers]
    for _ in range(6):
        colors = [
            names.setdefault(
                (colors[i], *sorted((colors[j], d) for j, d in near[i])),
                len(names),
            )
            for i in range(len(numbers))
        ]
    return tuple(sorted(colors))


def _ligands(
    crystal: Crystal, piece: Piece, judge: _Judge
) -> tuple[list[Content], NDArray[np.int64] | None]:
    """Return the ligands that end on one metal atom, and the charge of all.

    Returns
    -------
    ends : list of Content
        One entry per ligand.
    charges : (int, int) or None
        The likely and the highest possible charge of everything but the metal
        atoms.
    """
    graph, numbers = crystal.graph, crystal.atoms.numbers
    others = [i for i in piece.cells if not is_metal(numbers[i])]
    if len(others) == len(piece.cells):
        return [], None
    ends = []
    total: NDArray[np.int64] | None = np.zeros(2, dtype=int)
    for ligand in graph.pieces(others):
        atoms = tuple(ligand.cells)
        metals: set[Copy] = set()
        lengths = []
        for i in atoms:
            for j, image, bond in graph.neighbors[i]:
                if is_metal(numbers[j]):
                    metals.add((j, add(ligand.cells[i], image)))
                    lengths.append(np.linalg.norm(crystal.bond_vectors[bond]))
        found = None if ligand.rank else judge.charge(atoms)
        charge = None if found is None else found.value
        text = formula(numbers[list(atoms)])
        note = ""
        lone = len(atoms) == 1 and numbers[atoms[0]] == OXYGEN
        if lone and len(metals) == 1 and min(lengths) > _SINGLE_METAL_OXYGEN:
            note = "water or hydroxide, its hydrogen atoms are not in the file"
            charge = None
        if found is None or charge is None or total is None:
            total = None
        else:
            total += (charge, found.highest)
        if len(metals) == 1 and not ligand.rank:
            name = _NAMES.get((text, charge), "")
            ends.append(Content("ligand", text, name, 1, charge, atoms, note))
    return ends, total


def _group(contents: Iterable[Content]) -> list[Content]:
    """Unite equal entries and count them, the most frequent ones first."""
    groups = defaultdict(list)
    for one in contents:
        key = one.kind, one.formula, one.name, one.charge, one.note
        groups[key].append(one)
    united = [
        Content(
            kind,
            text,
            name,
            len(members),
            charge,
            tuple(i for content in members for i in content.atoms),
            note,
        )
        for (kind, text, name, charge, note), members in groups.items()
    ]
    return sorted(united, key=lambda c: (c.kind != "ligand", -len(c.atoms)))


def _left_out(crystal: Crystal) -> list[Content]:
    """Return an entry for all positions that were left out on reading."""
    groups: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for entry in crystal.set_aside:
        groups[entry.reason][entry.symbol or entry.label] += entry.count
    return [
        Content(
            "left out",
            " ".join(
                symbol + (str(n) if n > 1 else "")
                for symbol, n in sorted(symbols.items())
            ),
            "",
            1,
            None,
            (),
            reason,
        )
        for reason, symbols in groups.items()
    ]


def _hydrogen_warnings(
    crystal: Crystal,
    frameworks: Sequence[Piece],
    missing: Sequence[MissingHydrogen],
) -> list[str]:
    """Say which hydrogen atoms of the frameworks are missing."""
    numbers = crystal.atoms.numbers
    members = {i for piece in frameworks for i in piece.cells}
    warnings = []
    lacking = [m for m in missing if m.atom in members]
    if lacking:
        n = sum(m.count for m in lacking)
        labels = sorted({crystal.labels[m.atom] for m in lacking})
        more = " and others" if len(labels) > 6 else ""
        warnings.append(
            f"{n} hydrogen atoms are missing on carbon atoms of the framework "
            f"({', '.join(labels[:6])}{more})."
        )
    bare = []
    for i in members:
        if numbers[i] != OXYGEN:
            continue
        near = [int(numbers[j]) for j, *_ in crystal.graph.neighbors[i]]
        if not all(is_metal(n) for n in near):
            continue
        shortest = min(
            np.linalg.norm(crystal.bond_vectors[bond])
            for *_, bond in crystal.graph.neighbors[i]
        )
        # Four metal atoms leave no room for hydrogen.
        if len(near) < 4 and shortest > _SINGLE_METAL_OXYGEN:
            bare.append(crystal.labels[i])
    if bare and not _shows_hydroxide(crystal, members):
        labels = sorted(set(bare))
        more = " and others" if len(labels) > 6 else ""
        warnings.append(
            f"{len(bare)} oxygen atoms are bonded to metal atoms only "
            f"({', '.join(labels[:6])}{more}). Without hydrogen atoms in the "
            "file they can be oxide, hydroxide or water."
        )
    return warnings


def _shows_hydroxide(crystal: Crystal, members: Iterable[int]) -> bool:
    """Return whether the file shows hydrogen atoms on some of its oxygen."""
    numbers = crystal.atoms.numbers
    return any(
        numbers[i] == OXYGEN
        and any(numbers[j] == HYDROGEN for j, *_ in crystal.graph.neighbors[i])
        for i in members
    )


def _contact_warnings(
    crystal: Crystal, frameworks: Sequence[Piece]
) -> list[str]:
    """Name contacts that would change the frameworks if they were bonds."""
    owner = {
        i: k for k, piece in enumerate(crystal.graph.whole) for i in piece.cells
    }
    repeating = {owner[next(iter(piece.cells))] for piece in frameworks}
    joining, between_others = [], []
    for contact in crystal.contacts:
        n_repeating = len(repeating & {owner[contact[0]], owner[contact[1]]})
        if not n_repeating:
            between_others.append(contact)
        elif owner[contact[0]] != owner[contact[1]]:
            joining.append(contact)
    warnings = []
    if joining:
        warnings.append(
            "Some atoms are a little too far apart for a bond, and bonds there "
            f"would join separate parts: {_list_contacts(crystal, joining)}."
        )
    joined = BondGraph(
        crystal.graph.n_vertices,
        [*crystal.bonds.tolist(), *(c[:2] for c in between_others)],
        [*crystal.bond_images.tolist(), *(c[2] for c in between_others)],
    )
    more = {
        i
        for piece in (joined.whole if between_others else ())
        if piece.rank and owner[next(iter(piece.cells))] not in repeating
        for i in piece.cells
    }
    if more:
        contacts = [c for c in between_others if c[0] in more]
        warnings.append(
            f"{len(more)} atoms outside the framework would form another "
            "framework if atoms that are a little too far apart were bonded: "
            f"{_list_contacts(crystal, contacts)}."
        )
    return warnings


def _list_contacts(crystal: Crystal, contacts: Iterable[Contact]) -> str:
    """Name the shortest contacts, each pair of sites once."""
    found: dict[tuple[str, str], float] = {}
    for i, j, _, distance in contacts:
        key = crystal.labels[i], crystal.labels[j]
        found[key] = min(distance, found.get(key, 9.0))
    return ", ".join(
        f"{a}-{b} {distance:.2f} Å"
        for (a, b), distance in sorted(found.items(), key=lambda x: x[1])[:4]
    )


def _balance(
    crystal: Crystal, frameworks: Sequence[Piece], likely: int, highest: int
) -> list[str]:
    """Compare the charges with what the metal atoms can balance."""
    numbers = crystal.atoms.numbers
    metals = Counter(
        int(numbers[i])
        for piece in frameworks
        for i in piece.cells
        if is_metal(numbers[i])
    )
    if not metals or any(n not in _OXIDATION_STATES for n in metals):
        return []
    low, high = (
        sum(_OXIDATION_STATES[n][k] * count for n, count in metals.items())
        for k in (0, 1)
    )
    if low + likely <= 0 <= high + highest:
        return []
    count = sum(metals.values())
    names = " and ".join(chemical_symbols[n] for n in sorted(metals))
    if low + likely > 0:
        excess, missing = low + likely, "Anions"
    else:
        excess, missing = high + highest, "Hydrogen atoms or cations"
    return [
        f"The charges do not balance: with {_range(low, high, count)} for "
        f"{names}, a net charge of {excess:+d} remains in the unit cell. "
        f"{missing} present in the crystal are probably missing from the file."
    ]


def _range(low: int, high: int, count: int) -> str:
    """Write the usual mean charges of metal atoms."""
    if low == high:
        return f"{low / count:+.2g}"
    return f"{low / count:+.2g} to {high / count:+.2g}"


def without(crystal: Crystal, atoms: Collection[int], reason: str) -> Crystal:
    """Return the crystal without some of its atoms.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    atoms : collection of int
        Atoms to remove together with their bonds.
    reason : str
        Entry for the list of things that were left out.

    Returns
    -------
    Crystal
        A new crystal.
    """
    gone = np.zeros(len(crystal.atoms), dtype=bool)
    gone[list(atoms)] = True
    new = np.cumsum(~gone) - 1
    kept = ~gone[crystal.bonds].any(axis=1)
    symbols = symbols_of(crystal.atoms)
    removed = Counter(
        (crystal.labels[i], symbols[i]) for i in np.flatnonzero(gone)
    )
    types = crystal.bond_types
    return Crystal(
        crystal.name,
        crystal.atoms[~gone],
        new[crystal.bonds[kept]],
        crystal.bond_images[kept],
        None
        if types is None
        else [t for t, k in zip(types, kept, strict=True) if k],
        [label for label, g in zip(crystal.labels, gone, strict=True) if not g],
        crystal.occupancies[~gone],
        crystal.set_aside
        + [
            SetAside(label, symbol, count, reason)
            for (label, symbol), count in removed.items()
        ],
        list(crystal.notes),
        list(crystal.warnings),
        [
            ([int(new[i]) for i in members if not gone[i]], text)
            for members, text in crystal.conflicts
            if not gone[members].all()
        ],
        [
            (int(new[i]), int(new[j]), image, distance)
            for i, j, image, distance in crystal.contacts
            if not gone[i] and not gone[j]
        ],
    )
