"""Turn the parts between cuts into building blocks.

Every connected part of a crystal between the cuts is a :class:`Fragment`. Equal
fragments make up a :class:`Unit`, which has one building block: the copy that is
closest to the mean of all, with a connection point at the mean of the cut bonds to
each neighbor. How far the other copies are from it is part of the result.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Literal, override

import ase
import numpy as np
from numpy.typing import NDArray

from ..blocks.building_block import BuildingBlock
from ..blocks.partners import remember, surroundings
from ..blocks.periodic_block import Block, PeriodicBlock
from ..platform.input_checks import SINGLE
from .crystal import Crystal
from .cutting import Cuts
from .elements import HYDROGEN, formula, is_metal
from .graph import (
    HOME,
    BondGraph,
    Cell,
    Piece,
    add,
    lattice_basis,
    reduce_cell,
    subtract,
)
from .matching import Colors, Placement, Shape, isomorphism, superpose

# Copies of a unit of which some atom except hydrogen is farther than this
# (angstrom) from its counterpart, after they were laid on top of each other, have
# another shape and become a unit of their own.
SAME_SHAPE = 0.3
# Connection points may be this far apart (angstrom) in units with at least
# _ATOMS_WITH_SHAPE heavy atoms. A neighbor that is bent aside moves them, although
# the unit is the same.
SAME_ENDS = 0.5
_ATOMS_WITH_SHAPE = 4
# How often a copy closer to the middle of a group is made its representative.
_MAX_MOVES = 5

#: ``"linker"`` for what joins two other units, ``"node"`` for everything else.
type UnitKind = Literal["node", "linker"]

# One of the fragments to compare: its part, its number there, its shape and its atoms.
type _Copy = tuple[int, int, Shape, tuple[int, ...]]


@dataclass(frozen=True)
class End:
    """The side of a cut bond that belongs to a fragment.

    Attributes
    ----------
    bond : int
        Number of the bond in the crystal.
    side : int
        0 or 1, which end of the bond this is.
    """

    bond: int
    side: int


@dataclass(frozen=True, eq=False)
class Fragment:
    """One unit of the crystal at its place.

    Attributes
    ----------
    atoms : tuple of int
        Atoms of the crystal.
    cells : tuple of (int, int, int)
        Unit cell in which each atom lies.
    lattice : tuple of (int, int, int)
        Translations that map the fragment onto itself.
    ends : tuple of End
        One end per cut bond, in the order used by the network.
    ties : tuple of (int, int)
        Atoms that belong together although no bonds connect them.
    """

    atoms: tuple[int, ...]
    cells: tuple[Cell, ...]
    lattice: tuple[Cell, ...]
    ends: tuple[End, ...]
    ties: tuple[tuple[int, int], ...] = ()
    # Ends with the same point lead to one neighbor. Empty for one per bond.
    grouped: tuple[int, ...] = ()

    @cached_property
    def point_of(self) -> tuple[int, ...]:
        """tuple of int: Connection point of each end."""
        return self.grouped or tuple(range(len(self.ends)))

    @cached_property
    def cell_of(self) -> dict[int, Cell]:
        """dict: Cell of every atom."""
        return dict(zip(self.atoms, self.cells, strict=True))

    @property
    def rank(self) -> int:
        """int: Number of directions in which the fragment repeats."""
        return len(self.lattice)


@dataclass(frozen=True, eq=False)
class Joint:
    """All cut bonds between two fragments.

    Attributes
    ----------
    fragments : (int, int)
        Numbers of the two fragments in their part.
    image : (int, int, int)
        Cell of the second fragment relative to the first, in unit cells of
        the crystal.
    bonds : tuple of (int, int)
        For every bond the end at the first and at the second
        fragment.
    """

    fragments: tuple[int, int]
    image: Cell
    bonds: tuple[tuple[int, int], ...]


@dataclass(frozen=True, eq=False)
class Part:
    """One framework of the crystal, taken apart.

    Attributes
    ----------
    piece : Piece
        Its atoms and translations.
    fragments : list of Fragment
        One copy of each unit per translation of the framework.
    joints : list of Joint
        How they are bonded.
    """

    piece: Piece
    fragments: list[Fragment]
    joints: list[Joint]

    @cached_property
    def neighbors(self) -> list[set[tuple[int, Cell]]]:
        """list of set: Neighbors up to the periods of the two fragments."""
        near: list[set[tuple[int, Cell]]] = [set() for _ in self.fragments]
        for joint in self.joints:
            (a, b), image = joint.fragments, joint.image
            back = subtract(HOME, image)
            lattice = _joint_lattice(self.fragments[a], self.fragments[b])
            near[a].add((b, reduce_cell(image, lattice)))
            near[b].add((a, reduce_cell(back, lattice)))
        return near


def _joint_lattice(a: Fragment, b: Fragment) -> tuple[Cell, ...]:
    """Return the shifts that preserve a pair of fragments up to translation.

    Moving either end by its own period leaves that fragment unchanged.
    The relative image can therefore change by any sum of their periods.
    """
    if a.lattice and b.lattice and a.lattice != b.lattice:
        return lattice_basis([*a.lattice, *b.lattice])
    return a.lattice or b.lattice


def take_apart(crystal: Crystal, cuts: Cuts) -> list[Part]:
    """Return the frameworks of a crystal as fragments and joints.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    cuts : Cuts
        Which bonds separate the units.

    Returns
    -------
    list of Part
        One per framework. Pieces that do not repeat are left out.
    """
    graph, cut = crystal.graph, cuts.bonds
    ties = sorted(cuts.ties)
    tied = graph.with_bonds(ties) if ties else graph
    parts = []
    for piece in graph.whole:
        if piece.rank == 0:
            continue
        fragments: list[Fragment] = []
        owner = {}
        for unit in tied.pieces(piece.cells, cut):
            # Place it so that it is a part of the framework as given.
            first = next(iter(unit.cells))
            shift = subtract(piece.cells[first], unit.cells[first])
            atoms = tuple(sorted(unit.cells))
            ends = []
            for i in atoms:
                for bond in sorted({b for *_, b in graph.neighbors[i]}):
                    if bond in cut:
                        i0, j0, _ = graph.bonds[bond]
                        ends += [
                            End(bond, side)
                            for side, k in enumerate((i0, j0))
                            if k == i
                        ]
            for i in atoms:
                owner[i] = len(fragments)
            fragments.append(
                Fragment(
                    atoms,
                    tuple(add(unit.cells[i], shift) for i in atoms),
                    unit.lattice,
                    tuple(ends),
                    tuple((i, j) for i, j, _ in ties if i in unit.cells),
                )
            )
        joints = _joints(graph, fragments, owner)
        if not any(fragment.rank for fragment in fragments):
            fragments = _group_ends(fragments, joints)
        parts.append(Part(piece, fragments, joints))
    return parts


def _group_ends(
    fragments: list[Fragment], joints: list[Joint]
) -> list[Fragment]:
    """Give each neighbor one point, in order of the first bond to it."""
    labels = [list(range(len(f.ends))) for f in fragments]
    for joint in joints:
        if len(joint.bonds) > 1:
            for side, f in enumerate(joint.fragments):
                ends = [pair[side] for pair in joint.bonds]
                for end in ends:
                    labels[f][end] = min(ends)
    result = []
    for fragment, row in zip(fragments, labels, strict=True):
        order = {p: k for k, p in enumerate(dict.fromkeys(row))}
        if len(order) < len(row):
            fragment = replace(fragment, grouped=tuple(order[p] for p in row))
        result.append(fragment)
    return result


def _joints(
    graph: BondGraph, fragments: Sequence[Fragment], owner: Mapping[int, int]
) -> list[Joint]:
    """Collect the cut bonds between the same two fragments."""
    points = {
        end: (f, k)
        for f, fragment in enumerate(fragments)
        for k, end in enumerate(fragment.ends)
    }
    joined = defaultdict(list)
    for bond in sorted({end.bond for end in points}):
        i, j, image = graph.bonds[bond]
        a, b = owner[i], owner[j]
        step = subtract(
            add(fragments[a].cell_of[i], image), fragments[b].cell_of[j]
        )
        pair = points[End(bond, 0)][1], points[End(bond, 1)][1]
        lattice = _joint_lattice(fragments[a], fragments[b])
        step = reduce_cell(step, lattice)
        back = reduce_cell(subtract(HOME, step), lattice)
        if (b, a, back) < (a, b, step):
            a, b, step, pair = b, a, back, pair[::-1]
        joined[a, b, step].append(pair)
    return [
        Joint((a, b), step, tuple(pairs))
        for (a, b, step), pairs in sorted(joined.items())
    ]


@dataclass(frozen=True, eq=False)
class Member:
    """One copy of a unit in the crystal.

    Attributes
    ----------
    part, fragment : int
        Its place in the list of parts and among the fragments there.
    atoms : numpy.ndarray of int
        Atoms of the crystal in the order of the atoms of the block.
    points : numpy.ndarray of int
        For every connection point of the block, its point on the fragment.
    is_mirrored : bool
        Whether this copy is the mirror image of the block.
    distances : numpy.ndarray
        How far its atoms and connection points are from those of the block
        (angstrom).
    matrix : numpy.ndarray of shape (3, 3)
        How the shape of the unit is turned, and mirrored, to lie on this copy.
        Applied to row vectors from the right.
    """

    part: int
    fragment: int
    atoms: NDArray[np.int64]
    points: NDArray[np.int64]
    is_mirrored: bool
    distances: NDArray[np.float64]
    matrix: NDArray[np.float64]


@dataclass(eq=False)
class Unit:
    """A building unit of the crystal.

    Attributes
    ----------
    name : str
        ``"node1"``, ``"linker1"`` and so on. Units with the same atoms and
        bonds in different conformations are ``"linker1a"``, ``"linker1b"``.
    kind : str
        ``"node"``, or ``"linker"`` if it joins two other units.
    block : BuildingBlock or PeriodicBlock
        The copy that represents the unit.
    members : list of Member
        All copies.
    count : int
        Number of copies in the unit cell of the crystal.
    known_as : str or None
        Name of the bundled block with the same atoms, bonds and conformation,
        if there is one.
    remark : str
        Further remarks, for example that groups are rotated about single bonds,
        or which bundled block has the same bonds in a different conformation or
        differs only in its hydrogen atoms.
    family : str
        The name without the letter for the conformation.
    """

    name: str
    kind: UnitKind
    block: Block
    members: list[Member]
    count: int
    known_as: str | None = None
    remark: str = ""
    shape: Shape = field(repr=False, kw_only=True)
    family: str = ""

    @property
    def is_node(self) -> bool:
        """bool: Whether the unit is on a vertex of the net."""
        return self.kind == "node"

    @property
    def is_periodic(self) -> bool:
        """bool: Whether the unit is a rod or a sheet."""
        return isinstance(self.block, PeriodicBlock)

    @property
    def formula(self) -> str:
        """str: Its chemical formula; for rods and sheets, that of one period."""
        return formula(self.block.atoms.numbers)

    @property
    def n_connection_points(self) -> int:
        """int: Number of connection points.

        This is the number of neighbors or, for rods and sheets and the units
        next to them, of bonds per period.
        """
        return self.block.n_connection_points

    @property
    def has_metal(self) -> bool:
        """bool: Whether it contains metal atoms."""
        return any(is_metal(n) for n in self.block.atoms.numbers)

    @property
    def spread(self) -> float:
        """float: Largest distance of an atom from its position in the block.

        This compares each copy in the crystal with the representative one
        (angstrom), and so measures the error of using one block for all copies.
        """
        return max(float(member.distances.max()) for member in self.members)

    @override
    def __repr__(self) -> str:
        """Return the name, the formula, and how often it occurs."""
        known = f" = {self.known_as}" if self.known_as else ""
        return (
            f"Unit: {self.name}{known}, {self.formula}, "
            f"{self.n_connection_points} connection points, {self.count} "
            "per cell"
        )


# One fragment as a copy of its unit.
type UnitCopy = tuple[Unit, Member]


def finite(block: Block) -> BuildingBlock:
    """Return a block that does not repeat, and refuse any other."""
    match block:
        case BuildingBlock():
            return block
        case PeriodicBlock():
            raise TypeError(f"{block.name} is a rod or sheet")


def periodic(block: Block) -> PeriodicBlock:
    """Return a rod or sheet, and refuse any other block."""
    match block:
        case PeriodicBlock():
            return block
        case BuildingBlock():
            raise TypeError(f"{block.name} is not a rod or sheet")


def shape_of(
    crystal: Crystal, fragment: Fragment, *, per_bond: bool = False
) -> Shape:
    """Return the atoms and connection points of a fragment in space.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    fragment : Fragment
        One unit.
    per_bond : bool, optional
        Keep one point per cut bond to compare with older blocks.

    Returns
    -------
    Shape
        The atoms in the order of the fragment, then one connection point at
        the mean of the bond midpoints at each joint.
    """
    cell = crystal.atoms.cell.array
    atoms = np.array(fragment.atoms)
    positions = crystal.atoms.positions[atoms] + np.array(fragment.cells) @ cell
    index = {i: k for k, i in enumerate(fragment.atoms)}
    cut = {end.bond for end in fragment.ends}
    inner = sorted(
        {
            bond
            for i in fragment.atoms
            for *_, bond in crystal.graph.neighbors[i]
            if bond not in cut
        }
    )
    bonds = [
        (index[i], index[j])
        for i, j, _ in (crystal.graph.bonds[bond] for bond in inner)
    ]
    points = []
    for end in fragment.ends:
        atom = index[crystal.graph.bonds[end.bond][:2][end.side]]
        half = 0.5 * crystal.bond_vectors[end.bond]
        points.append(positions[atom] + (-half if end.side else half))
        bonds.append((atom, len(atoms) + len(points) - 1))
    if fragment.grouped and not per_bond:
        n = len(atoms)
        groups = fragment.grouped
        bonds = [(i, j if j < n else n + groups[j - n]) for i, j in bonds]
        midpoints = np.zeros((max(groups) + 1, 3))
        np.add.at(midpoints, list(groups), points)
        points = list(midpoints / np.bincount(groups)[:, None])
    images = None
    if fragment.rank:
        # The fragment already places each atom in one cell. Only the remaining
        # translation belongs to the bond. Each point lies beside its anchor.
        cells = np.array(fragment.cells)
        i, j = np.array(bonds[: len(inner)], dtype=int).reshape(-1, 2).T
        shifts = cells[i] + crystal.bond_images[inner] - cells[j]
        images = np.zeros((len(bonds), fragment.rank), dtype=int)
        images[: len(inner)] = np.rint(
            shifts @ np.linalg.pinv(np.array(fragment.lattice))
        )
    return Shape(
        np.append(crystal.atoms.numbers[atoms], [0] * len(points)),
        np.vstack([positions, *points]),
        bonds,
        np.array(fragment.lattice, dtype=float).reshape(-1, 3) @ cell,
        ties=[(index[i], index[j]) for i, j in fragment.ties],
        types=_types_of(
            crystal, bonds, [*inner, *(end.bond for end in fragment.ends)]
        ),
        images=images,
    )


def _types_of(
    crystal: Crystal,
    bonds: Sequence[tuple[int, int]],
    numbers: Sequence[int],
) -> list[str] | None:
    """Return the types of the bonds of a unit from the crystal, if it has any.

    ``numbers`` are those of the bonds in the crystal. A block has one type for a pair
    of atoms. Where the pair is bonded twice, to other copies or to two atoms behind
    the same connection point, and the types differ, it is that of a single bond.
    """
    if crystal.bond_types is None:
        return None
    types = [crystal.bond_types[n] for n in numbers]
    of_pair = defaultdict(set)
    for (i, j), kind in zip(bonds, types, strict=True):
        of_pair[min(i, j), max(i, j)].add(kind)
    return [
        kind if len(of_pair[min(i, j), max(i, j)]) == 1 else SINGLE
        for (i, j), kind in zip(bonds, types, strict=True)
    ]


def block_of(
    name: str, shape: Shape, info: dict[str, object] | None = None
) -> Block:
    """Return a shape as a building block.

    Parameters
    ----------
    name : str
        Name of the block.
    shape : Shape
        Atoms, bonds, and the lattice of rods and sheets.
    info : dict, optional
        Entries for ``atoms.info``.

    Returns
    -------
    BuildingBlock or PeriodicBlock
        The block with its connection points around the origin.
    """
    is_point = shape.numbers == 0
    center = shape.positions[is_point if is_point.any() else ...].mean(axis=0)
    atoms = ase.Atoms(
        numbers=shape.numbers,
        positions=shape.positions - center,
        info=info or {},
    )
    bonds = np.array(shape.bonds, dtype=int)
    if not len(shape.lattice):
        several = any(
            len(shape.neighbors[i]) > 1 for i in np.flatnonzero(is_point)
        )
        return BuildingBlock.from_atoms(
            atoms, name, bonds, shape.types, joint_bonds=several
        )
    cell = np.zeros((3, 3))
    pbc = np.array(
        [False, False, True] if len(shape.lattice) == 1 else [True, True, False]
    )
    cell[pbc] = shape.lattice
    atoms.set_cell(cell)
    atoms.set_pbc(pbc)
    return PeriodicBlock.from_atoms(
        atoms, name, bonds, shape.types, bond_images=shape.images
    )


def _partners(
    graph: BondGraph,
    parts: Sequence[Part],
    members: Sequence[Member],
    kinds: Sequence[str],
) -> Iterator[tuple[int, str, str]]:
    """Align the cuts of every copy to the atoms and points of the block."""
    copies = []
    for member in members:
        fragment = parts[member.part].fragments[member.fragment]
        atoms = {atom: i for i, atom in enumerate(member.atoms.tolist())}
        points = np.argsort(member.points)
        cuts = {}
        counts: Counter[tuple[int, int]] = Counter()
        for p, end in zip(fragment.point_of, fragment.ends, strict=True):
            pair = graph.bonds[end.bond][:2]
            atom = pair[end.side]
            key = (int(points[p]), atoms[atom])
            cuts[*key, counts[key]] = kinds[atom], kinds[pair[1 - end.side]]
            counts[key] += 1
        copies.append(cuts)
    varying = {
        key[1]
        for key, (_, partner) in copies[0].items()
        if any(
            copy[key][1].partition(".")[0] != partner.partition(".")[0]
            for copy in copies[1:]
        )
    }
    for key, (own, partner) in copies[0].items():
        # Repeated neighbors of the same atom can trade places. Only the
        # set of its partners in each copy will be compared.
        if key[1] in varying:
            others = [copy[key][1].partition(".")[0] for copy in copies[1:]]
            partner = "~".join([partner, *others])
        yield key[0], own, partner


def find_units(
    crystal: Crystal, parts: Sequence[Part], colors: Colors | None = None
) -> list[Unit]:
    """Sort the fragments of all frameworks into units.

    Parameters
    ----------
    crystal : Crystal
        Atoms and bonds.
    parts : list of Part
        Result of :func:`take_apart`.
    colors : Colors, optional
        Names of surroundings, to compare the units with others later.

    Returns
    -------
    list of Unit
        Nodes before linkers, and those with more connection points first.
    """
    colors = colors or Colors()
    groups = defaultdict(list)
    for p, part in enumerate(parts):
        kinds = _kinds(crystal, part)
        for f, fragment in enumerate(part.fragments):
            shape = colors.paint(shape_of(crystal, fragment))
            key = (
                kinds[f],
                len(part.neighbors[f]),
                shape.signature,
                len(shape.lattice),
                len(shape.bonds),
            )
            groups[key].append((p, f, shape, fragment.atoms))

    families = [
        (kind, reference, shapes)
        for (kind, *_), copies in groups.items()
        for reference, shapes in _families(copies)
    ]
    families.sort(
        key=lambda entry: (
            entry[0] != "node",
            -len(entry[1].lattice),
            -np.count_nonzero(entry[1].numbers == 0),
            -len(entry[1].numbers),
            # What is left must not depend on the order of the atoms.
            formula(entry[1].numbers),
            -sum(len(members) for _, members in entry[2]),
            # Do not let roundoff in the sum of distances decide a tie.
            round(entry[1].extent, 7),
            len(entry[1].bonds),
            _metal_groups(entry[1]),
            _bond_order_key(entry[1]),
        )
    )
    cut = {end.bond for part in parts for f in part.fragments for end in f.ends}
    symbols = crystal.atoms.get_chemical_symbols()
    kinds_of_atoms = [
        surroundings(
            symbols[i], (symbols[j] for j, _, b in near if b not in cut)
        )
        for i, near in enumerate(crystal.graph.neighbors)
    ]
    units = []
    numbers: Counter[str] = Counter()
    for kind, _, shapes in families:
        numbers[kind] += 1
        family = f"{kind}{numbers[kind]}"
        shapes.sort(key=lambda entry: -len(entry[1]))
        for k, (shape, members) in enumerate(shapes):
            name = family + (_letters(k) if len(shapes) > 1 else "")
            block = block_of(name, shape)
            remember(
                block.atoms,
                _partners(crystal.graph, parts, members, kinds_of_atoms),
            )
            units.append(
                Unit(
                    name,
                    kind,
                    block,
                    members,
                    len(members),
                    shape=shape,
                    family=family,
                )
            )
    return units


type _Conformation = tuple[Shape, list[Member]]


def _metal_groups(shape: Shape) -> list[int]:
    """Put larger connected groups of metals first when unit sizes tie."""
    metals = [i for i, n in enumerate(shape.numbers.tolist()) if is_metal(n)]
    if len(metals) < 2:
        return []
    # Only connectivity inside one unit matters here. The lengths below
    # distinguish bonds that reach different images of the same atom.
    graph = BondGraph(
        len(shape.numbers), shape.bonds, [HOME] * len(shape.bonds)
    )
    return sorted(-len(piece.cells) for piece in graph.pieces(metals))


def _bond_order_key(shape: Shape) -> list[tuple[int, int, int, float]]:
    """Break ties in size by the elements, common neighbors and lengths of bonds."""
    near: list[set[int]] = [set() for _ in shape.numbers]
    for i, j in shape.bonds:
        near[i].add(j)
        near[j].add(i)
    first, second = np.array(shape.bonds, dtype=int).reshape(-1, 2).T
    vectors = shape.positions[second] - shape.positions[first]
    if shape.images is not None:
        vectors += shape.images @ shape.lattice
    lengths = np.linalg.norm(vectors, axis=1).round(7).tolist()
    numbers = shape.numbers.tolist()
    return sorted(
        (
            min(numbers[i], numbers[j]),
            max(numbers[i], numbers[j]),
            len(near[i] & near[j]),
            length,
        )
        for (i, j), length in zip(shape.bonds, lengths, strict=True)
    )


def _families(
    copies: list[_Copy],
) -> Iterator[tuple[Shape, list[_Conformation]]]:
    """Allow substitution of conformations only after matching their graphs."""
    families: list[list[_Conformation]] = []
    for shape, members in sort_by_shape(copies):
        for family in families:
            if _same_graph(family[0][0], shape):
                family.append((shape, members))
                break
        else:
            families.append([(shape, members)])
    for family in families:
        # Keep the original ordering key when the signature sufficed.
        yield copies[0][2] if len(families) == 1 else family[0][0], family


def _same_graph(a: Shape, b: Shape) -> bool:
    """Check real bonds as well as the neighbors used for recognition.

    A graph on one period cannot establish correspondence of the images.
    For rods and sheets try the placements found by superposition, allowing
    different conformations but still requiring every bond image to match.
    """
    if len(a.lattice) != len(b.lattice) or len(a.bonds) != len(b.bonds):
        return False
    if len(a.lattice):
        return (
            a.images is not None
            and b.images is not None
            and lay_on(a, b, within=np.inf, for_rebuild=True) is not None
        )

    def counts(shape: Shape) -> list[Counter[int]]:
        near = [Counter[int]() for _ in shape.numbers]
        for i, j in shape.bonds:
            near[i][j] += 1
            near[j][i] += 1
        return near

    first, second = counts(a), counts(b)

    def agrees(i: int, j: int, known: Mapping[int, int]) -> bool:
        # Check each pair when its second end is assigned. Equal totals and
        # a bijection then leave no extra bonds in the other shape.
        return first[i][i] == second[j][j] and all(
            second[j][known[k]] == n for k, n in first[i].items() if k in known
        )

    return isomorphism(a, b, agrees=agrees) is not None


def _letters(k: int) -> str:
    """Return a, b, ..., z, aa, ab and so on."""
    text = ""
    while k >= 0:
        text = chr(ord("a") + k % 26) + text
        k = k // 26 - 1
    return text


def _kinds(crystal: Crystal, part: Part) -> list[UnitKind]:
    """Return for every fragment whether it is a node or a linker."""
    kinds: list[UnitKind] = [
        "node" if fragment.rank or len(near) != 2 else "linker"
        for fragment, near in zip(part.fragments, part.neighbors, strict=True)
    ]
    if "node" in kinds:
        return kinds
    # A chain has no branch points. Its metal atoms are the natural nodes.
    with_metal = [
        any(is_metal(n) for n in crystal.atoms.numbers[list(fragment.atoms)])
        for fragment in part.fragments
    ]
    if any(with_metal):
        return ["node" if metal else "linker" for metal in with_metal]
    return ["node"] * len(kinds)


def sort_by_shape(copies: Iterable[_Copy]) -> Iterator[_Conformation]:
    """Lay equal fragments on top of each other and pick one for all.

    The result depends on the shapes alone, not on the order of the copies. The
    search begins in the middle of them and moves the representative to the mean of
    its group until it stays. Of the groups on this way the largest one is taken.

    Parameters
    ----------
    copies : list of (int, int, Shape, tuple of int)
        Part, fragment, shape and atoms of units with equal signatures.

    Yields
    ------
    shape : Shape
        The copy that represents the others.
    members : list of Member
        All copies of this shape, the representative one first.
    """
    copies = sorted(copies, key=lambda copy: copy[2].extent)
    while copies:
        chosen, rest = copies[len(copies) // 2], []
        placed: list[tuple[_Copy, Placement]] = []
        tried: list[_Copy] = []
        while len(tried) < _MAX_MOVES and all(chosen is not t for t in tried):
            tried.append(chosen)
            group, others = _lay_on(chosen, copies)
            if len(group) >= len(placed):
                placed, rest = group, others
            chosen = _middle(group)
        reference = placed[0][0][2]
        n_atoms = int(np.count_nonzero(reference.numbers))
        yield (
            reference,
            [
                Member(
                    part,
                    fragment,
                    np.array(atoms)[placement.order[:n_atoms]],
                    placement.order[n_atoms:] - n_atoms,
                    placement.is_mirrored,
                    placement.distances,
                    placement.matrix,
                )
                for (part, fragment, _, atoms), placement in placed
            ],
        )
        copies = rest


def _middle(placed: Sequence[tuple[_Copy, Placement]]) -> _Copy:
    """Return the copy that is closest to the mean of a group."""
    if len(placed) < 3:
        return placed[0][0]
    offsets = np.array([placement.offsets for _, placement in placed])
    errors = np.sum((offsets - offsets.mean(axis=0)) ** 2, axis=(1, 2))
    return placed[int(np.argmin(errors.round(3)))][0]


def _lay_on(
    chosen: _Copy, copies: Iterable[_Copy]
) -> tuple[list[tuple[_Copy, Placement]], list[_Copy]]:
    """Lay one fragment on every copy.

    Returns
    -------
    placed : list of (copy, Placement)
        The copies on which it fits, beginning with itself.
    rest : list
        The others.
    """
    reference = chosen[2]
    n = len(reference.numbers)
    itself = Placement(np.eye(3), np.zeros(3), np.arange(n), np.zeros((n, 3)))
    placed, rest = [(chosen, itself)], []
    for copy in copies:
        if copy is chosen:
            continue
        placement = lay_on(reference, copy[2], for_rebuild=True)
        if placement is not None:
            placed.append((copy, placement))
        else:
            rest.append(copy)
    return placed, rest


def lay_on(
    shape: Shape,
    other: Shape,
    within: float = SAME_SHAPE,
    *,
    for_rebuild: bool = False,
) -> Placement | None:
    """Lay a unit on another one of the same shape.

    Parameters
    ----------
    shape, other : Shape
        Units painted by the same :class:`Colors`.
    within : float, optional
        Largest distance of corresponding atoms (angstrom). Hydrogen atoms may
        be up to 1 angstrom apart in any case, and connection points up to
        ``SAME_ENDS`` if the other atoms are enough to tell the shape.
    for_rebuild : bool, optional
        Require the actual bonds and their images as well as the neighbors
        used for library lookup and exchanges.

    Returns
    -------
    Placement or None
        ``None`` if they have other atoms, bonds or shapes.
    """
    limits = np.full(len(shape.numbers), within)
    limits[shape.numbers == HYDROGEN] = np.inf
    ends = shape.numbers == 0
    if (np.isfinite(limits) & ~ends).sum() >= _ATOMS_WITH_SHAPE:
        limits[ends] = max(within, SAME_ENDS)

    def accepts(placement: Placement) -> bool:
        order = placement.order.tolist()
        return _keeps_neighbors(shape, other, order) and _keeps_bonds(
            shape, other, placement
        )

    good = [
        placement
        for placement in superpose(
            shape, other, accepts=accepts if for_rebuild else None
        )
        if placement is not None
        and (placement.distances <= limits).all()
        and (
            for_rebuild
            or _keeps_neighbors(shape, other, placement.order.tolist())
        )
    ]
    # Prefer a rotation unless the mirror image fits clearly better.
    return min(good, key=lambda p: p.rmsd + 0.02 * p.is_mirrored, default=None)


def _keeps_neighbors(a: Shape, b: Shape, order: Sequence[int]) -> bool:
    """Match the neighbors used for recognition, including ties."""
    return all(
        sorted(order[j] for j in near) == sorted(b.neighbors[order[i]])
        for i, near in enumerate(a.neighbors)
    )


def _keeps_bonds(a: Shape, b: Shape, placement: Placement) -> bool:
    """Compare undirected bonds with multiplicity, independently of labels and ties."""
    order = placement.order
    if a.images is None or b.images is None:
        return a.images is b.images and Counter(
            tuple(sorted((order[i], order[j]))) for i, j in a.bonds
        ) == Counter(tuple(sorted(pair)) for pair in b.bonds)

    # Express a's periods in b's basis. Each atom can also land an integer
    # number of periods away from its counterpart, changing the bond image.
    inverse = np.linalg.pinv(b.lattice)
    periods = np.rint(a.lattice @ placement.matrix @ inverse).astype(int)
    if (
        periods.shape[0] != periods.shape[1]
        or abs(round(np.linalg.det(periods))) != 1
    ):
        return False
    gaps = a.positions @ placement.matrix + placement.shift - b.positions[order]
    steps = np.rint(gaps @ inverse).astype(int)
    pairs = np.array(a.bonds, dtype=int).reshape(-1, 2)
    i, j = pairs.T
    images = a.images @ periods + steps[j] - steps[i]

    def edges(
        pairs: NDArray[np.int64], shifts: NDArray[np.int64]
    ) -> Counter[tuple[int, int, tuple[int, ...]]]:
        return Counter(
            min((x, y, tuple(s)), (y, x, tuple(-n for n in s)))
            for (x, y), s in zip(pairs.tolist(), shifts.tolist(), strict=True)
        )

    return edges(order[pairs], images) == edges(np.array(b.bonds), b.images)
