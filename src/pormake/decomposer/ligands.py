"""The ligands of a framework and the groups by which they hold metal atoms.

Only elements and bonds count here, never coordinates.

* The metal atoms of a framework separate its **ligands**. The hydrogen atom of a
  hydrogen bond counts like a metal atom.
* The atoms of a ligand that hold metal atoms form **donor groups**: a donor
  with the atom it sits on (a carboxylate, a phosphonate, a nitrile), the
  whole ring system if one of them is part of a ring (pyridine, a phenolate),
  and everything that closes a chelate ring with one metal atom.
"""

import itertools
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from ase.data import chemical_symbols

from .elements import CARBON, HYDROGEN, is_metal
from .graph import BondGraph, Cell, Clusters, Copy, Piece, add, subtract
from .hydrogen_bonds import is_hydrogen_bonded

# Atoms in the largest ring that one metal atom closes with a ligand. Larger
# rings are not chelates: they open and close with the shape of the ligand.
MAX_CHELATE_RING = 7

# Atoms in the largest ring that ties two metal atoms together. Two
# carboxylates between two metal atoms close a ring of eight.
MAX_TIE_RING = 8

# Atoms in the largest ring inside a unit. The inner ring of a porphyrin has 16, an
# 18-crown-6 has 18, and the pores of most covalent frameworks have more. Small nodes that
# are bonded directly make smaller pores. The next limit counts if the atoms on rings
# are not separate molecules with the one before.
MOLECULAR_RINGS = (20, 16, 12, 10, 8, 6)


class Hold(NamedTuple):
    """A bond between a ligand and a metal atom.

    Attributes
    ----------
    donor, metal : int
        The two atoms.
    cell : (int, int, int)
        Cell of the metal atom relative to the piece of the ligand.
    bond : int
        Number of the bond.
    """

    donor: int
    metal: int
    cell: Cell
    bond: int


@dataclass(frozen=True, eq=False)
class Fragment:
    """A part of a ligand between cuts.

    Attributes
    ----------
    piece : Piece
        Its atoms.
    holds : tuple of Hold
        Every bond to a metal atom.
    is_end : bool
        Whether a cut separates it from the rest of its ligand.
    """

    piece: Piece
    holds: tuple[Hold, ...]
    is_end: bool


class Framework:
    """One connected framework, seen as metal atoms and ligands.

    Parameters
    ----------
    graph : BondGraph
        Atoms and bonds of the crystal.
    numbers : sequence of int
        Atomic numbers.
    piece : Piece
        The atoms of the framework.

    Attributes
    ----------
    cores : set of int
        Metal atoms, and hydrogen atoms between two molecules. Those that hold
        nothing but one ligand belong to it and are not among them.
    metals : list of int
        The same in the order of the piece.
    ligands : list of Piece
        What is left without them.
    warnings : list of str
        Choices that could have been made differently.
    """

    def __init__(
        self, graph: BondGraph, numbers: Sequence[int], piece: Piece
    ) -> None:
        self.graph = graph
        self.numbers = numbers
        self.piece = piece
        self.cores = {
            i
            for i in piece.cells
            if is_metal(numbers[i]) or is_hydrogen_bonded(graph, numbers, i)
        }
        self.ligands = self._pieces_without_cores()
        inner = self._cores_in_ligands()
        if inner:
            self.cores -= inner
            self.ligands = self._pieces_without_cores()
        self.metals = [i for i in piece.cells if i in self.cores]
        self.warnings: list[str] = []
        self._rings: dict[Piece, set[int]] = {}

    def _pieces_without_cores(self) -> list[Piece]:
        """Return the parts of the framework between the metal atoms."""
        return self.graph.pieces(
            [i for i in self.piece.cells if i not in self.cores]
        )

    def _cores_in_ligands(self) -> set[int]:
        """Return the metal atoms that hold nothing but a single ligand.

        The metal atom of a porphyrin sits in the ligand like any other atom of
        it, unless something that leads further is bonded to it as well.
        """
        copies, owner = Clusters(self.graph.n_vertices), {}
        for ligand in self.ligands:
            first = next(iter(ligand.cells))
            for i, cell in ligand.cells.items():
                copies.join(first, i, cell)
                owner[i] = ligand
            for period in ligand.lattice:
                copies.join(first, first, period)
        single = {
            id(ligand)
            for ligand in self.ligands
            if len({(m, cell) for _, m, cell, _ in self.holds(ligand)}) == 1
            and not ligand.rank
        }
        inner = set()
        for i in self.cores:
            around = [(j, image) for j, image, _ in self.graph.neighbors[i]]
            if any(j in self.cores for j, _ in around):
                continue
            holding = {
                copies.instance(j, image)
                for j, image in around
                if id(owner[j]) not in single
            }
            if len(holding) == 1:
                ((root, _),) = holding
                if self.has_carbon(owner[root]):
                    inner.add(i)
        return inner

    def formula(self, atoms: Iterable[int]) -> str:
        """Return the formula of some atoms, carbon and hydrogen first."""
        counts = Counter(self.numbers[i] for i in atoms)
        order = sorted(
            counts,
            key=lambda n: (n != CARBON, n != HYDROGEN, chemical_symbols[n]),
        )
        return "".join(
            chemical_symbols[n] + (str(counts[n]) if counts[n] > 1 else "")
            for n in order
        )

    def warn(self, text: str) -> None:
        """Keep a doubt, once."""
        if text not in self.warnings:
            self.warnings.append(text)

    def bonds(self) -> list[tuple[int, int, int, Cell]]:
        """Return the number and the ends of every bond of the framework."""
        return [
            (bond, i, j, image)
            for bond, (i, j, image) in enumerate(self.graph.bonds)
            if i in self.piece.cells
        ]

    def fragments(self, cut: Collection[int]) -> list[Fragment]:
        """Return the parts of all ligands without some bonds."""
        ends = {
            i
            for bond in cut
            for i in self.graph.bonds[bond][:2]
            if self.cores.isdisjoint(self.graph.bonds[bond][:2])
        }
        fragments: list[Fragment] = []
        for ligand in self.ligands:
            pieces = [ligand]
            if not ends.isdisjoint(ligand.cells):
                pieces = self.graph.pieces(ligand.cells, cut)
            fragments += [
                Fragment(
                    piece,
                    self.holds(piece, cut),
                    not ends.isdisjoint(piece.cells),
                )
                for piece in pieces
            ]
        return fragments

    def holds(
        self, piece: Piece, cut: Collection[int] = frozenset()
    ) -> tuple[Hold, ...]:
        """Return the bonds of a piece to metal atoms, but for those cut."""
        return tuple(
            Hold(i, j, add(cell, image), bond)
            for i, cell in piece.cells.items()
            for j, image, bond in self.graph.neighbors[i]
            if j in self.cores and bond not in cut
        )

    def has_carbon(self, piece: Piece) -> bool:
        """Return whether a piece is organic."""
        return any(self.numbers[i] == CARBON for i in piece.cells)

    def ring_bonds(self, piece: Piece) -> set[int]:
        """Return the bonds of a piece that lie on rings."""
        if piece not in self._rings:
            inside = piece.cells
            if piece.rank:
                bonds = self._molecular_ring_bonds(inside)
            else:
                bridges = self.graph.bridges(piece)
                bonds = {
                    bond
                    for i in inside
                    for j, _, bond in self.graph.neighbors[i]
                    if j in inside and bond not in bridges
                }
            self._rings[piece] = bonds
        return self._rings[piece]

    def _molecular_ring_bonds(self, atoms: Collection[int]) -> set[int]:
        """Return the bonds on rings that do not run through the framework."""
        largest: set[int] = set()
        for limit in MOLECULAR_RINGS:
            bonds = self.graph.ring_bonds(atoms, limit)
            rings = Clusters(self.graph.n_vertices)
            for bond in bonds:
                rings.join(*self.graph.bonds[bond])
            if not any(map(rings.lattice, atoms)):
                if largest:
                    self.warn(
                        f"Rings of more than {limit} atoms were taken for "
                        "pores of the framework, not for parts of its units."
                    )
                return bonds
            largest = largest or bonds
        return largest

    def is_on_ring(self, i: int, piece: Piece) -> bool:
        """Return whether an atom lies on a ring of its piece."""
        return any(i in self.graph.bonds[b][:2] for b in self.ring_bonds(piece))

    def links(self, i: int) -> bool:
        """Return whether an atom belongs to a ligand of several metal atoms."""
        if i in self.cores:
            return True
        ligand = next(piece for piece in self.ligands if i in piece.cells)
        holds = self.holds(ligand)
        return len({(metal, cell) for _, metal, cell, _ in holds}) > 1

    def is_shared(self, metal: int, cell: Cell, piece: Piece) -> bool:
        """Return whether a metal atom at a ligand joins it to others.

        It does not if it holds no other ligand that leads further, like the
        metal atom of a porphyrin. ``cell`` is relative to the ligand.
        """
        return any(
            piece.cells.get(j) != add(cell, image) and self.links(j)
            for j, image, _ in self.graph.neighbors[metal]
        )

    def seat(self, donor: int, piece: Piece) -> Copy | None:
        """Return the only heavy neighbor of a donor in its ligand, if any.

        This is the carbon atom of a carboxylate for its oxygen atoms.
        """
        near = [
            (j, image)
            for j, image, _ in self.graph.neighbors[donor]
            if j in piece.cells and self.numbers[j] != HYDROGEN
        ]
        return near[0] if len(near) == 1 else None

    def donor_groups(
        self, fragment: Fragment, *, with_rings: bool
    ) -> tuple[Clusters, set[int], set[int]]:
        """Collect the donor groups of a fragment.

        Parameters
        ----------
        fragment : Fragment
            Atoms to group.
        with_rings : bool
            Whether donors take the ring that they sit on along, and all atoms
            of their chelate rings.

        Returns
        -------
        groups : Clusters
            Sets of atoms between which there may be a cut.
        held : set of int
            Roots of the groups that hold metal atoms.
        on_ring : set of int
            Atoms on rings.
        """
        piece = fragment.piece
        groups = Clusters(self.graph.n_vertices)
        on_ring: set[int] = set()
        for bond in self.ring_bonds(piece):
            i, j, image = self.graph.bonds[bond]
            groups.join(i, j, image)
            on_ring |= {i, j}
        donors = {donor for donor, *_ in fragment.holds}
        for donor in sorted(donors):
            seat = self.seat(donor, piece)
            if seat and (with_rings or seat[0] not in on_ring):
                groups.join(donor, *seat)
        if with_rings:
            for walk in self.chelates(fragment):
                for (a, here), (b, there) in itertools.pairwise(walk):
                    groups.join(a, b, subtract(there, here))
        return groups, {groups.find(donor)[0] for donor in donors}, on_ring

    def chelates(self, fragment: Fragment) -> Iterator[list[Copy]]:
        """Yield the ways through a fragment that one metal atom closes."""
        inside = fragment.piece.cells
        by_metal = defaultdict(list)
        for donor, metal, cell, _ in fragment.holds:
            # The donor as seen by the metal atom in the home cell.
            by_metal[metal].append((donor, subtract(inside[donor], cell)))
        for holds in by_metal.values():
            for (a, here), (b, there) in itertools.combinations(holds, 2):
                walk = self.graph.shortest_path(
                    a,
                    (b, subtract(there, here)),
                    MAX_CHELATE_RING - 2,
                    allowed=inside.__contains__,
                )
                if walk is not None:
                    yield walk

    def skeleton(
        self, piece: Piece, groups: Clusters, held: set[int]
    ) -> dict[int, list[tuple[int, int]]]:
        """Return the bonds between groups, without side chains.

        Groups with a single neighbor are removed until none is left but
        those that hold metal atoms.

        Returns
        -------
        dict
            For the root of every remaining group its bonds, as the number of
            the bond and the root of the group at the other end.
        """
        around = defaultdict(list)
        for i in piece.cells:
            for j, image, bond in self.graph.neighbors[i]:
                if j in piece.cells and groups.instance(i) != groups.instance(
                    j, image
                ):
                    around[groups.find(i)[0]].append((bond, groups.find(j)[0]))
        loose = [group for group, bonds in around.items() if len(bonds) < 2]
        while loose:
            group = loose.pop()
            if group in held or group not in around:
                continue
            for bond, other in around.pop(group):
                around[other] = [b for b in around[other] if b[0] != bond]
                if len(around[other]) < 2:
                    loose.append(other)
        return around

    def sides(self, fragment: Fragment, clusters: Clusters) -> list[list[Hold]]:
        """Sort the bonds of a fragment to metal atoms by cluster.

        Returns
        -------
        list of list
            Bonds that lead to the same cluster, or to metal atoms that this
            fragment ties together.
        """
        by_cluster = defaultdict(list)
        for hold in fragment.holds:
            by_cluster[clusters.instance(hold.metal, hold.cell)].append(hold)
        sides = list(by_cluster.values())
        k = 1
        while k < len(sides):
            for side in sides[:k]:
                if any(
                    self._ties(fragment, one, two)
                    for one in side
                    for two in sides[k]
                ):
                    side += sides.pop(k)
                    # The larger side may tie what the smaller one did not.
                    k = 1
                    break
            else:
                k += 1
        return sides

    def _ties(self, fragment: Fragment, one: Hold, two: Hold) -> bool:
        """Return whether a fragment holds two metal atoms close together."""
        piece = fragment.piece
        (a, metal_a, cell_a, _), (b, metal_b, cell_b, _) = one, two
        step = subtract(piece.cells[b], piece.cells[a])
        if any(
            (j, image) == (b, step) for j, image, _ in self.graph.neighbors[a]
        ):
            return True
        if fragment.is_end:
            seat_a, seat_b = self.seat(a, piece), self.seat(b, piece)
            if (
                seat_a
                and seat_b
                and seat_a[0] == seat_b[0]
                and seat_a[1] == add(step, seat_b[1])
                and not self.is_on_ring(seat_a[0], piece)
            ):
                return True
        inner = self.graph.shortest_path(
            a, (b, step), MAX_TIE_RING - 3, allowed=piece.cells.__contains__
        )
        if inner is None:
            return False
        outer = self.graph.shortest_path(
            metal_a,
            (metal_b, subtract(cell_b, cell_a)),
            MAX_TIE_RING - len(inner) - 1,
            allowed=lambda i: i not in piece.cells,
        )
        return outer is not None
