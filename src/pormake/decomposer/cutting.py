"""Decide which bonds separate the building units of a framework.

Only elements and bonds count here, never coordinates. The rules follow from a
few terms:

* A **core** is a set of metal atoms that are bonded to each other or share a
  neighbor. The hydrogen atom of a hydrogen bond counts like a metal atom, so that
  two carboxylic acids that share two of them come out as one unit.
* The atoms of a ligand that hold metal atoms form **donor groups**: a donor
  with the atom it sits on (a carboxylate, a phosphonate, a nitrile), the
  whole ring system if one of them is part of a ring (pyridine, a phenolate),
  and everything that closes a chelate ring with one metal atom.
* A donor group **ties** two cores together if its donors are neighbors or
  share one atom, or if the cores are joined by another short way as well.

Under the convention ``"blocks"`` a cut goes through the covalent bond that
leads from a donor group to the rest of its ligand, if the rest holds metal
atoms, too. The group stays with its metal atoms, and the cores that it ties
together become one cluster. Where one group belongs to several clusters at the
same time, the bonds inside its chelate rings are cut (the ring of MOF-74), and
if it has none, the bonds to the metal atoms (the pillar DABCO, the imidazolate
of a ZIF). Metal atoms that such a group ties together still make up one cluster,
even if nothing else holds them (two triazolates fused to one benzene ring).
"""

import itertools
from collections import Counter, defaultdict
from dataclasses import dataclass

from ase.data import chemical_symbols

from .elements import CARBON, HYDROGEN, is_metal
from .errors import DecompositionError
from .graph import HOME, Clusters, add, subtract
from .hydrogen_bonds import is_hydrogen_bonded

CONVENTIONS = ("blocks", "single-node", "all-node", "ligand")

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


@dataclass(frozen=True)
class Cuts:
    """The bonds that separate the units of a crystal.

    Attributes
    ----------
    bonds : frozenset of int
        Numbers of the bonds in the graph.
    ties : frozenset of (int, int, (int, int, int))
        Atoms that belong to one unit although nothing in it holds them
        together, with the cell of the second one relative to the first.
    convention : str
        The convention they were chosen by.
    warnings : tuple of str
        Choices that could have been made differently.
    """

    bonds: frozenset
    ties: frozenset
    convention: str
    warnings: tuple


def find_cuts(graph, numbers, convention="blocks"):
    """Return the bonds that separate the units of all frameworks.

    Parameters
    ----------
    graph : BondGraph
        Atoms and bonds. Parts that do not repeat are left in one piece.
    numbers : sequence of int
        Atomic numbers.
    convention : str, optional
        One of :data:`CONVENTIONS`.

    Returns
    -------
    Cuts
        The bonds, and what is doubtful about them.

    Raises
    ------
    DecompositionError
        If a framework cannot be separated into units that repeat in fewer
        directions than itself.
    """
    if convention not in CONVENTIONS:
        raise ValueError(
            f"unknown convention {convention!r}, there are "
            + ", ".join(CONVENTIONS)
        )
    numbers = [int(n) for n in numbers]
    bonds, ties, warnings = set(), set(), []
    for piece in graph.whole:
        if piece.rank == 0:
            continue
        framework = _Framework(graph, numbers, piece)
        bonds |= framework.cut(convention)
        ties |= framework.ties
        warnings += [w for w in framework.warnings if w not in warnings]
    return Cuts(frozenset(bonds), frozenset(ties), convention, tuple(warnings))


@dataclass(frozen=True, eq=False)
class _Fragment:
    """A part of a ligand between cuts.

    Attributes
    ----------
    piece : Piece
        Its atoms.
    holds : tuple of (int, int, tuple, int)
        Every bond to a metal atom as donor, metal atom, the cell of the metal
        atom relative to the piece, and number of the bond.
    is_end : bool
        Whether a cut separates it from the rest of its ligand.
    """

    piece: object
    holds: tuple
    is_end: bool


class _Framework:
    """One connected framework on its way to being cut."""

    def __init__(self, graph, numbers, piece):
        self.graph = graph
        self.numbers = numbers
        self.piece = piece
        self.cores = {
            i
            for i in piece.cells
            if is_metal(numbers[i]) or is_hydrogen_bonded(graph, numbers, i)
        }
        self.metals = [i for i in piece.cells if i in self.cores]
        others = [i for i in piece.cells if i not in self.cores]
        self.ligands = graph.pieces(others)
        self.ties = set()
        self.warnings = []
        self._rings = {}

    def cut(self, convention):
        """Return the numbers of the bonds to cut."""
        if not self.metals:
            clusters = self._cut_covalent(convention)
        elif convention == "ligand":
            clusters = self._cut_at_metals(resolve_rods=True)
        else:
            clusters = self._cut_ligands(convention)
        self._absorb(clusters)
        self._check(clusters)
        bonds = self._separating(clusters)
        self._drop_needless_ties(bonds)
        return bonds

    # Results.

    def _formula(self, atoms):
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

    def _warn(self, text):
        """Keep a doubt, once."""
        if text not in self.warnings:
            self.warnings.append(text)

    def _bonds(self):
        """Return the number and the ends of every bond of the framework."""
        return [
            (bond, i, j, image)
            for bond, (i, j, image) in enumerate(self.graph.bonds)
            if i in self.piece.cells
        ]

    def _separating(self, clusters):
        """Return the bonds whose ends belong to different units."""
        return {
            bond
            for bond, i, j, image in self._bonds()
            if clusters.instance(i) != clusters.instance(j, image)
        }

    def _drop_needless_ties(self, cut):
        """Keep only the ties between atoms that no other bonds connect."""
        connected = Clusters(self.graph.n_vertices)
        for bond, i, j, image in self._bonds():
            if bond not in cut:
                connected.join(i, j, image)
        self.ties = {
            (i, j, image)
            for i, j, image in self.ties
            if connected.instance(i) != connected.instance(j, image)
        }

    def _is_too_large(self, clusters):
        """Return whether some unit is as endless as the whole framework."""
        return any(
            len(clusters.lattice(i)) >= self.piece.rank
            for i in self.piece.cells
        )

    def _check(self, clusters):
        """Refuse a result with a unit that is the framework itself."""
        if not self._is_too_large(clusters):
            return
        n = self.piece.rank
        where = f"{n} direction" + "s" * (n > 1)
        if self.metals:
            what = (
                "metal atoms"
                if any(is_metal(self.numbers[i]) for i in self.metals)
                else "hydrogen bonds"
            )
            reason = (
                f"its {what} are joined through single atoms in "
                f"{where}, so there are no separate clusters, rods or sheets"
            )
        else:
            reason = (
                f"it repeats in {where} and has no branch point that could "
                "be separated without opening a ring"
            )
        raise DecompositionError(
            f"the framework {self._formula(self.piece.cells)} cannot be "
            f"taken apart: {reason}"
        )

    def _absorb(self, clusters):
        """Join every unit that hangs on a single other one to that one."""
        while True:
            around = defaultdict(dict)
            for _, i, j, image in self._bonds():
                if clusters.instance(i) == clusters.instance(j, image):
                    continue
                back = subtract(HOME, image)
                for bond in ((i, j, image), (j, i, back)):
                    root, inner = clusters.find(bond[0])
                    if not clusters.lattice(root):
                        # The neighbor, as seen from the root of this unit.
                        neighbor = clusters.instance(
                            bond[1], add(inner, bond[2])
                        )
                        around[root][neighbor] = bond
            hanging = [
                bond
                for root, found in around.items()
                if len(found) == 1
                for (other, _), bond in found.items()
                if other != root
            ]
            if not hanging:
                return
            for bond in hanging:
                clusters.join(*bond)

    # Fragments and donor groups.

    def _fragments(self, cut):
        """Return the parts of all ligands without some bonds."""
        ends = {
            i
            for bond in cut
            for i in self.graph.bonds[bond][:2]
            if self.cores.isdisjoint(self.graph.bonds[bond][:2])
        }
        fragments = []
        for ligand in self.ligands:
            pieces = [ligand]
            if not ends.isdisjoint(ligand.cells):
                pieces = self.graph.pieces(ligand.cells, cut)
            fragments += [
                _Fragment(
                    piece,
                    self._holds(piece, cut),
                    not ends.isdisjoint(piece.cells),
                )
                for piece in pieces
            ]
        return fragments

    def _holds(self, piece, cut=frozenset()):
        """Return the bonds of a piece to metal atoms, but for those cut."""
        return tuple(
            (i, j, add(cell, image), bond)
            for i, cell in piece.cells.items()
            for j, image, bond in self.graph.neighbors[i]
            if j in self.cores and bond not in cut
        )

    def _has_carbon(self, piece):
        """Return whether a piece is organic."""
        return any(self.numbers[i] == CARBON for i in piece.cells)

    def _ring_bonds(self, piece):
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

    def _molecular_ring_bonds(self, atoms):
        """Return the bonds on rings that do not run through the framework."""
        largest = None
        for limit in MOLECULAR_RINGS:
            bonds = self.graph.ring_bonds(atoms, limit)
            rings = Clusters(self.graph.n_vertices)
            for bond in bonds:
                rings.join(*self.graph.bonds[bond])
            if not any(map(rings.lattice, atoms)):
                if largest is not None:
                    self._warn(
                        f"Rings of more than {limit} atoms were taken for "
                        "pores of the framework, not for parts of its units."
                    )
                return bonds
            largest = largest or bonds
        return largest

    def _seat(self, donor, piece):
        """Return the only heavy neighbor of a donor in its ligand, if any.

        This is the carbon atom of a carboxylate for its oxygen atoms.
        """
        near = [
            (j, image)
            for j, image, _ in self.graph.neighbors[donor]
            if j in piece.cells and self.numbers[j] != HYDROGEN
        ]
        return near[0] if len(near) == 1 else None

    def _groups(self, fragment, *, with_rings):
        """Collect the donor groups of a fragment.

        Parameters
        ----------
        fragment : _Fragment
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
        groups, on_ring = Clusters(self.graph.n_vertices), set()
        for bond in self._ring_bonds(piece):
            i, j, image = self.graph.bonds[bond]
            groups.join(i, j, image)
            on_ring |= {i, j}
        donors = {donor for donor, *_ in fragment.holds}
        for donor in sorted(donors):
            seat = self._seat(donor, piece)
            if seat and (with_rings or seat[0] not in on_ring):
                groups.join(donor, *seat)
        if with_rings:
            for walk in self._chelates(fragment):
                for (a, here), (b, there) in itertools.pairwise(walk):
                    groups.join(a, b, subtract(there, here))
        return groups, {groups.find(donor)[0] for donor in donors}, on_ring

    def _chelates(self, fragment):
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

    def _skeleton(self, piece, groups, held):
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

    def _bonds_at(self, chosen, skeleton, groups):
        """Return the skeleton bonds that leave some groups."""
        result = set()
        for group in chosen:
            for bond, _ in skeleton.get(group, ()):
                i, j, image = self.graph.bonds[bond]
                if groups.instance(i) != groups.instance(j, image):
                    result.add(bond)
        return result

    # Cuts through covalent bonds.

    def _cut_covalent(self, convention):
        """Separate a framework without metal atoms at its branch points."""
        if convention not in ("blocks", "all-node"):
            raise DecompositionError(
                f"the convention {convention!r} refers to metal atoms, and "
                f"the framework {self._formula(self.piece.cells)} has none; "
                "use 'blocks' or 'all-node'"
            )
        cut = self._cuts_in_ligand(self.piece, convention)
        clusters = Clusters(self.graph.n_vertices)
        self._hold_together(clusters, self._fragments(cut))
        return clusters

    def _cut_ligands(self, convention):
        """Cut between donor groups and the rest of the ligands."""
        cut = set()
        for piece in self.ligands:
            if self._has_carbon(piece):
                cut |= self._cuts_in_ligand(piece, convention)
        while True:
            clusters, shared = self._settle(cut)
            more = set()
            for fragment in shared:
                more |= self._cuts_in_shared_group(fragment, clusters)
            if not more:
                break
            cut |= more

        if convention != "blocks" and any(map(clusters.lattice, self.metals)):
            if convention == "single-node":
                return self._cut_at_metals(resolve_rods=True)
            return self._resolved(cut)
        self._settle_shared(clusters, shared)
        if not self._is_too_large(clusters):
            self._tie_metals(clusters, shared)
            return clusters
        self._warn(
            "With their donor groups, the metal atoms make up a unit that "
            f"repeats in as many directions ({self.piece.rank}) as the "
            "framework. So the bonds between ligands and metal atoms were "
            "cut, as under the convention 'ligand'."
        )
        return self._cut_at_metals(resolve_rods=False)

    def _cuts_in_ligand(self, piece, convention):
        """Return the bonds by which donor groups and branch points leave."""
        ligand = _Fragment(piece, self._holds(piece), False)
        groups, held, on_ring = self._groups(ligand, with_rings=True)
        skeleton = self._skeleton(piece, groups, held)
        cutting = set(held)
        cut = set()
        if convention == "single-node":
            for group, bonds in self._ring_donors(ligand, groups, on_ring):
                cutting.discard(group)
                cut |= bonds
        if piece.rank or convention == "all-node":
            branches = {
                group
                for group, bonds in skeleton.items()
                if group not in held and len(bonds) > 2
            }
            if convention != "all-node":
                branches |= self._take_arms(
                    skeleton, groups, held, branches, on_ring
                )
            cutting |= branches
        return cut | self._bonds_at(cutting, skeleton, groups)

    def _ring_donors(self, ligand, groups, on_ring):
        """Yield ring groups that hold one metal atom, and those bonds.

        Pyridine is an example. A metal atom that no other ligand holds, as
        in a porphyrin, is part of the ligand and not listed.
        """
        by_group = defaultdict(list)
        for hold in ligand.holds:
            by_group[groups.find(hold[0])[0]].append(hold)
        for group, holds in by_group.items():
            metals = {(metal, cell) for _, metal, cell, _ in holds}
            if len(metals) > 1 or not all(h[0] in on_ring for h in holds):
                continue
            ((metal, cell),) = metals
            if any(
                ligand.piece.cells.get(j) != add(cell, image) and self._links(j)
                for j, image, _ in self.graph.neighbors[metal]
            ):
                yield group, {bond for *_, bond in holds}

    def _links(self, i):
        """Return whether an atom belongs to a ligand of several metal atoms."""
        if i in self.cores:
            return True
        ligand = next(piece for piece in self.ligands if i in piece.cells)
        holds = self._holds(ligand)
        return len({(metal, cell) for _, metal, cell, _ in holds}) > 1

    def _take_arms(self, skeleton, groups, held, branches, on_ring):
        """Join single atoms that branch with the units next to them.

        The nitrogen atom of triphenylamine takes its three rings along, unless
        a ring lies between two such atoms.

        Returns
        -------
        set of int
            Roots of the groups that were joined to a branch point.
        """
        arms = defaultdict(list)
        for group in branches - on_ring:
            for bond, other in skeleton[group]:
                if (
                    other in on_ring - held - branches
                    and len(skeleton[other]) == 2
                ):
                    arms[other].append(bond)
        joined = {
            arm: bonds[0] for arm, bonds in arms.items() if len(bonds) == 1
        }
        for bond in joined.values():
            groups.join(*self.graph.bonds[bond])
        return set(joined)

    def _cuts_in_shared_group(self, fragment, clusters):
        """Return cuts inside the chelate rings of a group between clusters.

        They separate the donors from the ring that they share. There are none
        if the ring itself holds a metal atom.
        """
        if not self._has_carbon(fragment.piece):
            return set()
        groups, held, on_ring = self._groups(fragment, with_rings=False)
        metals = defaultdict(set)
        for donor, metal, cell, _ in fragment.holds:
            if donor in on_ring:
                return set()
            metals[groups.find(donor)[0]].add(clusters.instance(metal, cell))
        if any(len(found) > 1 for found in metals.values()):
            return set()
        skeleton = self._skeleton(fragment.piece, groups, held)
        return self._bonds_at(held, skeleton, groups)

    # Joining metal atoms and donor groups to clusters.

    def _hold_together(self, clusters, fragments):
        """Join the atoms of every fragment."""
        for fragment in fragments:
            first = next(iter(fragment.piece.cells))
            for i, cell in fragment.piece.cells.items():
                clusters.join(first, i, cell)
            for period in fragment.piece.lattice:
                clusters.join(first, first, period)

    def _join_metals(self, clusters):
        """Join metal atoms that are bonded to each other."""
        for _, i, j, image in self._bonds():
            if is_metal(self.numbers[i]) and is_metal(self.numbers[j]):
                clusters.join(i, j, image)

    @staticmethod
    def _attach(clusters, fragment, holds):
        """Join a fragment to the metal atoms at some of its bonds."""
        first = next(iter(fragment.piece.cells))
        for _, metal, cell, _ in holds:
            clusters.join(first, metal, cell)

    def _settle(self, cut):
        """Attach every fragment that belongs to one cluster.

        Returns
        -------
        clusters : Clusters
            Metal atoms with their donor groups.
        shared : list of _Fragment
            Fragments that hold metal atoms of several clusters. They are not
            attached to any.
        """
        clusters = Clusters(self.graph.n_vertices)
        fragments = self._fragments(cut)
        self._hold_together(clusters, fragments)
        self._join_metals(clusters)
        return clusters, self._attach_tied(clusters, fragments)

    def _attach_tied(self, clusters, fragments):
        """Attach fragments that belong to one cluster, and return the rest.

        The metal atoms that one of the others ties together are joined without
        it. Everything that is joined may tie more, so the fragments are looked
        at again until nothing changes. The order does not matter.
        """
        rest = [fragment for fragment in fragments if fragment.holds]
        for fragment in rest:
            first = {}
            for donor, metal, cell, _ in fragment.holds:
                known, home = first.setdefault(donor, (metal, cell))
                clusters.join(known, metal, subtract(cell, home))
        while True:
            shared, changed = [], False
            for fragment in rest:
                sides = self._sides(fragment, clusters)
                if len(sides) == 1:
                    self._attach(clusters, fragment, fragment.holds)
                    continue
                shared.append(fragment)
                for (_, first, home, _), *others in sides:
                    for _, metal, cell, _ in others:
                        step = subtract(cell, home)
                        if clusters.instance(first) != clusters.instance(
                            metal, step
                        ):
                            clusters.join(first, metal, step)
                            changed = True
            if len(shared) == len(rest) and not changed:
                return shared
            rest = shared

    def _settle_shared(self, clusters, shared):
        """Attach groups between clusters to the one they hold best, if any."""
        chosen = []
        for fragment in shared:
            sides = sorted(self._sides(fragment, clusters), key=len)
            if len(sides[-1]) > len(sides[-2]):
                chosen.append((fragment, sides[-1]))
                self._warn(
                    f"{self._formula(fragment.piece.cells)} belongs to several "
                    "clusters and has no covalent bond that could be cut. It "
                    "was counted to the one that it holds with more bonds; it "
                    "could also be a unit of its own, as under the convention "
                    "'ligand'."
                )
        for fragment, side in chosen:
            self._attach(clusters, fragment, side)

    def _tie_metals(self, clusters, shared):
        """Keep the metal atoms together that groups between clusters tie."""
        for fragment in shared:
            for side in self._sides(fragment, clusters):
                for one, two in itertools.combinations(side, 2):
                    (_, a, here, _), (_, b, there, _) = one, two
                    if b < a:
                        a, here, b, there = b, there, a, here
                    if (a, here) != (b, there):
                        self.ties.add((a, b, subtract(there, here)))

    def _sides(self, fragment, clusters):
        """Sort the bonds of a fragment to metal atoms by cluster.

        Returns
        -------
        list of list
            Bonds that lead to the same cluster, or to metal atoms that this
            fragment ties together.
        """
        by_cluster = defaultdict(list)
        for hold in fragment.holds:
            by_cluster[clusters.instance(hold[1], hold[2])].append(hold)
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

    def _ties(self, fragment, one, two):
        """Return whether a fragment holds two metal atoms close together."""
        piece = fragment.piece
        (a, metal_a, cell_a, _), (b, metal_b, cell_b, _) = one, two
        step = subtract(piece.cells[b], piece.cells[a])
        if any(
            (j, image) == (b, step) for j, image, _ in self.graph.neighbors[a]
        ):
            return True
        if fragment.is_end:
            seats = self._seat(a, piece), self._seat(b, piece)
            if (
                all(seats)
                and seats[0][0] == seats[1][0]
                and seats[0][1] == add(step, seats[1][1])
                and not self._is_on_ring(seats[0][0], piece)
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

    def _is_on_ring(self, i, piece):
        """Return whether an atom lies on a ring of its piece."""
        return any(
            i in self.graph.bonds[b][:2] for b in self._ring_bonds(piece)
        )

    # Cuts at the metal atoms.

    def _cut_at_metals(self, resolve_rods):
        """Cut the bonds between metal atoms and ligands with carbon.

        Parameters
        ----------
        resolve_rods : bool
            Whether to cut endless inorganic units into their metal atoms, too.
        """
        fragments = self._fragments(set())
        organic = [f for f in fragments if self._has_carbon(f.piece)]
        inorganic = [f for f in fragments if not self._has_carbon(f.piece)]
        clusters = Clusters(self.graph.n_vertices)
        self._hold_together(clusters, fragments)
        self._join_metals(clusters)
        self._attach_tied(clusters, inorganic)
        if resolve_rods and any(map(clusters.lattice, self.metals)):
            return self._resolved(set())
        self._attach_whole(clusters, organic)
        return clusters

    def _resolved(self, cut):
        """Cut everything from the metal atoms that holds more than one."""
        clusters = Clusters(self.graph.n_vertices)
        fragments = self._fragments(cut)
        self._hold_together(clusters, fragments)
        self._join_metals(clusters)
        if any(map(clusters.lattice, self.metals)):
            clusters = Clusters(self.graph.n_vertices)
            self._hold_together(clusters, fragments)
        self._attach_whole(clusters, fragments)
        return clusters

    def _attach_whole(self, clusters, fragments):
        """Attach the fragments that hold metal atoms of one cluster only."""
        single = [
            fragment
            for fragment in fragments
            if len({clusters.instance(m, c) for _, m, c, _ in fragment.holds})
            == 1
        ]
        for fragment in single:
            self._attach(clusters, fragment, fragment.holds)
