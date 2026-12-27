"""Decide which bonds separate the building units of a framework.

Only elements and bonds count here, never coordinates. The rules follow from a
few terms:

* A **core** is a set of metal atoms that are bonded to each other or share a
  neighbor. The hydrogen atom of a hydrogen bond counts like a metal atom, so that
  two carboxylic acids that share two of them come out as one unit.
* The atoms of a ligand that hold metal atoms form **donor groups**, see
  :mod:`.ligands`.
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
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from ase.data import chemical_symbols

from .elements import CARBON, HYDROGEN, is_metal
from .errors import DecompositionError
from .graph import (
    HOME,
    Bond,
    BondGraph,
    Clusters,
    Copy,
    Neighbor,
    Piece,
    add,
    subtract,
)
from .ligands import Fragment, Framework, Hold
from .options import Convention, check_options

# One side of a ring that links two units: the bonds to the two linking atoms, each with
# the carbon atom at its end.
type _Side = tuple[tuple[int, int], tuple[int, int]]

# The conventions by which ligands are cut, and not only the bonds to metal atoms.
type _InLigands = Literal["blocks", "single-node", "all-node"]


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

    bonds: frozenset[int]
    ties: frozenset[Bond]
    convention: Convention
    warnings: tuple[str, ...]


def find_cuts(
    graph: BondGraph,
    numbers: Iterable[int | np.integer],
    convention: Convention = "blocks",
) -> Cuts:
    """Return the bonds that separate the units of all frameworks.

    Parameters
    ----------
    graph : BondGraph
        Atoms and bonds. Parts that do not repeat are left in one piece.
    numbers : sequence of int
        Atomic numbers.
    convention : str, optional
        Where linkers and nodes are separated, see :func:`decompose`.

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
    check_options({"convention": convention})
    numbers = [int(n) for n in numbers]
    bonds: set[int] = set()
    ties: set[Bond] = set()
    warnings: list[str] = []
    for piece in graph.whole:
        if piece.rank == 0:
            continue
        framework = _Cutting(graph, numbers, piece)
        bonds |= framework.cut(convention)
        ties |= framework.ties
        warnings += [w for w in framework.warnings if w not in warnings]
    return Cuts(frozenset(bonds), frozenset(ties), convention, tuple(warnings))


class _Cutting(Framework):
    """One connected framework on its way to being cut."""

    def __init__(
        self, graph: BondGraph, numbers: Sequence[int], piece: Piece
    ) -> None:
        super().__init__(graph, numbers, piece)
        self.ties: set[Bond] = set()

    def cut(self, convention: Convention) -> set[int]:
        """Return the numbers of the bonds to cut."""
        clusters = self._find_clusters(convention)
        self._absorb(clusters)
        self._check(clusters)
        bonds = self._separating(clusters)
        self._drop_needless_ties(bonds)
        return bonds

    def _find_clusters(self, convention: Convention) -> Clusters:
        """Return the units under a convention."""
        match convention:
            case "ligand":
                if self.metals:
                    return self._cut_at_metals(resolve_rods=True)
                raise DecompositionError(
                    f"the convention {convention!r} refers to metal atoms, "
                    f"and the framework {self.formula(self.piece.cells)} is "
                    "not held together by any; use another convention"
                )
            case "blocks" | "single-node" | "all-node":
                if self.metals:
                    return self._cut_ligands(convention)
                return self._cut_covalent(convention)

    # Results.

    def _separating(self, clusters: Clusters) -> set[int]:
        """Return the bonds whose ends belong to different units."""
        return {
            bond
            for bond, i, j, image in self.bonds()
            if clusters.instance(i) != clusters.instance(j, image)
        }

    def _drop_needless_ties(self, cut: set[int]) -> None:
        """Keep only the ties between atoms that no other bonds connect."""
        connected = Clusters(self.graph.n_vertices)
        for bond, i, j, image in self.bonds():
            if bond not in cut:
                connected.join(i, j, image)
        self.ties = {
            (i, j, image)
            for i, j, image in self.ties
            if connected.instance(i) != connected.instance(j, image)
        }

    def _is_too_large(self, clusters: Clusters) -> bool:
        """Return whether some unit is as endless as the whole framework."""
        return any(
            len(clusters.lattice(i)) >= self.piece.rank
            for i in self.piece.cells
        )

    def _check(self, clusters: Clusters) -> None:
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
                "be separated"
            )
        raise DecompositionError(
            f"the framework {self.formula(self.piece.cells)} cannot be "
            f"taken apart: {reason}"
        )

    def _absorb(self, clusters: Clusters) -> None:
        """Join every unit that hangs on a single other one to that one.

        A row of units that leaves another one and comes back to it hangs on it,
        too: a net has no edge from a vertex to itself in the same cell.
        """
        while True:
            around: defaultdict[int, dict[Copy, Bond]] = defaultdict(dict)
            for _, i, j, image in self.bonds():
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
            ] or _closed_rows(clusters, around)
            if not hanging:
                return
            for bond in hanging:
                clusters.join(*bond)

    # Fragments and donor groups.

    def _bonds_at(
        self,
        chosen: Iterable[int],
        skeleton: dict[int, list[tuple[int, int]]],
        groups: Clusters,
    ) -> set[int]:
        """Return the skeleton bonds that leave some groups."""
        result: set[int] = set()
        for group in chosen:
            for bond, _ in skeleton.get(group, ()):
                i, j, image = self.graph.bonds[bond]
                if groups.instance(i) != groups.instance(j, image):
                    result.add(bond)
        return result

    # Cuts through covalent bonds.

    def _cut_covalent(self, convention: _InLigands) -> Clusters:
        """Separate a framework without metal atoms at its branch points."""
        cut = self._cuts_in_ligand(self.piece, convention)
        clusters = self._clusters_without(cut)
        if self._is_too_large(clusters):
            return self._clusters_without(cut | self._cuts_in_rings(cut))
        match convention:
            case "blocks" | "all-node":
                return clusters
            case "single-node":
                whole = self._clusters_without(
                    cut - self._bonds_in_molecules(cut, clusters)
                )
                return clusters if self._is_too_large(whole) else whole

    def _clusters_without(self, cut: set[int]) -> Clusters:
        """Return the parts of a framework without metal atoms."""
        clusters = Clusters(self.graph.n_vertices)
        self._hold_together(clusters, self.fragments(cut))
        return clusters

    def _cuts_in_rings(self, cut: set[int]) -> set[int]:
        """Return cuts through the rings by which fused units are linked.

        Two molecules can be joined by two bonds at a time, as in a dioxin or a
        pyrazine ring. The two atoms between them are no carbon atoms. They go
        with the unit that is no branch point, or with the smaller one.
        """
        rings = self._linking_rings()
        opened = {bond for ring in rings for side in ring for bond, *_ in side}
        units = self._clusters_without(cut | opened)
        count: Counter[int] = Counter()
        for bond in cut:
            for i in self.graph.bonds[bond][:2]:
                count[units.find(i)[0]] += 1
        ends = [[units.find(side[0][1])[0] for side in ring] for ring in rings]
        for pair in ends:
            count.update(pair)
        size = Counter(units.find(i)[0] for i in self.piece.cells)
        cuts: set[int] = set()
        for ring, pair in zip(rings, ends, strict=True):
            keys = [(count[k] > 2, size[k], count[k]) for k in pair]
            if max(keys)[0] and keys[0] != keys[1]:
                cuts |= {bond for bond, _ in ring[keys.index(max(keys))]}
        if cuts:
            kinds = {
                "-".join(
                    sorted(
                        chemical_symbols[self.numbers[i]]
                        for i in self.graph.bonds[bond][:2]
                    )
                )
                for bond in cuts
            }
            self.warn(
                "The units are fused to each other. The rings between them were "
                f"opened at their {' and '.join(sorted(kinds))} bonds."
            )
        return cuts

    def _linking_rings(self) -> list[tuple[_Side, _Side]]:
        """Return the rings of six with two opposite atoms that link the rest.

        Returns
        -------
        list of ((bond, atom), (bond, atom)), twice
            For both sides of each ring, the bonds to the two linking atoms
            and the carbon atoms at their ends.
        """

        def carbon_at(i: int) -> list[Neighbor]:
            return [
                (j, image, bond)
                for j, image, bond in self.graph.neighbors[i]
                if self.numbers[j] == CARBON
            ]

        links = {
            i: carbon_at(i)
            for i in self.piece.cells
            if self.numbers[i] not in (CARBON, HYDROGEN)
            and len(carbon_at(i)) == 2
        }
        rings = {}
        for i, sides in links.items():
            # Every way over two carbon atoms to another such atom.
            ways = [
                {
                    (k, add(add(image, step), far)): ((bond, j), (last, m))
                    for m, step, _ in carbon_at(j)
                    for k, far, last in self.graph.neighbors[m]
                    if k in links
                    and (k, add(add(image, step), far)) != (i, HOME)
                }
                for j, image, bond in sides
            ]
            for end in ways[0].keys() & ways[1].keys():
                ring = ways[0][end], ways[1][end]
                rings[frozenset(b for side in ring for b, _ in side)] = ring
        return [rings[key] for key in sorted(rings, key=sorted)]

    def _bonds_in_molecules(
        self, cut: set[int], clusters: Clusters
    ) -> set[int]:
        """Return the cuts between two branch points of the same molecule.

        Covalent frameworks are made by forming bonds to nitrogen, oxygen or
        boron, so branch points that a bond between carbon atoms joins were one
        molecule before.
        """
        around = defaultdict(set)
        for bond in cut:
            i, j, image = self.graph.bonds[bond]
            back = subtract(HOME, image)
            for a, b, step in ((i, j, image), (j, i, back)):
                root, inner = clusters.find(a)
                around[root].add(clusters.instance(b, add(inner, step)))
        return {
            bond
            for bond in cut
            if all(
                self.numbers[i] == CARBON
                and len(around[clusters.find(i)[0]]) > 2
                for i in self.graph.bonds[bond][:2]
            )
        }

    def _cut_ligands(self, convention: _InLigands) -> Clusters:
        """Cut between donor groups and the rest of the ligands."""
        cut: set[int] = set()
        for piece in self.ligands:
            if self.has_carbon(piece) or piece.rank == self.piece.rank:
                cut |= self._cuts_in_ligand(piece, convention)
        while True:
            clusters, shared = self._settle(cut)
            more: set[int] = set()
            for fragment in shared:
                more |= self._cuts_in_shared_group(fragment, clusters)
            if not more:
                break
            cut |= more

        if any(map(clusters.lattice, self.metals)):
            match convention:
                case "blocks":
                    pass
                case "single-node":
                    return self._cut_at_metals(resolve_rods=True)
                case "all-node":
                    return self._resolved(cut)
        self._settle_shared(clusters, shared)
        if not self._is_too_large(clusters):
            self._tie_metals(clusters, shared)
            return clusters
        clusters = self._cut_at_metals(resolve_rods=False)
        if self._is_too_large(clusters):
            self.warn(
                "The metal atoms are joined through single atoms in as many "
                f"directions ({self.piece.rank}) as the framework repeats in, "
                "so there are no separate clusters, rods or sheets. Every "
                "metal atom became a unit, as under the convention 'ligand'."
            )
            return self._cut_at_metals(resolve_rods=True)
        self.warn(
            "With their donor groups, the metal atoms make up a unit that "
            f"repeats in as many directions ({self.piece.rank}) as the "
            "framework. So the bonds between ligands and metal atoms were "
            "cut, as under the convention 'ligand'."
        )
        return clusters

    def _cuts_in_ligand(self, piece: Piece, convention: _InLigands) -> set[int]:
        """Return the bonds by which donor groups and branch points leave."""
        ligand = Fragment(piece, self.holds(piece), False)
        groups, held, on_ring = self.donor_groups(ligand, with_rings=True)
        skeleton = self.skeleton(piece, groups, held)
        cutting = set(held)
        cut: set[int] = set()
        branches = {
            group
            for group, bonds in skeleton.items()
            if group not in held and len(bonds) > 2
        }
        match convention:
            case "blocks":
                takes_arms = piece.rank > 0
            case "single-node":
                takes_arms = piece.rank > 0
                for group, bonds in self._ring_donors(ligand, groups, on_ring):
                    cutting.discard(group)
                    cut |= bonds
            case "all-node":
                takes_arms = False
                cutting |= branches
        if takes_arms:
            cutting |= branches
            cutting |= self._take_arms(
                skeleton, groups, held, branches, on_ring
            )
        return cut | self._bonds_at(cutting, skeleton, groups)

    def _ring_donors(
        self, ligand: Fragment, groups: Clusters, on_ring: set[int]
    ) -> Iterator[tuple[int, set[int]]]:
        """Yield ring groups that hold one metal atom, and those bonds.

        Pyridine is an example. A metal atom that no other ligand holds, as
        in a porphyrin, is part of the ligand and not listed.
        """
        by_group = defaultdict(list)
        for hold in ligand.holds:
            by_group[groups.find(hold.donor)[0]].append(hold)
        for group, holds in by_group.items():
            metals = {(metal, cell) for _, metal, cell, _ in holds}
            if len(metals) > 1 or not all(h.donor in on_ring for h in holds):
                continue
            ((metal, cell),) = metals
            if self.is_shared(metal, cell, ligand.piece):
                yield group, {bond for *_, bond in holds}

    def _take_arms(
        self,
        skeleton: dict[int, list[tuple[int, int]]],
        groups: Clusters,
        held: set[int],
        branches: set[int],
        on_ring: set[int],
    ) -> set[int]:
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

    def _cuts_in_shared_group(
        self, fragment: Fragment, clusters: Clusters
    ) -> set[int]:
        """Return cuts inside the chelate rings of a group between clusters.

        They separate the donors from the ring that they share. There are none
        if the ring itself holds a metal atom.
        """
        if not self.has_carbon(fragment.piece):
            return set()
        groups, held, on_ring = self.donor_groups(fragment, with_rings=False)
        metals = defaultdict(set)
        for donor, metal, cell, _ in fragment.holds:
            if donor in on_ring:
                return set()
            metals[groups.find(donor)[0]].add(clusters.instance(metal, cell))
        if any(len(found) > 1 for found in metals.values()):
            return set()
        skeleton = self.skeleton(fragment.piece, groups, held)
        return self._bonds_at(held, skeleton, groups)

    # Joining metal atoms and donor groups to clusters.

    def _hold_together(
        self, clusters: Clusters, fragments: Iterable[Fragment]
    ) -> None:
        """Join the atoms of every fragment."""
        for fragment in fragments:
            first = next(iter(fragment.piece.cells))
            for i, cell in fragment.piece.cells.items():
                clusters.join(first, i, cell)
            for period in fragment.piece.lattice:
                clusters.join(first, first, period)

    def _join_metals(self, clusters: Clusters) -> None:
        """Join metal atoms that are bonded to each other."""
        for _, i, j, image in self.bonds():
            if is_metal(self.numbers[i]) and is_metal(self.numbers[j]):
                clusters.join(i, j, image)

    @staticmethod
    def _attach(
        clusters: Clusters, fragment: Fragment, holds: Iterable[Hold]
    ) -> None:
        """Join a fragment to the metal atoms at some of its bonds."""
        first = next(iter(fragment.piece.cells))
        for _, metal, cell, _ in holds:
            clusters.join(first, metal, cell)

    def _settle(self, cut: set[int]) -> tuple[Clusters, list[Fragment]]:
        """Attach every fragment that belongs to one cluster.

        Returns
        -------
        clusters : Clusters
            Metal atoms with their donor groups.
        shared : list of Fragment
            Fragments that hold metal atoms of several clusters. They are not
            attached to any.
        """
        clusters = Clusters(self.graph.n_vertices)
        fragments = self.fragments(cut)
        self._hold_together(clusters, fragments)
        self._join_metals(clusters)
        return clusters, self._attach_tied(clusters, fragments)

    def _attach_tied(
        self, clusters: Clusters, fragments: Iterable[Fragment]
    ) -> list[Fragment]:
        """Attach fragments that belong to one cluster, and return the rest.

        The metal atoms that one of the others ties together are joined without
        it. Everything that is joined may tie more, so the fragments are looked
        at again until nothing changes. The order does not matter.
        """
        rest = [fragment for fragment in fragments if fragment.holds]
        for fragment in rest:
            first: dict[int, Copy] = {}
            for donor, metal, cell, _ in fragment.holds:
                known, home = first.setdefault(donor, (metal, cell))
                clusters.join(known, metal, subtract(cell, home))
        while True:
            shared, changed = [], False
            for fragment in rest:
                sides = self.sides(fragment, clusters)
                if len(sides) == 1:
                    self._attach(clusters, fragment, fragment.holds)
                    continue
                shared.append(fragment)
                for one, *others in sides:
                    for other in others:
                        step = subtract(other.cell, one.cell)
                        if clusters.instance(one.metal) != clusters.instance(
                            other.metal, step
                        ):
                            clusters.join(one.metal, other.metal, step)
                            changed = True
            if len(shared) == len(rest) and not changed:
                return shared
            rest = shared

    def _settle_shared(
        self, clusters: Clusters, shared: Iterable[Fragment]
    ) -> None:
        """Attach groups between clusters to the one they hold best, if any."""
        chosen = []
        for fragment in shared:
            sides = sorted(self.sides(fragment, clusters), key=len)
            if len(sides[-1]) > len(sides[-2]):
                chosen.append((fragment, sides[-1]))
                self.warn(
                    f"{self.formula(fragment.piece.cells)} belongs to several "
                    "clusters and has no covalent bond that could be cut. It "
                    "was assigned to the one to which it has more bonds; it "
                    "could also be a unit of its own, as under the convention "
                    "'ligand'."
                )
        for fragment, side in chosen:
            self._attach(clusters, fragment, side)

    def _tie_metals(
        self, clusters: Clusters, shared: Iterable[Fragment]
    ) -> None:
        """Keep the metal atoms together that groups between clusters tie."""
        for fragment in shared:
            for side in self.sides(fragment, clusters):
                for one, two in itertools.combinations(side, 2):
                    (_, a, here, _), (_, b, there, _) = one, two
                    if (a, here) != (b, there):
                        # The same tie, seen from its two ends.
                        ahead = a, b, subtract(there, here)
                        back = b, a, subtract(here, there)
                        self.ties.add(min(ahead, back))

    # Cuts at the metal atoms.

    def _cut_at_metals(self, resolve_rods: bool) -> Clusters:
        """Cut the bonds between metal atoms and ligands with carbon.

        Parameters
        ----------
        resolve_rods : bool
            Whether to cut endless inorganic units into their metal atoms, too.
        """
        cut: set[int] = set()
        for piece in self.ligands:
            # No unit can be as endless as the framework, not even a ligand.
            if piece.rank == self.piece.rank:
                cut |= self._cuts_in_ligand(piece, "blocks")
        fragments = self.fragments(cut)
        organic = [f for f in fragments if self.has_carbon(f.piece)]
        inorganic = [f for f in fragments if not self.has_carbon(f.piece)]
        clusters = Clusters(self.graph.n_vertices)
        self._hold_together(clusters, fragments)
        self._join_metals(clusters)
        self._attach_tied(clusters, inorganic)
        if resolve_rods and any(map(clusters.lattice, self.metals)):
            return self._resolved(cut)
        self._attach_whole(clusters, organic)
        return clusters

    def _resolved(self, cut: set[int]) -> Clusters:
        """Cut everything from the metal atoms that holds more than one."""
        clusters = Clusters(self.graph.n_vertices)
        fragments = self.fragments(cut)
        self._hold_together(clusters, fragments)
        self._join_metals(clusters)
        if any(map(clusters.lattice, self.metals)):
            clusters = Clusters(self.graph.n_vertices)
            self._hold_together(clusters, fragments)
        self._attach_whole(clusters, fragments)
        return clusters

    def _attach_whole(
        self, clusters: Clusters, fragments: Iterable[Fragment]
    ) -> None:
        """Attach the fragments that hold metal atoms of one cluster only."""
        single = [
            fragment
            for fragment in fragments
            if len({clusters.instance(m, c) for _, m, c, _ in fragment.holds})
            == 1
        ]
        for fragment in single:
            self._attach(clusters, fragment, fragment.holds)


def _closed_rows(
    clusters: Clusters, around: Mapping[int, Mapping[Copy, Bond]]
) -> list[Bond]:
    """Find rows of units that leave a unit and come back to the same one.

    Parameters
    ----------
    clusters : Clusters
        The units.
    around : dict
        For the root of every unit its neighbors, as seen from it, each with a
        bond to it.

    Returns
    -------
    list of (int, int, (int, int, int))
        For every such row the bond by which it can be joined to that unit.
    """

    def follow(start: int, way: Copy) -> tuple[Copy, Bond] | None:
        """Return the end of the row on one side and the last bond there."""
        before, here, seen = (start, HOME), way, {start}
        bond = around[start][way]
        while len(around.get(here[0], ())) == 2:
            root, cell = here
            if root in seen:
                return None
            seen.add(root)
            ((onward, bond),) = [
                (copy, last)
                for (other, step), last in around[root].items()
                if (copy := clusters.instance(other, add(cell, step))) != before
            ]
            before, here = here, onward
        return here, bond

    found: dict[Bond, None] = {}
    for root, neighbors in around.items():
        if len(neighbors) != 2:
            continue
        one, other = (follow(root, way) for way in neighbors)
        if one is not None and other is not None and one[0] == other[0]:
            found[min(one[1], other[1])] = None
    return list(found)
