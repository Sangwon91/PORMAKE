"""Infer CIF bond types for explicit XYZ bond lists, without moving atoms."""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from pormake import BuildingBlock, PeriodicBlock
from pormake.blocks.metals import METAL_LIKE

METALS = set(METAL_LIKE) - {"B", "Si", "As", "Ge"}
ORDER = {"S": 1, "A": 1.5, "D": 2, "T": 3}


class Graph:
    """One period, with a separate edge for each bonded image.

    Parameters
    ----------
    block : BuildingBlock or PeriodicBlock
        Block with explicit bonds. The original orders are ignored.
    """

    def __init__(self, block):
        """Keep the file order and orient vectors outwards at each atom."""
        self.symbol = block.atoms.get_chemical_symbols()
        self.pairs = block.bonds.tolist()
        if isinstance(block, PeriodicBlock):
            vectors = block.bond_vectors
        else:
            ends = block.atoms.positions[block.bonds]
            vectors = ends[:, 1] - ends[:, 0]
        self.length = np.linalg.norm(vectors, axis=1)
        self.types = ["S"] * len(self.pairs)
        self.adj = [{} for _ in self.symbol]
        self.vector = [{} for _ in self.symbol]
        for e, (i, j) in enumerate(self.pairs):
            self.adj[i][e] = j
            self.adj[j][e] = i
            self.vector[i][e] = vectors[e]
            self.vector[j][e] = -vectors[e]
        self.org = [
            {e: j for e, j in row.items() if self.symbol[j] not in METALS}
            for row in self.adj
        ]
        self.degree = list(map(len, self.org))

    def bonds(self, i, symbol):
        """Return edges to an element."""
        return [e for e, j in self.adj[i].items() if self.symbol[j] == symbol]

    def coordination(self, i):
        """Count bonds to metals."""
        return len(self.adj[i]) - self.degree[i]

    def oxo(self, i, n):
        """Distribute n double bonds over terminal oxygen atoms.

        Prefer free over coordinated oxygen, then fewer metal neighbors.
        Equal sharing at the cutoff is represented by A.
        """
        groups = {}
        for e in self.bonds(i, "O"):
            j = self.adj[i][e]
            cuts = len(self.bonds(j, "X"))
            if self.degree[j] - cuts == 1:
                groups.setdefault(self.coordination(j) + cuts, []).append(e)
        if (
            self.symbol[i] == "S"
            and len(self.bonds(i, "O")) == 3
            and len(groups.get(1, [])) == 2
        ):
            a, b = (self.adj[i][e] for e in groups[1])
            if (set(self.adj[a].values()) & set(self.adj[b].values())) - {i}:
                for e in self.bonds(i, "O"):
                    self.types[e] = "A"
                return
        for _, edges in sorted(groups.items()):
            if n <= 0:
                break
            for e in edges:
                self.types[e] = "D" if n >= len(edges) else "A"
            n -= len(edges)

    def groups(self):
        """Assign oxo groups before looking for conjugated rings."""
        for i, x in enumerate(self.symbol):
            oxy = self.bonds(i, "O")
            if x == "N" and self.azide(i):
                for e in self.org[i]:
                    self.types[e] = "D"
            elif x in {"N", "Cl"} and len(oxy) >= 2:
                for e in oxy:
                    self.types[e] = "A"
            elif x == "C" and self.degree[i] == 3 and oxy:
                self.carbonyl(i, oxy)
            elif x in {"P", "As"} and self.degree[i] == 4:
                self.oxo(i, 1)
            elif x in {"Se", "S"} and oxy:
                self.oxo(i, self.degree[i] - 2)

    def carbonyl(self, i, oxy):
        """Separate carboxylates, amidates and azo enolates."""
        if len(oxy) >= 2:
            self.oxo(i, 1)
            return
        e = oxy[0]
        o = self.adj[i][e]
        if not self.coordination(o) or self.degree[o] != 1:
            return
        for f in self.bonds(i, "N"):
            n = self.adj[i][f]
            # A lactam retains its carbonyl when oxygen coordinates.
            if self.bonds(n, "H") and self.length[e] < 1.30:
                self.types[e] = "D"
                return
            if (
                self.coordination(n)
                and self.degree[n] == 2
                and self.length[f] < 1.35
            ):
                self.types[e] = self.types[f] = "A"
        # A short azo bond leaves the adjacent carbon available for C=C.
        for f in self.bonds(i, "C"):
            c = self.adj[i][f]
            if (
                self.degree[c] == 3
                and self.length[f] < 1.44
                and self.bonds(c, "X")
                and any(
                    self.bonds(self.adj[c][g], "N") for g in self.bonds(c, "N")
                )
            ):
                self.types[f] = "D"

    def azide(self, i):
        """Both terminal nitrogens of an azide have a double bond."""
        return self.degree[i] == 2 and all(
            self.symbol[j] == "N"
            and self.degree[j] - len(self.bonds(j, "X")) == 1
            for j in self.org[i].values()
        )

    def conjugated(self, i):
        """Check whether a ring atom can supply a p orbital."""
        x = self.symbol[i]
        if x == "C":
            if self.degree[i] > 3 or any(
                self.types[e] == "D" for e in self.org[i]
            ):
                return False
            return not any(
                self.degree[j] == 1
                and not self.coordination(j)
                and self.length[e] < 1.28
                for e, j in self.org[i].items()
                if self.symbol[j] == "O"
            )
        if x == "N":
            return self.degree[i] <= 3
        return x in {"O", "S", "Se"} and self.degree[i] == 2

    def cycles(self, atoms, edges, allowed, limit=6):
        """Enumerate short cycles, rejecting paths into the next period."""
        i = atoms[-1]
        for e, j in self.org[i].items():
            if j == atoms[0] and len(atoms) >= 5 and edges[0] < e:
                loop = (*edges, e)
                if (
                    np.linalg.norm(
                        sum(
                            self.vector[k][b]
                            for k, b in zip(atoms, loop, strict=True)
                        )
                    )
                    < 1e-4
                ):
                    yield atoms, loop
            elif (
                (limit == 7 or j > atoms[0])
                and j in allowed
                and j not in atoms
                and len(atoms) < limit
            ):
                yield from self.cycles((*atoms, j), (*edges, e), allowed, limit)

    def chelate(self, i):
        """Recognize the two halves of a beta-diketonate or anilate."""
        arms = []
        for e in self.bonds(i, "C"):
            j = self.adj[i][e]
            if self.degree[j] != 3:
                continue
            if len(self.bonds(j, "O")) > 1:
                continue
            for f, k in self.org[j].items():
                if self.donor(k, f):
                    arms.append((e, f))
        if len(arms) != 2 or arms[0][0] == arms[1][0]:
            return []
        return arms

    def donor(self, k, f):
        """Check for a short bond to an anionic O or N donor."""
        if self.symbol[k] == "O":
            return self.length[f] < 1.32 and (
                (self.degree[k] == 1 and self.coordination(k))
                or bool(self.bonds(k, "X"))
            )
        return (
            self.symbol[k] == "N"
            and self.length[f] < 1.35
            and bool(self.bonds(k, "X"))
            and self.coordination(k) > 0
        )

    def bridges(self, alpha):
        """Include the meso bridges between pyrroles in the pi system."""
        for i, x in enumerate(self.symbol):
            if x != "C" or i in alpha or self.degree[i] > 3:
                continue
            links = [e for e, j in self.org[i].items() if j in alpha]
            if (
                len(links) == 2
                and alpha[self.adj[i][links[0]]] != alpha[self.adj[i][links[1]]]
            ):
                for e in links:
                    self.types[e] = "A"

    def rings(self):
        """Mark aromatic rings, including shared edges in fused systems."""
        allowed = {i for i in range(len(self.symbol)) if self.conjugated(i)}
        alpha = {}
        for i in sorted(allowed):
            if (
                self.symbol[i] == "C"
                and self.degree[i] == 3
                and not self.bonds(i, "O")
            ):
                for e, f in self.chelate(i):
                    self.types[e] = self.types[f] = "A"
        for i in sorted(allowed):
            for atoms, edges in self.cycles((i,), (), allowed):
                elements = {self.symbol[j] for j in atoms}
                if len(edges) == 5 and elements == {"C"}:
                    self.azulene(atoms, edges, allowed)
                elif self.aromatic(atoms, elements):
                    self.pyrrole(atoms, alpha)
                    for e in edges:
                        self.types[e] = "A"
        self.bridges(alpha)

    def aromatic(self, atoms, elements):
        """Exclude six-membered ethers and exocyclic enolates."""
        if len(atoms) == 6 and elements - {"C", "N"}:
            return False
        return not any(
            self.types[e] == "A"
            and self.symbol[k] == "O"
            and (self.degree[k] == 1 or self.bonds(k, "X"))
            for j in atoms
            for e, k in self.org[j].items()
        )

    def pyrrole(self, atoms, alpha):
        """Record which pyrrole each alpha carbon belongs to."""
        if len(atoms) == 5 and [self.symbol[j] for j in atoms].count("N") == 1:
            n = next(j for j in atoms if self.symbol[j] == "N")
            for j in self.org[n].values():
                if j in atoms:
                    alpha[j] = n

    def azulene(self, atoms, edges, allowed):
        """Find a seven-membered carbon ring fused to a five-membered one."""
        for e in edges:
            a, _ = self.pairs[e]
            for ring, loop in self.cycles((a,), (), allowed, 7):
                if (
                    len(loop) == 7
                    and e in loop
                    and len(set(ring) & set(atoms)) == 2
                    and all(self.symbol[j] == "C" for j in ring)
                ):
                    for f in set(edges) ^ set(loop):
                        self.types[f] = "A"

    def linear(self, i):
        """Allow a pi contact to a metal beside a linear alkyne."""
        a, b = self.org[i]
        return (
            self.vector[i][a] @ self.vector[i][b]
            < -0.85 * self.length[a] * self.length[b]
        )

    def carbon_deficit(self, i):
        """Count a metal once for a sigma bond and ignore pi contacts."""
        n = self.degree[i]
        # A long bridging methoxide can lack its third hydrogen.
        if len(self.bonds(i, "H")) == 2 and n == 3 and self.bonds(i, "O"):
            e = self.bonds(i, "O")[0]
            if self.coordination(self.adj[i][e]) >= 2 and self.length[e] > 1.33:
                return 0
        if n == 1:
            n += min(1, self.coordination(i))
        elif n == 2 and self.coordination(i) and not self.linear(i):
            n += 1
        return max(0, 4 - n)

    def deficit(self, i):
        """Return the remaining number of pi bonds available."""
        x = self.symbol[i]
        n = self.degree[i]
        if x == "C":
            return self.carbon_deficit(i)
        if x == "N":
            if n == 1:
                j = next(iter(self.org[i].values()))
                if self.bonds(j, "S"):  # thiocyanate, N=C=S
                    return 1
            if (
                n == 2
                and self.bonds(i, "X")
                and self.bonds(i, "C")
                and self.length[self.bonds(i, "C")[0]] < 1.23
            ):
                return 2
            # A cut to a metal can occur on the imine nitrogen itself.
            if n == 3 and any(
                self.length[e] > 0.95 for e in self.bonds(i, "X")
            ):
                return 1
            return max(0, 3 - n)
        if x == "O" and n == 1:
            j = next(iter(self.org[i].values()))
            if self.symbol[j] == "C" and self.degree[j] == 1:
                return 2
        if x in {"O", "S", "Se"}:
            return int(n == 1 and not self.bonds(i, "O"))
        if x == "P" and n == 4 and self.bonds(i, "N"):
            return 1
        return 0

    def match(self):
        """Maximize satisfied valences, breaking ties by short bonds.

        The incidence matrix is block diagonal up to permutation. Each
        conjugated component thus has its own independent optimum.
        """
        capacity = np.array(
            [
                self.deficit(i) if all(self.types[e] == "S" for e in row) else 0
                for i, row in enumerate(self.adj)
            ]
        )
        edges = [
            e
            for e, (i, j) in enumerate(self.pairs)
            if capacity[i] and capacity[j]
        ]
        if not edges:
            return
        incidence = np.zeros((len(capacity), len(edges)))
        for col, e in enumerate(edges):
            for i in self.pairs[e]:
                incidence[i, col] += 1
        cost = self.length[edges].round(3)
        # Prefer the first listed edge in an exact resonance tie.
        cost[0] -= 0.0001
        result = milp(
            cost - 10 * len(edges),
            integrality=1,
            bounds=Bounds(0, 2),
            constraints=LinearConstraint(incidence, 0, capacity),
        )
        if not result.success:
            raise ValueError(result.message)
        for e, n in zip(edges, result.x, strict=True):
            self.types[e] = "SDT"[round(n)]

    def assign(self):
        """Return bond types in the input order."""
        self.groups()
        self.rings()
        self.match()
        return self.types

    def unresolved(self):
        """Yield atoms outside ordinary valences, including possible missing H."""
        for i, x in enumerate(self.symbol):
            types = "".join(sorted(self.types[e] for e in self.org[i]))
            order = sum(ORDER[t] for t in types)
            metals = self.coordination(i)
            if not self.satisfied(i, x, types, order, metals):
                yield f"{x}{i} ({types or '-'}, {metals} metal contacts)"

    def satisfied(self, i, x, types, order, metals):
        """Allow coordination, lone-pair donors and delocalized ions."""
        if x == "C":
            return (
                order == 4
                or types == "AAA"
                or (metals and order == 3)
                or (types == "T" and bool(self.bonds(i, "O")))
                or (types == "SS" and len(self.bonds(i, "N")) == 2)
                or len(self.bonds(i, "B")) >= 3
            )
        if x == "N":
            return (
                order in {3, 4}
                or types == "AAA"
                or (types == "D" and self.bonds(i, "N"))
                or (metals and types in {"", "D", "SS", "AS"})
            )
        if x == "O":
            return self.oxygen(i, types, metals) or (
                types == "T" and bool(self.bonds(i, "C"))
            )
        if x in {"P", "As"}:
            return order in {3, 5} or (
                len(types) == 4 and ("A" in types or not self.bonds(i, "O"))
            )
        if x in {"S", "Se"}:
            return (
                order in {2, 4, 6}
                or types in {"AA", "AAA", "AAAD", "AAAS"}
                or (metals and order <= 1)
            )
        if x == "H":
            return len(self.adj[i]) == 1
        if x == "B":
            return types in {"SSS", "SSSS"} or len(self.bonds(i, "B")) >= 5
        if x == "Si":
            return types == "SSSS"
        return True

    def oxygen(self, i, types, metals):
        """Ignore cut metal contacts and allow bridging oxygen."""
        if types in {"SS", "A", "D", "AA"}:
            return True
        if metals and types in {"", "S"}:
            return True
        if self.bonds(i, "X") and types in {"AS", "DS", "SSS"}:
            return True
        return types == "SSS" and (
            len(self.bonds(i, "S")) == 3 or len(self.bonds(i, "Ge")) == 3
        )


def process(path, write):
    """Check one file and optionally replace only the third bond field.

    Parameters
    ----------
    path : Path
        XYZ file with explicit bond types.
    write : bool
        Apply the proposed changes.

    Returns
    -------
    tuple of int
        Numbers of bonds, changes and unresolved atoms.
    """
    lines = path.read_bytes().splitlines(keepends=True)
    block = (PeriodicBlock if b"Lattice=" in lines[1] else BuildingBlock)(path)
    graph = Graph(block)
    types = graph.assign()
    issues = list(graph.unresolved())
    for issue in issues:
        print(f"{path.stem}: check {issue}")
    start = int(lines[0]) + 2
    rows = [k for k in range(start, len(lines)) if lines[k].strip()]
    if len(rows) != len(types):
        raise ValueError(f"{path}: supply an explicit bond list")
    changes = 0
    for e, k in enumerate(rows):
        match = re.fullmatch(rb"\s*(\d+)\s+(\d+)\s+([SDTA])\s*", lines[k])
        if not match or [int(match[1]), int(match[2])] != graph.pairs[e]:
            raise ValueError(f"{path}:{k + 1}: expected i j type")
        old = match[3].decode()
        if old == types[e]:
            continue
        changes += 1
        i, j = graph.pairs[e]
        print(
            f"{path.stem}: {i} {j} {old} -> {types[e]} ({graph.length[e]:.3f} A)"
        )
        lines[k] = (
            lines[k][: match.start(3)]
            + types[e].encode()
            + lines[k][match.end(3) :]
        )
    if write and changes:
        path.write_bytes(b"".join(lines))
    return len(types), changes, len(issues)


def main():
    """Report proposed changes unless --write was given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--write", action="store_true", help="replace types in place"
    )
    args = parser.parse_args()
    counts = [process(path, args.write) for path in args.files]
    bonds, changes, issues = np.sum(counts, axis=0)
    print(
        f"{len(counts)} files, {bonds} bonds, {changes} changes, {issues} atoms to check"
    )


if __name__ == "__main__":
    main()
