"""Count nodes, linkers and nets in the crystals of this folder, independently.

    python check_answers.py                 # compare every crystal with answers.json
    python check_answers.py HKUST-1 MOF-5   # only these
    python check_answers.py --describe HKUST-1

Uses numpy, ASE (CIF parser, radii, neighbour search) and distances only; no
code of PORMAKE. The rules are deliberately simple:

* Every site is expanded with the symmetry operations of the file. Disordered
  positions all stay; a unit is weighed by its occupancies, so superposed
  orientations of one linker count as one linker with the right composition.
* Two atoms are bonded if they are closer than the sum of their covalent radii
  plus 0.3 Å (``slack`` changes it). Metal-metal and metal-hydrogen contacts are not bonds.
* Metal atoms closer than ``metal_distance`` (given per crystal) form one
  cluster. Without it every metal atom is a cluster of its own.
* A crystal without metal atoms names the bonds to cut (``cut``, pairs of
  labels) and the atom in the middle of a node (``node_atom``).
  ``linker_metal`` names metal atoms that belong to a linker (porphyrins),
  ``node_ligands`` the formulas of ligands that belong to the node.
* What remains without the metal atoms falls into pieces. A piece that touches
  two or more clusters is a linker, one that touches one cluster is a cap or a
  coordinated molecule, one that touches none is a guest or a free ion.

The recipe of a crystal in ``answers.json`` names the sites to leave out first
(second positions that would join separate units, guests that touch the
framework in the disordered average).
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict, deque
from fractions import Fraction
from math import gcd
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.io.cif import parse_cif
from ase.neighborlist import neighbor_list

HERE = Path(__file__).resolve().parent
TD10 = HERE.parent / "td10.txt"
NONMETALS = {
    "H",
    "D",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Si",
    "P",
    "S",
    "Cl",
    "Se",
    "Br",
    "I",
}
SLACK = 0.3


def number(text):
    """Value of a CIF number such as 0.1234(5); 0 for '?' and '.'."""
    match = re.match(r"\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)", str(text))
    return float(match.group(1)) if match and match.group(1) != "." else 0.0


def operation(text):
    """Rotation and translation of a symmetry operation such as 'x,y+1/2,-z'."""
    rotation, shift = np.zeros((3, 3)), np.zeros(3)
    parts = str(text).lower().replace(" ", "").replace("'", "").split(",")
    for row, part in enumerate(parts):
        for sign, term in re.findall(r"([+-]?)([xyz]|[\d./]+)", part):
            factor = -1 if sign == "-" else 1
            if term in "xyz":
                rotation[row, "xyz".index(term)] = factor
            else:
                shift[row] += factor * float(Fraction(term))
    return rotation, shift


def element(symbol, label):
    match = re.match(r"([A-Z][a-z]?)", str(symbol or label).strip().title())
    name = match.group(1)
    if name not in atomic_numbers:
        name = name[0]
    return name


def read_crystal(path, recipe):
    """Cell and expanded sites: labels, elements, fractional xyz, occupancy."""
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        blocks = [b for b in parse_cif(handle) if b.get("_atom_site_fract_x")]
    block = blocks[0]
    operations = None
    for key in (
        "_space_group_symop_operation_xyz",
        "_symmetry_equiv_pos_as_xyz",
    ):
        operations = operations or block.get(key)
    if isinstance(operations, str):
        operations = [operations]
    operations = [operation(o) for o in operations or ["x,y,z"]]
    lengths = [number(block[f"_cell_length_{k}"]) for k in "abc"]
    angles = [
        number(block[f"_cell_angle_{k}"]) for k in ("alpha", "beta", "gamma")
    ]
    cell = Atoms(cell=lengths + angles).cell

    count = len(block["_atom_site_fract_x"])
    labels = [str(x) for x in block["_atom_site_label"]]
    symbols = block.get("_atom_site_type_symbol") or [None] * count
    occupancy = block.get("_atom_site_occupancy") or [1.0] * count
    xyz = np.array(
        [
            [number(v) for v in block[f"_atom_site_fract_{axis}"]]
            for axis in "xyz"
        ]
    ).T
    left_out = [re.compile(p) for p in recipe.get("leave_out", [])]
    out = {"label": [], "element": [], "xyz": [], "occupancy": []}
    omitted = Counter()
    for i in range(count):
        images = np.array([r @ xyz[i] + t for r, t in operations]) % 1.0
        kept = []
        for image in images:
            if kept:
                delta = np.array(kept) - image
                delta -= np.round(delta)
                if (np.linalg.norm(delta @ cell, axis=1) < 0.12).any():
                    continue
            kept.append(image)
        occ = occupancy[i]
        occ = number(occ) if str(occ).strip() not in ".?" else 1.0
        name = element(symbols[i], labels[i])
        if any(p.fullmatch(labels[i]) for p in left_out):
            omitted[name] += occ * len(kept)
            continue
        out["label"] += [labels[i]] * len(kept)
        out["element"] += [name] * len(kept)
        out["occupancy"] += [occ] * len(kept)
        out["xyz"] += kept
    return cell, out, omitted


def bonds_of(cell, sites, recipe):
    """Bonds (i, j, image of j) and the metal-metal contacts of a cluster."""
    elements = np.array(sites["element"])
    in_linker = re.compile(recipe.get("linker_metal", "(?!)"))
    metal = np.array(
        [
            e not in NONMETALS and not in_linker.fullmatch(label)
            for e, label in zip(elements, sites["label"], strict=True)
        ]
    )
    hydrogen = np.isin(elements, ["H", "D"])
    symbols = ["H" if e == "D" else e for e in elements]
    atoms = Atoms(symbols, scaled_positions=sites["xyz"], cell=cell, pbc=True)
    radii = covalent_radii[atoms.numbers]
    reach = float(recipe.get("metal_distance", 0.0))
    slack = float(recipe.get("slack", SLACK))
    i, j, image, d = neighbor_list(
        "ijSd", atoms, max(2 * radii.max() + slack, reach)
    )
    one = i < j
    one |= (i == j) & (
        (image[:, 0] > 0)
        | ((image[:, 0] == 0) & (image[:, 1] > 0))
        | ((image[:, 0] == 0) & (image[:, 1] == 0) & (image[:, 2] > 0))
    )
    i, j, image, d = i[one], j[one], image[one], d[one]
    both = metal[i] & metal[j]
    close = d < radii[i] + radii[j] + slack
    bad = (metal[i] & hydrogen[j]) | (hydrogen[i] & metal[j])
    bad |= hydrogen[i] & hydrogen[j]
    # A carboxylate carbon can come close to the metal atom it is not bonded to.
    carbon = elements == "C"
    if not recipe.get("metal_carbon_bonds"):
        bad |= (metal[i] & carbon[j]) | (carbon[i] & metal[j])
    bonded = close & ~both & ~bad
    contact = both & (d < reach)
    bonds = list(
        zip(i[bonded], j[bonded], map(tuple, image[bonded]), strict=True)
    )
    contacts = list(
        zip(i[contact], j[contact], map(tuple, image[contact]), strict=True)
    )
    return metal, bonds, contacts


def pieces(members, edges):
    """Connected pieces of a periodic graph.

    Returns for each piece its atoms with the cell each is reached in, and the
    lattice of translations that map the piece onto itself.
    """
    around = defaultdict(list)
    for a, b, image in edges:
        shift = np.array(image, dtype=int)
        around[a].append((b, shift))
        around[b].append((a, -shift))
    place, found = {}, []
    for start in members:
        if start in place:
            continue
        place[start] = np.zeros(3, dtype=int)
        inside, loops, queue = [start], set(), deque([start])
        while queue:
            a = queue.popleft()
            for b, shift in around[a]:
                here = place[a] + shift
                if b not in place:
                    place[b] = here
                    inside.append(b)
                    queue.append(b)
                elif (here != place[b]).any():
                    loops.add(tuple(int(v) for v in here - place[b]))
        found.append(({k: place[k] for k in inside}, lattice(loops)))
    return found


def lattice(vectors):
    """Integer row echelon basis of the lattice that the vectors span."""
    rows = [list(v) for v in vectors]
    basis = []
    for column in range(3):
        rows = [r for r in rows if any(r)]
        pivots = [r for r in rows if r[column]]
        rest = [r for r in rows if not r[column]]
        while len(pivots) > 1:
            pivots.sort(key=lambda r: abs(r[column]))
            first = pivots[0]
            reduced = [first]
            for r in pivots[1:]:
                q = r[column] // first[column]
                r = [x - q * y for x, y in zip(r, first, strict=True)]
                (reduced if r[column] else rest).append(r)
            pivots = reduced
        basis += pivots
        rows = rest
    return basis


def reduce_shift(shift, basis):
    """Representative of a cell shift modulo a lattice in echelon form."""
    shift = [int(v) for v in shift]
    for row in basis:
        column = next(k for k in range(3) if row[k])
        q = shift[column] // row[column]
        shift = [x - q * y for x, y in zip(shift, row, strict=True)]
    return tuple(shift)


def formula(counts):
    order = sorted(counts, key=lambda e: (e != "C", e not in "HD", e))
    text = []
    for e in order:
        n = round(counts[e], 2)
        if n > 0:
            text.append(e if n == 1 else f"{e}{n:g}")
    return " ".join(text)


def count(path, recipe):
    cell, sites, omitted = read_crystal(path, recipe)
    metal, bonds, contacts = bonds_of(cell, sites, recipe)
    n = len(metal)
    occupancy, elements = sites["occupancy"], sites["element"]
    labels = sites["label"]
    cut = [set(pair) for pair in recipe.get("cut", [])]

    def composition(atoms):
        total = Counter()
        for a in atoms:
            total[elements[a]] += occupancy[a]
        return total

    # Nodes: groups of metal atoms, or the pieces around the named atoms.
    if cut:
        inner = [b for b in bonds if {labels[b[0]], labels[b[1]]} not in cut]
        across = [b for b in bonds if {labels[b[0]], labels[b[1]]} in cut]
        everything = pieces(range(n), inner)
        centre = re.compile(recipe["node_atom"])
        nodes, others = [], []
        for piece in everything:
            hit = any(centre.fullmatch(labels[a]) for a in piece[0])
            (nodes if hit else others).append(piece)
    else:
        nodes = pieces([a for a in range(n) if metal[a]], contacts)
        inner = [b for b in bonds if not metal[b[0]] and not metal[b[1]]]
        across = [b for b in bonds if metal[b[0]] or metal[b[1]]]
        others = pieces([a for a in range(n) if not metal[a]], inner)
        absorbed = set(recipe.get("node_ligands", []))
        if absorbed:
            inside = {a for a in range(n) if metal[a]}
            for atoms, _ in others:
                if formula(composition(atoms)) in absorbed:
                    inside |= set(atoms)
            links = [b for b in bonds if b[0] in inside and b[1] in inside]
            nodes = pieces(sorted(inside), links + contacts)
            others = [p for p in others if not inside & set(p[0])]

    home = {}
    for k, (atoms, basis) in enumerate(nodes):
        for a, at in atoms.items():
            home[a] = (k, at, basis)
    touching = defaultdict(set)
    for a, b, image in across:
        shift = np.array(image, dtype=int)
        for x, y, s in ((a, b, shift), (b, a, -shift)):
            if y in home and x not in home:
                touching[x].add((y, tuple(int(v) for v in s)))

    linkers, caps, free = [], Counter(), Counter()
    node_caps = defaultdict(Counter)
    for atoms, basis in others:
        reached = set()
        for a, at in atoms.items():
            for y, s in touching.get(a, ()):
                k, node_at, node_basis = home[y]
                where = at + np.array(s) - node_at
                reached.add((k, reduce_shift(where, node_basis)))
        name = formula(composition(atoms))
        if len(reached) > 1 or basis:
            linkers.append((name, sorted(reached), len(basis)))
        elif reached:
            caps[name] += 1
            node_caps[next(iter(reached))[0]][name] += 1
        else:
            free[name] += 1

    # The net: nodes and linkers with three or more ends are vertices.
    edges, vertices = [], len(nodes)
    ends = Counter()
    for _, reached, _ in linkers:
        for k, _ in reached:
            ends[k] += 1
        if len(reached) == 2:
            (a, s), (b, t) = reached
            edges.append((a, b, tuple(np.subtract(t, s))))
        else:
            edges += [(vertices, k, s) for k, s in reached]
            vertices += 1
    whole = pieces(range(n), bonds + contacts)
    nets = Counter()
    for _, basis in whole:
        if basis:
            nets[len(basis)] += index(basis, len(basis))
    node_kinds = Counter()
    for k, (atoms, basis) in enumerate(nodes):
        kind = ("cluster", "rod", "sheet", "framework")[len(basis)]
        if not ends[k]:
            kind = "isolated"
        if cut:
            kind = "organic"
        node_kinds[(kind, formula(composition(atoms)), ends[k])] += 1
    linker_kinds = Counter((name, len(r)) for name, r, _ in linkers)
    finite = not any(basis for _, basis in nodes)
    return {
        "atoms_expanded": n,
        "nodes": [[*k, v] for k, v in sorted(node_kinds.items())],
        "linkers": [[*k, v] for k, v in sorted(linker_kinds.items())],
        "caps": dict(sorted(caps.items())),
        "free": dict(sorted(free.items())),
        "left_out": formula(omitted),
        "metals": metals_against_formula(path, sites, omitted),
        "periodicity": max(nets, default=0),
        "nets": nets[max(nets)] if nets else 0,
        "td10": td10(edges) if finite and edges else None,
    }


def metals_against_formula(path, sites, omitted):
    """Metal atoms per cell, and whether the formula of the file agrees.

    This tests the expansion with the symmetry operations: the formula and Z
    were written by the authors, not derived from the sites. None: no Z.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    total = Counter(omitted)
    for name, occ in zip(sites["element"], sites["occupancy"], strict=True):
        total[name] += occ
    z = re.search(r"_cell_formula_units_Z\s+(\d+)", text)
    stated = re.search(r"_chemical_formula_sum\s+'([^']*)'", text)
    stated = dict(re.findall(r"([A-Z][a-z]?)([\d.]*)", stated.group(1)))
    metals = {e: n for e, n in total.items() if e not in NONMETALS}
    if z is None:
        return {"per_cell": formula(metals), "as_in_formula": None}
    agree = True
    for name, found in metals.items():
        expected = float(stated.get(name, 0) or 1) * int(z.group(1))
        agree &= abs(found - expected) < 0.02 * expected
    return {"per_cell": formula(metals), "as_in_formula": agree}


def index(basis, rank):
    """How many copies of a net a translation lattice of the cell holds."""
    if rank == 3:
        return abs(round(np.linalg.det(np.array(basis))))
    rows = np.array(basis, dtype=int)
    minors = rows[0] if rank == 1 else np.cross(rows[0], rows[1])
    return gcd(*(int(v) for v in minors))


def td10(edges):
    """Sorted distinct numbers of vertices within ten steps.

    Two equal lists do not prove that two nets are the same; different lists
    prove that they differ.
    """
    around = defaultdict(set)
    for a, b, image in edges:
        shift = tuple(int(v) for v in image)
        around[a].add((b, shift))
        around[b].add((a, tuple(-v for v in shift)))
    values = set()
    straighten(around)
    for start in list(around):
        first = (start, 0, 0, 0)
        seen, shell = {first}, [first]
        for _ in range(10):
            following = []
            for a, x, y, z in shell:
                for b, (u, v, w) in around[a]:
                    new = (b, x + u, y + v, z + w)
                    if new not in seen:
                        seen.add(new)
                        following.append(new)
            shell = following
        values.add(len(seen))
    return sorted(values)


def straighten(around):
    """Replace every vertex with two neighbours by an edge between them."""
    for middle in [v for v, ends in around.items() if len(ends) == 2]:
        (a, s), (b, t) = around[middle]
        if middle in (a, b):
            continue
        shift = tuple(y - x for x, y in zip(s, t, strict=True))
        back = tuple(-v for v in shift)
        around[a].discard((middle, tuple(-v for v in s)))
        around[b].discard((middle, tuple(-v for v in t)))
        around[a].add((b, shift))
        around[b].add((a, back))
        del around[middle]


def published_td10():
    table = {}
    for line in TD10.read_text().splitlines():
        if line and not line.startswith("#"):
            name, *values = line.replace(":", " ").split()
            table[name] = sorted({int(float(v)) for v in values})
    return table


def compare(entry, found):
    """Differences between an entry of answers.json and what was counted."""
    wrong = []

    def check(what, expected, value):
        if expected != value:
            wrong.append(f"{what}: expected {expected}, found {value}")

    # Written by hand from the published formula.
    for part in ("nodes", "linkers"):
        by_hand = sorted((u["connections"], u["per_cell"]) for u in entry[part])
        rows = [r for r in found[part] if r[0] != "isolated"]
        check(part, by_hand, sorted((r[-2], r[-1]) for r in rows))
    kinds = {r[0] for r in found["nodes"]} - {"isolated"}
    check("building units", set(entry["building_units"]), kinds)
    check("nets", entry["interpenetrating_nets"]["number"], found["nets"])
    check("periodicity", entry["framework_periodicity"], found["periodicity"])
    if found["metals"]["per_cell"]:
        agree = found["metals"]["as_in_formula"] is not False
        expected = entry.get("metals_as_in_formula", True)
        check("metals as in formula", expected, agree)
    # Details that depend on the occupancies in the file.
    for key, expected in entry["counted"].items():
        check(key, expected, found[key])
    # A net in print must be among those with the counted TD10.
    named = entry["net"].get("single-node", {}).get("net")
    if named and found["td10"] and found["periodicity"] == 3:
        check(f"{named} has this TD10", True, named in found["same_td10"])
    return wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--describe", action="store_true")
    options = parser.parse_args()
    answers = json.loads((HERE / "answers.json").read_text())["crystals"]
    table = published_td10()
    failures = 0
    for name in options.names or sorted(answers):
        entry = answers[name]
        found = count(HERE / f"{name}.cif", entry.get("recipe", {}))
        same = [k for k, v in table.items() if v == found["td10"]]
        found["same_td10"] = same
        if options.describe:
            print(name, json.dumps(found, indent=1, ensure_ascii=False))
            continue
        wrong = compare(entry, found)
        failures += bool(wrong)
        print(f"{'FAIL' if wrong else 'ok':4s} {name}")
        for line in wrong:
            print(f"     {line}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
