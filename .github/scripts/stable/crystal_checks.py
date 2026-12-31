"""Independent checks of the CIF, decomposition and two kinds of rebuild.

Only the objects returned to a user enter here. In particular no routine for
symmetry, bonding, matching or graph traversal comes from PORMAKE.
"""

import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import networkx as nx
import numpy as np
from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.io.cif import CifBlock, CifParser, str2float
from scipy.spatial import cKDTree

# Fractional and Cartesian distances may round either way at an inclusive limit.
LENGTH_ROUNDOFF = 1e-12


class Difference(Exception):
    """An answer disagrees with the file or with another answer."""


def require(ok, reason):
    """Keep checking even when Python assertions are switched off."""
    if not ok:
        raise Difference(reason)


def _orbit(positions, cell, tolerance):
    """Count symmetry copies of one site once, averaging roundoff at a face."""
    graph = nx.Graph()
    graph.add_nodes_from(range(len(positions)))
    delta = positions[:, None] - positions
    delta -= np.rint(delta)
    near = np.linalg.norm(delta @ cell, axis=2) < tolerance
    graph.add_edges_from(zip(*np.where(np.triu(near, 1)), strict=True))
    for group in nx.connected_components(graph):
        i = next(iter(group))
        yield positions[i] - delta[i, list(group)].mean(axis=0)


def _cif_text(path: Path) -> str:
    """Keep a pasted data_ line inside its semicolon-delimited text field.

    Pymatgen splits blocks before reading fields. Join lines inside affected
    fields as its tokenizer does, keeping both delimiters in column one.
    Reject broken delimiters instead of hiding the rest of the file.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"(?m)^;", text)
    if len(parts) % 2 == 0:
        raise ValueError("unterminated CIF text field")
    for i in range(1, len(parts), 2):
        after = parts[i + 1]
        if after and not after[0].isspace():
            raise ValueError("invalid closing delimiter in CIF text field")
        if "data_" in parts[i]:
            parts[i] = parts[i].removesuffix("\n").replace("\n", " ") + "\n"
    return ";".join(parts)


def _check_loops(text: str) -> None:
    """Reject partial rows before older pymatgen versions can drop them.

    The CIF tokenizer keeps unquoted words in slot zero. A quoted tag
    or a whole text field is one value, even if it contains a loop.
    """
    tokens = CifBlock._process_string(text)
    while tokens:
        if tokens.popleft()[0].lower() != "loop_":
            continue
        width = 0
        while tokens and tokens[0][0].startswith("_"):
            tokens.popleft()
            width += 1
        size = 0
        while tokens and not tokens[0][0].lower().startswith(
            ("_", "loop_", "data_")
        ):
            tokens.popleft()
            size += 1
        if not width or not size or size % width:
            raise ValueError("incomplete CIF loop")


def read_sites(path: Path):
    """Use pymatgen's CIF reader before it combines disordered sites.

    Count rows separately even if two alternative elements share a position.
    Keep fractional coordinates as written, without snapping to thirds.
    """
    text = _cif_text(path)
    _check_loops(text)
    parser = CifParser.from_str(text, frac_tolerance=0)
    for name, data in parser.as_dict().items():
        if "_atom_site_fract_x" in data:
            block = CifBlock(data, [], name)
            break
    else:
        raise ValueError("no CIF block with fractional coordinates")
    lattice = parser.get_lattice(block)
    operations = parser.get_symops(block)
    columns = [data[f"_atom_site_fract_{a}"] for a in "xyz"]
    symbols = data.get("_atom_site_type_symbol") or data["_atom_site_label"]
    labels = data.get("_atom_site_label") or [
        f"{symbol}{n + 1}" for n, symbol in enumerate(symbols)
    ]
    occupancy = data.get("_atom_site_occupancy", ["1"] * len(labels))
    flags = data.get("_atom_site_calc_flag", [""] * len(labels))
    sites, skipped = [], Counter()
    for label, symbol, share, flag, *xyz in zip(
        labels, symbols, occupancy, flags, *columns, strict=True
    ):
        fraction = 1 if share in ("?", ".") else str2float(share)
        if fraction <= 0 or flag.lower() == "dum" or set(xyz) & {"?", "."}:
            skipped[label, ""] += 1
            continue
        element = Element(symbol[:2] if symbol[1:2].islower() else symbol[0])
        coords = list(map(str2float, xyz))
        positions = np.array([op.operate(coords) for op in operations])
        if len(positions) > 1:
            positions = _orbit(positions, lattice.matrix, 0.1)
        sites.extend((label, element.symbol, x) for x in positions)
    return lattice, sites, skipped, data


def _match(expected, actual, cell, tolerance):
    """Match each atom to a periodic position, preserving multiplicity."""
    names, points = zip(*expected, strict=True)
    identifiers = {key: i for i, key in enumerate(dict.fromkeys(names))}
    labels, places = zip(*actual, strict=True)
    require(set(labels) <= identifiers.keys(), "wrong element or label")
    tree = cKDTree(
        np.c_[
            np.mod(points, 1).clip(max=1 - 1e-15),
            [identifiers[k] for k in names],
        ],
        boxsize=[1, 1, 1, 0],
    )
    _, indices = tree.query(
        np.c_[np.mod(places, 1), [identifiers[k] for k in labels]]
    )
    require(len(set(indices)) == len(indices), "atom used twice")
    require(
        all(names[i] == key for i, key in zip(indices, labels, strict=True)),
        "wrong element or label at site",
    )
    delta = np.array(places) - np.array(points)[indices]
    errors = np.linalg.norm((delta - np.rint(delta)) @ cell, axis=1)
    worst = np.argmax(errors)
    require(
        errors[worst] <= tolerance,
        f"moved atom {labels[worst]} by {errors[worst]:.5g} Å",
    )
    return indices


def _is_metal(symbol):
    """Count Sb and Te, whose lone pair makes some of their bonds long.

    In YAQKEI the sixth donor of Sb is 2.54 Å away, the radii add up to
    2.05 Å.
    """
    return Element(symbol).is_metal or symbol in ("Sb", "Te")


def _crowded(near, symbols, radii, missing):
    """Find overcoordinated sites and pairs of overlapping water molecules.

    The hydrogens of two alternative groups can share one carbon. It then
    has a fifth neighbor: S at 1.98 Å in 19170N2, Cl at 2.01 Å in 20441N3.
    A fluorine has a second one beside phosphorus, another F at 1.30 Å in
    GIWCOF. So allow 0.3 Å more than the radii, except for metals. In
    OPAHIY two positions of dimethylformamide share O and N, which then has
    six carbon atoms, and none of these is too close to another.

    Oxygen can bind several metal ions, but four nonmetal neighbors
    require alternatives. Even three are too many when two intact
    waters would have to share an O–O bond. Require a complete water
    in place of the missing one. Elsewhere, crowding at oxygen can
    explain a competing oxygen or hydrogen, never a missing backbone.
    """
    most = {"C": 4, "N": 4, "F": 1}
    hydrogens = defaultdict(set)
    oxygen_pairs = []
    around = defaultdict(set)
    for i, j, _, length in near:
        metal = _is_metal(symbols[j])
        if symbols[i] == "O":
            if metal:
                continue
            if symbols[j] == "H" and length < radii[i] + radii[j] + 0.12:
                hydrogens[i].add(j)
            if symbols[j] == "O" and length < radii[i] + radii[j] + 0.12:
                oxygen_pairs.append((i, j))
        margin = 0 if metal else 0.3
        if (symbols[i] in most or symbols[i] == "O") and (
            length < radii[i] + radii[j] + margin
        ):
            around[i].add(j)
    crowded = [
        i
        for i, found in around.items()
        if symbols[i] in most and len(found) > most[symbols[i]]
    ]
    evidence = {j for i in crowded for j in (i, *around[i])}
    return evidence, _oxygen_alternatives(
        around, hydrogens, oxygen_pairs, symbols, missing
    )


def _oxygen_alternatives(around, hydrogens, oxygen_pairs, symbols, missing):
    """Identify omitted O and H sites supported by the retained arrangement."""
    evidence = set()
    for i, neighbors in around.items():
        if symbols[i] != "O" or i in missing or len(neighbors) < 4:
            continue
        kept = neighbors - missing
        if len(kept) < 2:
            continue
        if len(hydrogens[i]) < 2:
            evidence.update(
                j
                for j in neighbors & missing
                if symbols[j] == "O" and len(hydrogens[j]) < 2
            )
        # A split hydroxyl needs competing heavy sites as well. Adjacent
        # waters do not justify stripping a hydrogen from a retained water.
        heavy = {j for j in neighbors if symbols[j] not in ("H", "O")}
        if hydrogens[i] & kept and heavy & kept and heavy & missing:
            evidence.update(hydrogens[i] & missing)
    for i, j in oxygen_pairs:
        first, second = hydrogens[i], hydrogens[j]
        if (
            len(first) == len(second) == 2
            and {i, *first} <= missing
            and missing.isdisjoint({j, *second})
        ):
            evidence.update((i, *first))
    return evidence


def _closest(one, other, total):
    """Return the length below which two atoms cannot both be there.

    Multiple bonds between C, N and O are as short as 80% of the radii.
    The bond in dioxygen has 1.21 Å, though. In OLANIA two positions of a
    carboxylate oxygen are 1.08 Å apart. Two atoms of any other element
    have no multiple bond. In DACSEI two positions of Se are 1.95 Å
    apart, while a Se-Se bond has 2.3 Å.
    """
    if one != other:
        return 0.8 * total
    return {"H": 1.2, "C": 0.8 * total, "N": 0.8 * total, "O": 1.1}.get(
        one, 0.9 * total
    )


def _alternatives(structure, symbols, missing):
    """Find clashes and competing partners of H, even when H was kept.

    Two hydrogens on alternative groups can be just 1.17 Å apart
    (ASANAL). In AQEGUY a hydrogen is 0.84 Å from O and 0.97 Å from C.
    A hydrogen belongs to the nearest other atom even if that is 1.25 Å
    away (21192N2). The next atom but one is at least 1.7 Å away. In
    XILDUT a hydroxyl hydrogen is 1.41 Å from C24 and 1.85 Å from C37,
    which was left out, so it belongs to that position of methanol.
    """
    graph = nx.Graph()
    graph.add_nodes_from(missing)
    owners = defaultdict(list)
    nearest = {}
    radii = np.array([CovalentRadius.radius[s] for s in symbols])
    lists = structure.get_neighbor_list(2 * max(radii) + 0.3)
    near = [pair for pair in zip(*lists, strict=True) if pair[0] != pair[1]]
    evidence, alternatives = _crowded(near, symbols, radii, missing)
    for i, j, _, length in near:
        total = radii[i] + radii[j]
        if length < _closest(symbols[i], symbols[j], total):
            evidence.add(i)
        if length < total + 0.12 and i in missing and j in missing:
            graph.add_edge(i, j)
        if symbols[i] == "H" != symbols[j]:
            nearest[i] = min(nearest.get(i, (1.4, i)), (length, j))
            limit = total + 0.12
            if not _is_metal(symbols[j]):
                limit = max(limit, 1.5)
            if length < limit:
                owners[i].append(j)
    for h, (_, owner) in nearest.items():
        if h in missing and owner in missing:
            graph.add_edge(h, owner)
    for h, neighbors in owners.items():
        if len(neighbors) > 1:
            evidence.update([h, *neighbors])
    # A missing water explains just its own three atoms. In particular,
    # it cannot account for a missing metal coordinated to its oxygen.
    graph.remove_nodes_from(alternatives)
    return graph, evidence


def _omissions(lattice, sites, data, kept):
    """Look for evidence of disorder in each omitted group in the file.

    A carbon and its hydrogens can be omitted together. Join just the
    omitted sites along possible bonds. At least one must be partial,
    too close to another site, or involved in a clash over a hydrogen.
    At 80% of the sum of the radii we include the O-O alternatives at
    1.05 Å in AQEGUY but keep the N-O bonds in a nitrate.
    """
    missing = set(range(len(sites))) - set(kept)
    if not missing:
        return
    labels, symbols, positions = zip(*sites, strict=True)
    partial = {
        label
        for label, share in zip(
            data.get("_atom_site_label", []),
            data.get("_atom_site_occupancy", []),
            strict=False,
        )
        if share not in ("?", ".") and str2float(share) < 1
    }
    structure = Structure(lattice, symbols, positions)
    graph, evidence = _alternatives(structure, symbols, missing)
    evidence.update(i for i in missing if labels[i] in partial)
    for group in nx.connected_components(graph):
        require(
            group & evidence, f"unsupported omission of {labels[min(group)]}"
        )


def _molecule(crystal, item):
    """Every connected copy of a guest or counterion must be finite."""
    chosen = set(item.atoms)
    edges = []
    for (i, j), step in pairs(crystal):
        if i in chosen or j in chosen:
            require(i in chosen and j in chosen, "bond leaves a molecule")
            edges.append(bond(i, j, step))
    require(
        _periodicity(chosen, edges, connected=False) == 0,
        f"periodic {item.kind} reported as a molecule",
    )


def source(path, parts):
    """Account for each input atom, including ions, guests and omitted sites."""
    lattice, sites, left, data = read_sites(path)
    c = parts.crystal
    require(
        np.allclose(
            lattice.parameters, c.atoms.cell.cellpar(), atol=1e-6, rtol=0
        ),
        "different input cell",
    )
    names = list(zip(c.labels, c.atoms.symbols, strict=True))
    index = _match(
        [((label, element), pos) for label, element, pos in sites],
        list(zip(names, c.atoms.get_scaled_positions(wrap=False), strict=True)),
        lattice.matrix,
        1e-4,
    )
    left.update((label, symbol) for label, symbol, _ in sites)
    left.subtract(names)
    omitted = Counter()
    for entry in parts.set_aside:
        require(
            entry.reason.strip() and entry.count > 0, "unexplained omission"
        )
        omitted[entry.label, entry.symbol] += entry.count
    require(
        left == omitted,
        f"unaccounted sites {list((left - omitted).items())[:3]}",
    )
    _omissions(lattice, sites, data, index)
    counted = []
    for item in parts.contents:
        if item.kind != "left out":
            formula = Composition(item.formula) * item.count
            elements = Counter(names[i][1] for i in item.atoms)
            require(formula.as_dict() == elements, f"wrong {item.kind} formula")
        if item.kind in ("framework", "guest", "ion"):
            counted.extend(item.atoms)
        if item.kind in ("guest", "ion"):
            _molecule(c, item)
    require(sorted(counted) == list(range(len(names))), "inventory differs")
    positions = np.array([sites[i][2] for i in index])
    # Keep the cell images to which the reported bonds refer.
    raw = c.atoms.get_scaled_positions(wrap=False)
    positions += np.rint(raw - positions)
    return Structure(lattice, list(c.atoms.symbols), positions)


def bond(i, j, image):
    """Represent either direction of a bond by the same endpoints and image."""
    return min((i, j, *image), (j, i, *(-int(x) for x in image)))


def pairs(answer):
    """Yield atom indices and lattice translations in the reported order."""
    return zip(answer.bonds.tolist(), answer.bond_images.tolist(), strict=True)


_DONORS = {"N", "O", "F", "S", "Cl", "Br", "I", "Se"}


def _donors(actual, symbols):
    """Index bonded donors by their atom and exact lattice image."""
    adjacent = defaultdict(set)
    for i, j, *image in actual:
        if symbols[j] in _DONORS:
            adjacent[i].add((j, *image))
        if symbols[i] in _DONORS:
            adjacent[j].add((i, *np.negative(image)))
    return adjacent


def _chelated(adjacent, i, j, step):
    """Two common donors screen, for example, P from Pr in GAJZAU."""
    other = {(k, *(image + step)) for k, *image in adjacent[j]}
    return len(adjacent[i] & other) >= 2


def _bridging_carboxylate(near, bound, degree, symbols, metal, carbon, step):
    """Test for a complete M–O–C(–C)–O–M bridge through two metal images.

    The carbon must have three short reported bonds in a trigonal plane.
    In the experimental bridges of HKUST-1, MIL-47-V and MOF-801 the
    C–O distances are 1.22–1.28 Å. The carbon is within 0.02 Å of the
    plane. Allow some distortion while excluding single C–O bonds.
    """
    if degree[carbon] != 3:
        return False
    if sorted(symbols[i] for i, *_ in near[carbon]) != ["C", "O", "O"]:
        return False
    vectors = list(near[carbon].values())
    a, b, c = vectors
    if max(a @ b, b @ c, c @ a) >= -1e-12:
        return False
    normal = np.cross(a - c, b - c)
    if abs(c @ normal) > (0.08 + LENGTH_ROUNDOFF) * np.linalg.norm(normal):
        return False
    ends = set()
    screened = False
    for (i, *image), vector in near[carbon].items():
        if symbols[i] == "C":
            if np.linalg.norm(vector) < 1.35 - LENGTH_ROUNDOFF:
                return False
            continue
        if (
            len(near[i]) != 1
            or not 1.15 - LENGTH_ROUNDOFF
            <= np.linalg.norm(vector)
            <= 1.32 + LENGTH_ROUNDOFF
        ):
            return False
        if degree[i] != 2 or len(bound[i]) != 1:
            return False
        ((j, *shift),) = bound[i]
        site = step + image
        end = (j, *(site + shift))
        ends.add(end)
        if end == (metal, 0, 0, 0):
            screened = near[metal][i, *site] @ vector < -1e-12
    return screened and len(ends) == 2


def _carbon_diagonal(near, bound, degree, symbols, metal, carbon, step):
    """Recognize a donor between a metal and an already substituted carbon.

    Every edge must be short and reported. Require an obtuse M–donor–C
    angle, so a donor beside the M–C segment cannot excuse a missing bond.
    For three substituents require an O–C–C–O chelate or a carboxylate bridge.
    """

    def between(c, offset):
        """Identify shared donors by atom and image in the metal's cell."""
        shared = set()
        for (j, *image), vector in near[c].items():
            site = (j, *(offset + image))
            if (
                symbols[j] in _DONORS
                and site in near[metal]
                and near[metal][site] @ vector < 0
            ):
                shared.add(site)
        return shared

    def oxygens(c, offset):
        """Find the intervening oxygen on a carbon with two carbon neighbors."""
        if sorted(symbols[i] for i, *_ in near[c]) != ["C", "C", "O"]:
            return set()
        return {site for site in between(c, offset) if symbols[site[0]] == "O"}

    if len(near[carbon]) == 4:
        return bool(between(carbon, step))
    if _bridging_carboxylate(near, bound, degree, symbols, metal, carbon, step):
        return True
    first = oxygens(carbon, step)
    return bool(first) and any(
        oxygens(c, step + image) - first
        for c, *image in near[carbon]
        if symbols[c] == "C"
    )


def _axial_oxygens(symbols, xyz, cell, edges):
    """Find possible fifth donors closing Ge–C–C–C–O rings, as in FJ-19.

    He et al. (10.1021/ja906735v.s002) report 2.320(10) Å. Allow two
    standard uncertainties only with a trans oxygen and four short bonds.
    Follow the ring through the crystal, including the final image.
    """
    if "Ge" not in symbols:
        return set()
    short = defaultdict(list)
    degree = Counter()
    candidates = []
    for i, j, *step in edges:
        degree.update((i, j))
        if symbols[j] == "Ge":
            i, j, step = j, i, np.negative(step)
        vector = xyz[j] + step @ cell - xyz[i]
        length = np.linalg.norm(vector)
        radii = (
            CovalentRadius.radius[symbols[i]]
            + CovalentRadius.radius[symbols[j]]
        )
        if 0.60 * radii <= length < radii + 0.12:
            short[i].append((j, np.array(step), vector))
            short[j].append((i, np.negative(step), -vector))
        elif (
            symbols[i] == "Ge"
            and symbols[j] == "O"
            and radii + 0.45 < length <= 2.34 + LENGTH_ROUNDOFF
        ):
            candidates.append((i, j, step, vector / length))

    found = set()
    for ge, oxygen, offset, axis in candidates:
        shell = sorted(symbols[a] for a, _, _ in short[ge])
        if degree[ge] != 5 or shell != ["C", "O", "O", "O"]:
            continue
        if not any(
            vector @ axis
            <= np.cos(np.radians(171.8)) * np.linalg.norm(vector) + 1e-12
            for a, _, vector in short[ge]
            if symbols[a] == "O"
        ):
            continue
        if any(
            d == oxygen and np.array_equal(x + y + z + w, offset)
            for a, x, _ in short[ge]
            if symbols[a] == "C"
            for b, y, _ in short[a]
            if symbols[b] == "C"
            for c, z, _ in short[b]
            if symbols[c] == "C" and (c != a or np.any(y + z))
            for d, w, _ in short[c]
        ):
            found.add(bond(ge, oxygen, offset))
    return found


def _check_reported_lengths(structure, actual, symbols, metals, radii):
    """Reject a reported bond outside its geometric range in its own image."""
    axial = _axial_oxygens(
        symbols, structure.cart_coords, structure.lattice.matrix, actual
    )
    for i, j, *step in actual:
        distance = structure.get_distance(i, j, jimage=step)
        limit = radii[i] + radii[j] + (0.85 if metals[i] or metals[j] else 0.45)
        require(
            0 < distance <= limit + LENGTH_ROUNDOFF or (i, j, *step) in axial,
            f"surplus bond {symbols[i]}{i}-{symbols[j]}{j}, {distance:.3f} Å",
        )


def distances(structure, crystal):
    """Check unequivocal bonds, leaving the middle range undecided.

    Distances minus the Cordero radii in pymatgen, in Å, for the first 60
    development MOFs: 99% of 13,573 nonmetal bonds were below +0.11,
    with a maximum of +0.31. For 2,995 metal to nonmetal bonds these
    numbers were +0.52 and +0.58 (Ag-O in BEKYUM). Allow up to +0.45
    and +0.85 respectively before calling a bond impossible. Require a
    bond below +0.12 for nonmetals and +0.08 for metal donors. Distances
    alone cannot distinguish metal-metal bonds, carbon behind a chelating
    group or a donor on a saturated carbon, hydrides or H-H contacts. Hydrogen
    in a disordered group can be close to two carbons (BEGDEY). Require
    a bond to one of the close partners in such a case.
    """
    symbols = [s.specie.symbol for s in structure]
    radii = np.array([CovalentRadius.radius[s] for s in symbols])
    metals = np.array([_is_metal(s) for s in symbols])
    actual = Counter(bond(*ij, step) for ij, step in pairs(crystal))
    require(all(n == 1 for n in actual.values()), "duplicate bond")
    donors = _donors(actual, symbols)
    _check_reported_lengths(structure, actual, symbols, metals, radii)
    first, second, images, lengths = structure.get_neighbor_list(
        2 * radii.max() + 0.12
    )
    limits = (
        radii[first]
        + radii[second]
        + np.where(metals[first] | metals[second], 0.08, 0.12)
    )
    close = lengths < limits
    # Only strictly short edges can excuse a missing diagonal. Preserve
    # the ordinary distance obligations even at rounded boundaries.
    support = lengths < limits - LENGTH_ROUNDOFF
    near = defaultdict(dict)
    bound = defaultdict(set)
    degree = Counter(k for i, j, *_ in actual for k in (i, j))
    xyz = structure.cart_coords
    for k in np.flatnonzero(support & ~metals[second]):
        i, j = int(first[k]), int(second[k])
        step = images[k].astype(int)
        if bond(i, j, step) in actual:
            if (
                metals[i]
                and symbols[j] == "O"
                and lengths[k] + LENGTH_ROUNDOFF >= 0.60 * (radii[i] + radii[j])
            ):
                bound[j].add((i, *-step))
            near[i][j, *step] = (
                xyz[j] + step @ structure.lattice.matrix - xyz[i]
            )
    hydrogen = defaultdict(set)
    for k in np.flatnonzero(close):
        i, j = int(first[k]), int(second[k])
        if metals[i] and metals[j]:
            continue
        elements = {symbols[i], symbols[j]}
        if (metals[i] or metals[j]) and (
            "H" in elements or _chelated(donors, i, j, images[k])
        ):
            continue
        key = bond(i, j, images[k].astype(int))
        if key not in actual and "C" in elements and (metals[i] or metals[j]):
            m, c, step = (i, j, images[k]) if metals[i] else (j, i, -images[k])
            if _carbon_diagonal(near, bound, degree, symbols, m, c, step):
                continue
        if "H" in elements:
            if symbols[i] == "H" and symbols[j] != "H":
                hydrogen[i].add(key)
        else:
            require(
                key in actual,
                f"missing bond {symbols[i]}{i}-{symbols[j]}{j} "
                f"at {lengths[k]:.3f} Å",
            )
    for h, options in hydrogen.items():
        require(any(key in actual for key in options), f"missing bond at H{h}")


def framework_atoms(parts):
    """Return the indices of the frameworks in the cell of the file."""
    return [i for c in parts.contents if c.kind == "framework" for i in c.atoms]


def same_crystal(whole, chosen, reference, indices, tolerance):
    """Fold a cell onto another and compare all atoms and bonds with images.

    Rods can have shorter periods than the input cell. Each image of a
    primitive atom and of each of its bonds must occur equally often.
    """
    cell = reference.atoms.cell.array
    transform = whole.atoms.cell.array @ np.linalg.inv(cell)
    basis = np.rint(transform).astype(int)
    copies = abs(round(np.linalg.det(basis)))
    require(
        copies > 0 and np.allclose(transform, basis, atol=1e-6),
        "cells are not commensurate",
    )
    scaled = reference.atoms.positions[indices] @ np.linalg.inv(cell)
    xyz = whole.atoms.positions[chosen] @ np.linalg.inv(cell)
    tree = cKDTree((scaled % 1).clip(max=1 - 1e-15), boxsize=1)
    _, mapping = tree.query(xyz)
    require(
        Counter(mapping) == dict.fromkeys(range(len(indices)), copies),
        "missing or repeated framework atom",
    )
    moved = xyz - scaled[mapping]
    steps = np.rint(moved).astype(int)
    require(
        np.linalg.norm((moved - steps) @ cell, axis=1).max() < tolerance,
        "moved framework atom",
    )
    target = np.array(indices)[mapping]
    require(
        np.array_equal(
            whole.atoms.numbers[chosen], reference.atoms.numbers[target]
        ),
        "wrong element",
    )
    place = dict(zip(chosen, target.tolist(), strict=True))
    shifts = dict(zip(chosen, steps, strict=True))
    found = Counter()
    for (i, j), image in pairs(whole):
        if i in place or j in place:
            delta = shifts[j] - shifts[i] + image @ basis
            found[bond(place[i], place[j], delta)] += 1
    wanted = Counter()
    selected = set(indices)
    for (i, j), image in pairs(reference):
        if i in selected or j in selected:
            wanted[bond(i, j, image)] += copies
    require(found == wanted, "different framework bonds or images")


def _periodic(delta, periods):
    """Is delta an integer combination of the periods of two units?"""
    if not np.any(delta):
        return True
    if not periods:
        return False
    # Lattice membership by the gcd of the maximal minors, also for
    # intersecting rods with a redundant period.
    from itertools import combinations

    rank = np.linalg.matrix_rank(periods)

    def index(rows):
        """Return the gcd of minors of the given rank."""
        minors = [
            abs(round(np.linalg.det(np.array(group)[:, cols])))
            for group in combinations(rows, rank)
            for cols in combinations(range(3), rank)
        ]
        return np.gcd.reduce(minors)

    more = [*periods, delta]
    return np.linalg.matrix_rank(more) == rank and index(more) == index(periods)


def _joint(c, fragments, start, end, pair):
    """Trace a step of a net through its cut ends to one crystal bond."""
    f, a = start
    g, b = end
    left, right = fragments[f], fragments[g]
    p, q = left.ends[pair[0]], right.ends[pair[1]]
    require(p.bond == q.bond and p.side != q.side, "wrong connection in net")
    i, j = c.bonds[p.bond]
    step = c.bond_images[p.bond]
    if p.side:
        i, j, step = j, i, -step
    diff = np.array(a) + left.cell_of[i] + step - b - right.cell_of[j]
    require(
        _periodic(diff, left.lattice + right.lattice),
        f"wrong connection in net at bond {p.bond}, offset {diff}",
    )
    return p.bond


def _edges(c, network):
    """Compare every edge, through each intermediate linker, with the cuts."""
    fragments = network.part.fragments
    visited = list(network.vertices)
    used = Counter()
    for edge in network.edges:
        i, j = (network.vertices[n] for n in edge.ends)
        path = [
            (i, (0, 0, 0)),
            *((s.fragment, s.cell) for s in edge.steps),
            (j, edge.cell),
        ]
        visited.extend(s.fragment for s in edge.steps)
        for (start, end), group in zip(pairwise(path), edge.bonds, strict=True):
            require(group, "empty connection in net")
            for pair in group:
                used[_joint(c, fragments, start, end, pair)] += 1
    require(
        sorted(visited) == list(range(len(fragments))),
        "net omits or repeats units",
    )
    ends = Counter((e.bond, e.side) for f in fragments for e in f.ends)
    require(
        ends == Counter((b, s) for b in used for s in (0, 1))
        and all(n == 1 for n in used.values()),
        "missing or repeated net connection",
    )
    cells = np.array([edge.cell for edge in network.edges]).reshape(-1, 3)
    require(
        np.array_equal(network.images @ network.basis, cells),
        "wrong connection in net coordinates",
    )
    return set(used)


def _positions(c, fragment, member):
    """Locate the block's atoms and the midpoint of each cut in this copy."""
    cell = c.atoms.cell.array
    positions = c.atoms.positions
    actual = (
        positions[member.atoms]
        + np.array([fragment.cell_of[i] for i in member.atoms]) @ cell
    )
    groups = defaultdict(list)
    for point, end in zip(fragment.point_of, fragment.ends, strict=True):
        i, j = c.bonds[end.bond]
        mid = (positions[i] + positions[j] + c.bond_images[end.bond] @ cell) / 2
        offset = (
            fragment.cell_of[i]
            if not end.side
            else (fragment.cell_of[j] - c.bond_images[end.bond])
        )
        groups[point].append(mid + offset @ cell)
    require(sorted(member.points) == sorted(groups), "wrong connection points")
    targets = np.vstack(
        [actual, *(np.mean(groups[p], axis=0) for p in member.points)]
    )
    lattice = np.array(fragment.lattice).reshape(-1, 3) @ cell
    return targets, lattice


def _turn(parts, unit):
    """Fit the representative block and its periods to the crystal."""
    first = unit.members[0]
    net = parts.frameworks[first.part]
    fragment = net.network.part.fragments[first.fragment]
    target, lattice = _positions(net.crystal, fragment, first)
    atoms = unit.block.atoms
    before = np.vstack(
        (
            atoms.positions - atoms.positions.mean(axis=0),
            atoms.cell.array[atoms.pbc],
        )
    )
    after = np.vstack((target - target.mean(axis=0), lattice))
    # Force a proper rotation. For a planar block the last axis is free.
    u, _, vt = np.linalg.svd(before.T @ after)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    turn = u @ vt
    require(
        np.allclose(before @ turn, after, atol=1e-5, rtol=0),
        f"moved atom or point in {unit.name}",
    )
    return turn


def _block(c, fragment, unit, member, turn):
    """Match elements, internal bonds and anchors of a representative copy."""
    block = unit.block
    real = np.flatnonzero(block.atoms.numbers)
    points = np.flatnonzero(block.atoms.numbers == 0)
    require(
        sorted(member.atoms) == sorted(fragment.atoms)
        and np.array_equal(
            c.atoms.numbers[member.atoms], block.atoms.numbers[real]
        ),
        f"wrong atoms in {unit.name}",
    )
    atoms = dict(zip(real, member.atoms, strict=True))
    ends = dict(zip(points, member.points, strict=True))
    target, lattice = _positions(c, fragment, member)
    rotation = turn @ member.matrix
    delta = block.atoms.positions @ rotation - target
    if len(lattice):
        delta -= np.rint((delta - delta[0]) @ np.linalg.pinv(lattice)) @ lattice
    gap = np.linalg.norm(delta - delta.mean(axis=0), axis=1)
    require(
        np.all(gap <= np.where(block.atoms.numbers == 1, 1.0, 0.5) + 1e-6),
        f"moved {unit.name} atom or point by {max(gap):.4g} Å",
    )
    expected = Counter(
        (c.bonds[e.bond, e.side], p)
        for e, p in zip(fragment.ends, fragment.point_of, strict=True)
    )
    inner, cut = Counter(), Counter()
    inverse = np.linalg.inv(c.atoms.cell.array)
    for k, (a, b) in enumerate(block.bonds):
        if a in ends:
            a, b = b, a
        if b in ends:
            cut[atoms[a], ends[b]] += 1
        else:
            i, j = atoms[a], atoms[b]
            if len(lattice):
                vector = block.bond_vectors[k] @ rotation
                shift = vector + c.atoms.positions[i] - c.atoms.positions[j]
                image = np.rint(shift @ inverse).astype(int)
            else:
                image = np.subtract(fragment.cell_of[j], fragment.cell_of[i])
            inner[bond(i, j, image)] += 1
    require(expected == cut, f"wrong anchor bonds in {unit.name}")
    return inner


def decomposition(parts):
    """Check that the units and their net partition the framework exactly."""
    c = parts.net.crystal
    chosen = []
    turns = {unit: _turn(parts, unit) for unit in parts.units}
    members = []
    for net in parts.frameworks:
        network = net.network
        fragments = network.part.fragments
        indices = list(network.part.piece.cells)
        require(
            sorted(i for f in fragments for i in f.atoms) == sorted(indices),
            "missing or repeated atom in units",
        )
        chosen.extend(indices)
        cut = _edges(c, network)
        internal = Counter()
        for fragment, (unit, member) in zip(fragments, net.units, strict=True):
            members.append(member)
            internal.update(_block(c, fragment, unit, member, turns[unit]))
        selected = set(indices)
        expected = Counter(
            bond(i, j, c.bond_images[b])
            for b, (i, j) in enumerate(c.bonds)
            if i in selected and b not in cut
        )
        require(internal == expected, "different internal bonds")
    same_crystal(parts.crystal, framework_atoms(parts), c, chosen, 0.051)
    copies = len(framework_atoms(parts)) // len(chosen)
    require(
        Counter(members) == Counter(m for u in parts.units for m in u.members)
        and all(u.count == copies * len(u.members) for u in parts.units),
        "wrong number of copies",
    )
    return chosen


def _neighborhoods(answer, chosen):
    """Count elements and the elements bonded to each atom in one cell."""
    elements = list(answer.atoms.symbols)
    graph = nx.MultiGraph()
    graph.add_nodes_from(chosen)
    for i, j in answer.bonds:
        if i in graph or j in graph:
            require(i in graph and j in graph, "bond leaves the framework")
            graph.add_edge(i, j)
    return Counter(
        (
            elements[i],
            tuple(
                sorted(
                    elements[j]
                    for j in graph[i]
                    for _ in range(len(graph[i][j]) * (1 + (i == j)))
                )
            ),
        )
        for i in graph
    )


def _totals(neighbors, scale):
    """Count atoms and directed bonds per common number of atoms."""
    elements, edges = Counter(), Counter()
    for (symbol, around), count in neighbors.items():
        elements[symbol] += scale * count
        for partner in around:
            edges[tuple(sorted((symbol, partner)))] += scale * count
    return elements, edges


def _periodicity(chosen, edges, connected=True):
    """Find the dimension of the lattice generated by walks between copies."""
    graph = nx.Graph()
    graph.add_nodes_from(chosen)
    for i, j, *image in edges:
        graph.add_edge(i, j, start=i, image=np.array(image))
    offset = {}
    for group in nx.connected_components(graph):
        require(not connected or not offset, "disconnected framework")
        root = next(iter(group))
        offset[root] = np.zeros(3, dtype=int)
        for i, j in nx.bfs_edges(graph, root):
            edge = graph[i][j]
            sign = 1 if edge["start"] == i else -1
            offset[j] = offset[i] + sign * edge["image"]
    cycles = [offset[i] + image - offset[j] for i, j, *image in edges]
    return np.linalg.matrix_rank(cycles) if cycles else 0


def _warned_change(before, after, metals, named, counted):
    """Allow a donor for carbon at a named metal, and bonds named in pairs.

    Only pairs in ``counted`` may give an atom more or fewer neighbors.
    """
    atom, old = before
    symbol, new = after
    if atom != symbol:
        return False
    lost = Counter(old) - Counter(new)
    gained = Counter(new) - Counter(old)
    pairs = {frozenset((atom, other)) for other in (*lost, *gained)}
    if pairs <= named | counted and (len(old) == len(new) or pairs & counted):
        return True
    if atom in metals:
        return len(old) == len(new) and set(gained) <= {"C"}
    if atom == "C":
        return not lost and set(gained) <= metals
    return not gained and set(lost) <= metals


def _neighbors_match(before, after, *allowed):
    """Pair all changed neighborhoods with allowed replacements.

    Several different donor environments may become the same environment.
    Match the counts in a common number of formula units by a flow.
    """
    if before == after:
        return True
    if not any(allowed):
        return False
    graph = nx.DiGraph()
    old, new = before - after, after - before
    for a, count in old.items():
        graph.add_edge("start", (0, a), capacity=count)
        for b in new:
            if _warned_change(a, b, *allowed):
                graph.add_edge((0, a), (1, b), capacity=count)
    for b, count in new.items():
        graph.add_edge((1, b), "end", capacity=count)
    return nx.maximum_flow_value(graph, "start", "end") == old.total()


def by_type(built, net, warnings, edges=None):
    """Compare a single net per chemical formula, allowing a new cell.

    The by-type builder can turn asymmetric blocks or exchange arms, so
    the atom numbers and the order of the neighbors need not agree.
    """
    chosen = net.network.part.piece.cells
    expected = _neighborhoods(net.crystal, chosen)
    actual = _neighborhoods(built, range(len(built.atoms)))
    before, old = _totals(expected, len(built.atoms))
    after, new = _totals(actual, len(chosen))
    require(len(built.atoms) and before == after, "different composition")
    if edges is not None:
        require(
            _periodicity(range(len(built.atoms)), edges) == net.network.rank,
            "by-type bonds have a different periodicity",
        )
    metals = {
        symbol
        for text in warnings
        for names in re.findall(r"\bjoin ([A-Za-z, ]+) to carbon atoms", text)
        for symbol in names.split(", ")
        if symbol in before and _is_metal(symbol)
    }
    # "8 Ag-N (formerly Ag-C)" tells which bonds to look at, in both directions.
    named, counted = (
        {
            frozenset(pair.split("-"))
            for text in warnings
            if words in text
            for pair in re.findall(r"\b[A-Z][a-z]?-[A-Z][a-z]?\b", text)
        }
        for words in ("changes in bond partners", "number of bonds changes")
    )
    changes = [f"{a}-{b}" for a, b in sorted(new - old)]
    missing = [f"{a}-{b}" for a, b in sorted(old - new)]
    require(
        (counted or old.total() == new.total())
        and _neighbors_match(
            Counter({k: n * len(built.atoms) for k, n in expected.items()}),
            Counter({k: n * len(chosen) for k, n in actual.items()}),
            metals if old != new else set(),
            named,
            counted,
        ),
        f"different bonded neighbors, surplus bonds {changes}, fewer {missing}",
    )


def _written_bonds(data, sites, mapping, fractional):
    """Decode the P1 bond loop, even when the build leaves images implicit."""
    index = {sites[k][0]: i for i, k in enumerate(mapping)}
    require(len(index) == len(mapping), "repeated label in written CIF")
    shifts = np.rint([sites[k][2] for k in mapping] - fractional).astype(int)
    fields = ("atom_site_label_1", "atom_site_label_2", "site_symmetry_2")
    columns = [data["_geom_bond_" + name] for name in fields]
    edges = []
    for first, second, symmetry in zip(*columns, strict=True):
        i, j = index[first], index[second]
        code = "555" if symmetry == "." else symmetry.removeprefix("1_")
        image = np.array(list(code), dtype=int) - 5
        edges.append(bond(i, j, image + shifts[j] - shifts[i]))
    require(len(edges) == len(set(edges)), "repeated bond in written CIF")
    return edges


def _clashes(atoms):
    """Collect even bonded contacts and contacts with periodic images."""
    symbols = list(atoms.symbols)
    structure = Structure(
        atoms.cell.array, symbols, atoms.get_scaled_positions(wrap=False)
    )
    close = defaultdict(list)
    for i, j, image, d in zip(
        *structure.get_neighbor_list(0.6, exclude_self=False), strict=True
    ):
        if i != j or np.any(image):
            close[tuple(sorted((symbols[i], symbols[j])))].append(d)
    return close


def _overlaps(atoms, warnings, parts, net):
    """Inherit only contacts already as close in a disordered crystal."""
    if any(
        word in text.lower()
        for text in warnings
        for word in ("overlap", "too close", "on top of each other")
    ):
        return
    clashes = _clashes(atoms)
    if not clashes:
        return
    known = {}
    copies = 1
    if parts and any("disorder" in text.lower() for text in parts.warnings):
        if net is None:
            original = parts.crystal.atoms[framework_atoms(parts)]
        else:
            original = net.crystal.atoms[list(net.network.part.piece.cells)]
        known = _clashes(original)
        copies = Fraction(len(atoms), len(original))
    for pair, distances in clashes.items():
        old = sorted(known.get(pair, []) * copies.numerator)
        new = sorted(distances * copies.denominator)
        require(
            len(new) <= len(old)
            and np.all(np.array(old[: len(new)]) <= np.array(new) + 1e-4),
            f"{'-'.join(pair)} atoms overlap at {new[0]:.4f} Å",
        )


def _length_warning(pair, distance, short, warnings):
    """A warning must cover this element pair or this range of long bonds."""
    for text in warnings:
        match = re.search(r"unusual length: (\w+-\w+) measures ([\d.]+)", text)
        if match and sorted(match[1].split("-")) == pair:
            limit = float(match[2])
            if (
                distance >= limit - 0.006
                if short
                else distance <= limit + 0.006
            ):
                return True
        match = re.search(
            r"bonds between building blocks .* longer than ([\d.]+) "
            r"angstrom; the longest is ([\d.]+)",
            text,
        )
        if (
            match
            and not short
            and float(match[1]) < distance <= float(match[2]) + 0.006
        ):
            return True
    return False


def _lengths(atoms, edges, warnings):
    """Check every bond in the image actually written, including internal ones.

    Use the long limits from the file check. Even a short metal oxo
    bond can be 0.67 times the radius sum, so allow down to 0.60.
    """
    positions, cell = atoms.positions, atoms.cell.array
    symbols = list(atoms.symbols)
    axial = _axial_oxygens(symbols, positions, cell, edges)
    for i, j, *image in edges:
        distance = np.linalg.norm(positions[j] + image @ cell - positions[i])
        pair = sorted((symbols[i], symbols[j]))
        radius = sum(CovalentRadius.radius[s] for s in pair)
        margin = 0.85 if any(_is_metal(s) for s in pair) else 0.45
        short = distance < 0.60 * radius
        require(
            (not short and distance <= radius + margin + LENGTH_ROUNDOFF)
            or (i, j, *image) in axial
            or _length_warning(pair, distance, short, warnings),
            f"impossible bond length {symbols[i]}{i}-{symbols[j]}{j} "
            f"at {list(map(int, image))}, {distance:.3f} Å",
        )


def check_output(built, path, warnings, parts=None, net=None):
    """Check the geometry and CIF at its precision and return imaged bonds."""
    atoms = built.atoms
    cell = atoms.cell.array
    require(
        np.isfinite(cell).all()
        and np.linalg.det(cell) > 0
        and np.isfinite(atoms.positions).all()
        and np.isfinite(atoms.get_initial_charges()).all(),
        "invalid cell, coordinates or charges",
    )
    fractional = atoms.positions @ np.linalg.inv(cell)
    _overlaps(atoms, warnings, parts, net)
    built.write_cif(path)
    lattice, sites, skipped, data = read_sites(path)
    require(
        np.allclose(
            lattice.parameters, Lattice(cell).parameters, rtol=0, atol=0.000501
        ),
        "written CIF cell differs",
    )
    require(
        not skipped and len(sites) == len(atoms),
        "written CIF atom count differs",
    )
    mapping = _match(
        [(symbol, pos) for _, symbol, pos in sites],
        list(zip(atoms.symbols, fractional, strict=True)),
        np.eye(3),
        9e-6,
    )
    written = _written_bonds(data, sites, mapping, fractional)
    if built.bond_images is not None:
        expected = Counter(bond(*ij, img) for ij, img in pairs(built))
        require(Counter(written) == expected, "written CIF has different bonds")
    else:
        require(
            Counter((i, j) for i, j, *_ in written)
            == Counter(tuple(sorted(ij)) for ij in built.bonds),
            "written CIF has different endpoints",
        )
    _lengths(atoms, written, warnings)
    return written
