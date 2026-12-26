"""Frameworks with missing linkers and clusters, compared with whole ones."""

import logging
from collections import Counter

import networkx as nx
import numpy as np
import pytest
from ase.data import covalent_radii
from ase.formula import Formula

import pormake as pm
from pormake.assembly.contacts import CLASH_FRACTION

#: Length of the cell of UiO-66, COD 4512072 at 100 K.
UIO66 = 20.747
#: Blocks of UiO-66 without connection points, as part of the framework.
CLUSTER, LINKER = Formula("Zr6O32H4C12"), Formula("C6H4")
CARBOXYLIC_ACIDS = "E_carboxylic_acid_pair"


@pytest.fixture(autouse=True)
def no_warnings(caplog, monkeypatch):
    """Let every build of these tests be one without a warning."""
    monkeypatch.setattr(logging.getLogger("pormake"), "propagate", True)
    caplog.set_level(logging.WARNING, logger="pormake")
    yield
    assert [r.getMessage() for r in caplog.get_records("call")] == []


@pytest.fixture(scope="module")
def uio66(database):
    """Return the net of UiO-66 and its blocks by slot."""
    fcu = database.get_topo("fcu")
    return fcu, pm.Builder().make_bbs_by_type(
        fcu, {0: database.get_bb("N419")}, {(0, 0): database.get_bb("E14")}
    )


def half(linker, name, close=True):
    """Return a cap: the piece of a linker at its first connection point.

    If the linker is in one piece, a hydrogen atom closes the other end, or
    nothing does.
    """
    first, second = linker.connection_point_indices
    atoms, bonds = linker.atoms.copy(), linker.bonds
    anchor = linker.attached_atoms[1]
    graph = nx.Graph(bonds.tolist())
    if not close:
        graph.remove_node(second)
    elif nx.has_path(graph, first, second):
        out = atoms.positions[second] - atoms.positions[anchor]
        atoms.symbols[second] = "H"
        atoms.positions[second] = atoms.positions[anchor] + 1.08 * (
            out / np.linalg.norm(out)
        )
    kept = sorted(nx.node_connected_component(graph, first))
    number = {atom: k for k, atom in enumerate(kept)}
    return pm.BuildingBlock.from_atoms(
        atoms[kept],
        name,
        [
            (number[i], number[j])
            for i, j in bonds.tolist()
            if i in number and j in number
        ],
    )


def pieces_and_rank(framework):
    """Return the formula and the periodicity of everything that is bonded."""
    graph = nx.MultiGraph()
    graph.add_nodes_from(range(len(framework.atoms)))
    for (i, j), image in zip(
        framework.bonds.tolist(), framework.bond_images, strict=True
    ):
        graph.add_edge(i, j, start=i, image=np.array(image))
    pieces = []
    for piece in nx.connected_components(graph):
        root = next(iter(piece))
        place = {root: np.zeros(3, dtype=int)}
        for i, j in nx.bfs_edges(graph, root):
            [step, *_] = graph[i][j].values()
            sign = 1 if step["start"] == i else -1
            place[j] = place[i] + sign * step["image"]
        around = [
            place[d["start"]] + d["image"] - place[j if d["start"] == i else i]
            for i, j, d in graph.subgraph(piece).edges(data=True)
        ]
        formula = framework.atoms[sorted(piece)].symbols.formula
        pieces.append((formula, np.linalg.matrix_rank(np.array(around))))
    return pieces


def check(framework, whole, touched, formula):
    """Check a framework with defects against the one without any.

    ``touched`` are the slots whose blocks are missing. Everything else is where
    it was, and all bonds between the atoms that are left are the same.
    """
    np.testing.assert_allclose(
        framework.atoms.cell[:], whole.atoms.cell[:], atol=1e-6
    )
    for slot, (own, other) in enumerate(
        zip(
            framework.info["located_bbs"],
            whole.info["located_bbs"],
            strict=True,
        )
    ):
        if other is None:
            assert own is None
            continue
        np.testing.assert_allclose(
            own.connection_points, other.connection_points, atol=1e-6
        )
        if slot not in touched:
            np.testing.assert_allclose(
                own.atoms.positions, other.atoms.positions, atol=1e-6
            )
    assert kept_bonds(framework, touched) == kept_bonds(whole, touched)

    atoms, bonds = framework.atoms, framework.bonds
    assert atoms.symbols.formula.count() == formula.count()
    steps = (
        atoms.positions[bonds[:, 1]]
        - atoms.positions[bonds[:, 0]]
        + framework.bond_images @ atoms.cell[:]
    )
    radii = covalent_radii[atoms.numbers][bonds].sum(axis=1)
    lengths = np.linalg.norm(steps, axis=1)
    assert (lengths / radii).max() < 1.2
    assert framework.info["min_contact"] >= CLASH_FRACTION
    # No atom has lost a neighbor.
    n_bonds = np.bincount(bonds.ravel(), minlength=len(atoms))
    assert set(n_bonds[atoms.symbols == "C"]) <= {3}
    assert set(n_bonds[atoms.symbols == "H"]) == {1}


def kept_bonds(framework, touched):
    """Return the bonds between slots that are not touched, in any order."""
    owners, numbers = [], []
    for slot, bb in enumerate(framework.info["located_bbs"]):
        n = 0 if bb is None else np.count_nonzero(bb.atoms.numbers)
        owners += [slot] * n
        numbers += range(n)
    return Counter(
        ((owners[i], numbers[i]), (owners[j], numbers[j]), kind, tuple(image))
        for (i, j), kind, image in zip(
            framework.bonds.tolist(),
            framework.bond_types,
            framework.bond_images.tolist(),
            strict=True,
        )
        if not {owners[i], owners[j]} & touched
    )


def total(*parts):
    """Return the sum of formulas, each with how often it occurs."""
    counts = Counter()
    for formula, n in parts:
        for symbol, k in formula.count().items():
            counts[symbol] += n * k
    return Formula.from_dict({s: n for s, n in counts.items() if n})


def beside(net, node):
    return {neighbor.index for neighbor in net.neighbor_list[node]}


def build(builder, net, bbs):
    """Build without wrapping, so that positions can be compared."""
    return builder.build(net, bbs, wrap=False)


def test_uio66_without_some_linkers(uio66, builder):
    """Formate takes the place of terephthalate, at 1.08 for C-H."""
    fcu, bbs = uio66
    whole = build(builder, fcu, bbs)
    slots = {4, 9, 20}
    framework = build(builder, fcu, pm.remove_linkers(fcu, bbs, slots))
    formula = total((CLUSTER, 4), (LINKER, 21), (Formula("H"), 6))
    check(framework, whole, slots, formula)
    assert framework.atoms.cell.lengths() == pytest.approx(UIO66, rel=3e-3)
    assert pieces_and_rank(framework) == [(formula, 3)]


@pytest.mark.parametrize("cap", ["formate", "benzoate"])
def test_uio66_without_a_cluster(database, uio66, builder, cap):
    """The arrangement with the net reo in small regions of UiO-66(Hf).

    Cliffe et al., Nat. Commun. 2014, 5, 4176: one of four clusters and its
    12 linkers are missing, and the cell of the others is primitive, of the
    same length. Each of the three clusters that are left has 8 linkers.
    """
    fcu, bbs = uio66
    whole = build(builder, fcu, bbs)
    block, atoms = "H", Formula("H")
    if cap == "benzoate":
        block, atoms = half(database.get_bb("E14"), "phenyl"), Formula("C6H5")
    framework = build(builder, fcu, pm.remove_nodes(fcu, bbs, 0, block))
    check(
        framework,
        whole,
        {0} | beside(fcu, 0),
        total((CLUSTER, 3), (LINKER, 12), (atoms, 12)),
    )
    assert framework.atoms.cell.lengths() == pytest.approx(UIO66, rel=3e-3)
    [(_, rank)] = pieces_and_rank(framework)
    assert rank == 3

    # The clusters and linkers that are left form the net reo.
    reo = database.get_topo("reo")
    left = nx.MultiGraph()
    for slot in fcu.edge_indices:
        first, second, _ = fcu.get_edge_ends(slot)
        if 0 not in (first, second):
            left.add_edge(first, second)
    regular = nx.MultiGraph(
        [reo.get_edge_ends(slot)[:2] for slot in reo.edge_indices]
    )
    assert nx.is_isomorphic(left, regular)


def test_a_mixture_of_defects(database, uio66, builder):
    """Clusters, linkers and different caps, in a larger cell."""
    fcu, _ = uio66
    net = fcu * (2, 1, 1)
    bbs = builder.make_bbs_by_type(
        net, {0: database.get_bb("N419")}, {(0, 0): database.get_bb("E14")}
    )
    whole = build(builder, net, bbs)
    gone = net.node_indices[0]
    around = beside(net, gone)
    # Two clusters without a common linker, and linkers beside none of them.
    other = next(
        node for node in net.node_indices[2:] if not beside(net, node) & around
    )
    around |= beside(net, other)
    single = [slot for slot in net.edge_indices if slot not in around][:2]

    phenyl = half(database.get_bb("E14"), "phenyl")
    bbs = pm.remove_nodes(net, bbs, gone, phenyl)
    bbs = pm.remove_nodes(net, bbs, other)
    bbs = pm.remove_linkers(net, bbs, single[0])
    bbs = pm.remove_linkers(net, bbs, single[1], "F")
    framework = build(builder, net, bbs)
    check(
        framework,
        whole,
        {gone, other, *around, *single},
        total(
            (CLUSTER, 6),
            (LINKER, 48 - 24 - 2),
            (Formula("C6H5"), 12),
            (Formula("H"), 12 + 2),
            (Formula("F"), 2),
        ),
    )


def test_caps_turn_if_another_twist_suits_them(database, uio66, builder):
    """2,6-Dichlorobenzoate is twisted, as chlorine atoms push the oxygens away.

    The terephthalate that was there is flat.
    """
    fcu, bbs = uio66
    phenyl = half(database.get_bb("E14"), "dichlorophenyl")
    symbols, positions = phenyl.atoms.symbols, phenyl.atoms.positions
    [anchor], ring = phenyl.attached_atoms, set(np.flatnonzero(symbols == "C"))
    for i, j in phenyl.bonds.tolist():
        for near, atom in ((i, j), (j, i)):
            if atom in ring and near in ring and near != anchor == atom:
                [h] = [
                    k
                    for bond in phenyl.bonds.tolist()
                    for k in bond
                    if near in bond and symbols[k] == "H"
                ]
                out = positions[h] - positions[near]
                positions[h] = positions[near] + 1.74 * (
                    out / np.linalg.norm(out)
                )
                symbols[h] = "Cl"
    phenyl.atoms.symbols = symbols
    assert phenyl.atoms.symbols.formula.count() == {
        "C": 6,
        "H": 3,
        "Cl": 2,
        "X": 1,
    }

    framework = build(builder, fcu, pm.remove_nodes(fcu, bbs, 0, phenyl))
    assert framework.info["min_contact"] >= CLASH_FRACTION
    normals = {}
    for slot, block in enumerate(framework.info["located_bbs"]):
        if block is not None and "Cl" in block.atoms.symbols:
            carbons = block.atoms.positions[block.atoms.symbols == "C"]
            normals[slot] = np.linalg.svd(carbons - carbons.mean(0))[2][2]
    whole = build(builder, fcu, bbs).info["located_bbs"]
    assert len(normals) == 12
    for slot, normal in normals.items():
        carbons = whole[slot].atoms.positions[whole[slot].atoms.symbols == "C"]
        flat = np.linalg.svd(carbons - carbons.mean(0))[2][2]
        angle = np.degrees(np.arccos(min(1, abs(normal @ flat))))
        assert 50 < angle <= 90.001


def test_mof5_keeps_its_clusters_turned(database, builder):
    """Neighboring clusters are mirror images, also beside a vacancy.

    Without the linkers, the clusters next to it could turn as well.
    """
    net = database.get_topo("pcu") * (2, 2, 2)
    bbs = builder.make_bbs_by_type(
        net, {0: database.get_bb("N16")}, {(0, 0): database.get_bb("E14")}
    )
    whole = build(builder, net, bbs)
    for slots in ([0], [0, 1], [0, 3, 5, 6]):
        nodes = net.node_indices[slots].tolist()
        framework = build(builder, net, pm.remove_nodes(net, bbs, nodes))
        around = set().union(*(beside(net, node) for node in nodes))
        gone = sum(
            set(net.get_edge_ends(slot)[:2]) <= set(nodes) for slot in around
        )
        cluster = Formula("Zn4O13C6")
        check(
            framework,
            whole,
            {*nodes, *around},
            total(
                (cluster, 8 - len(nodes)),
                (LINKER, 24 - len(around)),
                (Formula("H"), len(around) - gone),
            ),
        )


def test_vacancy_in_a_layer_of_molecules(layers, builder):
    """One of eight molecules of trimesic acid is missing.

    The linkers are pairs of acids, so half a pair is the cap that leaves the
    other molecules complete. COD 1555266 has the layer without defects.
    """
    database = pm.Database()
    net = database.get_topo("hcb") * (2, 2, 1)
    pair = database.get_bb(CARBOXYLIC_ACIDS)
    bbs = builder.make_bbs_by_type(
        net, {0: database.get_bb("N10")}, {(0, 0): pair}
    )
    whole = build(builder, net, bbs)
    gone = net.node_indices[0]
    bbs = pm.remove_nodes(net, bbs, gone, half(pair, "acid"))
    framework = build(builder, net, bbs)
    molecule = Formula("C9H6O6")
    np.testing.assert_allclose(
        framework.atoms.cell[:], whole.atoms.cell[:], atol=1e-6
    )
    pieces = pieces_and_rank(framework)
    assert [rank for _, rank in pieces] == [0] * 7
    assert all(f.count() == molecule.count() for f, _ in pieces)
    # All atoms that are left are where they were, those of the caps as well.
    before = whole.atoms.positions
    for position in framework.atoms.positions:
        assert np.linalg.norm(before - position, axis=1).min() < 1e-6


def test_the_node_that_is_bonded_directly(database, builder):
    """HKUST-1 without some of its paddle wheels.

    A hydrogen atom takes the place of each carboxylate on the rings.
    """
    tbo = database.get_topo("tbo")
    bbs = builder.make_bbs_by_type(
        tbo, {0: database.get_bb("N10"), 1: database.get_bb("N409")}
    )
    whole = build(builder, tbo, bbs)
    gone = [i for i in tbo.node_indices if tbo.node_types[i] == 1][:2]
    framework = build(builder, tbo, pm.remove_nodes(tbo, bbs, gone))
    n = Counter(whole.info["topology"].node_types.tolist())
    wheel = bbs[gone[0]].atoms[bbs[gone[0]].atoms.numbers > 0].symbols.formula
    check(
        framework,
        whole,
        {int(i) for i in gone},
        total(
            (Formula("C6H3"), n[0]),
            (wheel, n[1] - 2),
            (Formula("H"), 8),
        ),
    )


@pytest.mark.parametrize("name", ["tfz", "mou", "hof"])
def test_a_node_with_and_without_linkers_can_be_missing(
    database, builder, name
):
    """Some of its arms end in linkers, and the others in the next node.

    Which of its connection points are which shows only in the build. The caps
    stand where the other nodes were bonded, and the linkers get their own.
    """
    net = database.get_topo(name) * (2, 1, 1)
    blocks = {3: database.get_bb("N10"), 4: database.get_bb("N409")}
    nodes = {
        t: blocks[len(net.neighbor_list[int(i)])]
        for i, t in enumerate(net.node_types)
        if t >= 0
    }
    linker = database.get_bb("E14")
    bbs = builder.make_bbs_by_type(net, nodes, {(1, 1): linker})
    whole = builder.build(net, bbs, wrap=False, max_enlarged_atoms=0)
    gone = next(int(i) for i in net.node_indices if net.node_types[i] == 1)
    around = beside(net, gone)
    linked = {i for i in around if bbs[i] is not None}
    assert linked and linked != around

    changed = pm.remove_nodes(net, bbs, gone)
    framework = builder.build(net, changed, wrap=False, max_enlarged_atoms=0)
    # An edge to a copy of the node itself takes two arms and leaves no neighbor.
    arms = Counter(neighbor.index for neighbor in net.neighbor_list[gone])
    n = sum(k == 1 for k in arms.values())
    node = bbs[gone].atoms[bbs[gone].atoms.numbers > 0].symbols.formula
    lost = Counter(whole.atoms.symbols.formula.count())
    lost.subtract(node.count())
    for _ in linked:
        lost.subtract(LINKER.count())
    lost["H"] += n
    check(
        framework,
        whole,
        {gone} | linked,
        Formula.from_dict({s: k for s, k in lost.items() if k}),
    )


@pytest.mark.parametrize("missing", ["linker", "node", "zinc only"])
def test_zif8_settles_as_if_it_were_whole(database, builder, missing):
    """The linkers are bent, so clusters and linkers leave their slots.

    Without a zinc atom, its four linkers hang on one end. Methyl groups are in
    each other's way if a linker is turned over.
    """
    net = database.get_topo("sod")
    bbs = builder.make_bbs_by_type(
        net,
        {0: database.get_bb("N_tetrahedral_Zn")},
        {(0, 0): database.get_bb("E_2-methylimidazolate")},
    )
    whole = build(builder, net, bbs)
    assert whole.info["settled"] and whole.info["strain"] < 1e-3
    if missing == "linker":
        touched = {int(net.edge_indices[3])}
        # There is no room for water on both zinc atoms.
        bbs = pm.remove_linkers(net, bbs, touched, "F")
    else:
        gone = int(net.node_indices[0])
        touched = {gone} | beside(net, gone)
        cap = database.get_bb("C_water")
        if missing == "zinc only":
            linker = database.get_bb("E_2-methylimidazolate")
            cap = half(linker, "imidazolate", close=False)
        bbs = pm.remove_nodes(net, bbs, gone, cap)
    framework = build(builder, net, bbs)
    if missing == "zinc only":
        assert framework.info["min_contact"] == pytest.approx(
            whole.info["min_contact"], abs=1e-3
        )
    for key in ("settled", "settled_symmetry"):
        assert framework.info[key] == whole.info[key]
    # Rounding errors differ from one address in memory to the next.
    for key in ("strain", "strain_before"):
        assert framework.info[key] == pytest.approx(whole.info[key], abs=1e-9)
    assert framework.info["min_contact"] >= CLASH_FRACTION
    np.testing.assert_allclose(
        framework.atoms.cell[:], whole.atoms.cell[:], atol=1e-6
    )
    placed = (f.info["located_bbs"] for f in (framework, whole))
    for slot, (own, other) in enumerate(zip(*placed, strict=True)):
        if slot not in touched:
            np.testing.assert_allclose(
                own.atoms.positions, other.atoms.positions, atol=1e-6
            )
    assert kept_bonds(framework, touched) == kept_bonds(whole, touched)


def test_blocks_with_open_ends_do_not_settle(database, builder):
    """Nothing is known about the angle of a bond that is not there."""
    net = database.get_topo("sod")
    bbs = builder.make_bbs_by_type(
        net,
        {0: database.get_bb("N_tetrahedral_Zn")},
        {(0, 0): database.get_bb("E_2-methylimidazolate")},
    )
    gone = net.node_indices[0]
    bbs = [
        block
        and pm.BuildingBlock.from_atoms(
            block.atoms, block.name, block.bonds, block.bond_types
        )
        for block in pm.remove_nodes(net, bbs, gone, "F")
    ]
    info = build(builder, net, bbs).info
    assert not info["settled"] and not info["folded"]
    assert info["settled_symmetry"] is None
    assert np.isnan(info["strain"]) and np.isnan(info["strain_before"])
