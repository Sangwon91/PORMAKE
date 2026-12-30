"""Frameworks of rods and sheets come apart into one period of them."""

from collections import Counter
from dataclasses import replace

import ase
import ase.build
import numpy as np
import pytest

import pormake as pm
from pormake.database.net_identity import identify_as
from pormake.decomposer import DecompositionError
from pormake.decomposer.blocks_by_type import choose_by_type
from pormake.decomposer.cutting import Cuts
from pormake.decomposer.network import find_network
from pormake.decomposer.proof import SETTLED
from pormake.decomposer.rods import build_rods, shrink
from pormake.nets.net import NetFormatError
from pormake.rods_sheets.block_net import PeriodicBuildError

FRAMEWORKS = {
    "mof74": ("hcb", "Zn-MOF-74", "dobdc-ring"),
    "mil53": ("sql", "Al-MIL-53", "E14"),
    "dobpdc": ("hcb", "Zn-dobpdc", None),
}


@pytest.fixture(scope="module")
def build(layer):
    """Return a framework of rods by name."""

    def make(name):
        net, rod, linker = FRAMEWORKS[name]
        topology = layer(net)
        blocks = [None] * topology.n_slots
        for i in topology.node_indices:
            blocks[i] = pm.load_periodic_block(rod)
        if linker:
            for i in topology.edge_indices:
                blocks[i] = (
                    pm.Database().get_bb(linker)
                    if linker == "E14"
                    else pm.load_periodic_block(linker)
                )
        return pm.PeriodicBuilder().build(topology, blocks)

    return make


def content(parts):
    """Return how often each unit occurs per cell."""
    return Counter({u.known_as or u.formula: u.count for u in parts.units})


@pytest.fixture(scope="module", params=FRAMEWORKS)
def framework(request, build):
    return request.param, build(request.param)


def test_rods_come_back(framework):
    name, built = framework
    net, rod, linker = FRAMEWORKS[name]
    parts = pm.decompose(built.atoms)
    (node,) = parts.nodes
    assert node.known_as == rod
    assert isinstance(node.block, pm.PeriodicBlock)
    assert [unit.known_as for unit in parts.linkers] == [linker] * bool(linker)
    assert parts.net.periodicity == 2
    neighbors = {"hcb": 3, "sql": 4}[net]
    assert parts.net.coordination == {("node1", neighbors): node.count}
    proof = parts.verify()
    assert proof.is_reproduced
    assert proof.max_displacement < 0.05


@pytest.mark.parametrize(
    "whole",
    [
        [[1, 0, 0], [0, 1, 0], [0, 0, 2]],
        [[1, 0, 1], [0, 1, 0], [0, 0, 1]],
        [[0, 0, 1], [1, 0, 1], [0, 1, 1]],
    ],
    ids=["double period", "sheared", "along a"],
)
def test_the_period_does_not_depend_on_the_cell(framework, disguise, whole):
    _, built = framework
    atoms = disguise(built.atoms, whole)
    parts = pm.decompose(atoms)
    n_cells = round(abs(np.linalg.det(whole)))
    once = content(pm.decompose(built.atoms))
    assert content(parts) == Counter({k: n * n_cells for k, n in once.items()})
    assert sum(len(c.atoms) for c in parts.contents) == len(atoms)
    assert parts.verify().max_displacement < 0.05


def test_a_modulated_rod_keeps_its_long_period(build):
    """Two periods that differ are not one."""
    atoms = ase.build.make_supercell(build("mil53").atoms, np.diag([1, 1, 2]))
    metal = np.flatnonzero(atoms.numbers == 13)[0]
    atoms.positions[metal] += [0.2, 0.0, 0.0]
    (node,) = pm.decompose(atoms).nodes
    single = pm.load_periodic_block("Al-MIL-53")
    assert node.block.n_atoms == 2 * single.n_atoms


def test_linkers_between_rods_are_exchanged(build):
    longer = pm.Database().get_bb("E34")
    parts = pm.decompose(build("mil53").atoms)
    new = pm.decompose(parts.replace({"E14": longer}).build().atoms)
    assert content(new)["E34"] == content(parts)["E14"]
    assert new.nodes[0].known_as == "Al-MIL-53"
    with pytest.raises(ValueError, match="is a finite unit"):
        parts.replace({"linker1": pm.load_periodic_block("Al-MIL-53")})


def pillared_sheets():
    """Return layers of zinc and oxygen atoms with bipyridine in between."""
    a, zn_n, cc = 3.9, 2.1, 1.48
    # One pyridine ring, its nitrogen atom at the origin and its axis along z. It
    # stands on the diagonal of the layer, where it has the most room.
    ring = [("N", 0, 0), ("C", 1.14, 0.69), ("C", -1.14, 0.69)]
    ring += [("C", 1.19, 2.08), ("C", -1.19, 2.08), ("C", 0, 2.80)]
    ring += [("H", 2.05, 0.10), ("H", -2.05, 0.10)]
    ring += [("H", 2.13, 2.62), ("H", -2.13, 2.62)]
    c = 2 * (zn_n + 2.80) + cc
    symbols, positions = ["Zn", "O", "O"], [(0, 0, 0), (a / 2, 0, 0)]
    positions.append((0, a / 2, 0))
    for sign in (1, -1):
        for symbol, x, z in ring:
            symbols.append(symbol)
            across = x / np.sqrt(2)
            positions.append((across, across, sign * (zn_n + z)))
    return ase.Atoms(symbols, positions, cell=[a, a, c], pbc=True)


def with_copper(atoms):
    """Replace the zinc of the second layer."""
    atoms.numbers[np.flatnonzero(atoms.numbers == 30)[1]] = 29


def with_a_turned_layer(atoms):
    """Turn the second layer by a quarter, with the rings on both of its sides."""
    atoms.positions[-20:, 0] *= -1


def with_rings_across(atoms):
    """Turn the rings below the second layer by a quarter."""
    atoms.positions[-10:, 0] *= -1


@pytest.mark.parametrize(
    ("n_layers", "changed", "n_sheets"),
    [
        (1, None, 1),
        (3, None, 1),
        (2, with_a_turned_layer, 1),
        (2, with_copper, 2),
        (2, with_rings_across, 2),
    ],
    ids=["one", "three equal ones", "turned", "another metal", "another shape"],
)
def test_a_stack_of_sheets_has_the_net_that_builds_it(
    n_layers, changed, n_sheets
):
    """The chain in RCSR winds around others, and no sheet can lie on it."""
    atoms = pillared_sheets() * (1, 1, n_layers)
    if changed:
        changed(atoms)
    parts = pm.decompose(atoms)
    assert parts.net.names == ("stack",)
    assert parts.net.certainty == "proven"
    assert parts.net.is_stack
    assert parts.verify().is_reproduced

    choice = parts.net.blocks_by_type
    assert choice.topology.n_nodes == n_sheets
    assert choice.replaced == ()
    again = pm.PeriodicBuilder().build_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    assert again.info["doubts"] == []
    assert len(again.atoms) * n_layers == len(atoms) * n_sheets
    assert again.atoms.cell.volume * n_layers == pytest.approx(
        atoms.cell.volume * n_sheets, rel=1e-3
    )


def test_a_pillar_as_a_node_between_sheets(tmp_path, monkeypatch):
    """Cut out the whole pillar and put it on the chain as a node."""

    def cut_pillars(graph, numbers, convention):
        cut = frozenset(
            k
            for k, (i, j, _) in enumerate(graph.bonds)
            if {numbers[i], numbers[j]} == {7, 30}
        )
        return Cuts(cut, frozenset(), convention, ())

    monkeypatch.setattr(
        "pormake.decomposer.decomposition.find_cuts", cut_pillars
    )
    # A straight pillar with one nitrogen at each end. Its turn around
    # the sheet normal cannot change the fit or bring atoms too close.
    atoms = ase.Atoms(
        "ZnO2N2",
        [(0, 0, 0), (1.95, 0, 0), (0, 1.95, 0), (0, 0, 2.1), (0, 0, 3.2)],
        cell=[3.9, 3.9, 5.3],
        pbc=True,
    )
    net = pm.decompose(atoms).net
    part = net.network.part
    network = find_network(part, [True] * len(part.fragments))
    mixed = replace(net, network=network)
    choice = mixed.blocks_by_type
    assert mixed.topology.periodicity == 1
    assert len(choice.nodes) == 2
    path = tmp_path / "pillars.cgd"
    choice.topology.write_cgd(path)
    chain = pm.Topology(path)
    np.testing.assert_array_equal(chain.node_types, choice.topology.node_types)
    again = pm.PeriodicBuilder().build_by_type(
        chain, choice.node_bbs, choice.edge_bbs
    )
    assert sorted(again.atoms.numbers) == sorted(atoms.numbers)
    assert again.atoms.cell.volume == pytest.approx(atoms.cell.volume, rel=1e-3)


def test_a_chain_of_finite_nodes_is_no_stack():
    """It keeps the name that the databases have."""
    chain = pillared_sheets()
    c = chain.cell[2, 2]
    chain.numbers[1:3] = 17
    chain.positions[1:3] = [(2.2, 0, 0), (-2.2, 0, 0)]
    chain.set_cell([12, 12, c])
    net = pm.decompose(chain).net
    assert net.periodicity == 1
    assert not net.is_stack
    assert "lcw_component_3" in net.names


def test_a_net_with_a_larger_cell_gets_a_unit_for_every_type():
    """One cell of the crystal reaches only one of two nodes."""
    parts = pm.decompose(pillared_sheets())
    (sheet,) = parts.units
    net = pm.stack(2)
    found = identify_as(parts.net.graph, net).correspondences["stack"]
    choice = choose_by_type(net, found, [sheet], [None])
    assert choice.nodes == {0: sheet, 1: sheet}
    assert choice.edges == {}


@pytest.mark.parametrize(
    "whole", [np.eye(3, dtype=int), [[2, 1, 0], [0, 1, 0], [1, 0, 1]]]
)
def test_sheets_come_out_whole(disguise, whole):
    atoms = disguise(pillared_sheets(), whole)
    parts = pm.decompose(atoms)
    (sheet,) = parts.units
    assert isinstance(sheet.block, pm.PeriodicBlock)
    assert sheet.block.periodicity == 2
    assert sheet.formula == "C10H8N2O2Zn"
    assert sheet.n_connection_points == 2
    assert sheet.count == round(abs(np.linalg.det(whole)))
    proof = parts.verify()
    assert proof.is_complete
    assert proof.max_displacement < 0.05
    assert proof.worst(SETTLED).reason == "rods and sheets do not settle"


def test_the_search_for_an_arrangement_can_be_given_up(framework):
    _, built = framework
    parts = pm.decompose(built.atoms)
    late = parts.verify(seconds=0.0)
    assert late.is_complete
    assert late.is_cut
    assert not late.is_reproduced
    assert "the time limit of 0 s was reached" in late.worst("own net").reason
    assert not late.worst("ideal net").is_cut
    assert "did not rebuild the crystal" in late.conclusion
    # What was given up is tried again if there is more time.
    proof = parts.verify()
    assert not proof.is_cut
    assert proof.is_reproduced
    assert parts.verify(seconds=0.0) is proof


def test_the_builder_says_that_it_gave_up(build):
    parts = pm.decompose(build("mil53").atoms)
    (framework,) = parts.frameworks
    net = shrink(framework.network)
    with pytest.raises(DecompositionError, match="did not finish within 0 s"):
        build_rods(framework.crystal, net, framework.units, seconds=0.0)


def test_conflicting_bond_types_in_a_repeated_cell_are_reported(build):
    """Reducing two periods to one must not silently choose one label."""
    larger = pm.make_supercell(build("mil53"), (1, 1, 2))
    larger.bond_types[0] = "T"
    parts = pm.decompose(larger, bonds="file")
    assert any("bond types" in text for text in parts.warnings)


def _bridged_rods(centers="CN", length=7, bent=False):
    """Return one rod with one bridge along a and two along b."""
    # A Zn–O rod repeats every 12 Å. The three Zn atoms have one
    # bridge on either side, along b at 0 and 4 Å and along a at 8 Å.
    span = 4 + 1.5 * (length + 1)
    positions = [[0.0, 0.0, 2.0 * i] for i in range(6)]
    elements = ["Zn", "O"] * 3
    for axis, z in [(0, 8), (1, 0), (1, 4)]:
        for k in range(length + 2):
            point = [0.0, 0.0, float(z)]
            point[axis] = 2 + 1.5 * k
            if bent:
                point[1 - axis] = 1 - abs(4 - k) / 5
            positions.append(point)
            elements.append(centers[axis] if 2 * k == length + 1 else "C")
    return ase.Atoms(elements, positions, cell=[span, span, 12], pbc=True)


@pytest.mark.parametrize("length", [5, 7])
@pytest.mark.parametrize("centers", ["CN", "NC", "CC"])
def test_mixed_linkers_keep_their_counts_per_rod_period(
    tmp_path, centers, length
):
    """A single bridge along a and a pair along b keep their middle atoms."""
    atoms = _bridged_rods(centers, length)
    parts = pm.decompose(atoms)
    expected = Counter(atoms.symbols)
    assert Counter(parts.build().atoms.symbols) == expected
    choice = parts.net.blocks_by_type
    path = tmp_path / "layer.cgd"
    choice.topology.write_cgd(path)
    nets = [choice.topology, pm.Topology(path)]
    if centers != "CC":
        nets.append(pm.Topology.from_net(choice.topology.net))
    for net in nets:
        built = pm.PeriodicBuilder().build_by_type(
            net, choice.node_bbs, choice.edge_bbs
        )
        assert Counter(built.atoms.symbols) == expected


@pytest.mark.parametrize(
    "counts", ["", "1", "1 0", "1 -2", "2 x", "1 2 3", "1 2147483648"]
)
def test_bad_linker_counts_cannot_change_a_layer(layer, tmp_path, counts):
    """Each edge needs a positive whole number of linkers per period."""
    path = tmp_path / "layer.cgd"
    layer("sql").write_cgd(path)
    text = path.read_text()
    path.write_text(
        text.replace(
            "# PORMAKE_TYPES", f"# PORMAKE_LINKERS {counts}\n  # PORMAKE_TYPES"
        )
    )
    with pytest.raises(NetFormatError, match="PORMAKE_LINKERS"):
        pm.Topology(path)


def test_projected_counts_survive_a_known_net(tmp_path):
    """A catalog net can have the right types but lose the bundle sizes."""
    atoms = _bridged_rods() * (2, 1, 1)
    atoms.symbols[len(atoms) // 2] = "Cu"
    path = tmp_path / "example.cgd"
    database = pm.Database(topo_dir=tmp_path, download=False)
    choice = pm.decompose(
        atoms, database=database, name="example"
    ).net.blocks_on_crystal
    choice.topology.write_cgd(path)
    lines = path.read_text().splitlines()
    path.write_text(
        "\n".join(line for line in lines if "PORMAKE_LINKERS" not in line)
        + "\n"
    )
    parts = pm.decompose(
        atoms, database=pm.Database(topo_dir=tmp_path, download=False)
    )
    assert "example" in parts.net.names
    choice = parts.net.blocks_by_type
    built = pm.PeriodicBuilder().build_by_type(
        choice.topology, choice.node_bbs, choice.edge_bbs
    )
    assert Counter(built.atoms.symbols) == Counter(atoms.symbols)


@pytest.mark.parametrize("n", [1, 2])
def test_group_search_respects_counts_per_period(tmp_path, n):
    """Neither two nor four linkers can consume the six points of a rod."""
    atoms = _bridged_rods(bent=True)
    choice = pm.decompose(atoms).net.blocks_by_type
    path = tmp_path / "bent.cgd"
    choice.topology.write_cgd(path)
    lines = path.read_text().splitlines()
    path.write_text(
        "\n".join(
            f"  # PORMAKE_LINKERS {n} {n}"
            if "PORMAKE_LINKERS" in line
            else line
            for line in lines
        )
        + "\n"
    )
    with pytest.raises(PeriodicBuildError, match="linker counts"):
        pm.PeriodicBuilder().build_by_type(
            pm.Topology(path),
            choice.node_bbs,
            choice.edge_bbs,
            max_enlarged_atoms=0,
        )


@pytest.mark.parametrize("second", ["2 1", "1 2", "1 1", "2 2"])
def test_repeated_layers_respect_both_sets_of_counts(tmp_path, second):
    """A second layer may only copy a first layer with the same counts."""
    atoms = _bridged_rods(bent=True)
    choice = pm.decompose(atoms).net.blocks_by_type
    path = tmp_path / "layers.cgd"
    (choice.topology * (1, 1, 2)).write_cgd(path)
    text = path.read_text()
    assert "PORMAKE_LINKERS 2 1 2 1" in text
    path.write_text(text.replace("2 1 2 1", f"2 1 {second}"))

    def build():
        """Build without adding another period."""
        return pm.PeriodicBuilder().build_by_type(
            pm.Topology(path),
            choice.node_bbs,
            choice.edge_bbs,
            max_enlarged_atoms=0,
        )

    if second == "2 1":
        assert Counter(build().atoms.symbols) == Counter(
            (atoms * (1, 1, 2)).symbols
        )
    else:
        with pytest.raises(PeriodicBuildError):
            build()
